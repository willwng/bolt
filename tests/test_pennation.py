"""
Validate pennation model (bolt/_src/muscle/pennation.py) against OpenSim's MuscleFixedWidthPennationModel.

For every muscle of every test model, Bolt's functions and OpenSim's are evaluated on the same inputs over Bolt's
fiber-length range [min, max]. Bolt's minimum fiber length is the larger of the pennation model's minimum and its
contraction model's floor (0.2 for DGF), so below the floor the fiber state is clamped: the pennation angle there must
be OpenSim's angle at the clamped length.
"""

from __future__ import annotations

import math

import numpy as np
import opensim as osim
import pytest
import warp as wp

import bolt
from bolt import consts
from bolt._src.muscle import pennation
from models import MODEL_NAMES, model_path
from tolerances import MUSCLE_SPEED_MS

ANGLE_ATOL = 2e-6     # rad (float32)
LENGTH_RTOL = 2e-6
VELOCITY_ATOL = MUSCLE_SPEED_MS  # m/s (rad/s for the pennation angular velocity)
VELOCITY_RTOL = 5e-5  # float32: tan(phi) near the 84 deg cap and muscle - fiber velocity cancellation
N_LENGTHS = 41


@wp.kernel
def _pennation_kernel(
        phi_opt: wp.array(dtype=float),
        l_opt: wp.array(dtype=float),
        s_min: wp.array(dtype=float),
        s: wp.array(dtype=float),
        v: wp.array(dtype=float),
        path_length: wp.array(dtype=float),
        path_velocity: wp.array(dtype=float),
        tendon_slack: wp.array(dtype=float),
        # out
        width: wp.array(dtype=float),
        phi: wp.array(dtype=float),
        dphi: wp.array(dtype=float),
        fiber_vel_at: wp.array(dtype=float),
        tendon_vel: wp.array(dtype=float),
        fiber_vel: wp.array(dtype=float),
        rigid_fiber_length: wp.array(dtype=float),
):
    i = wp.tid()
    width[i] = pennation.get_fiber_width(l_opt[i], phi_opt[i])
    p = pennation.calc_pennation_angle(phi_opt[i], l_opt[i], s[i], s_min[i])
    phi[i] = p
    length = s[i] * l_opt[i]
    d = pennation.calc_pennation_angular_velocity(phi_opt[i], length, v[i], wp.tan(p))
    dphi[i] = d
    fiber_vel_at[i] = pennation.calc_fiber_velocity_along_tendon(length, v[i], wp.sin(p), wp.cos(p), d)
    tv = pennation.calc_tendon_velocity(wp.cos(p), wp.sin(p), d, length, v[i], path_velocity[i])
    tendon_vel[i] = tv
    fiber_vel[i] = pennation.calc_fiber_velocity(wp.cos(p), path_velocity[i], tv)
    rigid_fiber_length[i] = pennation.calc_fiber_length(
        path_length[i], l_opt[i], phi_opt[i], tendon_slack[i], s_min[i] * l_opt[i])


@pytest.fixture(scope="module", params=MODEL_NAMES)
def comparison(request):
    path = model_path(request.param)
    load = bolt.load_model(model_path=path, n_worlds=1, integrator=bolt.IntegratorType.EULER_FIXED,
                           requires_visuals=False)
    md = load.model.muscle_metadata.numpy()
    osim_model = osim.Model(path)
    osim_model.initSystem()
    muscles = osim_model.getMuscles()
    rng = np.random.default_rng(0)

    rows = {k: [] for k in ("muscle", "phi_opt", "l_opt", "s_min", "s", "v", "path_length", "path_velocity",
                            "tendon_slack", "osim_min_norm", "max_pennation")}
    pms = []
    for name, j in load.muscle_id_lookup.items():
        m = muscles.get(name)
        m = getattr(osim, m.getConcreteClassName()).safeDownCast(m)
        l_opt = float(md["optimal_fiber_length"][j])
        phi_opt = float(md["optimal_pennation_angle"][j])
        max_pen = m.get_maximum_pennation_angle()
        pm = osim.MuscleFixedWidthPennationModel(l_opt, phi_opt, max_pen)
        pm.finalizeFromProperties()
        s_min, s_max = float(md["min_norm_fiber_length"][j]), float(md["max_norm_fiber_length"][j])
        # Bolt's range, plus a few clamped lengths below its minimum
        s = np.concatenate([np.linspace(s_min, s_max, N_LENGTHS), s_min * np.array([0.5, 0.9, 0.999])])
        n = len(s)
        l_s = float(md["tendon_slack_length"][j])
        # rigid-tendon path lengths spanning the region below and above the minimum length along the tendon
        lat = np.linspace(-0.2, 1.5, n) * l_opt
        rows["muscle"] += [name] * n
        rows["phi_opt"] += [phi_opt] * n
        rows["l_opt"] += [l_opt] * n
        rows["s_min"] += [s_min] * n
        rows["s"] += list(s)
        rows["v"] += list(rng.uniform(-1.0, 1.0, n) * l_opt * 10.0)
        rows["path_length"] += list(l_s + lat)
        rows["path_velocity"] += list(rng.uniform(-1.0, 1.0, n))
        rows["tendon_slack"] += [l_s] * n
        rows["osim_min_norm"] += [pm.getMinimumFiberLength() / l_opt] * n
        rows["max_pennation"] += [max_pen] * n
        pms += [pm] * n

    arr = {k: np.array(v) for k, v in rows.items() if k != "muscle"}
    n = len(pms)
    outs = {k: wp.zeros(n, dtype=float) for k in ("width", "phi", "dphi", "fiber_vel_at", "tendon_vel", "fiber_vel",
                                                  "rigid_fiber_length")}
    f32 = lambda k: wp.array(arr[k].astype(np.float32), dtype=float)  # noqa: E731
    wp.launch(_pennation_kernel, dim=n,
              inputs=[f32("phi_opt"), f32("l_opt"), f32("s_min"), f32("s"), f32("v"), f32("path_length"),
                      f32("path_velocity"), f32("tendon_slack")],
              outputs=list(outs.values()))
    bolt_out = {k: o.numpy().astype(float) for k, o in outs.items()}

    # OpenSim on the same inputs (angle at the clamped length below Bolt's minimum)
    ref = {k: np.zeros(n) for k in outs}
    for i, pm in enumerate(pms):
        l_opt = arr["l_opt"][i]
        length = max(arr["s"][i], arr["s_min"][i]) * l_opt
        p = pm.calcPennationAngle(length)
        ref["width"][i] = pm.getParallelogramHeight()
        ref["phi"][i] = p
        length = arr["s"][i] * l_opt  # velocities use the unclamped length, as Bolt's kernel above
        d = pm.calcPennationAngularVelocity(math.tan(p), length, arr["v"][i])
        ref["dphi"][i] = d
        ref["fiber_vel_at"][i] = pm.calcFiberVelocityAlongTendon(length, arr["v"][i], math.sin(p), math.cos(p), d)
        tv = pm.calcTendonVelocity(math.cos(p), math.sin(p), d, length, arr["v"][i], arr["path_velocity"][i])
        ref["tendon_vel"][i] = tv
        ref["fiber_vel"][i] = pm.calcFiberVelocity(math.cos(p), arr["path_velocity"][i], tv)
        ref["rigid_fiber_length"][i] = pm.calcFiberLength(arr["path_length"][i], arr["tendon_slack"][i])
    return {"bolt": bolt_out, "osim": ref, "inputs": arr, "muscles": np.array(rows["muscle"])}


def _worst(c, key, err):
    i = int(np.argmax(err))
    return f"{key}: worst {c['muscles'][i]} s={c['inputs']['s'][i]:.4f}: bolt {c['bolt'][key][i]} osim {c['osim'][key][i]}"


def test_max_pennation_angle_matches(comparison):
    np.testing.assert_allclose(comparison["inputs"]["max_pennation"], consts.M_MAX_PENNATION_ANGLE, atol=1e-7)


def test_minimum_fiber_length_covers_pennation_minimum(comparison):
    """ Bolt's minimum is OpenSim's pennation minimum, or the contraction model's floor where that is longer """
    c = comparison["inputs"]
    expected = np.maximum(c["osim_min_norm"], consts.MIN_NORM_FIBER_LENGTH)
    np.testing.assert_allclose(c["s_min"], expected, rtol=1e-5)


@pytest.mark.parametrize("key", ["width", "phi", "dphi", "fiber_vel_at", "tendon_vel", "fiber_vel"])
def test_pennation_functions_match_opensim(comparison, key):
    b, o = comparison["bolt"][key], comparison["osim"][key]
    atol, rtol = (ANGLE_ATOL, LENGTH_RTOL) if key in ("width", "phi") else (VELOCITY_ATOL, VELOCITY_RTOL)
    err = np.abs(b - o) - (atol + rtol * np.abs(o))
    assert np.all(err <= 0.0), _worst(comparison, key, err)


def test_pennation_angle_continuous_at_minimum(comparison):
    """ No jump between Bolt's minimum length and just above it """
    c, phi = comparison["inputs"], comparison["bolt"]["phi"]
    at_min = np.isclose(c["s"], c["s_min"], rtol=0, atol=1e-7)
    nxt = np.flatnonzero(at_min) + 1  # next sample in the linspace
    jump = np.abs(phi[nxt] - phi[at_min])
    step = c["s"][nxt] - c["s"][at_min]
    # |dphi/ds| = tan(phi)/s bounds the change over one sample
    bound = np.tan(phi[at_min]) / c["s"][at_min] * step * 1.5 + ANGLE_ATOL
    assert np.all(jump <= bound)


def test_rigid_tendon_fiber_length_below_minimum(comparison):
    """
    Below the minimum length along the tendon, calc_fiber_length returns the minimum fiber length itself, not the
    minimum length along the tendon (which the contraction kernel's clamp would otherwise hide)
    """
    c = comparison
    x = c["inputs"]
    s_min_len = x["s_min"] * x["l_opt"]
    below = x["path_length"] - x["tendon_slack"] < s_min_len * math.cos(consts.M_MAX_PENNATION_ANGLE)
    assert below.any(), "the inputs must reach below the minimum length along the tendon"
    np.testing.assert_allclose(c["bolt"]["rigid_fiber_length"][below], s_min_len[below], rtol=LENGTH_RTOL)


def test_rigid_tendon_fiber_length_matches_opensim(comparison):
    """ Below the minimum length along the tendon both return the minimum fiber length (Bolt's, which is OpenSim's
    unless the contraction floor is longer) """
    c = comparison
    b, o = c["bolt"]["rigid_fiber_length"], c["osim"]["rigid_fiber_length"]
    s_min_len = c["inputs"]["s_min"] * c["inputs"]["l_opt"]
    # Bolt clamps the result to its own minimum afterwards (contraction kernel); compare after that clamp
    b, o = np.maximum(b, s_min_len), np.maximum(o, s_min_len)
    np.testing.assert_allclose(b, o, rtol=LENGTH_RTOL, atol=1e-7)
