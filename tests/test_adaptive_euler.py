"""
Adaptive Euler's linearly implicit update of stiff fibers (m.opt.linearly_implicit_fibers, integrate/common.py) on the
Warp path.

The update's closed-form J = d sdot / ds and sdot_t (contraction.fiber_state_jacobian_dgf) are checked against finite
differences of the fwd's fiber state derivative, and the steps against a tight-accuracy reference.
"""

from __future__ import annotations

import numpy as np
import pytest
import warp as wp

import bolt
from bolt._src.muscle import contraction
from bolt._src.pipeline import forward
from bolt.types import FiberVelocityInfo
from bolt.types import MuscleLengthInfo
from bolt.types import MuscleMetadata
from models import POINT_PATH_MODEL, STANDING_PELVIS_HEIGHT, model_path

N_WORLDS = 64

pytestmark = pytest.mark.skipif(not wp.is_cuda_available(), reason="the fiber states' tests run on CUDA")


@wp.kernel
def _fiber_state_jacobian(
        muscle_metadata: wp.array(dtype=MuscleMetadata),
        muscle_length_info: wp.array2d(dtype=MuscleLengthInfo),
        muscle_velocity_info: wp.array2d(dtype=FiberVelocityInfo),
        m_act: wp.array2d(dtype=float),
        m_act_dot: wp.array2d(dtype=float),
        muscle_velocity: wp.array2d(dtype=float),
        out: wp.array2d(dtype=wp.vec2),
):
    w, i = wp.tid()
    out[w, i] = contraction.fiber_state_jacobian_dgf(muscle_metadata[i], muscle_length_info[w, i],
                                                     muscle_velocity_info[w, i], m_act[w, i], m_act_dot[w, i],
                                                     muscle_velocity[w, i])


def _jacobian(m, d) -> tuple[np.ndarray, np.ndarray]:
    """ (J, sdot_t) per world and muscle, from the last fwd's muscle info """
    out = wp.zeros((d.nworld, m.nmuscle), dtype=wp.vec2)
    wp.launch(_fiber_state_jacobian, dim=(d.nworld, m.nmuscle),
              inputs=[m.muscle_metadata, d.muscle_length_info, d.muscle_velocity_info, d.m_act, d.m_act_dot,
                      d.muscle_velocity], outputs=[out])
    jt = out.numpy().astype(np.float64)
    return jt[..., 0], jt[..., 1]


def _sdot(m, d, m_state: np.ndarray | None = None, m_act: np.ndarray | None = None) -> np.ndarray:
    """ The fwd's fiber state derivatives with m_state and m_act set """
    if m_state is not None:
        d.m_state.assign(m_state.astype(np.float32))
    if m_act is not None:
        d.m_act.assign(m_act.astype(np.float32))
    forward.fwd(m, d)
    return d.m_state_dot.numpy().astype(np.float64)


def _load(name: str = POINT_PATH_MODEL, seed: int = 3, speed: float = 0.5):
    """
    The model standing with its joints perturbed, reset (equilibrated fibers), then random speeds, excitations and
    activations
    """
    lr = bolt.load_model(model_path=model_path(name), n_worlds=N_WORLDS, integrator=bolt.IntegratorType.EULER_ADAPTIVE,
                         requires_visuals=False)
    m, d = lr.model, lr.data
    rng = np.random.default_rng(seed)
    q = d.qpos.numpy()
    q[:, lr.qpos_id_lookup["pelvis_ty"]] = STANDING_PELVIS_HEIGHT[name]
    ids = [i for n, i in lr.qpos_id_lookup.items() if not n.startswith("pelvis")]
    q[:, ids] += 0.05 * rng.standard_normal((N_WORLDS, len(ids)))
    d.qpos.assign(q.astype(np.float32))
    d.world_reset.fill_(True)
    bolt.reset(m, d)
    d.m_excitations.assign(rng.uniform(0.0, 0.5, size=(N_WORLDS, m.nmuscle)).astype(np.float32))
    d.m_act.assign(rng.uniform(0.05, 1.0, size=(N_WORLDS, m.nmuscle)).astype(np.float32))
    d.qvel.assign(speed * rng.standard_normal((N_WORLDS, m.nv)).astype(np.float32))
    forward.fwd(m, d)
    return lr


def _smooth_fibers(m, d) -> np.ndarray:
    """ The compliant fibers away from the kinks of sdot (slack tendon, tendon force clamp, minimum length) """
    elastic = ~m.muscle_metadata.numpy()["ignore_tendon_compliance"]
    fse = d.muscle_length_info.numpy()["tendon_force_multiplier"]
    s = d.m_state.numpy()
    s_min = m.muscle_metadata.numpy()["min_norm_fiber_length"]
    return elastic[None, :] & (fse > 0.01) & (fse < 4.9) & (s > s_min + 0.05)


def test_fiber_state_jacobian_matches_finite_differences():
    """
    J against central differences of sdot in s, by c / |J| (the fiber's own scale: c = 0.1 balances the curvature of
    the exponential tendon curve against the fiber velocity solve's tolerance): measured within 6e-3 of |J| (1.3e-2 on
    other states)
    """
    lr = _load()
    m, d = lr.model, lr.data
    J, _ = _jacobian(m, d)
    smooth = _smooth_fibers(m, d)
    stiff = smooth & (np.abs(J) > 50.0)
    assert stiff.sum() > 100, "the test needs stiff fibers"
    s0 = d.m_state.numpy().astype(np.float64)
    ds = np.where(stiff, 0.1 / np.maximum(np.abs(J), 1.0), 0.0)
    fd = (_sdot(m, d, s0 + ds) - _sdot(m, d, s0 - ds)) / np.where(stiff, 2.0 * ds, 1.0)
    err = np.abs(fd - J)[stiff] / np.abs(J)[stiff]
    assert err.max() < 3e-2, f"J relative difference from finite differences up to {err.max():.2e}"


def test_fiber_state_time_derivative_matches_finite_differences():
    """
    At rest (no path velocity), sdot_t is the activation's part, (d sdot / da) * a_dot: against central differences of
    sdot in the activation (by 1e-2): measured within 1.2e-2
    """
    lr = _load(speed=0.0)
    m, d = lr.model, lr.data
    assert np.abs(d.muscle_velocity.numpy()).max() == 0.0
    _, sdot_t = _jacobian(m, d)
    a0, adot = d.m_act.numpy().astype(np.float64), d.m_act_dot.numpy().astype(np.float64)
    da = 1e-2
    checked = _smooth_fibers(m, d) & (np.abs(sdot_t) > 10.0) & (a0 > 2.0 * da)
    assert checked.sum() > 100, "the test needs fibers whose sdot changes with the activation"
    fd = (_sdot(m, d, m_act=a0 + da) - _sdot(m, d, m_act=a0 - da)) / (2.0 * da) * adot
    err = np.abs(fd - sdot_t)[checked] / np.abs(sdot_t)[checked]
    assert err.max() < 3e-2, f"sdot_t relative difference from finite differences up to {err.max():.2e}"


# --- steps against a tight reference ---

STEP_STATE = ["time", "next_time", "qpos", "qvel", "m_state", "m_act", "step_size", "prev_error", "step_accepted"]
REFERENCE_ACCURACY = 3e-5  # plain adaptive Euler: measured within 1.3e-4 (fibers) and 6e-4 (qpos) of 1e-5's


class Steps:
    """ One 10 ms step of POINT_PATH_MODEL from the same state, by options; the reference: REFERENCE_ACCURACY """

    def __init__(self):
        self.lr = _load()
        d = self.lr.data
        self.s0 = {f: getattr(d, f).numpy().copy() for f in STEP_STATE}
        self.ref = self.step(REFERENCE_ACCURACY, linearly_implicit_fibers=False)

    def step(self, accuracy: float, **options) -> dict:
        m, d = self.lr.model, self.lr.data
        for f, v in self.s0.items():
            getattr(d, f).assign(v)
        for k, v in options.items():
            setattr(m.opt, k, v)
        m.opt.accuracy = accuracy
        bolt.increment_next_time(m, d, 0.01)
        bolt.step(m, d)
        out = {f: getattr(d, f).numpy().astype(np.float64) for f in ("qpos", "m_state")}
        out["attempts"] = d.steps_attempted.numpy().copy()
        return out

    def errors(self, out: dict) -> tuple[float, float]:
        """ The largest coordinate and fiber state differences from the reference """
        return (float(np.abs(out["qpos"] - self.ref["qpos"]).max()),
                float(np.abs(out["m_state"] - self.ref["m_state"]).max()))


@pytest.fixture(scope="module")
def steps() -> Steps:
    return Steps()


def test_linearly_implicit_fibers_converge(steps):
    """
    With the linearly implicit update, the fiber states converge to the reference as the accuracy tightens: measured
    within 2.8e-3 at accuracy 0.1 and 1.5e-4 at 1e-3. At 0.1, the explicit update lets a stiff fiber overshoot by 0.23
    """
    (_, loose), (_, tight) = (steps.errors(steps.step(acc, linearly_implicit_fibers=True)) for acc in (0.1, 1e-3))
    _, explicit = steps.errors(steps.step(0.1, linearly_implicit_fibers=False))
    assert loose < 1e-2 and tight < 1e-3 and tight < 0.2 * loose, f"fiber state errors {loose:.2e}, {tight:.2e}"
    assert explicit > 10.0 * loose, f"explicit update's fiber state error {explicit:.2e}: the test checks nothing"
