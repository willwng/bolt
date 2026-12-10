"""
The fused pipeline (m.opt.fused, bolt/_src/cuda/pipeline.py) must compute what the per-stage Warp kernels compute.

Stages: from a state realized by the Warp fwd, each fused stage's outputs are first set to another state's values (so
an output the stage fails to write fails the comparison), then the stage runs on the realized inputs and its outputs
are compared with the Warp fwd's. Pipeline: a fused fwd against a Warp fwd, and fused steps against integrate_adaptive.
CUDA only.
"""

from __future__ import annotations

import numpy as np
import pytest
import warp as wp

import bolt
from bolt._src.cuda import pipeline
from bolt._src.pipeline import forward
from bolt._src.pipeline import step as step_mod
from models import FN_PATH_FILE, FN_PATH_MODEL, STANDING_PELVIS_HEIGHT, model_path

N_WORLDS = 16
# Relative to each field's largest magnitude. The fused kernels sum in other orders than the reference's atomics, and
# the accelerations amplify the difference (measured up to ~2e-6)
RTOL = 1e-5
# The fiber velocity solve (force_curves.calc_damped_norm_fiber_velocity) stops within a force tolerance, and on weak
# or barely stretched muscles, whose force hardly depends on the velocity, rounding differences (another compilation,
# other fused multiply-adds) move where it stops: the velocity differs by ~1e-4 of the largest one while both solutions
# are converged. So the fields derived from it are compared loosely, and the solve is checked by its equilibrium
# residual instead (_check_solve)
RTOL_FIBER_VELOCITY = 1e-3
FIBER_VELOCITY_FIELDS = {"m_state_dot", "muscle_velocity_info", "muscle_norm_fiber_velocity",
                         "muscle_active_velocity_multiplier", "muscle_actuation_active", "muscle_dynamics_info"}

# Each stage's outputs. Not body_P, body_PPlus, body_eps, body_zPlus: articulated-body intermediates the fused kernels
# keep on chip
KINEMATICS = ["cst_fn_output", "mob_scratch", "mob_X_FM", "mob_X_PB", "mob_X_GB", "mob_H_FM", "mob_H", "mob_phi",
              "body_COM_G", "body_Mk_G", "subtree_com", "subtree_mass", "qdot", "body_V_FM", "body_V_PB_G",
              "body_V_GB", "mob_HDot_FM", "mob_HDot", "body_VD_PB_G", "body_gyro_force", "mob_coriolis_acc",
              "body_total_coriolis_acc", "body_total_centrifugal_force"]
MUSCLE_DYNAMICS = ["muscle_length", "muscle_velocity", "m_act_dot", "m_state_dot", "muscle_actuation", "qfrc_muscle"]
MUSCLE_OBSERVATIONS = ["muscle_moment_arm", "muscle_length_info", "muscle_velocity_info", "muscle_dynamics_info",
                       "muscle_passive_length_multiplier", "muscle_active_length_multiplier",
                       "muscle_active_velocity_multiplier", "muscle_actuation_active", "muscle_actuation_passive",
                       "muscle_norm_fiber_length", "muscle_norm_fiber_velocity"]
FORCES = ["body_F_gravity", "body_F_contact", "body_F", "ufrc_spring", "ufrc_damper", "ufrc_limit", "ufrc_actuator",
          "ufrc_muscle", "ufrc_total"]
DYNAMICS = ["mob_G", "mob_DI", "body_articulated_centrifugal_force", "qacc", "body_A_GB"]
# What observe() writes besides the muscle observations
WORLD_OBSERVATIONS = ["site_pos_G", "site_vel_G", "geom_X", "grf", "geom_cforce", "geom_self_cforce",
                      "body_self_cforce"]

pytestmark = pytest.mark.skipif(not wp.is_cuda_available(), reason="the fused pipeline is CUDA only")


def _flat(a: wp.array | np.ndarray) -> np.ndarray:
    x = a.numpy() if isinstance(a, wp.array) else a
    if x.dtype.fields:
        x = np.concatenate([x[f].reshape(x.shape + (-1,)).astype(np.float64) for f in x.dtype.names], axis=-1)
    return x.reshape(x.shape[0], -1).astype(np.float64)


def _check(d, ref: dict, fields: list[str], rows=slice(None)):
    for f in fields:
        x, r = _flat(getattr(d, f))[rows], ref[f][rows]
        err = np.abs(x - r).max() / max(np.abs(r).max(), 1e-12)
        rtol = RTOL_FIBER_VELOCITY if f in FIBER_VELOCITY_FIELDS else RTOL
        assert err < rtol, f"{f}: relative error {err:.2e}"


def _residual(m, di: wp.array | np.ndarray) -> np.ndarray:
    """
    The fiber velocity solve's equilibrium residual |F_fiber cos(pennation) - F_tendon| of the elastic-tendon muscles,
    from the muscle dynamics infos
    """
    di = di.numpy() if isinstance(di, wp.array) else di
    elastic = ~m.muscle_metadata.numpy()["ignore_tendon_compliance"]
    return np.abs(di["fiber_force_along_tendon"] - di["tendon_force"])[:, elastic].astype(np.float64)


def _check_solve(m, res: np.ndarray, ref_residual: np.ndarray):
    """
    The residual no worse than twice the reference's or the solve's tolerance (force_curves: max(1e-10 F_iso, 1e-4)).
    Twice: the solve stops on its own expression of the fiber force, which rounds differently from the outputs' one
    """
    elastic = ~m.muscle_metadata.numpy()["ignore_tendon_compliance"]
    tol = np.maximum(1e-10 * m.muscle_metadata.numpy()["max_isometric_force"], 1e-4)[elastic]
    assert (res <= 2.0 * np.maximum(ref_residual, tol)).all(), f"fiber velocity solve residual up to {res.max():.3g} N"


def _set_state(lr, seed: int):
    """ A random state with the contacts engaged, reset (equilibrated fibers, valid activations), then random speeds,
    excitations and activations """
    m, d = lr.model, lr.data
    rng = np.random.default_rng(seed)
    qpos = lr.data.qpos.numpy()
    qpos[:, lr.qpos_id_lookup["pelvis_ty"]] = STANDING_PELVIS_HEIGHT[FN_PATH_MODEL] - 0.01
    ids = [i for n, i in lr.qpos_id_lookup.items() if not n.startswith("pelvis")]
    qpos[:, ids] += 0.15 * rng.standard_normal((N_WORLDS, len(ids)))
    d.qpos.assign(qpos.astype(np.float32))
    d.world_reset.fill_(True)
    bolt.reset(m, d)
    d.qvel.assign(0.5 * rng.standard_normal((N_WORLDS, m.nv)).astype(np.float32))
    d.m_excitations.assign(rng.uniform(0.0, 1.0, size=(N_WORLDS, m.nmuscle)).astype(np.float32))
    d.m_act.assign(rng.uniform(0.05, 1.0, size=(N_WORLDS, m.nmuscle)).astype(np.float32))
    if m.nactuator:
        d.a_act.assign(rng.uniform(0.0, 1.0, size=(N_WORLDS, m.nactuator)).astype(np.float32))


def _load(n_worlds: int = N_WORLDS, explicit_gravity: bool = True):
    lr = bolt.load_model(model_path=model_path(FN_PATH_MODEL), n_worlds=n_worlds,
                         integrator=bolt.IntegratorType.EULER_ADAPTIVE, requires_visuals=False,
                         muscle_fn_path=FN_PATH_FILE, fused=True)
    lr.model.opt.explicit_gravity = explicit_gravity
    return lr


def _restore(d, snapshot: dict):
    for k, v in snapshot.items():
        getattr(d, k).assign(v)


def _realized(lr, outputs: list[str]):
    """
    Realizes state 1 by the Warp fwd, then sets outputs to state 2's values. Returns the reference: state 1's Data
    outputs and contact count (flattened, _flat), and its fiber velocity solve's residual
    """
    m, d = lr.model, lr.data
    m.opt.fused = False
    _set_state(lr, seed=2)
    forward.fwd(m, d)
    other = {f: getattr(d, f).numpy().copy() for f in outputs}
    _set_state(lr, seed=1)
    forward.fwd(m, d)
    ref = {f: _flat(getattr(d, f)) for f in outputs + ["nacon"]}
    residual = _residual(m, d.muscle_dynamics_info)
    for f in outputs:
        getattr(d, f).assign(other[f])
    m.opt.fused = True
    return ref, residual


# --- stages ---

def test_kinematics():
    lr = _load()
    m, d = lr.model, lr.data
    ref, _ = _realized(lr, KINEMATICS)
    pipeline.get(m, d).kinematics(m, d)
    _check(d, ref, KINEMATICS)


def test_muscles():
    lr = _load()
    m, d = lr.model, lr.data
    fields = MUSCLE_DYNAMICS + MUSCLE_OBSERVATIONS
    ref, ref_residual = _realized(lr, fields)
    pipeline.get(m, d).muscles(m, d)
    _check(d, ref, fields)
    _check_solve(m, _residual(m, d.muscle_dynamics_info), ref_residual)


def test_muscle_passes_write_their_outputs_only():
    """ The substeps' pass writes the dynamics outputs only, the observation pass the observations only """
    lr = _load()
    m, d = lr.model, lr.data
    fields = MUSCLE_DYNAMICS + MUSCLE_OBSERVATIONS
    ref, _ = _realized(lr, fields)
    other = {f: _flat(getattr(d, f)) for f in fields}
    stages = pipeline.get(m, d)
    stages.muscles(m, d, dynamics=True, observations=False)
    _check(d, ref, MUSCLE_DYNAMICS)
    _check(d, other, MUSCLE_OBSERVATIONS)
    stages.muscles(m, d, dynamics=False, observations=True)
    _check(d, ref, fields)


@pytest.mark.parametrize("explicit_gravity", [True, False], ids=["gravity-force", "gravity-acceleration"])
def test_forces(explicit_gravity):
    lr = _load(explicit_gravity=explicit_gravity)
    m, d = lr.model, lr.data
    ref, _ = _realized(lr, FORCES)
    assert int(d.nacon.numpy()[0]) > 0 and np.abs(ref["body_F_contact"]).max() > 0.0, "the test needs contacts"
    pipeline.get(m, d).forces(m, d)
    _check(d, ref, FORCES)


@pytest.mark.parametrize("explicit_gravity", [True, False], ids=["gravity-force", "gravity-acceleration"])
def test_dynamics(explicit_gravity):
    lr = _load(explicit_gravity=explicit_gravity)
    m, d = lr.model, lr.data
    ref, _ = _realized(lr, DYNAMICS)
    pipeline.get(m, d).dynamics(m, d)
    _check(d, ref, DYNAMICS)


def test_stages_skip_done_worlds():
    """ The worlds done integrating keep their values """
    lr = _load()
    m, d = lr.model, lr.data
    fields = KINEMATICS + MUSCLE_DYNAMICS + MUSCLE_OBSERVATIONS + FORCES + DYNAMICS
    _set_state(lr, seed=4)
    forward.fwd(m, d)
    before = {f: _flat(getattr(d, f)) for f in fields}
    done = np.arange(N_WORLDS) % 3 == 0
    rng = np.random.default_rng(5)
    d.qpos.assign(d.qpos.numpy() + 0.1 * rng.standard_normal(d.qpos.shape).astype(np.float32))
    d.qvel.assign(d.qvel.numpy() + rng.standard_normal(d.qvel.shape).astype(np.float32))
    d.integration_done.assign(done)
    pipeline.get(m, d).fwd(m, d, observe=False)
    pipeline.get(m, d).muscles(m, d, dynamics=False, observations=True)
    for f in fields:
        np.testing.assert_array_equal(_flat(getattr(d, f))[done], before[f][done], err_msg=f)


# --- the pipeline ---

def test_fwd_matches_warp():
    lr = _load()
    m, d = lr.model, lr.data
    fields = KINEMATICS + MUSCLE_DYNAMICS + MUSCLE_OBSERVATIONS + FORCES + DYNAMICS + WORLD_OBSERVATIONS
    ref, ref_residual = _realized(lr, fields)
    forward.fwd(m, d)
    _check(d, ref, fields)
    _check_solve(m, _residual(m, d.muscle_dynamics_info), ref_residual)
    np.testing.assert_array_equal(_flat(d.nacon), ref["nacon"])


def test_unsupported_models_raise():
    with pytest.raises(ValueError, match="point or wrapping muscle paths"):
        bolt.load_model(model_path=model_path(FN_PATH_MODEL), n_worlds=2, integrator=bolt.IntegratorType.EULER_ADAPTIVE,
                        requires_visuals=False, fused=True)
    with pytest.raises(ValueError, match="only EULER_ADAPTIVE"):
        bolt.load_model(model_path=model_path(FN_PATH_MODEL), n_worlds=2, integrator=bolt.IntegratorType.RK4_FIXED,
                        requires_visuals=False, muscle_fn_path=FN_PATH_FILE, fused=True)


def test_reinitialize_rechecks_options():
    """ An unsupported option set after load_model(fused=True) is reported by reinitialize_model, not at capture """
    lr = _load(n_worlds=2)
    bolt.set_implicit_friction_damping(lr.model, True)
    with pytest.raises(ValueError, match="implicit friction damping"):
        bolt.reinitialize_model(lr.model, lr.data)


def test_reinitialize_rebuilds_for_model_changes():
    """
    The kernels bake in the model, so a change after load_model(fused=True) (here the activation dynamics) is picked
    up by reinitialize_model, after which the step still captures into a graph
    """
    lr = _load(n_worlds=2)
    m, d = lr.model, lr.data
    assert not pipeline.get(m, d).muscle.activation_dgf
    bolt.set_activation_type(m, bolt.ActivationType.DGF)
    bolt.reinitialize_model(m, d)
    assert pipeline.get(m, d).muscle.activation_dgf
    with wp.ScopedCapture() as capture:
        step_mod.increment_next_time(m, d, 0.01)
        step_mod.step(m, d)
    wp.capture_launch(capture.graph)
    assert np.isfinite(d.qpos.numpy()).all()


STEP_STATE = ["time", "qpos", "qvel", "m_state", "m_act", "a_act", "step_size", "prev_error", "step_accepted"]
STEP_WORLDS = 64


def _step_model():
    lr = _load(n_worlds=STEP_WORLDS)
    m, d = lr.model, lr.data
    rng = np.random.default_rng(3)
    q = d.qpos.numpy()
    q[:, lr.qpos_id_lookup["pelvis_ty"]] = STANDING_PELVIS_HEIGHT[FN_PATH_MODEL]
    ids = [i for n, i in lr.qpos_id_lookup.items() if not n.startswith("pelvis")]
    q[:, ids] += 0.05 * rng.standard_normal((STEP_WORLDS, len(ids)))
    d.qpos.assign(q.astype(np.float32))
    d.world_reset.fill_(True)
    bolt.reset(m, d)
    d.m_excitations.assign(rng.uniform(0.0, 0.5, size=(STEP_WORLDS, m.nmuscle)).astype(np.float32))
    return m, d


def _steps(m, d, fused: bool, n: int = 1, dt: float = 0.01) -> dict:
    m.opt.fused = fused
    attempts = np.zeros(STEP_WORLDS)
    for _ in range(n):
        step_mod.increment_next_time(m, d, dt)
        step_mod.step(m, d, realize_state=True)
        attempts += d.steps_attempted.numpy()
    return {"attempts": attempts, **{f: getattr(d, f).numpy().copy() for f in ["time", "qpos", "qvel", "next_time"]}}


def test_step_matches_integrate_adaptive():
    """
    From the same states, every world reaches next_time with about the same attempt counts on average, and positions
    within ~1e-4 of the largest: the adaptive decisions and stiff contacts amplify last-bit differences (a 1e-7 nudge of
    the reference's qpos changes the counts in ~70% of the worlds, by up to a few percent of the mean)
    """
    m, d = _step_model()
    s0 = {f: getattr(d, f).numpy().copy() for f in STEP_STATE}
    ref = _steps(m, d, fused=False)
    _restore(d, s0)
    out = _steps(m, d, fused=True)
    np.testing.assert_array_equal(out["time"], out["next_time"])
    assert abs(out["attempts"].mean() / ref["attempts"].mean() - 1.0) < 0.02
    err = np.abs(out["qpos"].astype(np.float64) - ref["qpos"]).max() / np.abs(ref["qpos"]).max()
    assert err < 1e-3, f"qpos relative difference {err:.2e}"


def test_step_many_steps():
    """ Ten steps: finite, on time, and the attempt counts close to integrate_adaptive's """
    m, d = _step_model()
    s0 = {f: getattr(d, f).numpy().copy() for f in STEP_STATE}
    counts = {}
    for fused in (False, True):
        _restore(d, s0)
        out = _steps(m, d, fused, n=10)
        assert np.isfinite(out["qpos"]).all()
        np.testing.assert_allclose(out["time"], s0["time"] + 0.1, rtol=1e-5)
        counts[fused] = out["attempts"].mean()
    assert abs(counts[True] / counts[False] - 1.0) < 0.05


def test_step_leaves_state_realized():
    """
    The step's derivatives and observations are those of a Warp fwd of its final state (the observations by the
    observation pass, after substeps that skipped them)
    """
    m, d = _step_model()
    _steps(m, d, fused=True)
    fields = MUSCLE_DYNAMICS + MUSCLE_OBSERVATIONS + FORCES + DYNAMICS + WORLD_OBSERVATIONS + ["mob_X_GB", "body_V_GB"]
    stepped = {f: _flat(getattr(d, f)) for f in fields}
    stepped_residual = _residual(m, d.muscle_dynamics_info)
    m.opt.fused = False
    forward.fwd(m, d)
    for f in fields:
        x = _flat(getattr(d, f))
        err = np.abs(stepped[f] - x).max() / max(np.abs(x).max(), 1e-12)
        # the derivatives: rounded differently on the ill-conditioned muscle curves
        rtol = RTOL_FIBER_VELOCITY if f in FIBER_VELOCITY_FIELDS else 1e-4
        assert err < rtol, f"{f}: relative difference {err:.2e} from a fresh fwd"
    _check_solve(m, stepped_residual, _residual(m, d.muscle_dynamics_info))


def test_step_in_graph():
    """ The fused step captures into a CUDA graph (its capture_while loop included) and replays like eager steps """
    m, d = _step_model()
    s0 = {f: getattr(d, f).numpy().copy() for f in STEP_STATE}
    eager = _steps(m, d, fused=True, n=3)
    _restore(d, s0)
    with wp.ScopedCapture() as capture:
        step_mod.increment_next_time(m, d, 0.01)
        step_mod.step(m, d)
    _restore(d, s0)
    for _ in range(3):
        wp.capture_launch(capture.graph)
    np.testing.assert_array_equal(d.time.numpy(), eager["time"])
    np.testing.assert_array_equal(d.qpos.numpy(), eager["qpos"])
