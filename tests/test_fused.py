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
from bolt._src.contact import stateful_contacts
from bolt._src.cuda import pipeline
from bolt._src.integrate import euler_adaptive
from bolt._src.kinematics import custom_joints
from bolt._src.muscle import contraction
from bolt._src.pipeline import forward
from bolt._src.pipeline import step as step_mod
from bolt.types import FiberVelocityInfo
from bolt.types import MobilizerType
from bolt.types import MuscleLengthInfo
from bolt.types import MuscleMetadata
from models import FN_PATH_FILE, FN_PATH_MODEL, POINT_PATH_MODEL, STANDING_PELVIS_HEIGHT, coupled_model, \
    extra_bodies_model, joint_types_model, mixed_path_file, model_path, stateful_contact_model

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
MUSCLE_DYNAMICS = ["muscle_length", "muscle_velocity", "m_act_dot", "m_state_dot", "muscle_actuation", "qfrc_muscle",
                   "body_F_muscle"]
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
# The force stage's outputs on a model with stateful contacts
STATEFUL_FORCES = FORCES + ["stl_contact_state_dot"]
# The implicit damping options (m.opt), each tested on its own
IMPLICIT = ["implicit_damping", "implicit_friction_damping"]

pytestmark = pytest.mark.skipif(not wp.is_cuda_available(), reason="the fused pipeline is CUDA only")


def _flat(a: wp.array | np.ndarray) -> np.ndarray:
    x = a.numpy() if isinstance(a, wp.array) else a
    if x.dtype.fields:
        x = np.concatenate([x[f].reshape(x.shape + (-1,)).astype(np.float64) for f in x.dtype.names], axis=-1)
    return x.reshape(x.shape[0], -1).astype(np.float64)


def _check(d, ref: dict, fields: list[str], rows=slice(None), floor: dict | None = None):
    """ Each field within its relative tolerance, or within floor[field] (_damping_sensitivity) if that is larger """
    for f in fields:
        x, r = _flat(getattr(d, f))[rows], ref[f][rows]
        err = np.abs(x - r).max() / max(np.abs(r).max(), 1e-12)
        rtol = max(RTOL_FIBER_VELOCITY if f in FIBER_VELOCITY_FIELDS else RTOL, (floor or {}).get(f, 0.0))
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


# The scene case: two copies of the model ("agent") AGENT_SPACING (m) apart to the side, where some of their colliders
# touch, and a ball at BALL_POSITION (tx, ty, tz): between them in front of their shins, touching them in most worlds
AGENT_SPACING = 0.45
BALL_POSITION = (0.0, 0.25, 0.5 * AGENT_SPACING)


def _pose(lr, q: np.ndarray, pelvis_height: float, scale: float, rng):
    """
    The model's pelvis at pelvis_height, its other coordinates perturbed by scale. The scene case: every agent's so,
    agent a AGENT_SPACING a to the side, and the ball at BALL_POSITION
    """
    if not lr.objects:
        _pose_model(lr.qpos_id_lookup, q, pelvis_height, scale, rng)
        return
    for a, agent in enumerate(lr.groups["agent"].copies):
        lookup, agent_q = agent.qpos_id_lookup, q[:, agent.qpos]
        _pose_model(lookup, agent_q, pelvis_height, scale, rng)
        agent_q[:, lookup["pelvis_tz"]] = a * AGENT_SPACING
    ball = lr.objects["ball"]
    ball_q = q[:, ball.qpos]
    ball_q[:] = 0.0
    for coordinate, value in zip(("ball_tx", "ball_ty", "ball_tz", "ball_quat_w"), BALL_POSITION + (1.0,)):
        ball_q[:, ball.qpos_id_lookup[coordinate]] = value


def _pose_model(qpos_id_lookup: dict, q: np.ndarray, pelvis_height: float, scale: float, rng):
    q[:, qpos_id_lookup["pelvis_ty"]] = pelvis_height
    ids = [i for n, i in qpos_id_lookup.items() if not n.startswith("pelvis")]
    q[:, ids] += scale * rng.standard_normal((q.shape[0], len(ids)))


# Coordinates _set_state spreads over a range instead: the point path model's knees, so that its conditional path
# points are active in some worlds and not in others
SPREAD_COORDINATES = {POINT_PATH_MODEL: {"knee_angle_r": (-2.0, 0.1), "knee_angle_l": (-2.0, 0.1)}}


def _set_state(lr, seed: int):
    """ A random state with the contacts engaged, reset (equilibrated fibers, valid activations), then random speeds,
    excitations and activations """
    m, d = lr.model, lr.data
    rng = np.random.default_rng(seed)
    qpos = lr.data.qpos.numpy()
    _pose(lr, qpos, STANDING_PELVIS_HEIGHT[lr.test_model] - 0.01, 0.15, rng)
    for name, (lo, hi) in SPREAD_COORDINATES.get(lr.test_model, {}).items():
        qpos[:, lr.qpos_id_lookup[name]] = rng.uniform(lo, hi, N_WORLDS)
    d.qpos.assign(qpos.astype(np.float32))
    d.world_reset.fill_(True)
    bolt.reset(m, d)
    d.qvel.assign(0.5 * rng.standard_normal((N_WORLDS, m.nv)).astype(np.float32))
    d.m_excitations.assign(rng.uniform(0.0, 1.0, size=(N_WORLDS, m.nmuscle)).astype(np.float32))
    d.m_act.assign(rng.uniform(0.05, 1.0, size=(N_WORLDS, m.nmuscle)).astype(np.float32))
    if m.nactuator:
        d.a_act.assign(rng.uniform(0.0, 1.0, size=(N_WORLDS, m.nactuator)).astype(np.float32))
    if m.nstlcontact:  # sliding states across [0, 1], anchors a few mm from the stations: sticking and sliding
        state = d.stl_contact_state.numpy()
        state[..., 0] = rng.uniform(0.0, 1.0, size=state.shape[:2])
        state[..., 1:] += 0.002 * rng.standard_normal(state[..., 1:].shape)
        d.stl_contact_state.assign(state)
    d.actual_step_size.assign(rng.uniform(2e-3, 1e-2, size=N_WORLDS).astype(np.float32))  # (implicit damping's)


def _load(n_worlds: int = N_WORLDS, explicit_gravity: bool = True, path: str | None = None,
          implicit: str | None = None, beam: bool = False, name: str = FN_PATH_MODEL,
          fn_file: str | None = FN_PATH_FILE, scene: bool = False):
    """
    The model name, or the copy of FN_PATH_MODEL at path (stateful_contact_model, coupled_model, joint_types_model),
    with the function-based paths of fn_file (None: none); scene: two copies of it ("agent") and a ball in each world;
    implicit: an m.opt option to turn on; beam: make the joint types model's gimbal of BEAM_JOINT_COORDINATE a beam
    (_make_beam). lr.test_model: the model's name
    """
    path = path or model_path(name)
    integrator = bolt.IntegratorType.EULER_ADAPTIVE
    if scene:
        objects = (bolt.SceneObject("agent", path, fn_file, count=2), bolt.SceneObject("ball", model_path("ball")))
        lr = bolt.load_scene(bolt.Scene(objects), n_worlds=n_worlds, integrator=integrator, requires_visuals=False,
                             fused=not beam)
    else:
        lr = bolt.load_model(model_path=path, n_worlds=n_worlds, integrator=integrator, requires_visuals=False,
                             muscle_fn_path=fn_file, fused=not beam)
    lr.test_model = name
    lr.model.opt.explicit_gravity = explicit_gravity
    if implicit:
        setattr(lr.model.opt, implicit, True)
    if beam:
        _make_beam(lr)
        bolt.set_fused(lr.model, lr.data, True)
    return lr


@pytest.fixture(scope="module")
def stateful_contacts_path(tmp_path_factory) -> str:
    """ FN_PATH_MODEL with stateful contacts on the feet, next to its Hunt-Crossley ones """
    return stateful_contact_model(str(tmp_path_factory.mktemp("stateful_contacts")))


@pytest.fixture(scope="module")
def extra_bodies_path(tmp_path_factory) -> str:
    """ FN_PATH_MODEL with more than 32 bodies, its feet past body 32 (extra_bodies_model) """
    return extra_bodies_model(str(tmp_path_factory.mktemp("extra_bodies")))


@pytest.fixture(scope="module")
def extra_bodies_couplers_path(tmp_path_factory, couplers_path) -> str:
    """ The model with couplers (coupled_model) and more than 32 bodies """
    return extra_bodies_model(str(tmp_path_factory.mktemp("extra_bodies_couplers")), base=couplers_path)


def _check_extra_bodies(m):
    """ More bodies than lanes, with contacts on bodies past the first 32 (a lane's second slot) """
    assert m.nbody > 32 and (m.geom_bodyid.numpy() >= 32).any()


def _check_scene(lr):
    """ The scene case: bodies numbered object by object, not level by level (the sweeps' LEV_BODY), more than 32 """
    m = lr.model
    assert list(lr.objects) == ["agent0", "agent1", "ball"] and m.nbody > 32
    assert not np.array_equal(np.concatenate([lvl.numpy() for lvl in m.body_tree]), np.arange(m.nbody))


def _object_contacts(m, d) -> dict[tuple[int, int], int]:
    """ The number of penetrating contacts between the colliders of each pair of objects, over all worlds """
    n = min(int(d.nacon.numpy()[0]), d.naconmax)
    geom, dist = d.contact.geom.numpy()[:n], d.contact.dist.numpy()[:n]
    objects = np.sort(m.body_objectid.numpy()[m.geom_bodyid.numpy()][geom], axis=1)
    between = (objects[:, 0] >= 0) & (objects[:, 0] != objects[:, 1]) & (dist < 0.0)
    pairs, counts = np.unique(objects[between], axis=0, return_counts=True)
    return {(int(o1), int(o2)): int(count) for (o1, o2), count in zip(pairs, counts)}


@pytest.fixture(scope="module")
def mixed_fn_file(tmp_path_factory) -> str:
    """ Function-based paths of some of FN_PATH_MODEL's muscles, its wrapping ones among them (mixed_path_file) """
    return mixed_path_file(str(tmp_path_factory.mktemp("mixed_paths")))


@pytest.fixture(scope="module")
def joint_types_path(tmp_path_factory) -> str:
    """ FN_PATH_MODEL with gimbal, ellipsoid and universal joints (joint_types_model) """
    return joint_types_model(str(tmp_path_factory.mktemp("joint_types")))


# The joint types model's gimbal joint _make_beam turns into a beam, and the beam's length: OpenSim 4.6 has no
# CantileverFreeBeamJoint, the joint the loader maps to BEAM, so no .osim produces one
BEAM_JOINT_COORDINATE, BEAM_LENGTH = "shoulder_flexion_r", 0.3
# The mobilizer types the joint types cases must have
JOINT_TYPES = {MobilizerType.UNIVERSAL, MobilizerType.GIMBAL, MobilizerType.BEAM, MobilizerType.ELLIPSOID}


def _make_beam(lr):
    """ The mobilizer of BEAM_JOINT_COORDINATE (a gimbal) as a beam, with the loader's extra info """
    m = lr.model
    mob_type, extra = m.mob_type.numpy(), m.mob_extra_info.numpy()
    b = int(np.flatnonzero(m.mob_qposadr.numpy() == lr.qpos_id_lookup[BEAM_JOINT_COORDINATE])[0])
    assert mob_type[b] == MobilizerType.GIMBAL
    mob_type[b] = MobilizerType.BEAM
    extra[b] = (BEAM_LENGTH, 2.0 / 3.0 * BEAM_LENGTH, 4.0 / 15.0 * BEAM_LENGTH)  # joint_helper.get_extra_info
    m.mob_type.assign(mob_type)
    m.mob_extra_info.assign(extra)
    assert {MobilizerType(int(t)) for t in mob_type} >= JOINT_TYPES


def _case_args(case: str, request) -> dict:
    """
    _load's arguments for a test case: FN_PATH_MODEL, or its copy with stateful contacts, couplers, the other joint
    types or more than 32 bodies, or the point path model, or FN_PATH_MODEL or its copy with couplers with point and
    function paths, or a scene of two copies of FN_PATH_MODEL and a ball (by the case's prefix)
    """
    if case.startswith("scene"):
        return {"scene": True}
    if case.startswith("stateful-contacts"):
        return {"path": request.getfixturevalue("stateful_contacts_path")}
    if case.startswith("couplers"):
        return {"path": request.getfixturevalue("couplers_path")}
    if case.startswith("joint-types"):
        return {"path": request.getfixturevalue("joint_types_path"), "beam": True}
    if case.startswith("extra-bodies-couplers"):
        return {"path": request.getfixturevalue("extra_bodies_couplers_path")}
    if case.startswith("extra-bodies"):
        return {"path": request.getfixturevalue("extra_bodies_path")}
    if case.startswith("points"):
        return {"name": POINT_PATH_MODEL, "fn_file": None}
    if case.startswith("mixed-couplers"):
        return {"path": request.getfixturevalue("couplers_path"), "fn_file": request.getfixturevalue("mixed_fn_file")}
    if case.startswith("mixed"):
        return {"fn_file": request.getfixturevalue("mixed_fn_file")}
    return {}


def _check_stateful_contacts_push(m, d):
    """ The test needs the stateful contacts engaged: their (Warp) forces on the bodies, alone, are not all zero """
    F = wp.zeros_like(d.body_F_contact)
    grf = wp.clone(d.grf)
    stateful_contacts.contact_forces(m, d, body_F_contact_out=F,
                                     stl_contact_state_dot_out=wp.zeros_like(d.stl_contact_state_dot))
    d.grf.assign(grf)
    assert np.abs(_flat(F)).max() > 1.0, "the test needs the stateful contacts to push"


def _restore(d, snapshot: dict):
    for k, v in snapshot.items():
        getattr(d, k).assign(v)


@pytest.fixture(scope="module")
def couplers_path(tmp_path_factory) -> str:
    """ FN_PATH_MODEL with coordinate couplers on the feet """
    return coupled_model(str(tmp_path_factory.mktemp("couplers")))


def _coupler_residuals(m, d) -> tuple[np.ndarray, np.ndarray]:
    """
    The couplers' position and velocity errors q_dep - scale f(q_indep), u_dep - scale f'(q_indep) u_indep (nworld,
    ncoupler), f by the Warp functions of the state
    """
    custom_joints.evaluate_cst_functions(m, d)
    fn = d.cst_fn_output.numpy()[:, m.coupler_fnadr.numpy()].astype(np.float64)
    scale = m.coupler_scale.numpy()
    q, u = d.qpos.numpy().astype(np.float64), d.qvel.numpy().astype(np.float64)
    pos = q[:, m.coupler_dep_qposadr.numpy()] - scale * fn[..., 0]
    vel = u[:, m.coupler_dep_dofadr.numpy()] - scale * fn[..., 1] * u[:, m.coupler_indep_dofadr.numpy()]
    return pos, vel


def _off_couplers(m, d, seed: int):
    """ Moves the coupled coordinates and speeds off the couplers (the projection's input) """
    rng = np.random.default_rng(seed)
    q, u = d.qpos.numpy(), d.qvel.numpy()
    q[:, m.coupler_dep_qposadr.numpy()] += 0.1 * rng.standard_normal((d.nworld, m.ncoupler))
    u[:, m.coupler_dep_dofadr.numpy()] += rng.standard_normal((d.nworld, m.ncoupler))
    d.qpos.assign(q)
    d.qvel.assign(u)
    pos, vel = _coupler_residuals(m, d)
    assert np.abs(pos).min() > 1e-4 and np.abs(vel).min() > 1e-3, "the test needs the state off the couplers"


def _warp_fwd(m, d, implicit_step_scale: float = 1.0, project: bool = False):
    """
    The Warp fwd, and the point paths' moment arms, which the fused observations write and Warp's compute_muscle_moments
    (the function paths' are fwd's)
    """
    forward.fwd(m, d, implicit_step_scale, project=project)
    if m.muscle_pt_group.size:
        bolt.compute_muscle_moments(m, d)


def _realized(lr, outputs: list[str], implicit_step_scale: float = 1.0, project: bool = False):
    """
    Realizes state 1 by the Warp fwd, then sets outputs to state 2's values. Returns the reference: state 1's Data
    outputs, qpos, qvel and contact count (flattened, _flat), and its fiber velocity solve's residual. Checks that
    state 1 engages the stateful contacts, if any. project: state 1 starts off the couplers, the Warp fwd projects it,
    and qpos and qvel are set back to the unprojected state
    """
    m, d = lr.model, lr.data
    m.opt.fused = False
    _set_state(lr, seed=2)
    _warp_fwd(m, d, implicit_step_scale)
    other = {f: getattr(d, f).numpy().copy() for f in outputs}
    _set_state(lr, seed=1)
    if project:
        _off_couplers(m, d, seed=1)
    unprojected = {f: getattr(d, f).numpy().copy() for f in ("qpos", "qvel")}
    _warp_fwd(m, d, implicit_step_scale, project=project)
    ref = {f: _flat(getattr(d, f)) for f in outputs + ["qpos", "qvel", "nacon"]}
    residual = _residual(m, d.muscle_dynamics_info)
    if m.nstlcontact:
        _check_stateful_contacts_push(m, d)
    for f in outputs:
        getattr(d, f).assign(other[f])
    _restore(d, unprojected)
    m.opt.fused = True
    return ref, residual


# --- stages ---

@pytest.mark.parametrize("case", ["model", "joint-types", "extra-bodies", "scene"])
def test_kinematics(case, request):
    lr = _load(**_case_args(case, request))
    if case == "extra-bodies":
        _check_extra_bodies(lr.model)
    if case == "scene":
        _check_scene(lr)
    m, d = lr.model, lr.data
    ref, _ = _realized(lr, KINEMATICS)
    pipeline.get(m, d).kinematics(m, d)
    _check(d, ref, KINEMATICS)


def _check_point_path_features(m, ref: dict):
    """
    The point path model's state (ref, a _realized reference) exercises its conditional path points, some of them active
    in some worlds only, and its moving points: they pull on their coordinates (qfrc_muscle's only contributions
    without function paths) in every world
    """
    cond, ranges = m.site_cond_qposadr.numpy(), m.site_cond_range.numpy()
    sites = np.flatnonzero(cond >= 0)
    q = ref["qpos"][:, cond[sites]]
    active = (q >= ranges[sites, 0] - 1e-5) & (q <= ranges[sites, 1] + 1e-5)
    assert (active.any(axis=0) & ~active.all(axis=0)).sum() >= 4, "the test needs conditional points turning on and off"
    moving = m.site_moving_qposadr.numpy()
    coordinates = np.unique(moving[moving[:, 0] >= 0])
    assert coordinates.size and np.abs(ref["qfrc_muscle"][:, coordinates]).min() > 1.0, "the moving points must pull"


@pytest.mark.parametrize("case", ["model", "points", "mixed", "mixed-couplers"])
def test_muscles(case, request):
    """ points, mixed: the point path model, and FN_PATH_MODEL with point and function paths """
    lr = _load(**_case_args(case, request))
    m, d = lr.model, lr.data
    fields = MUSCLE_DYNAMICS + MUSCLE_OBSERVATIONS
    ref, ref_residual = _realized(lr, fields)
    if case == "points":
        _check_point_path_features(m, ref)
    pipeline.get(m, d).muscles(m, d)
    _check(d, ref, fields)
    _check_solve(m, _residual(m, d.muscle_dynamics_info), ref_residual)


def test_muscles_at_minimum_fiber_length():
    """
    The pennated elastic-tendon fibers at their minimum length, where pennation.calc_pennation_angle once jumped to the
    maximum angle (now the geometry's angle at the clamped length): the fused contraction matches Warp's
    """
    lr = _load()
    m, d = lr.model, lr.data
    _set_state(lr, seed=6)
    meta = m.muscle_metadata.numpy()
    pennated = ~meta["ignore_tendon_compliance"] & (meta["optimal_pennation_angle"] > 1e-8)
    assert pennated.any(), "the test needs pennated elastic-tendon muscles"
    state = d.m_state.numpy()
    state[:, pennated] = meta["min_norm_fiber_length"][pennated]
    d.m_state.assign(state)
    fields = MUSCLE_DYNAMICS + ["muscle_length_info"]
    m.opt.fused = False
    forward.fwd(m, d)
    ref = {f: _flat(getattr(d, f)) for f in fields}
    m.opt.fused = True
    pipeline.get(m, d).muscles(m, d)
    _check(d, ref, fields)


@wp.kernel
def _fiber_step(
        muscle_metadata: wp.array(dtype=MuscleMetadata),
        muscle_length_info: wp.array2d(dtype=MuscleLengthInfo),
        muscle_velocity_info: wp.array2d(dtype=FiberVelocityInfo),
        m_act: wp.array2d(dtype=float),
        m_act_dot: wp.array2d(dtype=float),
        muscle_velocity: wp.array2d(dtype=float),
        out: wp.array2d(dtype=wp.vec2),
):
    """ What the fused muscle kernel writes as a fiber's bolt::FiberStep: J and sdot_t """
    w, i = wp.tid()
    out[w, i] = contraction.fiber_state_jacobian_dgf(muscle_metadata[i], muscle_length_info[w, i],
                                                     muscle_velocity_info[w, i], m_act[w, i], m_act_dot[w, i],
                                                     muscle_velocity[w, i])


@pytest.mark.parametrize("case", ["model", "points"])
def test_muscles_fiber_step(case, request):
    """
    The muscle kernel's dynamics pass writes each compliant fiber's J and sdot_t (the linearly implicit fiber update)
    as the Warp functions compute them from the Warp fwd's muscle info: from the fiber velocity, so within
    RTOL_FIBER_VELOCITY. A fifth of the fibers start at their minimum length, which stretches their tendons to the force
    clamp (zero derivative), next to slack ones
    """
    lr = _load(**_case_args(case, request))
    m, d = lr.model, lr.data
    m.opt.fused = False
    _set_state(lr, seed=1)
    mm = m.muscle_metadata.numpy()
    fiber = d.m_state.numpy()
    short = (np.random.default_rng(1).uniform(size=fiber.shape) < 0.2) & ~mm["ignore_tendon_compliance"]
    d.m_state.assign(np.where(short, mm["min_norm_fiber_length"], fiber).astype(np.float32))
    _warp_fwd(m, d)
    fse = d.muscle_length_info.numpy()["tendon_force_multiplier"]
    assert (fse <= 1e-6).any() and (fse >= 5.0 - 1e-4).any(), "the test needs slack and clamped tendons"
    expected = wp.zeros((d.nworld, m.nmuscle), dtype=wp.vec2)
    wp.launch(_fiber_step, dim=(d.nworld, m.nmuscle),
              inputs=[m.muscle_metadata, d.muscle_length_info, d.muscle_velocity_info, d.m_act, d.m_act_dot,
                      d.muscle_velocity], outputs=[expected])
    expected = expected.numpy().astype(np.float64)
    m.opt.fused = True
    p = pipeline.get(m, d)
    p.fiber_step.zero_()
    p.muscles(m, d, observations=False)
    out = p.fiber_step.numpy()
    elastic = ~m.muscle_metadata.numpy()["ignore_tendon_compliance"]
    assert (np.abs(expected[..., 0][:, elastic]) > 100.0).any(), "the test needs stiff fibers"
    for k, name in enumerate(("J", "sdot_t")):
        x, r = out[..., k][:, elastic].astype(np.float64), expected[..., k][:, elastic]
        err = np.abs(x - r).max() / np.abs(r).max()
        assert err < RTOL_FIBER_VELOCITY, f"{name}: relative error {err:.2e}"


@pytest.mark.parametrize("case", ["model", "points"])
def test_muscle_passes_write_their_outputs_only(case, request):
    """ The substeps' pass writes the dynamics outputs only, the observation pass the observations only """
    lr = _load(**_case_args(case, request))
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


@pytest.mark.parametrize("case", ["model", "extra-bodies", "points", "scene"])
@pytest.mark.parametrize("explicit_gravity", [True, False], ids=["gravity-force", "gravity-acceleration"])
def test_forces(explicit_gravity, case, request):
    """ scene: with contacts between the agents, and between the ball and each agent """
    lr = _load(explicit_gravity=explicit_gravity, **_case_args(case, request))
    m, d = lr.model, lr.data
    ref, _ = _realized(lr, FORCES)
    assert int(d.nacon.numpy()[0]) > 0 and np.abs(ref["body_F_contact"]).max() > 0.0, "the test needs contacts"
    if case == "scene":
        contacts = _object_contacts(m, d)
        assert min(contacts.get(pair, 0) for pair in [(0, 1), (0, 2), (1, 2)]) > 0, f"the test needs them: {contacts}"
    pipeline.get(m, d).forces(m, d)
    _check(d, ref, FORCES)


@pytest.mark.parametrize("case", ["points", "mixed", "mixed-couplers"])
def test_muscle_forces(case, request):
    """
    The muscles' forces through the force stage: the substeps' muscle pass, then the forces, from the muscle forces
    (body_F_muscle, qfrc_muscle) of another state: the point paths' on the bodies and on the moving points' coordinates,
    and the function paths', in mobility space (ufrc_muscle) and in the totals
    """
    lr = _load(**_case_args(case, request))
    m, d = lr.model, lr.data
    fields = ["body_F_muscle", "qfrc_muscle"] + FORCES
    ref, _ = _realized(lr, fields)
    assert np.abs(ref["body_F_muscle"]).max() > 1.0 and np.abs(ref["ufrc_muscle"]).max() > 1.0
    stages = pipeline.get(m, d)
    stages.muscles(m, d, dynamics=True, observations=False)
    stages.forces(m, d)
    _check(d, ref, fields)


def test_forces_stateful_contacts(stateful_contacts_path):
    lr = _load(path=stateful_contacts_path)
    m, d = lr.model, lr.data
    ref, _ = _realized(lr, STATEFUL_FORCES)
    pipeline.get(m, d).forces(m, d)
    _check(d, ref, STATEFUL_FORCES)


@pytest.mark.parametrize("case", ["model", "joint-types", "extra-bodies", "scene"])
@pytest.mark.parametrize("explicit_gravity", [True, False], ids=["gravity-force", "gravity-acceleration"])
def test_dynamics(explicit_gravity, case, request):
    lr = _load(explicit_gravity=explicit_gravity, **_case_args(case, request))
    m, d = lr.model, lr.data
    ref, _ = _realized(lr, DYNAMICS)
    pipeline.get(m, d).dynamics(m, d)
    _check(d, ref, DYNAMICS)


# --- coordinate couplers ---

# What the substeps' kinematics write (bolt::kin_kernel<false>), but the couplers' cst_fn_output (see
# _check_coupler_functions)
KINEMATICS_SUBSTEP = ["qdot", "mob_X_GB", "body_V_GB", "mob_H", "mob_phi", "body_Mk_G", "mob_coriolis_acc",
                      "body_gyro_force"]


def _check_coupler_functions(m, d, ref: dict):
    """ The couplers' cst_fn_output, which the substeps' kinematics write too (the dynamics read them) """
    cols = (3 * m.coupler_fnadr.numpy()[:, None] + np.arange(3)).ravel()
    x, r = _flat(d.cst_fn_output)[:, cols], ref["cst_fn_output"][:, cols]
    assert np.abs(x - r).max() <= RTOL * np.abs(r).max(), "the couplers' functions"


@pytest.mark.parametrize("observations", [True, False], ids=["observations", "substep"])
def test_kinematics_projects(observations, couplers_path):
    """
    From a state off the couplers, the projecting kinematics put qpos and qvel back on them, then realize the
    projected state, like the Warp realize_position(project=True)
    """
    lr = _load(path=couplers_path)
    m, d = lr.model, lr.data
    ref, _ = _realized(lr, KINEMATICS, project=True)
    pipeline.get(m, d).kinematics(m, d, observations=observations, project=True)
    _check(d, ref, ["qpos", "qvel"] + (KINEMATICS if observations else KINEMATICS_SUBSTEP))
    _check_coupler_functions(m, d, ref)
    pos, vel = _coupler_residuals(m, d)
    assert np.abs(pos).max() < 1e-6 and np.abs(vel).max() < 1e-5


def _acceleration_residual(m, d) -> np.ndarray:
    """
    The couplers' acceleration errors udot_dep - scale (f' udot_indep + f'' u_indep^2) (nworld, ncoupler), relative to
    the largest term, f from cst_fn_output
    """
    fn = d.cst_fn_output.numpy()[:, m.coupler_fnadr.numpy()].astype(np.float64)
    scale = m.coupler_scale.numpy()
    a, u = d.qacc.numpy().astype(np.float64), d.qvel.numpy().astype(np.float64)
    dep, indep = m.coupler_dep_dofadr.numpy(), m.coupler_indep_dofadr.numpy()
    terms = [a[:, dep], scale * fn[..., 1] * a[:, indep], scale * fn[..., 2] * u[:, indep] ** 2]
    return np.abs(terms[0] - terms[1] - terms[2]) / np.max(np.abs(terms), axis=0)


@pytest.mark.parametrize("implicit", [None] + IMPLICIT)
def test_dynamics_couplers(implicit, couplers_path):
    """
    The constrained accelerations (and body accelerations), with and without implicit damping. The substeps' dynamics
    write qacc only
    """
    lr = _load(path=couplers_path, implicit=implicit)
    m, d = lr.model, lr.data
    scale = 0.5 if implicit else 1.0
    ref, _ = _realized(lr, DYNAMICS, implicit_step_scale=scale)
    other = {f: _flat(getattr(d, f)) for f in DYNAMICS}
    stages = pipeline.get(m, d)
    stages.dynamics(m, d, observe=False, implicit_step_scale=scale)
    _check(d, ref, ["qacc"])
    _check(d, other, ["mob_G", "mob_DI", "body_articulated_centrifugal_force", "body_A_GB"])
    stages.dynamics(m, d, implicit_step_scale=scale)
    _check(d, ref, DYNAMICS)
    # The constraints hold, to float32's cancellation in the solve (Warp's accelerations: up to 8e-5, the fused 5e-5)
    assert _acceleration_residual(m, d).max() < 1e-3


def test_dynamics_couplers_fast(couplers_path):
    """
    test_dynamics_couplers with the couplers' independent coordinates at 10 rad/s, where their bias b = scale f''
    u_indep^2 moves the accelerations well past the tolerance (at the other tests' speeds it hardly does)
    """
    lr = _load(path=couplers_path)
    m, d = lr.model, lr.data
    m.opt.fused = False
    _set_state(lr, seed=7)
    rng = np.random.default_rng(7)
    qvel = d.qvel.numpy()
    indep = m.coupler_indep_dofadr.numpy()
    qvel[:, indep] = 10.0 * rng.choice([-1.0, 1.0], size=(N_WORLDS, len(indep)))
    d.qvel.assign(qvel)
    forward.fwd(m, d)
    fn = d.cst_fn_output.numpy()[:, m.coupler_fnadr.numpy()]
    assert np.abs(m.coupler_scale.numpy() * fn[..., 2] * qvel[:, indep] ** 2).max() > 1.0, "the test needs a bias"
    fields = ["qacc", "body_A_GB"]
    ref = {f: _flat(getattr(d, f)) for f in fields}
    m.opt.fused = True
    d.qacc.zero_()
    d.body_A_GB.zero_()
    pipeline.get(m, d).dynamics(m, d)
    _check(d, ref, fields)
    assert _acceleration_residual(m, d).max() < 1e-3


@pytest.mark.parametrize("case", ["model", "points"])
def test_stages_skip_done_worlds(case, request):
    """ The worlds done integrating keep their values """
    lr = _load(**_case_args(case, request))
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

@pytest.mark.parametrize("case", ["model", "stateful-contacts", "couplers", "couplers-projected", "joint-types",
                                  "extra-bodies", "extra-bodies-couplers-projected", "points", "mixed",
                                  "mixed-couplers", "mixed-couplers-projected", "scene"])
def test_fwd_matches_warp(case, request):
    """
    ...-projected: from a state off the couplers, fwd(project=True). points, mixed: the point path model, FN_PATH_MODEL
    with point and function paths
    """
    stateful, project = case == "stateful-contacts", case.endswith("couplers-projected")
    lr = _load(**_case_args(case, request))
    m, d = lr.model, lr.data
    fields = KINEMATICS + MUSCLE_DYNAMICS + MUSCLE_OBSERVATIONS + (STATEFUL_FORCES if stateful else FORCES) + \
        DYNAMICS + WORLD_OBSERVATIONS
    ref, ref_residual = _realized(lr, fields, project=project)
    forward.fwd(m, d, project=project)
    _check(d, ref, fields + ["qpos", "qvel"])
    _check_solve(m, _residual(m, d.muscle_dynamics_info), ref_residual)
    np.testing.assert_array_equal(_flat(d.nacon), ref["nacon"])


def test_unsupported_models_raise():
    with pytest.raises(ValueError, match="wrapping muscle paths"):
        bolt.load_model(model_path=model_path(FN_PATH_MODEL), n_worlds=2, integrator=bolt.IntegratorType.EULER_ADAPTIVE,
                        requires_visuals=False, fused=True)
    with pytest.raises(ValueError, match="only EULER_ADAPTIVE"):
        bolt.load_model(model_path=model_path(FN_PATH_MODEL), n_worlds=2, integrator=bolt.IntegratorType.RK4_FIXED,
                        requires_visuals=False, muscle_fn_path=FN_PATH_FILE, fused=True)


def test_reinitialize_rechecks_options():
    """ An unsupported option set after load_model(fused=True) is reported by reinitialize_model, not at capture """
    lr = _load(n_worlds=2)
    lr.model.opt.integrator = bolt.IntegratorType.RK4_FIXED
    with pytest.raises(ValueError, match="only EULER_ADAPTIVE"):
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


def test_reinitialize_rebuilds_for_muscle_metadata_changes():
    """
    The muscle kernel computes the terms that depend on the muscle metadata only once, when the pipeline is built
    (bolt::MuscleParams): after a change to them, reinitialize_model's pipeline matches Warp's contraction again
    """
    lr = _load()
    m, d = lr.model, lr.data
    pipeline.get(m, d)
    meta = m.muscle_metadata.numpy()
    meta["optimal_pennation_angle"] = np.where(meta["optimal_pennation_angle"] > 1e-8, 0.3, 0.2)
    meta["strain_at_one_norm_force"] *= 0.8
    meta["min_norm_fiber_length"] *= 0.9
    m.muscle_metadata.assign(meta)
    bolt.reinitialize_model(m, d)
    _set_state(lr, seed=7)
    fields = MUSCLE_DYNAMICS + ["muscle_length_info"]
    m.opt.fused = False
    forward.fwd(m, d)
    ref = {f: _flat(getattr(d, f)) for f in fields}
    m.opt.fused = True
    pipeline.get(m, d).muscles(m, d)
    _check(d, ref, fields)


STEP_STATE = ["time","qpos", "qvel", "m_state", "m_act", "a_act", "step_size", "prev_error", "step_accepted"]
STEP_WORLDS = 64


def _step_model(implicit: str | None = None, **load_args):
    lr = _load(n_worlds=STEP_WORLDS, implicit=implicit, **load_args)
    m, d = lr.model, lr.data
    rng = np.random.default_rng(3)
    q = d.qpos.numpy()
    _pose(lr, q, STANDING_PELVIS_HEIGHT[lr.test_model], 0.05, rng)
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
    fields = ["time", "qpos", "qvel", "next_time"] + (["stl_contact_state"] if m.nstlcontact else [])
    return {"attempts": attempts, **{f: getattr(d, f).numpy().copy() for f in fields}}


# Each case on its own: the model, the model with stateful contacts, each implicit damping option, the model with
# couplers, alone and with implicit damping, with the other joint types, and with more than 32 bodies, alone and with
# couplers; the point path model, and the model with point and function paths, alone and with couplers; a scene of two
# copies of the model and a ball
STEP_CASES = ["model", "stateful-contacts"] + IMPLICIT + ["couplers", "couplers-implicit_damping", "joint-types",
                                                          "extra-bodies", "extra-bodies-couplers", "points", "mixed",
                                                          "mixed-couplers", "scene"]


def _check_on_couplers(m, d, s0: dict):
    """ The state is on the couplers, and their independent coordinates moved (the projection did something) """
    pos, vel = _coupler_residuals(m, d)
    assert np.abs(pos).max() < 1e-6 and np.abs(vel).max() < 1e-5, "off the couplers"
    indep = m.coupler_indep_qposadr.numpy()
    assert np.abs(d.qpos.numpy()[:, indep] - s0["qpos"][:, indep]).max() > 1e-4


@pytest.mark.parametrize("case", STEP_CASES)
def test_step_matches_integrate_adaptive(case, request):
    """
    From the same states, every world reaches next_time with about the same attempt counts on average, and positions
    within ~1e-4 of the largest: the adaptive decisions and stiff contacts amplify last-bit differences (a 1e-7 nudge of
    the reference's qpos changes the counts in ~70% of the worlds, by up to a few percent of the mean).
    The stateful contacts' anchors are positions too (measured up to 5.6e-4). Their sliding states K are a steep
    function of the anchors' speeds over the last half step (settle velocity 1 cm/s), so last-bit differences flip a
    few K entirely: over 12 runs, the fused step's K differ from integrate_adaptive's by more than 0.05 in up to 0.4% of
    the contacts (by up to 1), as two runs of integrate_adaptive do (its atomics summing in other orders). Hence K
    within 0.05 but for a few contacts. With couplers, the steps keep the state on them
    """
    stateful, implicit = case == "stateful-contacts", case.removeprefix("couplers-")
    m, d = _step_model(implicit if implicit in IMPLICIT else None, **_case_args(case, request))
    s0 = {f: getattr(d, f).numpy().copy() for f in STEP_STATE + (["stl_contact_state"] if stateful else [])}
    if stateful:
        _check_stateful_contacts_push(m, d)
    ref = _steps(m, d, fused=False)
    _restore(d, s0)
    out = _steps(m, d, fused=True)
    np.testing.assert_array_equal(out["time"], out["next_time"])
    assert abs(out["attempts"].mean() / ref["attempts"].mean() - 1.0) < 0.02
    err = np.abs(out["qpos"].astype(np.float64) - ref["qpos"]).max() / np.abs(ref["qpos"]).max()
    assert err < 1e-3, f"qpos relative difference {err:.2e}"
    if stateful:
        x, r = out["stl_contact_state"].astype(np.float64), ref["stl_contact_state"]
        err = np.abs(x[..., 1:] - r[..., 1:]).max() / np.abs(r[..., 1:]).max()
        assert err < 1e-3, f"stateful contact anchor relative difference {err:.2e}"
        off = (np.abs(x[..., 0] - r[..., 0]) > 0.05).mean()
        assert off < 0.02, f"stateful contact sliding states off by more than 0.05: {off:.1%}"
    if m.ncoupler:
        _check_on_couplers(m, d, s0)


def _first_attempt(m, d, fused: bool):
    """ The first attempt of a step of d.step_size (euler_adaptive.attempt_adaptive_step, FusedPipeline._attempt) """
    m.opt.fused = fused
    step_mod.increment_next_time(m, d, float(d.step_size.numpy().max()))
    forward.fwd(m, d)
    d.integration_done.zero_()
    d.steps_attempted.zero_()
    d.nintegrating.fill_(d.nworld)
    if fused:
        pipeline.get(m, d)._attempt(m, d)
    else:
        euler_adaptive.attempt_adaptive_step(m, d)


@pytest.mark.parametrize("joint_type", sorted(t.name for t in JOINT_TYPES))
def test_step_error_joint_types(joint_type, joint_types_path):
    """
    The error norm of a joint type's coordinates (mobilizers.scale_dq, for the ellipsoid N W N^-1): with only its dofs
    weighted, unequally (with equal weights N W N^-1 = W) and heavily, so the coordinates' error dominates the
    velocities' (scaled by 1 / |qvel| = 1 instead), and its angles away from 0 (where the ellipsoid's N is the
    identity), an attempt's error is integrate_adaptive's. The error is the difference of two integrations, so it keeps
    fewer digits than the states: measured within 1.5e-4
    """
    m, d = _step_model(path=joint_types_path, beam=True)
    mob_type, qadr, dadr, ndof = m.mob_type.numpy(), m.mob_qposadr.numpy(), m.mob_dofadr.numpy(), m.mob_dofnum.numpy()
    weights = np.zeros(m.nv, dtype=np.float32)
    qpos, qvel = d.qpos.numpy(), d.qvel.numpy()
    rng = np.random.default_rng(7)
    for b in np.flatnonzero(mob_type == MobilizerType[joint_type]):
        weights[dadr[b]:dadr[b] + ndof[b]] = 1e4 * np.arange(1, ndof[b] + 1)
        qpos[:, qadr[b]:qadr[b] + ndof[b]] = rng.uniform(-0.6, 0.6, size=(d.nworld, ndof[b]))
        qvel[:, dadr[b]:dadr[b] + ndof[b]] = rng.choice([-1.0, 1.0], size=(d.nworld, ndof[b]))
    m.opt.qvel_weights.assign(weights)
    m.opt.z_weights.zero_()
    d.qpos.assign(qpos)
    d.qvel.assign(qvel)
    d.step_size.fill_(1e-3)
    s0 = {f: getattr(d, f).numpy().copy() for f in STEP_STATE}
    errors = {}
    for fused in (False, True):
        _restore(d, s0)
        _first_attempt(m, d, fused)
        errors[fused] = d.error.numpy().astype(np.float64)
    assert errors[False].min() > 0.0
    err = np.abs(errors[True] / errors[False] - 1.0).max()
    assert err < 1e-3, f"error norm relative difference {err:.2e}"


@pytest.mark.parametrize("implicit", [None] + IMPLICIT)
def test_step_many_steps(implicit):
    """ Ten steps: finite, on time, and the attempt counts close to integrate_adaptive's """
    m, d = _step_model(implicit=implicit)
    s0 = {f: getattr(d, f).numpy().copy() for f in STEP_STATE}
    counts = {}
    for fused in (False, True):
        _restore(d, s0)
        out = _steps(m, d, fused, n=10)
        assert np.isfinite(out["qpos"]).all()
        np.testing.assert_allclose(out["time"], s0["time"] + 0.1, rtol=1e-5)
        counts[fused] = out["attempts"].mean()
    assert abs(counts[True] / counts[False] - 1.0) < 0.05


@pytest.mark.parametrize("case", ["model", "stateful-contacts", "couplers", "joint-types", "extra-bodies", "points",
                                  "mixed-couplers", "scene"])
def test_step_leaves_state_realized(case, request):
    """
    The step's derivatives and observations are those of a Warp fwd of its final state (the observations by the
    observation pass, after substeps that skipped them). With couplers, the state is on them: the fwd projects nothing
    """
    stateful = case == "stateful-contacts"
    m, d = _step_model(**_case_args(case, request))
    _steps(m, d, fused=True)
    fields = MUSCLE_DYNAMICS + MUSCLE_OBSERVATIONS + (STATEFUL_FORCES if stateful else FORCES) + DYNAMICS + \
        WORLD_OBSERVATIONS + ["mob_X_GB", "body_V_GB"]
    stepped = {f: _flat(getattr(d, f)) for f in fields}
    stepped_residual = _residual(m, d.muscle_dynamics_info)
    m.opt.fused = False
    _warp_fwd(m, d)
    for f in fields:
        x = _flat(getattr(d, f))
        err = np.abs(stepped[f] - x).max() / max(np.abs(x).max(), 1e-12)
        # the derivatives: rounded differently on the ill-conditioned muscle curves
        rtol = RTOL_FIBER_VELOCITY if f in FIBER_VELOCITY_FIELDS else 1e-4
        assert err < rtol, f"{f}: relative difference {err:.2e} from a fresh fwd"
    _check_solve(m, stepped_residual, _residual(m, d.muscle_dynamics_info))


@pytest.mark.parametrize("case", ["model", "couplers", "points", "mixed"])
def test_step_in_graph(case, request):
    """ The fused step captures into a CUDA graph (its capture_while loop included) and replays like eager steps """
    m, d = _step_model(**_case_args(case, request))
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


# --- the adaptive Euler options of the fiber states ---

# The fiber states (normalized fiber lengths) after a step, absolute: measured within 7e-5 of integrate_adaptive's
# (two runs of integrate_adaptive differ as much), while without the linearly implicit fiber update POINT_PATH_MODEL's
# move by 0.1
STEP_FIBER_ATOL = 1e-3


def _check_step(out: dict, ref: dict):
    """ A fused step against integrate_adaptive's: on time, attempt counts, coordinates and fiber states """
    np.testing.assert_array_equal(out["time"], out["next_time"])
    assert abs(out["attempts"].mean() / ref["attempts"].mean() - 1.0) < 0.02
    err = np.abs(out["qpos"].astype(np.float64) - ref["qpos"]).max() / np.abs(ref["qpos"]).max()
    assert err < 1e-3, f"qpos relative difference {err:.2e}"
    err = np.abs(out["m_state"].astype(np.float64) - ref["m_state"]).max()
    assert err < STEP_FIBER_ATOL, f"fiber state difference {err:.2e}"


def _fiber_steps(m, d, fused: bool, s0: dict, **options) -> dict:
    """ _steps from s0 with the options of m.opt set (rebuilding the fused kernels), and the fiber states """
    _restore(d, s0)
    for k, v in options.items():
        setattr(m.opt, k, v)
    bolt.reinitialize_model(m, d)
    out = _steps(m, d, fused)
    out["m_state"] = d.m_state.numpy().copy()
    return out


@pytest.mark.parametrize("case", ["model", "points"])
def test_step_linearly_implicit_fibers(case, request):
    """
    With the stiff fibers' linearly implicit update (the default), a fused step is integrate_adaptive's, fiber states
    included. On POINT_PATH_MODEL the update matters: without it, integrate_adaptive's fiber states differ (on
    FN_PATH_MODEL's step, few fibers are stiff, and they move by 4e-4 to 4e-3 from one run to another)
    """
    m, d = _step_model(**_case_args(case, request))
    assert m.opt.linearly_implicit_fibers
    s0 = {f: getattr(d, f).numpy().copy() for f in STEP_STATE}
    ref = _fiber_steps(m, d, False, s0)
    _check_step(_fiber_steps(m, d, True, s0), ref)
    if case == "points":
        explicit = _fiber_steps(m, d, False, s0, linearly_implicit_fibers=False)
        assert np.abs(explicit["m_state"] - ref["m_state"]).max() > 2.0 * STEP_FIBER_ATOL


# --- implicit damping ---

def _check_implicit_matters(lr, implicit: str, ref: dict):
    """ The reference's accelerations are not the explicit ones (state 1 still realized): the test checks something """
    m, d = lr.model, lr.data
    m.opt.fused = False
    setattr(m.opt, implicit, False)
    forward.fwd(m, d)
    explicit = _flat(d.qacc)
    setattr(m.opt, implicit, True)
    m.opt.fused = True
    assert np.abs(explicit - ref["qacc"]).max() > 100.0 * RTOL * np.abs(ref["qacc"]).max()


def _two_body_contacts(lr) -> set[tuple[str, str]]:
    """ The pairs of bodies (by name) with a pushing contact between them, from the last collision """
    m, d = lr.model, lr.data
    n = int(d.nacon.numpy()[0])
    names = {i: name for name, i in lr.body_id_lookup.items()}
    body = m.geom_bodyid.numpy()[d.contact.geom.numpy()[:n]]
    pushing = (d.contact.dist.numpy()[:n] < 0.0) & (body != 0).all(axis=1)
    return {tuple(sorted((names[b1], names[b2]))) for b1, b2 in body[pushing]}


def _damping_sensitivity(lr, ref: dict, fields: list[str], scale: float) -> dict:
    """
    With implicit friction damping, twice the relative change of the Warp dynamics' outputs when body_C_contact changes
    by float32 roundings (1e-7, relative), as when its atomics sum a body's contacts in another order: how well the
    reference itself is determined. The damping of the contacts between two moving bodies (each as if the other were
    ground) makes a few worlds of the test state, with deep contacts between the thighs, ill-conditioned: there, such a
    change moves qacc by up to 2.5e-5 of its largest value (measured), beyond RTOL. Leaves d as it was
    """
    m, d = lr.model, lr.data
    touched = set(fields) | set(DYNAMICS) | {"body_C_contact"}
    saved = {f: getattr(d, f).numpy().copy() for f in touched}
    for f in fields:  # (the reference's inputs of the dynamics, which _realized replaced; not the structs)
        if ref[f].size == saved[f].size:
            getattr(d, f).assign(ref[f].reshape(saved[f].shape).astype(saved[f].dtype))
    C = d.body_C_contact.numpy().astype(np.float64)
    noise = np.random.default_rng(0).standard_normal(C.shape)
    d.body_C_contact.assign((C * (1.0 + 1e-7 * noise)).astype(np.float32))
    m.opt.fused = False
    forward.implicit_accelerations(m, d, scale)
    out = {f: 2.0 * np.abs(_flat(getattr(d, f)) - ref[f]).max() / max(np.abs(ref[f]).max(), 1e-12)
           for f in fields if f in DYNAMICS}
    _restore(d, saved)
    m.opt.fused = True
    return out


def test_forces_implicit_friction_damping():
    """
    The contacts' damping matrices, summed per body: the ground contacts' on their moving body, and the contacts
    between two moving bodies (the two feet among them) on each of them
    """
    lr = _load(implicit="implicit_friction_damping")
    m, d = lr.model, lr.data
    fields = FORCES + ["body_C_contact"]
    ref, _ = _realized(lr, fields)
    assert np.abs(ref["body_C_contact"]).max() > 0.0, "the test needs contacts"
    assert ("calcn_l", "calcn_r") in _two_body_contacts(lr), "the test needs the feet touching each other"
    pipeline.get(m, d).forces(m, d)
    _check(d, ref, fields)


@pytest.mark.parametrize("scale", [1.0, 0.5])
@pytest.mark.parametrize("implicit", IMPLICIT)
def test_dynamics_implicit(implicit, scale):
    lr = _load(implicit=implicit)
    m, d = lr.model, lr.data
    ref, _ = _realized(lr, DYNAMICS, implicit_step_scale=scale)
    floor = _damping_sensitivity(lr, ref, DYNAMICS, scale) if implicit == "implicit_friction_damping" else None
    pipeline.get(m, d).dynamics(m, d, implicit_step_scale=scale)
    _check(d, ref, DYNAMICS, floor=floor)
    _check_implicit_matters(lr, implicit, ref)


@pytest.mark.parametrize("scale", [1.0, 0.5])
@pytest.mark.parametrize("implicit", IMPLICIT)
def test_fwd_implicit(implicit, scale):
    lr = _load(implicit=implicit)
    m, d = lr.model, lr.data
    fields = KINEMATICS + MUSCLE_DYNAMICS + FORCES + DYNAMICS + WORLD_OBSERVATIONS + ["body_C_contact"]
    ref, _ = _realized(lr, fields, implicit_step_scale=scale)
    floor = _damping_sensitivity(lr, ref, fields, scale) if implicit == "implicit_friction_damping" else None
    forward.fwd(m, d, implicit_step_scale=scale)
    _check(d, ref, fields, floor=floor)


def _last_step_sizes(m, d) -> np.ndarray:
    """ Each world's last attempt's step size h, from the attempts' scratch (bolt::AttemptScratch: y0, y1, t1, h) """
    # Count 32-bit words. State starts with a double clock and is padded to eight bytes.
    # Then come qpos, qvel, m_state, m_act, a_act, stl_contact_state (each array at least 1 long)
    state = 2 + m.nq + m.nv + 2 * m.nmuscle + max(m.nactuator, 1) + 3 * max(m.nstlcontact, 1)
    scratch = pipeline.get(m, d)._attempt_scratch.numpy().view(np.float32).reshape(d.nworld, -1)
    return scratch[:, 2 * (state + state % 2) + 2].copy()


@pytest.mark.parametrize("implicit", IMPLICIT)
def test_step_implicit_leaves_state_realized(implicit):
    """
    As test_step_leaves_state_realized, with implicit damping: the dynamics are those of each world's last attempt's
    step (integrate_adaptive's last fwd), which d.actual_step_size no longer holds for the worlds done early
    """
    m, d = _step_model(implicit=implicit)
    _steps(m, d, fused=True)
    fields = MUSCLE_DYNAMICS + FORCES + DYNAMICS + WORLD_OBSERVATIONS + ["mob_X_GB", "body_V_GB", "body_C_contact"]
    stepped = {f: _flat(getattr(d, f)) for f in fields}
    actual_step_size = d.actual_step_size.numpy().copy()
    h = _last_step_sizes(m, d)
    assert (h > 0.0).all() and (actual_step_size[actual_step_size > 0.0] == h[actual_step_size > 0.0]).all()
    m.opt.fused = False
    d.actual_step_size.assign(h)
    forward.fwd(m, d)
    for f in fields:
        x = _flat(getattr(d, f))
        err = np.abs(stepped[f] - x).max() / max(np.abs(x).max(), 1e-12)
        rtol = RTOL_FIBER_VELOCITY if f in FIBER_VELOCITY_FIELDS else 1e-4
        assert err < rtol, f"{f}: relative difference {err:.2e} from a fresh fwd"


def test_step_implicit_in_graph():
    """
    Implicit friction damping turned on after load_model(fused=True): reinitialize_model rebuilds the kernels with it,
    and the step captures into a graph and replays like eager steps
    """
    m, d = _step_model()
    bolt.set_implicit_friction_damping(m, True)
    bolt.reinitialize_model(m, d)
    assert pipeline.get(m, d).implicit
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


def test_captured_rollout_matches_steps():
    m, d = _step_model()
    s0 = {f: getattr(d, f).numpy().copy() for f in STEP_STATE}
    eager = _steps(m, d, fused=True, n=3)
    bolt.check_integration(d)
    for field in ("m_act", "m_state", "grf"):
        eager[field] = getattr(d, field).numpy().copy()
    _restore(d, s0)
    bolt.rollout(m, d, 0.01, 3)
    with wp.ScopedCapture() as capture:
        bolt.rollout(m, d, 0.01, 3)
    _restore(d, s0)
    # Rebuilding an unchanged model evicts the original pipeline from the cache.
    # The captured graph still owns the kernels and scratch it needs.
    pipeline.rebuild(m, d)
    wp.capture_launch(capture.graph)
    bolt.check_integration(d)
    for field in ("time", "qpos", "qvel", "m_act", "m_state", "grf"):
        np.testing.assert_allclose(getattr(d, field).numpy(), eager[field], rtol=1e-5, atol=1e-6, err_msg=field)


def test_fused_rollout_isolates_failed_world():
    m, d = _step_model()
    m.opt.fused = True
    v = d.qvel.numpy().copy()
    v[0, 0] = np.nan
    d.qvel.assign(v)
    q = d.qpos.numpy().copy()
    bolt.rollout(m, d, 0.0001, 2)
    assert d.integration_failed.numpy()[0]
    np.testing.assert_array_equal(d.qpos.numpy()[0], q[0])
    assert d.time.numpy()[0] == 0
    np.testing.assert_allclose(d.time.numpy()[1:], 0.0002)


def test_activation_change_invalidates_generated_pipeline():
    lr = _load(n_worlds=2)
    m, d = lr.model, lr.data
    original = pipeline.get(m, d)
    assert not original.muscle.activation_dgf
    bolt.set_activation_type(m, bolt.ActivationType.DGF)
    assert pipeline.get(m, d).muscle.activation_dgf


def test_muscle_schedule_switch_in_graph():
    """Replay the same graph with a full batch, partial blocks, a single survivor and no survivors."""
    limit = pipeline.muscle_spec.SPLIT_WORLDS_PER_SM * wp.get_device().sm_count
    lr = _load(n_worlds=limit + 3)
    m, d = lr.model, lr.data
    p = pipeline.get(m, d)
    assert p.muscle.split_limit == limit
    d.m_excitations.assign(np.random.default_rng(7).uniform(0, 1, d.m_excitations.shape).astype(np.float32))
    d.nintegrating.fill_(d.nworld)
    p.fwd(m, d, observe=False)
    fields = ["muscle_length", "muscle_velocity", "m_act_dot", "m_state_dot", "muscle_actuation", "qfrc_muscle"]
    ref = {f: _flat(getattr(d, f)) for f in fields}
    with wp.ScopedCapture() as capture:
        p.muscles(m, d, observations=False)
    order = np.random.default_rng(4).permutation(d.nworld)
    for count in (limit + 1, limit, 1, 0, d.nworld):
        active = order < count
        d.integration_done.assign(~active)
        d.nintegrating.fill_(count)
        for field in fields:
            getattr(d, field).fill_(-99.0)
        wp.capture_launch(capture.graph)
        if count:
            _check(d, ref, fields, rows=active)
        for field in fields:
            assert (_flat(getattr(d, field))[~active] == -99.0).all(), field


def test_hunt_crossley_two_point_contact_order():
    """Lower the model into the ground to exercise both endpoints of capsule contacts."""
    lr = _load()
    m, d = lr.model, lr.data
    _set_state(lr, seed=5)
    q = d.qpos.numpy().copy()
    q[:, lr.qpos_id_lookup["pelvis_ty"]] = np.linspace(-0.2, 1.05, d.nworld)
    d.qpos.assign(q)
    m.opt.fused = False
    _warp_fwd(m, d)
    n = int(d.nacon.numpy()[0])
    pairs = np.column_stack((d.contact.worldid.numpy()[:n], d.contact.geom.numpy()[:n]))
    penetrating = pairs[d.contact.dist.numpy()[:n] < 0]
    _, counts = np.unique(penetrating, axis=0, return_counts=True)
    assert (counts == 2).any()
    fields = ["body_F_contact", "body_F"]
    ref = {f: _flat(getattr(d, f)) for f in fields}
    m.opt.fused = True
    p = pipeline.get(m, d)
    p.forces(m, d)
    _check(d, ref, fields)
    first = d.body_F_contact.numpy().copy()
    p.forces(m, d)
    np.testing.assert_array_equal(d.body_F_contact.numpy(), first)
