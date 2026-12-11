import warp as wp

from bolt.consts import BOLT_SIG_REAL
from bolt.types import ActuatorMetadata
from bolt.types import FiberVelocityInfo
from bolt.types import MuscleLengthInfo
from bolt.types import Data
from bolt.types import Model
from bolt.types import MuscleMetadata
from bolt.types import StatefulContact

from .. import math
from ..kinematics import mobilizers
from ..muscle.curves import dgf
from ..warp_util import event_scope
from ..warp_util import launch

wp.set_module_options({"enable_backward": False})


@wp.kernel
def _next_position(
        # Model:
        mob_type: wp.array(dtype=int),
        mob_qposadr: wp.array(dtype=int),
        mob_dofadr: wp.array(dtype=int),
        mob_dofnum: wp.array(dtype=int),
        # Data in:
        integration_done_in: wp.array(dtype=bool),
        qpos_in: wp.array2d(dtype=float),
        qvel_in: wp.array2d(dtype=float),
        actual_step_size_in: wp.array(dtype=float),
        # In:
        scale: float,
        # Data out:
        qpos_out: wp.array2d(dtype=float),
):
    worldid, bodyid = wp.tid()
    if integration_done_in[worldid]:
        return
    timestep = actual_step_size_in[worldid] * scale

    mobtype = mob_type[bodyid]
    qpos_adr = mob_qposadr[bodyid]
    dof_adr = mob_dofadr[bodyid]
    dof_num = mob_dofnum[bodyid]

    qpos = qpos_in[worldid]
    qvel = qvel_in[worldid]
    qpos_next = qpos_out[worldid]

    mobilizers.integrate(mobtype, qpos, qvel, qpos_adr, dof_adr, timestep, dof_num, qpos_next)


@wp.kernel
def _next_velocity(
        # Data in:
        integration_done_in: wp.array(dtype=bool),
        qvel_in: wp.array2d(dtype=float),
        qacc_in: wp.array2d(dtype=float),
        actual_step_size_in: wp.array(dtype=float),
        # In:
        scale: float,
        # Data out:
        qvel_out: wp.array2d(dtype=float),
):
    worldid, dofid = wp.tid()
    if integration_done_in[worldid]:
        return
    timestep = actual_step_size_in[worldid] * scale
    qvel_out[worldid, dofid] = qvel_in[worldid, dofid] + qacc_in[worldid, dofid] * timestep


@wp.kernel
def _next_muscle_activation(
        # Model:
        muscle_metadata: wp.array(dtype=MuscleMetadata),
        # Data in:
        integration_done_in: wp.array(dtype=bool),
        act_in: wp.array2d(dtype=float),
        act_dot_in: wp.array2d(dtype=float),
        actual_step_size_in: wp.array(dtype=float),
        # In:
        scale: float,
        # Data out:
        act_out: wp.array2d(dtype=float),
):
    worldid, muscle_id = wp.tid()
    if integration_done_in[worldid]:
        return
    mm = muscle_metadata[muscle_id]
    step_size = actual_step_size_in[worldid] * scale

    # advance muscle activation
    act = act_in[worldid, muscle_id] + act_dot_in[worldid, muscle_id] * step_size
    act_out[worldid, muscle_id] = (wp.clamp(act, mm.min_activation, mm.max_activation))


@wp.func
def _fiber_state_jacobian(
        mm: MuscleMetadata,
        mli: MuscleLengthInfo,
        fvi: FiberVelocityInfo,
        activation: float,
        activation_dot: float,
        path_velocity: float,
) -> wp.vec2:
    """
    Closed-form J = d sdot / ds and sdot_t = d sdot / dt at fixed s for a compliant fiber with DGF curves, from the
    implicit-function theorem on the fiber-velocity equation solved by the contraction kernel:
      G(v; s, L, a) = (a fal(s) fv(v) + fpe(s) + beta v) cos(phi(s)) - fse(lt(s, L)),   sdot = v_max v
    Returns (0, 0) where the fiber state is clamped or G_v vanishes.
    """
    s = mli.norm_fiber_length
    v = fvi.norm_fiber_velocity
    if s <= mm.min_norm_fiber_length and v == 0.0:
        return wp.vec2(0.0, 0.0)  # pinned at the minimum length, velocity zeroed by the contraction kernel
    cphi = mli.cos_pennation_angle
    sphi = mli.sin_pennation_angle
    fal = mli.fiber_active_force_length_multiplier
    fpe = mli.fiber_passive_force_length_multiplier
    fv = fvi.fiber_force_velocity_multiplier
    beta = mm.fiber_damping
    a = activation

    dfal = dgf.calc_active_force_length_multiplier_derivative(s, mm.active_force_width_scale)
    dfpe = dgf.calc_passive_force_multiplier_derivative(s, mm.min_norm_fiber_length, mm.strain_at_one_norm_force)
    dfse = dgf.calc_tendon_force_multiplier_derivative(mli.norm_tendon_length, True)
    dfv = dgf.calc_force_velocity_multiplier_derivative(v)

    # Constant-height pennation: phi' = -tan(phi) / s and d(s cos phi)/ds = 1 / cos phi above the minimum length;
    # the pennation angle is evaluated at the clamped length below it (phi' = 0)
    dphi = 0.0
    dscos = cphi
    if s > mm.min_norm_fiber_length and sphi > 0.0 and cphi > BOLT_SIG_REAL:
        dphi = -(sphi / cphi) / s
        dscos = 1.0 / cphi

    F = a * fal * fv + fpe + beta * v
    Gv = (a * fal * dfv + beta) * cphi
    if wp.abs(Gv) < BOLT_SIG_REAL:
        return wp.vec2(0.0, 0.0)
    Gs = (a * dfal * fv + dfpe) * cphi - F * sphi * dphi + dfse * (mm.optimal_fiber_length / mm.tendon_slack_length) * dscos
    GL = -dfse / mm.tendon_slack_length
    Ga = fal * fv * cphi
    jac = -mm.v_max * Gs / Gv
    dot_t = -mm.v_max * (GL * path_velocity + Ga * activation_dot) / Gv
    return wp.vec2(jac, dot_t)


@wp.kernel
def _next_muscle_state(
        # Model:
        muscle_metadata: wp.array(dtype=MuscleMetadata),
        # Data in:
        integration_done_in: wp.array(dtype=bool),
        m_state_in: wp.array2d(dtype=float),
        m_state_dot_in: wp.array2d(dtype=float),
        actual_step_size_in: wp.array(dtype=float),
        m_act_in: wp.array2d(dtype=float),
        m_act_dot_in: wp.array2d(dtype=float),
        muscle_velocity_in: wp.array2d(dtype=float),
        muscle_length_info_in: wp.array2d(dtype=MuscleLengthInfo),
        muscle_velocity_info_in: wp.array2d(dtype=FiberVelocityInfo),
        # In:
        scale: float,
        linearly_implicit: bool,
        gate_scale: float,
        # Data out:
        m_state_out: wp.array2d(dtype=float),
):
    worldid, muscle_id = wp.tid()
    if integration_done_in[worldid]:
        return
    mm = muscle_metadata[muscle_id]
    # Rigid tendon, no state
    if mm.ignore_tendon_compliance:
        m_state_out[worldid, muscle_id] = 0.0
        return

    step_size = actual_step_size_in[worldid] * scale

    norm_fiber_length = m_state_in[worldid, muscle_id]
    sdot = m_state_dot_in[worldid, muscle_id]
    if linearly_implicit:
        # Rosenbrock-W Euler: s += h (sdot + h sdot_t) / (1 - h J), with J and sdot_t at the evaluation point (the
        # derivative's state: muscle info is written by the same fwd as m_state_dot, and m_act is not advanced yet)
        jt = _fiber_state_jacobian(
            mm,
            muscle_length_info_in[worldid, muscle_id],
            muscle_velocity_info_in[worldid, muscle_id],
            m_act_in[worldid, muscle_id],
            m_act_dot_in[worldid, muscle_id],
            muscle_velocity_in[worldid, muscle_id],
        )
        # Only for fibers that are stiff on this step: elsewhere the explicit update is as stable and, right after a
        # reset (fast-changing sdot of non-stiff fibers), more accurate. The gate uses h * gate_scale (the substep, or
        # the attempt's full step so that the full and half steps of an extrapolated attempt pick the same update)
        if -actual_step_size_in[worldid] * gate_scale * jt[0] > 0.5:
            sdot = (sdot + step_size * jt[1]) / (1.0 - step_size * jt[0])
    norm_fiber_length += step_size * sdot
    norm_fiber_length = wp.clamp(
        norm_fiber_length, mm.min_norm_fiber_length, mm.max_norm_fiber_length)
    m_state_out[worldid, muscle_id] = norm_fiber_length


@wp.kernel
def _next_actuator_activation(
        # Model:
        actuator_metadata: wp.array(dtype=ActuatorMetadata),
        # Data in:
        integration_done_in: wp.array(dtype=bool),
        act_in: wp.array2d(dtype=float),
        act_dot_in: wp.array2d(dtype=float),
        actual_step_size_in: wp.array(dtype=float),
        # In:
        scale: float,
        # Data out:
        act_out: wp.array2d(dtype=float),
):
    worldid, actuator_id = wp.tid()
    if integration_done_in[worldid]:
        return
    am = actuator_metadata[actuator_id]
    step_size = actual_step_size_in[worldid] * scale

    # advance muscle activation
    act = act_in[worldid, actuator_id] + act_dot_in[
        worldid, actuator_id] * step_size
    act_out[worldid, actuator_id] = (
        wp.clamp(act, am.min_activation, am.max_activation))
    return


@wp.kernel
def _next_stl_contact_state(
        # Model:
        stl_contact: wp.array(dtype=StatefulContact),
        # Data in:
        integration_done_in: wp.array(dtype=bool),
        stl_contact_state_dot_in: wp.array2d(dtype=wp.vec3),
        actual_step_size_in: wp.array(dtype=float),
        # In:
        scale: float,
        # Data out:
        stl_contact_state_out: wp.array2d(dtype=wp.vec3),
):
    worldid, conid = wp.tid()
    if integration_done_in[worldid]:
        return
    step_size = actual_step_size_in[worldid] * scale

    contact = stl_contact[conid]
    settle_velocity = contact.settle_velocity

    # State_dot holds wp.length(p0_delta), p0.x, p0.y
    state_dot = stl_contact_state_dot_in[worldid, conid]
    p0_delta_length = state_dot[0]
    p0 = wp.vec2(state_dot[1], state_dot[2])

    # Compute new sliding state (K) from the anchor's speed. An anchor that didn't move is sticking (K = 0)
    if step_size > BOLT_SIG_REAL:
        speed = p0_delta_length / step_size
        speed_frac = speed / settle_velocity
        K = math.step_up(wp.clamp(speed_frac, 0.0, 1.0))
    else:  # no time passed, so no speed to go by: keep the previous sliding state
        K = stl_contact_state_out[worldid, conid][0]

    # Update state
    stl_contact_state_out[worldid, conid] = wp.vec3(K, p0.x, p0.y)
    return


@wp.kernel
def _next_time(
        # Data in:
        integration_done_in: wp.array(dtype=bool),
        time_in: wp.array(dtype=float),
        actual_step_size_in: wp.array(dtype=float),
        # In:
        scale: float,
        # Data out:
        time_out: wp.array(dtype=float),
):
    worldid = wp.tid()
    if integration_done_in[worldid]:
        return
    step_size = actual_step_size_in[worldid] * scale
    time_out[worldid] = time_in[worldid] + step_size


@wp.kernel
def _update_fixed_step_size(
        # Data in:
        time_in: wp.array(dtype=float),
        next_time_in: wp.array(dtype=float),
        # Data out:
        actual_step_size_out: wp.array(dtype=float),
):
    worldid = wp.tid()
    actual_step_size_out[worldid] = next_time_in[worldid] - time_in[worldid]
    return


@event_scope
def advance(
        m: Model,
        d: Data,
        qacc: wp.array,
        qvel: wp.array,
        scale: float,
        time_scale: float,
        symplectic: bool = True,
        linearly_implicit_fibers: bool = False,
        fiber_gate_full_step: bool = False,
):
    """
    Advance state and time given state derivatives. With linearly_implicit_fibers (DGF curves only), compliant fiber
    states use the linearly implicit update of _next_muscle_state; the muscle info in d must come from the fwd that
    produced d.m_state_dot. fiber_gate_full_step: decide that update's stiffness gate with the full step h instead of
    h * scale
    """
    if m.nmuscle:
        # Fiber states first: the linearly implicit update reads the activation at the evaluation point
        launch(
            _next_muscle_state,
            dim=(d.nworld, m.nmuscle),
            inputs=[m.muscle_metadata, d.integration_done, d.m_state, d.m_state_dot, d.actual_step_size,
                    d.m_act, d.m_act_dot, d.muscle_velocity, d.muscle_length_info, d.muscle_velocity_info,
                    scale, linearly_implicit_fibers, 1.0 if fiber_gate_full_step else scale],
            outputs=[d.m_state],
        )
        launch(
            _next_muscle_activation,
            dim=(d.nworld, m.nmuscle),
            inputs=[m.muscle_metadata, d.integration_done, d.m_act, d.m_act_dot, d.actual_step_size, scale],
            outputs=[d.m_act],
        )

    if m.nactuator:
        launch(
            _next_actuator_activation,
            dim=(d.nworld, m.nactuator),
            inputs=[m.actuator_metadata, d.integration_done, d.a_act, d.a_act_dot, d.actual_step_size, scale],
            outputs=[d.a_act],
        )

    if m.nstlcontact:
        launch(
            _next_stl_contact_state,
            dim=(d.nworld, m.nstlcontact),
            inputs=[m.stl_contact, d.integration_done, d.stl_contact_state_dot, d.actual_step_size, scale],
            outputs=[d.stl_contact_state],
        )

    if symplectic:
        launch(
            _next_velocity,
            dim=(d.nworld, m.nv),
            inputs=[d.integration_done, d.qvel, qacc, d.actual_step_size, scale],
            outputs=[d.qvel],
        )
        launch(
            _next_position,
            dim=(d.nworld, m.nbody),
            inputs=[m.mob_type, m.mob_qposadr, m.mob_dofadr, m.mob_dofnum,
                    d.integration_done, d.qpos, qvel, d.actual_step_size, scale],
            outputs=[d.qpos],
        )
    else:
        launch(
            _next_position,
            dim=(d.nworld, m.nbody),
            inputs=[m.mob_type, m.mob_qposadr, m.mob_dofadr, m.mob_dofnum,
                    d.integration_done, d.qpos, qvel, d.actual_step_size, scale],
            outputs=[d.qpos],
        )
        launch(
            _next_velocity,
            dim=(d.nworld, m.nv),
            inputs=[d.integration_done, d.qvel, qacc, d.actual_step_size, scale],
            outputs=[d.qvel],
        )
    launch(
        _next_time,
        dim=d.nworld,
        inputs=[d.integration_done, d.time, d.actual_step_size, time_scale],
        outputs=[d.time],
    )


@event_scope
def update_step_size(m: Model, d: Data):
    """ For fixed time-stepping. Updates the actual step size to match the desired dt """
    launch(
        _update_fixed_step_size,
        dim=d.nworld,
        inputs=[d.time, d.next_time],
        outputs=[d.actual_step_size],
    )
