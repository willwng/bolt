import warp as wp

from bolt.consts import BOLT_SIG_REAL
from bolt.types import ActuatorMetadata
from bolt.types import ContractionType
from bolt.types import Data
from bolt.types import FiberVelocityInfo
from bolt.types import Model
from bolt.types import MuscleLengthInfo
from bolt.types import MuscleMetadata
from bolt.types import StatefulContact

from .. import math
from ..kinematics import mobilizers
from ..muscle import contraction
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
def _rk_position(
        mob_type: wp.array(dtype=int),
        qadr: wp.array(dtype=int),
        nq: wp.array(dtype=int),
        done: wp.array(dtype=bool),
        qdot: wp.array2d(dtype=float),
        h: wp.array(dtype=float),
        scale: float,
        qpos: wp.array2d(dtype=float),
):
    w, b = wp.tid()
    if done[w]:
        return
    start = qadr[b]
    for i in range(nq[b]):
        qpos[w, start + i] += h[w] * scale * qdot[w, start + i]
    mobilizers.ensure_valid_qpos(mob_type[b], start, qpos[w])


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


@wp.kernel
def _next_muscle_state(
        # Model:
        muscle_metadata: wp.array(dtype=MuscleMetadata),
        # Data in:
        integration_done_in: wp.array(dtype=bool),
        m_state_in: wp.array2d(dtype=float),
        m_state_dot_in: wp.array2d(dtype=float),
        actual_step_size_in: wp.array(dtype=float),
        # In:
        scale: float,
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
    norm_fiber_length += step_size * m_state_dot_in[worldid, muscle_id]
    norm_fiber_length = wp.clamp(
        norm_fiber_length, mm.min_norm_fiber_length, mm.max_norm_fiber_length)
    m_state_out[worldid, muscle_id] = norm_fiber_length


@wp.kernel
def _next_muscle_state_linearly_implicit(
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
        gate_scale: float,
        # Data out:
        m_state_out: wp.array2d(dtype=float),
):
    """
    _next_muscle_state, with the stiff fibers' states (h_gate * |J| > 0.5, h_gate = gate_scale * the step) taking the
    linearly implicit (Rosenbrock-W) Euler step s += h (sdot + h sdot_t) / (1 - h J) instead. J = d sdot / ds and sdot_t
    are those of the evaluation point (contraction.fiber_state_jacobian_dgf): its muscle info and activation, so this
    runs before the activations advance
    """
    worldid, muscle_id = wp.tid()
    if integration_done_in[worldid]:
        return
    mm = muscle_metadata[muscle_id]
    if mm.ignore_tendon_compliance:
        m_state_out[worldid, muscle_id] = 0.0
        return

    step_size = actual_step_size_in[worldid] * scale
    sdot = m_state_dot_in[worldid, muscle_id]
    jt = contraction.fiber_state_jacobian_dgf(
        mm, muscle_length_info_in[worldid, muscle_id], muscle_velocity_info_in[worldid, muscle_id],
        m_act_in[worldid, muscle_id], m_act_dot_in[worldid, muscle_id], muscle_velocity_in[worldid, muscle_id])
    # Only the fibers stiff on this step: on the others the explicit update is as stable and, right after a reset (the
    # fast-changing sdot of fibers that aren't stiff), more accurate
    if -actual_step_size_in[worldid] * gate_scale * jt[0] > 0.5:
        sdot = (sdot + step_size * jt[1]) / (1.0 - step_size * jt[0])
    norm_fiber_length = m_state_in[worldid, muscle_id] + step_size * sdot
    m_state_out[worldid, muscle_id] = wp.clamp(norm_fiber_length, mm.min_norm_fiber_length, mm.max_norm_fiber_length)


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
        time_in: wp.array(dtype=wp.float64),
        actual_step_size_in: wp.array(dtype=float),
        # In:
        scale: float,
        # Data out:
        time_out: wp.array(dtype=wp.float64),
):
    worldid = wp.tid()
    if integration_done_in[worldid]:
        return
    step_size = actual_step_size_in[worldid] * scale
    time_out[worldid] = time_in[worldid] + wp.float64(step_size)


@wp.kernel
def _update_fixed_step_size(
        # Data in:
        time_in: wp.array(dtype=wp.float64),
        next_time_in: wp.array(dtype=wp.float64),
        # Data out:
        actual_step_size_out: wp.array(dtype=float),
):
    worldid = wp.tid()
    actual_step_size_out[worldid] = float(next_time_in[worldid] - time_in[worldid])
    return


def linearly_implicit_fibers(m: Model) -> bool:
    """
    Whether adaptive Euler's stiff fibers take advance's linearly implicit update: m.opt.linearly_implicit_fibers, with
    the DGF curves (the closed-form Jacobian's)
    """
    return bool(m.opt.linearly_implicit_fibers) and m.opt.contraction_type == ContractionType.DGF


@event_scope
def advance(
        m: Model,
        d: Data,
        qacc: wp.array,
        position_rate: wp.array,
        scale: float,
        time_scale: float,
        symplectic: bool = True,
        implicit_fibers: bool = False,
        fiber_gate_scale: float | None = None,
):
    """
    position_rate is qvel for symplectic Euler and the weighted qdot for RK stages.
    implicit_fibers (DGF curves): the stiff compliant fibers take the
    linearly implicit update of _next_muscle_state_linearly_implicit, which reads the muscle info of the fwd that
    computed the derivatives; it gates on h * fiber_gate_scale (default: scale, the step taken)
    """
    if m.nmuscle:
        # The fiber states first: the linearly implicit update reads the activations of the evaluation point
        if implicit_fibers:
            launch(
                _next_muscle_state_linearly_implicit,
                dim=(d.nworld, m.nmuscle),
                inputs=[m.muscle_metadata, d.integration_done, d.m_state, d.m_state_dot, d.actual_step_size,
                        d.m_act, d.m_act_dot, d.muscle_velocity, d.muscle_length_info, d.muscle_velocity_info,
                        scale, scale if fiber_gate_scale is None else fiber_gate_scale],
                outputs=[d.m_state],
            )
        else:
            launch(
                _next_muscle_state,
                dim=(d.nworld, m.nmuscle),
                inputs=[m.muscle_metadata, d.integration_done, d.m_state, d.m_state_dot, d.actual_step_size, scale],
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

    # Friction anchors are discrete history. RK stages evaluate against the
    # last accepted anchor and commit once using the endpoint displacement.
    if symplectic:
        advance_contacts(m, d, scale)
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
                    d.integration_done, d.qpos, position_rate, d.actual_step_size, scale],
            outputs=[d.qpos],
        )
    else:
        launch(
            _rk_position,
            dim=(d.nworld, m.nbody),
            inputs=[m.mob_type, m.mob_qposadr, m.mob_qposnum, d.integration_done, position_rate, d.actual_step_size, scale],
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


def advance_contacts(m: Model, d: Data, scale: float):
    if m.nstlcontact:
        launch(
            _next_stl_contact_state,
            dim=(d.nworld, m.nstlcontact),
            inputs=[m.stl_contact, d.integration_done, d.stl_contact_state_dot, d.actual_step_size, scale],
            outputs=[d.stl_contact_state],
        )
