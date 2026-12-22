import warp as wp

from bolt.consts import M_MAX_NORM_TENDON_FORCE
from bolt.types import Data
from bolt.types import Model
from bolt.types import MuscleLengthInfo
from bolt.types import MuscleMetadata

from ..kinematics import mobilizers
from ..pipeline import forward
from ..warp_util import event_scope
from ..warp_util import launch
from . import adaptive_common
from . import common

wp.set_module_options({"enable_backward": False})


# --- Local Richardson extrapolation: y <- 2 y_half - y_full on accepted attempts ---
@wp.func
def _at_fiber_kink(info: MuscleLengthInfo) -> bool:
    """ sdot has a kink here (slack tendon, tendon force at its clamp, clamped fiber): don't extrapolate """
    fse = info.tendon_force_multiplier
    return fse <= 1e-6 or fse >= M_MAX_NORM_TENDON_FORCE - 1e-4 or info.fiber_state_clamped


@wp.kernel
def _mark_fiber_kinks(
        # Data in:
        integration_done_in: wp.array(dtype=bool),
        muscle_length_info_in: wp.array2d(dtype=MuscleLengthInfo),
        # Data out:
        m_state_kink_out: wp.array2d(dtype=bool),
):
    worldid, muscle_id = wp.tid()
    if integration_done_in[worldid]:
        return
    m_state_kink_out[worldid, muscle_id] = _at_fiber_kink(muscle_length_info_in[worldid, muscle_id])


@wp.kernel
def _extrapolate_2d(
        # Data in:
        integration_done_in: wp.array(dtype=bool),
        step_accepted_in: wp.array(dtype=bool),
        y_full_in: wp.array2d(dtype=float),
        # Data in/out:
        y_inout: wp.array2d(dtype=float),
):
    worldid, i = wp.tid()
    if integration_done_in[worldid] or not step_accepted_in[worldid]:
        return
    y_inout[worldid, i] = 2.0 * y_inout[worldid, i] - y_full_in[worldid, i]


@wp.kernel
def _normalize_extrapolated_qpos(
        # Model:
        mob_type: wp.array(dtype=int),
        mob_qposadr: wp.array(dtype=int),
        # Data in:
        integration_done_in: wp.array(dtype=bool),
        step_accepted_in: wp.array(dtype=bool),
        # Data in/out:
        qpos_inout: wp.array2d(dtype=float),
):
    worldid, bodyid = wp.tid()
    if integration_done_in[worldid] or not step_accepted_in[worldid]:
        return
    mobilizers.ensure_valid_qpos(mob_type[bodyid], mob_qposadr[bodyid], qpos_inout[worldid])


@wp.kernel
def _extrapolate_muscles(
        # Model:
        muscle_metadata: wp.array(dtype=MuscleMetadata),
        # Data in:
        integration_done_in: wp.array(dtype=bool),
        step_accepted_in: wp.array(dtype=bool),
        m_act_full_in: wp.array2d(dtype=float),
        m_state_full_in: wp.array2d(dtype=float),
        m_state_kink_in: wp.array2d(dtype=bool),
        muscle_length_info_in: wp.array2d(dtype=MuscleLengthInfo),
        # Data in/out:
        m_act_inout: wp.array2d(dtype=float),
        m_state_inout: wp.array2d(dtype=float),
):
    worldid, muscle_id = wp.tid()
    if integration_done_in[worldid] or not step_accepted_in[worldid]:
        return
    mm = muscle_metadata[muscle_id]
    act = 2.0 * m_act_inout[worldid, muscle_id] - m_act_full_in[worldid, muscle_id]
    m_act_inout[worldid, muscle_id] = wp.clamp(act, mm.min_activation, mm.max_activation)
    if mm.ignore_tendon_compliance:
        return
    # Kink at y_0 (flagged at the start of the attempt) or at the midpoint (the muscle info of the last fwd)
    if m_state_kink_in[worldid, muscle_id] or _at_fiber_kink(muscle_length_info_in[worldid, muscle_id]):
        return
    s = 2.0 * m_state_inout[worldid, muscle_id] - m_state_full_in[worldid, muscle_id]
    m_state_inout[worldid, muscle_id] = wp.clamp(s, mm.min_norm_fiber_length, mm.max_norm_fiber_length)


@event_scope
def mark_fiber_kinks(m: Model, d: Data):
    """ Flags fibers at a kink of sdot at y_0; the muscle info in d must come from the fwd at y_0 """
    if m.nmuscle:
        launch(_mark_fiber_kinks, dim=(d.nworld, m.nmuscle), inputs=[d.integration_done, d.muscle_length_info],
               outputs=[d.m_state_kink])


@event_scope
def extrapolate(m: Model, d: Data):
    """ y <- 2 y - y_full (integrator_scratch[1]) for accepted, active worlds, then clamp / normalize """
    full = d.integrator_scratch[1]
    mask = [d.integration_done, d.step_accepted]
    launch(_extrapolate_2d, dim=(d.nworld, m.nq), inputs=[*mask, full.qpos], outputs=[d.qpos])
    launch(_normalize_extrapolated_qpos, dim=(d.nworld, m.nbody), inputs=[m.mob_type, m.mob_qposadr, *mask],
           outputs=[d.qpos])
    launch(_extrapolate_2d, dim=(d.nworld, m.nv), inputs=[*mask, full.qvel], outputs=[d.qvel])
    if m.nmuscle:
        launch(_extrapolate_muscles, dim=(d.nworld, m.nmuscle),
               inputs=[m.muscle_metadata, *mask, full.m_act, full.m_state, d.m_state_kink, d.muscle_length_info],
               outputs=[d.m_act, d.m_state])


@event_scope
def attempt_adaptive_step(m: Model, d: Data):
    # Set the target time to integrate to, set actual step size
    adaptive_common.choose_target_time(m, d)

    # Adjust scales for error computation
    adaptive_common.adjust_err_scales(m, d)

    # Save state y_0
    adaptive_common.save_state(m, d, 0)

    # With implicit damping, accelerations depend on the step
    implicit = m.opt.implicit_friction_damping or m.opt.implicit_damping
    # The stiff fibers' linearly implicit update, from the muscle info of the fwd before each advance
    fibers = common.linearly_implicit_fibers(m)
    # Local Richardson extrapolation: the fiber gate must pick the same update in the full and the half steps, so it
    # is decided with the attempt's full step
    extrap = m.opt.richardson_extrapolation
    fiber_kw = dict(implicit_fibers=fibers, fiber_gate_scale=1.0 if extrap else None)
    if extrap:
        mark_fiber_kinks(m, d)
    if implicit:
        forward.implicit_accelerations(m, d, 1.0)

    # Big step using full current step size, store y_1
    common.advance(m, d, d.qacc, d.qvel, scale=1.0, time_scale=1.0, **fiber_kw)
    adaptive_common.save_state(m, d, 1)

    # Restore y_0 (note that y_0' is unmodified after restore). Take two half steps
    adaptive_common.restore_state(m, d, 0, only_on_reject=False)
    if implicit:
        forward.implicit_accelerations(m, d, 0.5)
    common.advance(m, d, d.qacc, d.qvel, 0.5, time_scale=0.5, **fiber_kw)
    forward.fwd(m, d, implicit_step_scale=0.5)  # realize for mid-point
    common.advance(m, d, d.qacc, d.qvel, 0.5, time_scale=0.5, **fiber_kw)

    # Compute error between y_1* and y_1
    adaptive_common.compute_error(m, d, 1, scale=1.0)

    # Reject step if accuracy isn't good, compute new step size. With extrapolation the estimate still measures the
    # O(h^2) error of the half steps (local extrapolation), so the controller is unchanged
    adaptive_common.adjust_step_size(m, d, 2.0)
    if extrap:
        extrapolate(m, d)

    # Restore state for worlds where the step was rejected
    adaptive_common.restore_state(m, d, 0, only_on_reject=True)

    # Prepare derivatives for the next attempt (or step). Must run before check_done_integrating, which
    # would otherwise make fwd skip the worlds that just finished
    forward.fwd(m, d, project=True)

    # Check if we've reached the target time
    adaptive_common.check_done_integrating(m, d)
    return


@event_scope
def integrate(m: Model, d: Data, continuing: bool = False):
    """ Steps from d.time to d.next_time using adaptive Euler. """
    adaptive_common.integrate_adaptive(m, d, attempt_adaptive_step, continuing)
