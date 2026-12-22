import functools

import warp as wp

from bolt.consts import BOLT_MINVAL
from bolt.consts import INITIAL_STEP_SIZE
from bolt.types import Data
from bolt.types import Model
from bolt.types import StepEstimator
from bolt.types import WrapGeodesic

from .. import math
from ..contact import collision_driver
from ..kinematics import mobilizers
from ..warp_util import event_scope
from ..warp_util import launch

wp.set_module_options({"enable_backward": False})


@wp.func
def _error_magnitude(value: float) -> float:
    # A max reduction can otherwise silently discard an isolated NaN.
    if not wp.isfinite(value):
        return wp.inf
    return wp.abs(value)


@wp.kernel
def _reset_step_size_control(
        # Data in:
        world_reset_in: wp.array(dtype=bool),
        # In:
        initial_step_size: float,
        # Data out:
        step_size_out: wp.array(dtype=float),
        prev_error_out: wp.array(dtype=float),
        accepted: wp.array(dtype=bool),
        failed: wp.array(dtype=bool),
):
    worldid = wp.tid()
    if not world_reset_in[worldid]:
        return
    failed[worldid] = False
    accepted[worldid] = False
    step_size_out[worldid] = initial_step_size
    prev_error_out[worldid] = 0.0  # no error history: the PI controller starts like the integral-only one


@event_scope
def reset_step_size_control(m: Model, d: Data):
    """ Reset adaptive integrator state """
    launch(
        _reset_step_size_control,
        dim=d.nworld,
        inputs=[d.world_reset, INITIAL_STEP_SIZE],
        outputs=[d.step_size, d.prev_error, d.step_accepted, d.integration_failed],
    )


@wp.kernel
def _determine_current_target_time(
        # Data in:
        time_in: wp.array(dtype=wp.float64),
        next_time_in: wp.array(dtype=wp.float64),
        step_size_in: wp.array(dtype=float),
        integration_done: wp.array(dtype=bool),
        # Data out:
        time1_out: wp.array(dtype=wp.float64),
        actual_step_size_out: wp.array(dtype=float),
        artificially_limited_out: wp.array(dtype=bool),
        steps_attempted_out: wp.array(dtype=int),
):
    worldid = wp.tid()
    if integration_done[worldid]:
        actual_step_size_out[worldid] = 0.0
        return

    t0 = time_in[worldid]
    t_max = next_time_in[worldid]
    current_step_size = wp.float64(step_size_in[worldid])
    artificially_limited_out[worldid] = False
    steps_attempted_out[worldid] += 1

    # If we lose more than a small fraction of the step size we wanted
    # to take (due to a need to stop at next_time/t_max), make a note so the
    # step size adjuster won't try to grow
    if t_max < t0 + wp.float64(0.95) * current_step_size:
        artificially_limited_out[worldid] = True
        time1_out[worldid] = t_max  # t_max is much smaller than step size
    elif t_max > t0 + wp.float64(1.001) * current_step_size:
        time1_out[worldid] = t0 + current_step_size  # t_max too big
    else:
        time1_out[worldid] = t_max  # roughly fits in a step, try for it

    # h = t1 - t0
    actual_step_size_out[worldid] = float(time1_out[worldid] - t0)
    return


@event_scope
def choose_target_time(m: Model, d: Data):
    launch(
        _determine_current_target_time,
        dim=d.nworld,
        inputs=[d.time, d.next_time, d.step_size, d.integration_done],
        outputs=[d.time1, d.actual_step_size, d.artificially_limited, d.steps_attempted],
    )


@wp.func
def _calc_relative_scaling(abs_v: float, w: float) -> float:
    """
    Choose the current value as its scale when it is large enough,
    otherwise use absolute scale
    """
    return (1.0 / abs_v) if abs_v * w > 1.0 else w


@functools.cache
def _err_scale_kernels(nv: int, nm: int, na: int):
    """ Kernels updating the error scales; tile shapes must be compile-time constants, hence one pair per size """

    @wp.kernel(module="unique")
    def adjust_qvel_scales(
            # Model:
            qvel_weights: wp.array(dtype=float),
            # Data in:
            qvel_in: wp.array2d(dtype=float),
            # Out:
            qvel_scales_out: wp.array2d(dtype=float),
    ):
        worldid = wp.tid()
        qvel_tile = wp.tile_load(qvel_in[worldid], shape=nv)
        qvel_weight_tile = wp.tile_load(qvel_weights, shape=nv)

        qvel_abs_tile = wp.tile_map(wp.abs, qvel_tile)
        qvel_scale_tile = wp.tile_map(_calc_relative_scaling, qvel_abs_tile, qvel_weight_tile)
        wp.tile_store(qvel_scales_out[worldid], qvel_scale_tile)
        return

    @wp.kernel(module="unique")
    def adjust_z_scales(
            # Model:
            z_weights: wp.array(dtype=float),
            # Data in:
            m_state_in: wp.array2d(dtype=float),
            m_act_in: wp.array2d(dtype=float),
            a_act_in: wp.array2d(dtype=float),
            # Out:
            z_scales_out: wp.array2d(dtype=float),
    ):
        worldid = wp.tid()
        if wp.static(nm):
            # muscle state
            m_state_tile = wp.tile_load(m_state_in[worldid], shape=nm)
            m_state_weight_tile = wp.tile_load(z_weights, shape=nm, offset=0)
            m_state_abs_tile = wp.tile_map(wp.abs, m_state_tile)
            m_state_scale_tile = wp.tile_map(_calc_relative_scaling, m_state_abs_tile, m_state_weight_tile)
            wp.tile_store(z_scales_out[worldid], m_state_scale_tile, offset=(0,))
            # muscle activation
            m_act_tile = wp.tile_load(m_act_in[worldid], shape=nm)
            m_act_weight_tile = wp.tile_load(z_weights, shape=nm, offset=nm)
            m_act_abs_tile = wp.tile_map(wp.abs, m_act_tile)
            m_act_scale_tile = wp.tile_map(_calc_relative_scaling, m_act_abs_tile, m_act_weight_tile)
            wp.tile_store(z_scales_out[worldid], m_act_scale_tile, offset=nm)
        if wp.static(na):
            # actuator activation
            a_act_tile = wp.tile_load(a_act_in[worldid], shape=na)
            a_act_weight_tile = wp.tile_load(z_weights, shape=na, offset=nm + nm)
            a_act_abs_tile = wp.tile_map(wp.abs, a_act_tile)
            a_act_scale_tile = wp.tile_map(_calc_relative_scaling, a_act_abs_tile, a_act_weight_tile)
            wp.tile_store(z_scales_out[worldid], a_act_scale_tile, offset=nm + nm)
        return

    return adjust_qvel_scales, adjust_z_scales


@event_scope
def adjust_err_scales(m: Model, d: Data):
    adjust_qvel_scales, adjust_z_scales = _err_scale_kernels(m.nv, m.nmuscle, m.nactuator)
    wp.launch_tiled(
        adjust_qvel_scales,
        dim=d.nworld,
        inputs=[m.opt.qvel_weights, d.qvel],
        outputs=[d.qvel_scales],
        block_dim=m.block_dim.adjust_scales,
    )
    wp.launch_tiled(
        adjust_z_scales,
        dim=d.nworld,
        inputs=[m.opt.z_weights, d.m_state, d.m_act, d.a_act],
        outputs=[d.z_scales],
        block_dim=m.block_dim.adjust_scales,
    )


@wp.kernel
def _check_done_integrating(
        # Data in:
        step_accepted_in: wp.array(dtype=bool),
        failed: wp.array(dtype=bool),
        time1_in: wp.array(dtype=wp.float64),
        next_time_in: wp.array(dtype=wp.float64),
        # Data out:
        time_out: wp.array(dtype=wp.float64),
        integration_done: wp.array(dtype=bool),
        nintegrating_out: wp.array(dtype=int),
):
    worldid = wp.tid()
    if integration_done[worldid]:
        return
    if step_accepted_in[worldid]:
        time_out[worldid] = time1_in[worldid]
    if failed[worldid] or (step_accepted_in[worldid] and time1_in[worldid] >= next_time_in[worldid]):
        integration_done[worldid] = True
        wp.atomic_add(nintegrating_out, 0, -1)


@event_scope
def check_done_integrating(m: Model, d: Data):
    launch(
        _check_done_integrating,
        dim=d.nworld,
        inputs=[d.step_accepted, d.integration_failed, d.time1, d.next_time],
        outputs=[d.time, d.integration_done, d.nintegrating],
    )


@functools.cache
def _error_kernels(nq: int, nv: int, nm: int, na: int, nz: int, use_inf_norm: bool):
    """ Kernels computing the state error; tile shapes must be compile-time constants, hence one set per size """

    @wp.kernel(module="unique")
    def compute_diffs(
            # Data in:
            qpos_in: wp.array2d(dtype=float),
            qvel_in: wp.array2d(dtype=float),
            m_state_in: wp.array2d(dtype=float),
            m_act_in: wp.array2d(dtype=float),
            a_act_in: wp.array2d(dtype=float),

            qpos_store_in: wp.array2d(dtype=float),
            qvel_store_in: wp.array2d(dtype=float),
            m_state_store_in: wp.array2d(dtype=float),
            m_act_store_in: wp.array2d(dtype=float),
            a_act_store_in: wp.array2d(dtype=float),
            # In:
            scale: float,
            # Out:
            qpos_diff_out: wp.array2d(dtype=float),
            qvel_diff_out: wp.array2d(dtype=float),
            z_diff_out: wp.array2d(dtype=float),
    ):
        worldid = wp.tid()

        # q_curr - q_stored
        qpos_tile = wp.tile_load(qpos_in[worldid], nq)
        qpos_s_tile = wp.tile_load(qpos_store_in[worldid], nq)
        q_diff_tile = scale * wp.tile_map(wp.sub, qpos_tile, qpos_s_tile)
        wp.tile_store(qpos_diff_out[worldid], q_diff_tile)

        # qvel_curr - qvel_stored
        qvel_tile = wp.tile_load(qvel_in[worldid], nv)
        qvel_s_tile = wp.tile_load(qvel_store_in[worldid], nv)
        qvel_diff_tile = scale * wp.tile_map(wp.sub, qvel_tile, qvel_s_tile)
        wp.tile_store(qvel_diff_out[worldid], qvel_diff_tile)
        if wp.static(nm):
            # m_state_curr - m_state_stored
            m_state_tile = wp.tile_load(m_state_in[worldid], nm)
            m_state_s_tile = wp.tile_load(m_state_store_in[worldid], nm)
            m_state_diff_tile = scale * wp.tile_map(wp.sub, m_state_tile, m_state_s_tile)
            wp.tile_store(z_diff_out[worldid], m_state_diff_tile, offset=(0,))
            # m_act_curr - m_act_stored
            m_act_tile = wp.tile_load(m_act_in[worldid], nm)
            m_act_s_tile = wp.tile_load(m_act_store_in[worldid], nm)
            m_act_diff_tile = scale * wp.tile_map(wp.sub, m_act_tile, m_act_s_tile)
            wp.tile_store(z_diff_out[worldid], m_act_diff_tile, offset=(nm,))
        if wp.static(na):
            # a_act_curr - a_act_stored
            a_act_tile = wp.tile_load(a_act_in[worldid], na)
            a_act_s_tile = wp.tile_load(a_act_store_in[worldid], na)
            a_act_diff_tile = scale * wp.tile_map(wp.sub, a_act_tile, a_act_s_tile)
            wp.tile_store(z_diff_out[worldid], a_act_diff_tile, offset=(nm + nm,))
        return

    @wp.kernel(module="unique")
    def compute_qpos_error(
            # Data in:
            qpos_diff_in: wp.array2d(dtype=float),
            # Out:
            qpos_error_out: wp.array(dtype=float),
    ):
        worldid = wp.tid()
        qpos_diff_tile = wp.tile_load(qpos_diff_in[worldid], nq)
        if wp.static(use_inf_norm):
            qpos_scaled_diff_abs = wp.tile_map(_error_magnitude, qpos_diff_tile)
            q_err = wp.tile_max(qpos_scaled_diff_abs)[0]
        else:
            qpos_scaled_diff_sq = wp.tile_map(math.sqr, qpos_diff_tile)
            q_err = wp.sqrt(wp.tile_sum(qpos_scaled_diff_sq)[0] / float(nq))
        qpos_error_out[worldid] = q_err
        return

    @wp.kernel(module="unique")
    def compute_qvel_error(
            # Data in:
            qvel_diff_in: wp.array2d(dtype=float),
            qvel_scales_in: wp.array2d(dtype=float),
            # Out:
            qvel_error_out: wp.array(dtype=float),
    ):
        worldid = wp.tid()
        # Multiply qvel_diff by scales
        qvel_diff_tile = wp.tile_load(qvel_diff_in[worldid], nv)
        qvel_scales_tile = wp.tile_load(qvel_scales_in[worldid], nv)
        qvel_scaled_diff_tile = wp.tile_map(wp.mul, qvel_diff_tile, qvel_scales_tile)
        # inf-norm or L2 norm error
        if wp.static(use_inf_norm):
            qvel_scaled_diff_abs = wp.tile_map(_error_magnitude, qvel_scaled_diff_tile)
            qv_err = wp.tile_max(qvel_scaled_diff_abs)[0]
        else:
            qvel_scaled_diff_sq = wp.tile_map(math.sqr, qvel_scaled_diff_tile)
            qv_err = wp.sqrt(wp.tile_sum(qvel_scaled_diff_sq)[0] / float(nv))
        qvel_error_out[worldid] = qv_err
        return

    @wp.kernel(module="unique")
    def compute_z_error(
            # Data in:
            z_diff_in: wp.array2d(dtype=float),
            z_scales_in: wp.array2d(dtype=float),
            # Out:
            z_error_out: wp.array(dtype=float),
    ):
        worldid = wp.tid()
        if wp.static(nz):
            # Multiply z_diff by scales
            z_diff_tile = wp.tile_load(z_diff_in[worldid], nz)
            z_scales_tile = wp.tile_load(z_scales_in[worldid], nz)
            z_scaled_diff_tile = wp.tile_map(wp.mul, z_diff_tile, z_scales_tile)
            # Error
            if wp.static(use_inf_norm):
                z_diff_abs = wp.tile_map(_error_magnitude, z_scaled_diff_tile)
                z_err = wp.tile_max(z_diff_abs)[0]
            else:
                z_diff_sq = wp.tile_map(math.sqr, z_scaled_diff_tile)
                z_err = wp.sqrt(wp.tile_sum(z_diff_sq)[0] / float(nz))
            z_error_out[worldid] = z_err
        return

    return compute_diffs, compute_qpos_error, compute_qvel_error, compute_z_error


@wp.kernel
def _aggregate_errors(
        # Data in:
        integration_done: wp.array(dtype=bool),
        qpos_error_in: wp.array(dtype=float),
        qvel_error_in: wp.array(dtype=float),
        z_error_in: wp.array(dtype=float),
        # Out:
        error_out: wp.array(dtype=float),
):
    worldid = wp.tid()
    if integration_done[worldid]:
        error_out[worldid] = 0.0
        return
    error = qpos_error_in[worldid]
    error = math.max_err(error, qvel_error_in[worldid])
    error = math.max_err(error, z_error_in[worldid])
    error_out[worldid] = error
    return


@event_scope
def compute_error(m: Model, d: Data, idx: int, scale: float = 1.0):
    """ Computes error of current state against integrator_scratch[idx]. Stores error in d.error. """
    scratch = d.integrator_scratch[idx]
    compute_diffs, compute_qpos_error, compute_qvel_error, compute_z_error = _error_kernels(
        m.nq, m.nv, m.nmuscle, m.nactuator, m.nz, m.opt.use_inf_norm)
    wp.launch_tiled(
        compute_diffs,
        dim=d.nworld,
        inputs=[
            d.qpos, d.qvel, d.m_state, d.m_act, d.a_act,
            scratch.qpos, scratch.qvel, scratch.m_state, scratch.m_act, scratch.a_act,
            scale,
        ],
        outputs=[d.qpos_diff, d.qvel_diff, d.z_diff, ],
        block_dim=m.block_dim.error_step,
    )

    # qpos error needs to be scaled by the qvel weights
    mobilizers.scale_dq(m, d, d.qpos_diff, d.qpos_diff_scaled)
    wp.launch_tiled(
        compute_qpos_error,
        dim=d.nworld,
        inputs=[d.qpos_diff_scaled],
        outputs=[d.qpos_err],
        block_dim=m.block_dim.error_step,
    )
    wp.launch_tiled(
        compute_qvel_error,
        dim=d.nworld,
        inputs=[d.qvel_diff, d.qvel_scales],
        outputs=[d.qvel_err],
        block_dim=m.block_dim.error_step,
    )
    wp.launch_tiled(
        compute_z_error,
        dim=d.nworld,
        inputs=[d.z_diff, d.z_scales],
        outputs=[d.z_err],
        block_dim=m.block_dim.error_step,
    )
    launch(
        _aggregate_errors,
        dim=d.nworld,
        inputs=[d.integration_done, d.qpos_err, d.qvel_err, d.z_err],
        outputs=[d.error],
    )
    return


@wp.kernel
def _adjust_step_size(
        # Data in:
        integration_done_in: wp.array(dtype=bool),
        step_size_in: wp.array(dtype=float),
        error_in: wp.array(dtype=float),
        artificially_limited_in: wp.array(dtype=bool),
        actual_h: wp.array(dtype=float),
        target: wp.array(dtype=wp.float64),
        endpoint: wp.array(dtype=wp.float64),
        initial: wp.array(dtype=wp.float64),
        attempts: wp.array(dtype=int),
        # In:
        safety: float,
        min_shrink: float,
        max_grow: float,
        min_step_size: float,
        max_step_size: float,
        hysteresis_low: float,
        hysteresis_high: float,
        accuracy: float,
        err_order: float,
        pi_controller: bool,
        pi_alpha: float,
        pi_beta: float,
        # Data out:
        step_size_out: wp.array(dtype=float),
        step_accepted_out: wp.array(dtype=bool),
        failed: wp.array(dtype=bool),
        prev_error_out: wp.array(dtype=float),
):
    worldid = wp.tid()
    if integration_done_in[worldid]:
        return

    # Start with the actual step size taken
    curr_step_size = step_size_in[worldid]
    error = error_in[worldid]
    if wp.isinf(error) or wp.isnan(error):
        new_step_size = curr_step_size * min_shrink
    elif wp.abs(error) < BOLT_MINVAL:
        new_step_size = curr_step_size * max_grow
    elif pi_controller:
        # PI controller (Gustafsson; Hairer & Wanner II, IV.2): h * (tol/err)^alpha * (err_prev/tol)^beta.
        # The previous error only enters on accepted steps
        prev_error = prev_error_out[worldid]
        prev_rejected = not step_accepted_out[worldid]

        new_step_size = safety * curr_step_size * wp.pow(accuracy / error, pi_alpha / err_order)
        if error <= accuracy and prev_error > 0.0:
            new_step_size *= wp.pow(prev_error / accuracy, pi_beta / err_order)
        # Don't grow right after a rejection
        if prev_rejected:
            new_step_size = wp.min(new_step_size, curr_step_size)
    else:
        new_step_size = (safety * curr_step_size * wp.pow(accuracy / error, 1.0 / err_order))
    # If the new step is bigger than the old, don't make the change if the
    #  old one was artificially limited or if the change
    #  would be very small
    if new_step_size > curr_step_size:
        if artificially_limited_in[worldid] or new_step_size < hysteresis_high * curr_step_size:
            new_step_size = curr_step_size

    # If we're supposed to shrink the step size but the one we have actually
    # achieved the desired accuracy last time, we won't change the step now.
    # Otherwise, if we are going to shrink the step
    if new_step_size < curr_step_size:
        if error <= accuracy:
            new_step_size = curr_step_size
        else:
            new_step_size = wp.min(new_step_size, hysteresis_low * curr_step_size)

    # Keep the size change within the allowable bounds
    new_step_size = wp.min(new_step_size, max_grow * curr_step_size)
    new_step_size = wp.max(new_step_size, min_shrink * curr_step_size)
    new_step_size = wp.clamp(new_step_size, min_step_size, max_step_size)
    step_size_out[worldid] = new_step_size
    # Never treat a clamped proposal as evidence that the error is acceptable.
    h = actual_h[worldid]
    valid = wp.isfinite(h) and wp.isfinite(target[worldid]) and (h > 0.0 or (h == 0.0 and target[worldid] == initial[worldid]))
    accepted = valid and wp.isfinite(error) and error <= accuracy
    exhausted = attempts[worldid] >= 100000 and (not accepted or endpoint[worldid] < target[worldid])
    failed[worldid] = not valid or exhausted or (not accepted and new_step_size >= curr_step_size)
    accepted = accepted and not failed[worldid]
    step_accepted_out[worldid] = accepted
    # Store error
    if accepted:
        prev_error_out[worldid] = wp.max(error, 1.0e-4 * accuracy)
    return


@event_scope
def adjust_step_size(m: Model, d: Data, err_order: float):
    launch(
        _adjust_step_size,
        dim=d.nworld,
        inputs=[
            d.integration_done,
            d.step_size,
            d.error,
            d.artificially_limited,
            d.actual_step_size, d.next_time, d.time1, d.integrator_scratch[0].time, d.steps_attempted,
            m.opt.safety,
            m.opt.min_shrink,
            m.opt.max_grow,
            m.opt.min_step_size,
            m.opt.max_step_size,
            m.opt.hysteresis_low,
            m.opt.hysteresis_high,
            m.opt.accuracy,
            err_order,
            m.opt.step_estimator == StepEstimator.PI_CONTROL,
            m.opt.pi_alpha,
            m.opt.pi_beta,
        ],
        outputs=[d.step_size, d.step_accepted, d.integration_failed, d.prev_error],
    )


# --- Saving/restoring the state and its derivative in the integrator scratch space ---
@event_scope
def save_state(m: Model, d: Data, idx: int):
    """ Copies the state into integrator_scratch[idx] """
    dest = d.integrator_scratch[idx]
    wp.copy(dest.time, d.time)
    wp.copy(dest.qpos, d.qpos)
    wp.copy(dest.qvel, d.qvel)
    if m.nmuscle:
        wp.copy(dest.m_act, d.m_act)
        wp.copy(dest.m_state, d.m_state)
    if m.nactuator:
        wp.copy(dest.a_act, d.a_act)
    if m.nstlcontact:
        wp.copy(dest.stl_contact_state, d.stl_contact_state)
    if m.nwrap:
        wp.copy(dest.wrap_geodesic, d.wrap_geodesic)


@event_scope
def save_state_dot(m: Model, d: Data, idx: int):
    """ Copies the state derivative into integrator_dot_scratch[idx] """
    dest = d.integrator_dot_scratch[idx]
    for name in derivative_fields(m):
        wp.copy(getattr(dest, name), getattr(d, name))


@functools.cache
def _restore_state_kernel(nq: int, nv: int, nm: int, na: int, nstl: int):
    """ Restores the state for worlds whose step was rejected (tile shapes must be compile-time constants) """

    @wp.kernel(module="unique")
    def restore_state_conditional(
            # Data in
            done_integrating_in: wp.array(dtype=bool),
            step_accepted_in: wp.array(dtype=bool),
            time_in: wp.array(dtype=wp.float64),
            qpos_in: wp.array2d(dtype=float),
            qvel_in: wp.array2d(dtype=float),
            m_state_in: wp.array2d(dtype=float),
            m_act_in: wp.array2d(dtype=float),
            a_act_in: wp.array2d(dtype=float),
            stl_contact_state_in: wp.array2d(dtype=wp.vec3),
            # Data out:
            time_out: wp.array(dtype=wp.float64),
            qpos_out: wp.array2d(dtype=float),
            qvel_out: wp.array2d(dtype=float),
            m_state_out: wp.array2d(dtype=float),
            m_act_out: wp.array2d(dtype=float),
            a_act_out: wp.array2d(dtype=float),
            stl_contact_state_out: wp.array2d(dtype=wp.vec3),
    ):
        worldid = wp.tid()
        if step_accepted_in[worldid] or done_integrating_in[worldid]:
            return
        time_out[worldid] = time_in[worldid]

        wp.tile_store(qpos_out[worldid], wp.tile_load(qpos_in[worldid], shape=(nq,)))
        wp.tile_store(qvel_out[worldid], wp.tile_load(qvel_in[worldid], shape=(nv,)))
        if wp.static(nm):
            wp.tile_store(m_state_out[worldid], wp.tile_load(m_state_in[worldid], shape=(nm,)))
            wp.tile_store(m_act_out[worldid], wp.tile_load(m_act_in[worldid], shape=(nm,)))
        if wp.static(na):
            wp.tile_store(a_act_out[worldid], wp.tile_load(a_act_in[worldid], shape=(na,)))
        if wp.static(nstl):
            wp.tile_store(stl_contact_state_out[worldid], wp.tile_load(stl_contact_state_in[worldid], shape=(nstl,)))

    return restore_state_conditional


@wp.kernel
def _restore_wrap_geodesic_kernel(
        # Data in:
        done_integrating_in: wp.array(dtype=bool),
        step_accepted_in: wp.array(dtype=bool),
        wrap_geodesic_in: wp.array2d(dtype=WrapGeodesic),
        # Data out:
        wrap_geodesic_out: wp.array2d(dtype=WrapGeodesic),
):
    """ Restores the wrapping solver's warm start for worlds whose step was rejected """
    worldid, wrapid = wp.tid()
    if step_accepted_in[worldid] or done_integrating_in[worldid]:
        return
    wrap_geodesic_out[worldid, wrapid] = wrap_geodesic_in[worldid, wrapid]


@event_scope
def restore_state(m: Model, d: Data, idx: int, only_on_reject: bool):
    """ Restores the state from integrator_scratch[idx], for every world or only those whose step was rejected """
    src = d.integrator_scratch[idx]
    if only_on_reject:
        wp.launch_tiled(
            _restore_state_kernel(m.nq, m.nv, m.nmuscle, m.nactuator, m.nstlcontact),
            dim=d.nworld,
            inputs=[d.integration_done, d.step_accepted,
                    src.time, src.qpos, src.qvel, src.m_state, src.m_act, src.a_act, src.stl_contact_state],
            outputs=[d.time, d.qpos, d.qvel, d.m_state, d.m_act, d.a_act, d.stl_contact_state],
            block_dim=m.block_dim.restore_state,
        )
        # The geodesics are the warm start of the next evaluation: one solved at a rejected state would carry over
        if m.nwrap:
            launch(_restore_wrap_geodesic_kernel, dim=(d.nworld, m.nwrap),
                   inputs=[d.integration_done, d.step_accepted, src.wrap_geodesic], outputs=[d.wrap_geodesic])
    else:  # everyone gets restored!
        wp.copy(d.time, src.time)
        wp.copy(d.qpos, src.qpos)
        wp.copy(d.qvel, src.qvel)
        if m.nmuscle:
            wp.copy(d.m_act, src.m_act)
            wp.copy(d.m_state, src.m_state)
        if m.nactuator:
            wp.copy(d.a_act, src.a_act)
        if m.nstlcontact:
            wp.copy(d.stl_contact_state, src.stl_contact_state)
        if m.nwrap:
            wp.copy(d.wrap_geodesic, src.wrap_geodesic)


def derivative_fields(m: Model):
    fields = ["qdot", "qacc"]
    if m.nmuscle:
        fields.extend(("m_act_dot", "m_state_dot"))
    if m.nactuator:
        fields.append("a_act_dot")
    return fields


@wp.kernel
def _add_scaled(done: wp.array(dtype=bool), src: wp.array2d(dtype=float), factor: float, dest: wp.array2d(dtype=float)):
    w, i = wp.tid()
    if done[w]:
        return
    dest[w, i] += factor * src[w, i]


def add_derivatives(m, d, src, dest, factor):
    """Accumulate stage derivatives, including N(q_stage) u_stage in coordinate space."""
    for name in derivative_fields(m):
        x = getattr(src, name)
        launch(_add_scaled, dim=x.shape, inputs=[d.integration_done, x, factor], outputs=[getattr(dest, name)])


def add_to_state_dot(m: Model, d: Data, scale: float, idx: int):
    add_derivatives(m, d, d.integrator_dot_scratch[idx], d, scale)


@wp.kernel
def _resume_worlds(failed: wp.array(dtype=bool), done: wp.array(dtype=bool), count: wp.array(dtype=int)):
    w = wp.tid()
    done[w] = failed[w]
    if failed[w]:
        wp.atomic_add(count, 0, -1)


def begin_step(d: Data, continuing: bool):
    """Failed worlds stay at their last valid state for the rest of a rollout."""
    d.steps_attempted.zero_()
    d.nintegrating.fill_(d.nworld)
    if continuing:
        launch(_resume_worlds, dim=d.nworld, inputs=[d.integration_failed],
               outputs=[d.integration_done, d.nintegrating])
    else:
        d.integration_done.zero_()
        d.integration_failed.zero_()


@event_scope
def integrate_adaptive(m: Model, d: Data, attempt_step, continuing: bool = False):
    """ Steps from d.time to d.next_time """
    begin_step(d, continuing)
    wp.capture_while(
        d.nintegrating,
        while_body=attempt_step,
        m=m,
        d=d,
    )

    d.integration_done.zero_()
    collision_driver.collision(m, d)  # a bit annoying, need to run collision detection again since it's a shared array
