"""Local reverse kernels for the kinematics portion of the ABA pullback."""

from functools import cache

import warp as wp

from bolt.consts import BOLT_SIG_REAL
from bolt.types import KinematicsScratch

from ..warp_util import launch
from . import custom_joints as cj
from . import position as pos
from . import velocity as vel


@wp.kernel(enable_backward=False)
def _poly_vjp(
        fn_adr: wp.array(dtype=int),
        q_adr: wp.array(dtype=int),
        coeff: wp.array(dtype=float),
        coeff_adr: wp.array(dtype=int),
        coeff_num: wp.array(dtype=int),
        done: wp.array(dtype=bool),
        qpos: wp.array2d(dtype=float),
        values: wp.array2d(dtype=wp.vec3),
        bar: wp.array2d(dtype=wp.vec3),
        qbar: wp.array2d(dtype=float),
):
    # Warp requires mutable scalars for the dynamic loops below.
    # Horner's dynamic loop carries state across iterations. Differentiate
    # explicitly up to f''' since the joint bias acceleration uses f''.
    w, i = wp.tid()
    if done[w]:
        return
    q = qpos[w, q_adr[i]]
    f, df, d2, d3 = float(0.0), float(0.0), float(0.0), float(0.0)  # noqa: UP018
    for j in range(coeff_num[i]):
        d3 = d3 * q + d2
        d2 = d2 * q + df
        df = df * q + f
        f = f * q + coeff[coeff_adr[i] + j]
    k = fn_adr[i]
    v = values[w, k]
    wp.atomic_add(qbar, w, q_adr[i], wp.dot(bar[w, k], wp.vec3(v[1], v[2], 6.0 * d3)))


@wp.kernel(enable_backward=False)
def _spline_vjp(
        fn_adr: wp.array(dtype=int),
        q_adr: wp.array(dtype=int),
        points: wp.array(dtype=wp.vec3),
        adr: wp.array(dtype=int),
        count: wp.array(dtype=int),
        done: wp.array(dtype=bool),
        qpos: wp.array2d(dtype=float),
        values: wp.array2d(dtype=wp.vec3),
        bar: wp.array2d(dtype=wp.vec3),
        qbar: wp.array2d(dtype=float),
):
    # Match _eval_spline_fn at knots and in both linear extrapolation regions.
    w, i = wp.tid()
    if done[w]:
        return
    q = qpos[w, q_adr[i]]
    lo = adr[i]
    hi = lo + count[i] - 1
    d3 = 0.0
    if points[lo][0] < q and q < points[hi][0]:  # noqa: PLR1716
        while hi - lo > 1:
            mid = lo + (hi - lo) // 2
            if points[mid][0] <= q:
                lo = mid
            else:
                hi = mid
        h = points[hi][0] - points[lo][0]
        if h > BOLT_SIG_REAL:
            d3 = (points[hi][2] - points[lo][2]) / h
    k = fn_adr[i]
    v = values[w, k]
    wp.atomic_add(qbar, w, q_adr[i], wp.dot(bar[w, k], wp.vec3(v[1], v[2], d3)))


@cache
def _local_kernel(kernel):
    # A separate module leaves forward-only compilation unchanged.
    return wp.kernel(kernel.func, module=__name__, enable_backward=True)


def allocate_kinematics_scratch(m, d, *, velocity_only=False, adj=None):
    """Native CUDA keeps intermediates on chip. Only Warp needs the per-stage arrays."""
    outputs = {name: getattr(adj, name) if adj is not None else wp.empty_like(getattr(d, name))
               for name in ("qpos", "qvel")}
    scratch = KinematicsScratch(m, d, {"integration_done": d.integration_done}, outputs, [], velocity_only)
    if m.opt.fused:
        from ..cuda import kinematics_adjoint
        kinematics_adjoint.prepare(scratch)
    else:
        _bind_warp(scratch)
    return scratch


def _bind_warp(scratch):
    """Bind local reverse launches once, including after switching backends."""
    m, d = scratch.model, scratch.data
    aliases = {}

    def stage(kernel, model, inputs, outputs, count=m.nbody, tree=False):
        if not count:
            return
        reads, writes = inputs.split(), outputs.split()
        for name in reads + writes:
            if name not in aliases:
                a = getattr(d, name)
                # Warp views (e.g. qpos[w]) route gradients through the
                # source array's grad pointer. Bind it on a private alias.
                scratch.primals[name] = a
                if name not in scratch.buffers:
                    scratch.buffers[name] = wp.empty_like(a)
                aliases[name] = wp.array(ptr=a.ptr, dtype=a.dtype, shape=a.shape, strides=a.strides,
                                         device=a.device, grad=scratch.buffers[name]) if a.size else a
        args = [getattr(m, name) for name in model.split()] + [d.integration_done]
        grads = [None] * len(args) + [scratch.buffers[name] for name in reads]
        args.extend(aliases[name] for name in reads)
        if tree:
            args.append(m.nbody)
            grads.append(0)
        dim = d.nworld if tree else (d.nworld, count)
        scratch.stages.append({
            "kernel": _local_kernel(kernel), "dim": dim, "inputs": args,
            "outputs": [aliases[name] for name in writes], "adjoint": True,
            "adj_inputs": grads, "adj_outputs": [scratch.buffers[name] for name in writes],
        })

    joint = 'mob_type mob_dofadr mob_extra_info mob_dofnum mob_to_cst_id cst_txfm_dof cst_txfm_axes'
    ground = 'body_parentid mob_X_PF mob_X_MB mob_dofnum mob_dofadr'
    stage(cj._eval_lin_fn, 'linear_fn_adr linear_fn_qpos_adr linear_fn_mb',
          'qpos', 'cst_fn_output', m.nlinearfn)
    stage(cj._fetch_fn_into_cst, 'cst_to_mob_id', 'cst_fn_output', 'mob_scratch', m.njnts_cst)
    stage(pos._calc_mobilizer_X_FM, 'mob_type mob_qposadr mob_extra_info mob_to_cst_id cst_txfm_axes',
          'qpos', 'mob_X_FM mob_scratch')
    stage(pos._body_transforms, 'body_parentid mob_type mob_X_PF mob_X_MB',
          'mob_X_FM', 'mob_X_PB mob_X_GB', tree=True)
    stage(pos._across_joint_velocity_jacobian, joint, 'mob_scratch', 'mob_H_FM')
    stage(pos._parent_to_child_joint_velocity_jacobian_in_ground, ground,
          'mob_X_GB mob_X_FM mob_H_FM', 'mob_H')
    stage(pos._joint_independent_kinematics, 'body_parentid body_mass_center body_mass body_unit_inertia_OB_B',
          'mob_X_GB mob_X_PB', 'mob_phi body_COM_G body_Mk_G')
    stage(vel._compute_body_velocities, 'mob_dofnum mob_dofadr',
          'qvel mob_H_FM mob_H', 'body_V_FM body_V_PB_G')
    stage(vel._compute_body_velocities_in_ground, 'body_parentid', 'mob_phi body_V_PB_G',
          'body_V_GB', tree=True)
    # A polynomial coupler can be the only user of custom functions.
    if (m.npolyfn or m.nsplinefn) and 'cst_fn_output' not in scratch.buffers:
        scratch.buffers['cst_fn_output'] = wp.empty_like(d.cst_fn_output)
    if scratch.velocity_only:
        return
    stage(vel._across_joint_velocity_jacobian_dot, joint,
          'qvel mob_scratch body_V_FM mob_H_FM', 'mob_HDot_FM')
    stage(vel._parent_to_child_joint_velocity_jacobian_in_ground_dot, ground,
          'mob_X_GB mob_X_FM mob_H_FM mob_H mob_HDot_FM body_V_GB body_V_FM', 'mob_HDot')
    stage(vel._compute_parent_to_child_accelerations, 'mob_dofnum mob_dofadr',
          'qvel mob_HDot', 'body_VD_PB_G')
    stage(vel._gyroscopic_forces, 'body_mass', 'body_V_GB body_Mk_G', 'body_gyro_force')
    stage(vel._coriolis_acceleration, 'body_parentid', 'mob_phi body_V_GB body_VD_PB_G',
          'mob_coriolis_acc body_total_coriolis_acc', tree=True)


def backward_kinematics(m, d, adj, scratch, *, motion=None):
    """Overwrite adj.qpos, adding to the direct coupler contribution in adj.qvel."""
    names = ('mob_H', 'mob_phi', 'body_Mk_G', 'body_gyro_force', 'mob_coriolis_acc', 'cst_fn_output', 'qvel')
    seeds = {name: getattr(adj, name) for name in names}
    if motion is not None:
        seeds["mob_X_GB"], seeds["body_V_GB"] = motion
    bars = kinematics_vjp(scratch, seeds)
    for name in ("qpos", "qvel"):
        if getattr(adj, name) is not bars[name]:
            wp.copy(getattr(adj, name), bars[name])


def kinematics_vjp(scratch, seeds):
    """Pull back named output seeds into reusable qpos and qvel buffers."""
    m, d = scratch.model, scratch.data
    if any(getattr(d, name) is not array for name, array in scratch.primals.items()):
        raise ValueError("KinematicsScratch requires the original Data arrays")
    bars = scratch.buffers
    if m.opt.fused:
        from ..cuda import kinematics_adjoint
        if kinematics_adjoint.supports(scratch, seeds):
            kinematics_adjoint.launch(scratch, seeds)
            return bars
    if not scratch.stages:
        _bind_warp(scratch)
    for name, buf in scratch.buffers.items():
        if name in seeds:
            if buf is not seeds[name]:
                wp.copy(buf, seeds[name])
        else:
            buf.zero_()
    for stage in reversed(scratch.stages):
        launch(**stage)
    if m.npolyfn:
        launch(_poly_vjp, (d.nworld, m.npolyfn),
               inputs=[m.poly_fn_adr, m.poly_fn_qpos_adr, m.poly_fn_coeff, m.poly_fn_coeff_adr, m.poly_fn_coeff_num,
                       d.integration_done, d.qpos, d.cst_fn_output, bars['cst_fn_output']], outputs=[bars['qpos']])
    if m.nsplinefn:
        launch(_spline_vjp, (d.nworld, m.nsplinefn),
               inputs=[m.spline_fn_adr, m.spline_fn_qpos_adr, m.spline_fn_xy_y2s, m.spline_fn_xys_adr,
                       m.spline_fn_xys_num, d.integration_done, d.qpos, d.cst_fn_output, bars['cst_fn_output']],
               outputs=[bars['qpos']])
    return bars
