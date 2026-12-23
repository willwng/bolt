"""Analytical pullback of a realized acceleration solve. See docs/aba_vjp.md."""

from copy import copy

import warp as wp

from bolt.types import Adjoint, ArticulatedInertia, Data, Model, SpatialInertia

from .. import math
from ..warp_util import event_scope, launch
from . import acceleration, constraints

wp.set_module_options({"enable_backward": False})


# Only array outputs are reset. Keep the incoming seed and workspace intact.
_OUTPUTS = tuple(name for name, field in Adjoint.__annotations__.items()
                 if isinstance(field, wp.array) and name != "qacc")


def _mass_solve(m: Model, d: Data, seed: wp.array, adj: Adjoint):
    """Apply the forward factors with no bias, preserving the primal solve's scratch arrays."""
    work = copy(d)
    work.body_eps, work.body_zPlus = adj.scratch.W, adj.scratch.T
    zero = adj.scratch.zero_body
    acceleration.solve_udot(m, work, seed, zero, zero, zero, adj.ufrc_total, adj.body_F)
    if m.ncoupler:
        # Project both lambda and B with the primal Y and A columns. Zero speeds give a zero constraint bias.
        launch(
            constraints._coupler_solve,
            dim=d.nworld,
            inputs=[m.coupler_fnadr, m.coupler_scale, m.coupler_indep_dofadr, m.coupler_dep_dofadr,
                    d.integration_done, adj.scratch.zero_u, d.cst_fn_output, d.coupler_Y, d.coupler_A,
                    m.ncoupler, m.nv, m.nbody],
            outputs=[adj.scratch.coupler_GY, adj.eta, adj.ufrc_total, adj.body_F],
        )


@wp.kernel
def _coupler_vjp(
        fnadr: wp.array(dtype=int),
        scale: wp.array(dtype=float),
        indep: wp.array(dtype=int),
        done: wp.array(dtype=bool),
        u: wp.array2d(dtype=float),
        a: wp.array2d(dtype=float),
        fn: wp.array2d(dtype=wp.vec3),
        mu: wp.array2d(dtype=float),
        lam: wp.array2d(dtype=float),
        eta: wp.array2d(dtype=float),
        ncoupler: int,
        bar_fn: wp.array2d(dtype=wp.vec3),
        bar_u: wp.array2d(dtype=float),
):
    w = wp.tid()
    if done[w]:
        return
    # Independent coordinates can be shared, so accumulate all rows in one thread.
    for k in range(ncoupler):
        i = indep[k]
        f = fnadr[k]
        speed = u[w, i]
        bar_C = -mu[w, k] * lam[w, i] - eta[w, k] * a[w, i]
        bar_b = eta[w, k]
        bar_fn[w, f] = bar_fn[w, f] + scale[k] * wp.vec3(0.0, -bar_C, speed * speed * bar_b)
        bar_u[w, i] = bar_u[w, i] + 2.0 * scale[k] * fn[w, f][2] * speed * bar_b


@wp.kernel
def _inward(
        level: wp.array(dtype=int),
        children: wp.array(dtype=int),
        children_adr: wp.array(dtype=int),
        children_num: wp.array(dtype=int),
        done: wp.array(dtype=bool),
        phi: wp.array2d(dtype=wp.vec3),
        Mk: wp.array2d(dtype=SpatialInertia),
        contact: wp.array2d(dtype=wp.spatial_matrix),
        gyro: wp.array2d(dtype=wp.spatial_vector),
        force: wp.array2d(dtype=wp.spatial_vector),
        A: wp.array2d(dtype=wp.spatial_vector),
        B: wp.array2d(dtype=wp.spatial_vector),
        step: wp.array(dtype=float),
        step_scale: float,
        implicit_friction: bool,
        W: wp.array2d(dtype=wp.spatial_vector),
        T: wp.array2d(dtype=wp.spatial_vector),
):
    w, node = wp.tid()
    if done[w]:
        return
    i = level[node]
    h = step[w] * step_scale
    Ai, Bi = A[w, i], B[w, i]
    mk = Mk[w, i]
    inertia = math.spatial_inertia_to_articulated_inertia(mk)
    if implicit_friction:
        J, F, _, M = math.extract_33_blocks(h * contact[w, i])
        inertia = math.articulated_inertia_add(inertia, ArticulatedInertia(M, J, F))

    # Both wrench recurrences use the same child shifts. Inertia is symmetric.
    Wi = math.articulated_inertia_mul(inertia, Ai) + gyro[w, i] - force[w, i]
    Ti = math.articulated_inertia_mul(inertia, Bi)
    for k in range(children_num[i]):
        j = children[children_adr[i] + k]
        Wi += math.multiply_phi(phi[w, j], W[w, j])
        Ti += math.multiply_phi(phi[w, j], T[w, j])
    W[w, i] = Wi
    T[w, i] = Ti


@wp.kernel
def _local(
        parent: wp.array(dtype=int),
        dofadr: wp.array(dtype=int),
        dofnum: wp.array(dtype=int),
        done: wp.array(dtype=bool),
        Mk: wp.array2d(dtype=SpatialInertia),
        A: wp.array2d(dtype=wp.spatial_vector),
        a: wp.array2d(dtype=float),
        B: wp.array2d(dtype=wp.spatial_vector),
        lam: wp.array2d(dtype=float),
        step: wp.array(dtype=float),
        step_scale: float,
        implicit_damping: bool,
        implicit_friction: bool,
        W: wp.array2d(dtype=wp.spatial_vector),
        T: wp.array2d(dtype=wp.spatial_vector),
        bar_gyro: wp.array2d(dtype=wp.spatial_vector),
        bar_coriolis: wp.array2d(dtype=wp.spatial_vector),
        bar_phi: wp.array2d(dtype=wp.vec3),
        bar_H: wp.array2d(dtype=wp.spatial_vector),
        bar_armature: wp.array2d(dtype=float),
        bar_damping: wp.array2d(dtype=float),
        bar_I: wp.array2d(dtype=wp.spatial_matrix),
        bar_Mk: wp.array2d(dtype=SpatialInertia),
        bar_contact: wp.array2d(dtype=wp.spatial_matrix),
):
    w, node = wp.tid()
    if done[w]:
        return
    i = node + 1
    p = parent[i]
    h = step[w] * step_scale
    Wi, Ti = W[w, i], T[w, i]
    Ai, Bi = A[w, i], B[w, i]
    mk = Mk[w, i]
    bar_gyro[w, i] = -Bi
    bar_coriolis[w, i] = -Ti
    bar_phi[w, i] = (wp.cross(wp.spatial_top(B[w, p]), wp.spatial_bottom(Wi))
                     + wp.cross(wp.spatial_top(A[w, p]), wp.spatial_bottom(Ti)))
    for r in range(dofnum[i]):
        d = dofadr[i] + r
        bar_H[w, d] = -lam[w, d] * Wi - a[w, d] * Ti
        diagonal = -lam[w, d] * a[w, d]
        bar_armature[w, d] = diagonal
        if implicit_damping:
            bar_damping[w, d] = h * diagonal

    # Pull back -B^T I A through SpatialInertia(m, p, G) and the contact block packing.
    dI = wp.outer(-Bi, Ai)
    bar_I[w, i] = dI
    aw, av = wp.spatial_top(Ai), wp.spatial_bottom(Ai)
    bw, bv = wp.spatial_top(Bi), wp.spatial_bottom(Bi)
    dm = -wp.dot(bw, mk.G @ aw + wp.cross(mk.p, av)) - wp.dot(bv, av - wp.cross(mk.p, aw))
    dp = mk.m * (wp.cross(bw, av) + wp.cross(aw, bv))
    bar_Mk[w, i] = SpatialInertia(dm, dp, -mk.m * wp.outer(bw, aw))
    if implicit_friction:
        # Only the upper right block of body_C_contact is used to set both off-diagonal blocks.
        dC = h * dI
        for row in range(3):
            for col in range(3):
                dC[row, col + 3] = dC[row, col + 3] + dC[col + 3, row]
                dC[col + 3, row] = 0.0
        bar_contact[w, i] = dC


@event_scope
def backward_dynamics(m: Model, d: Data, seed: wp.array, adj: Adjoint, implicit_step_scale: float = 1.0):
    """Overwrite the intermediate VJP for seed · qacc, treating the applied forces as independent inputs.

    The factorization, solved accelerations, integration mask and step scale must match the forward
    evaluation. Includes the direct coupler terms in qvel and cst_fn_output. Kinematics runs separately.
    """
    for name in _OUTPUTS:
        output = getattr(adj, name)
        if output.size:
            output.zero_()
    if m.opt.fused:
        from ..cuda import pipeline
        pipeline.get(m, d).adjoint_solve(m, d, seed, adj, implicit_step_scale)
    else:
        _mass_solve(m, d, seed, adj)
        for level in reversed(m.body_tree[1:]):
            launch(
                _inward,
                dim=(d.nworld, level.size),
                inputs=[level, m.body_children, m.body_children_adr, m.body_children_num, d.integration_done,
                        d.mob_phi, d.body_Mk_G, d.body_C_contact, d.body_gyro_force, d.body_F, d.body_A_GB,
                        adj.body_F, d.actual_step_size, implicit_step_scale, m.opt.implicit_friction_damping],
                outputs=[adj.scratch.W, adj.scratch.T],
            )
    if m.ncoupler:
        launch(
            _coupler_vjp,
            dim=d.nworld,
            inputs=[m.coupler_fnadr, m.coupler_scale, m.coupler_indep_dofadr, d.integration_done,
                    d.qvel, d.qacc, d.cst_fn_output, d.coupler_rhs, adj.ufrc_total, adj.eta, m.ncoupler],
            outputs=[adj.cst_fn_output, adj.qvel],
        )
    launch(
        _local,
        dim=(d.nworld, m.nbody - 1),
        inputs=[m.body_parentid, m.mob_dofadr, m.mob_dofnum, d.integration_done, d.body_Mk_G,
                d.body_A_GB, d.qacc, adj.body_F, adj.ufrc_total, d.actual_step_size, implicit_step_scale,
                m.opt.implicit_damping, m.opt.implicit_friction_damping, adj.scratch.W, adj.scratch.T],
        outputs=[adj.body_gyro_force, adj.mob_coriolis_acc, adj.mob_phi, adj.mob_H,
                 adj.dof_armature, adj.dof_damping, adj.body_I, adj.body_Mk_G, adj.body_C_contact],
    )
