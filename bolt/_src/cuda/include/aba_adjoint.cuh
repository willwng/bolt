// Adjoint of one observed dynamics evaluation. See docs/aba_vjp.md. The forward dynamics have already exported
// the packed joint factors (G, DI), body accelerations and constraint multipliers. All scratch is private to this
// launch. The caller zeros the output arrays, including the ground body and any masked worlds.
#pragma once

#include "skeleton.cuh"

namespace bolt {

__device__ inline void dyn_adjoint_kernel(const DynArgs& a, int nworld, const float* seed, float* lambda,
                                          spatial_vector* B, float* eta, spatial_vector* W, spatial_vector* T,
                                          float implicit_step_scale) {
    constexpr int NW = model::DYN_WARPS * model::DYN_WPW;
    __shared__ __align__(16) unsigned char storage[sizeof(DynShared) * NW];
    const int i = threadIdx.x / DYN_LPW, world = blockIdx.x * NW + i;
    const bool live = world < nworld && !a.integration_done[world];
    if (__all_sync(0xffffffffu, !live)) return;
    // Keep the tail lanes at a valid base pointer while they participate in the warp synchronizations.
    const int w = live ? world : 0, j = live ? threadIdx.x % DYN_LPW : NO_LANE;
    DynShared& s = reinterpret_cast<DynShared*>(storage)[i];
    const int v0 = w * model::NV, b0 = w * model::NB;

    // Restore the factors from the observed forward solve. mob_DI stores a padded spatial vector per column.
    world_copy<model::NV>(s.H, a.mob_H + v0, j);
    world_copy<model::NV>(s.G, a.mob_G + v0, j);
    for (int l = 1; l < model::NLEV; ++l)
        for_level_bodies(l, j, [&](const DynBody& y) {
            for (int col = 0; col < y.ndof; ++col) {
                const spatial_vector v = a.mob_DI[v0 + y.dadr + col];
                for (int r = 0; r < y.ndof; ++r) s.DI[y.diadr + col * y.ndof + r] = v[r];
            }
        });
    __syncwarp();

    // The same solve as a coordinate coupler column, with the acceleration cotangent as its RHS. Project both
    // the generalized and spatial responses in the constrained case. The primal accelerations are untouched.
    solve_mass(a, w, j, s, s.qacc, B + b0, [&](int k) { return seed[v0 + k]; });
    correct_couplers<true, true>(a, w, j, s, B, eta);
    world_copy<model::NV>(lambda + v0, s.qacc, j);

    // W and T use the same child gather, reusing the alternating shared rows for shifted child wrenches.
    float h = 0.0f;
    if constexpr (model::IMPLICIT_FRICTION_DAMPING)
        if (live) h = a.actual_step_size[w] * implicit_step_scale;
    for_levels_down(1, [&](int l) {
        for_level_bodies(l, j, [&](const DynBody& y) {
            const int bw = b0 + y.b;
            ArticulatedInertia I = spatial_to_articulated(a.body_Mk_G[bw]);
            if constexpr (model::IMPLICIT_FRICTION_DAMPING)
                I = articulated_add(I, contact_damping_inertia(h, a.body_C_contact[bw]));
            spatial_vector f = wp::sub(wp::add(articulated_mul(I, a.body_A_GB[bw]), a.body_gyro_force[bw]),
                                       a.body_F[bw]);
            spatial_vector t = articulated_mul(I, B[bw]);
            for (int ch = y.ch_begin; ch < y.ch_end; ++ch) {
                const int child = model::CHILD_I[ch];
                f = wp::add(f, s.zPlus[(l + 1) & 1][child]);
                t = wp::add(t, s.A[(l + 1) & 1][child]);
            }
            W[bw] = f;
            T[bw] = t;
            if (l > 1) {
                const vec3 phi = a.mob_phi[bw];
                s.zPlus[l & 1][y.i] = multiply_phi(phi, f);
                s.A[l & 1][y.i] = multiply_phi(phi, t);
            }
        });
    });
}

}  // namespace bolt
