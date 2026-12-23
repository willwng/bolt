// Adjoint of one observed dynamics evaluation. The forward dynamics have already exported
// the packed joint factors (G, DI), body accelerations and constraint multipliers. All scratch is private to this
// launch. The general solve takes pre-zeroed outputs. Adaptive replay solves all worlds without couplers.
#pragma once

#include "skeleton.cuh"

namespace bolt {

// Adaptive replay only consumes the force, contact and kinematics seeds.
// Emit them while both inward wrenches are live, without storing W, T or
// materializing the dense inertia and parameter derivatives.
struct StageBars {
    spatial_vector *H, *gyro, *coriolis;
    vec3* phi;
    SpatialInertia* Mk;
    mat66* contact;
};

__device__ inline void stage_bars(const DynArgs& a, const StageBars& g, const DynBody& y,
                                  int v0, int b0, const float* lambda, const spatial_vector* B,
                                  const spatial_vector& f, const spatial_vector& t, float h) {
    const int k = b0 + y.b, p = model::PARENT[y.b];
    const spatial_vector A = a.body_A_GB[k], b = B[y.b];
    g.gyro[k] = wp::neg(b);
    g.coriolis[k] = wp::neg(t);
    g.phi[k] = wp::add(wp::cross(wp::spatial_top(B[p]), wp::spatial_bottom(f)),
                       wp::cross(wp::spatial_top(a.body_A_GB[b0 + p]), wp::spatial_bottom(t)));
    for (int r = 0; r < y.ndof; ++r) {
        const int d = y.dadr + r;
        g.H[v0 + d] = wp::sub(wp::mul(f, -lambda[d]), wp::mul(t, a.qacc[v0 + d]));
    }
    // Only p and G depend on body orientation.
    const vec3 aw = wp::spatial_top(A), bw = wp::spatial_top(b);
    const float m = a.body_Mk_G[k].m;
    const vec3 dp = wp::add(wp::cross(bw, wp::spatial_bottom(A)), wp::cross(aw, wp::spatial_bottom(b)));
    g.Mk[k] = SpatialInertia{0.f, wp::mul(dp, m), wp::mul(wp::outer(bw, aw), -m)};
    if constexpr (model::IMPLICIT_FRICTION_DAMPING) {
        // The upper right contact block supplies both off-diagonal blocks.
        mat66 dc = wp::mul(wp::outer(wp::neg(b), A), h);
#pragma unroll
        for (int i = 0; i < 3; ++i) {
#pragma unroll
            for (int j = 0; j < 3; ++j) {
                dc.data[i][j + 3] += dc.data[j + 3][i];
                dc.data[j + 3][i] = 0.f;
            }
        }
        g.contact[k] = dc;
    }
}

template<bool STAGE = false>
__device__ inline void dyn_adjoint_kernel(const DynArgs& a, int nworld, const float* seed, float* lambda,
                                          spatial_vector* B, float* eta, spatial_vector* W, spatial_vector* T,
                                          float implicit_step_scale, StageBars bars = {}) {
    constexpr int NW = model::DYN_WARPS * model::DYN_WPW;
    __shared__ __align__(16) unsigned char storage[sizeof(DynShared) * NW];
    const int i = threadIdx.x / DYN_LPW, world = blockIdx.x * NW + i;
    const bool live = world < nworld && !a.integration_done[world];
    if (__all_sync(0xffffffffu, !live)) return;
    // Keep the tail lanes at a valid base pointer while they participate in the warp synchronizations.
    const int w = live ? world : 0, j = live ? threadIdx.x % DYN_LPW : NO_LANE;
    DynShared& s = reinterpret_cast<DynShared*>(storage)[i];
    const int v0 = w * model::NV, b0 = w * model::NB;

    // Replay has no couplers. Reuse their shared response row for the
    // transpose solve so children read parent accelerations on chip.
    spatial_vector* response = STAGE ? s.cpl.A[0] : B + b0;
    if constexpr (STAGE) {
        if (j == 0) {
            response[0] = spatial_vector();
            B[b0] = spatial_vector();
            if constexpr (model::IMPLICIT_FRICTION_DAMPING) bars.contact[b0] = mat66();
        }
    }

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
    solve_mass(a, w, j, s, s.qacc, response, [&](int k) { return seed[v0 + k]; });
    if constexpr (!STAGE) correct_couplers<true, true>(a, w, j, s, B, eta);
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
            spatial_vector t = articulated_mul(I, response[y.b]);
            for (int ch = y.ch_begin; ch < y.ch_end; ++ch) {
                const int child = model::CHILD_I[ch];
                f = wp::add(f, s.zPlus[(l + 1) & 1][child]);
                t = wp::add(t, s.A[(l + 1) & 1][child]);
            }
            if constexpr (STAGE) {
                B[bw] = response[y.b];
                stage_bars(a, bars, y, v0, b0, s.qacc, response, f, t, h);
            } else {
                W[bw] = f;
                T[bw] = t;
            }
            if (l > 1) {
                const vec3 phi = a.mob_phi[bw];
                s.zPlus[l & 1][y.i] = multiply_phi(phi, f);
                s.A[l & 1][y.i] = multiply_phi(phi, t);
            }
        });
    });
}

}  // namespace bolt
