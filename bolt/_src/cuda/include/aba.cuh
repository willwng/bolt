// The articulated-body algorithm of one body, mirroring bolt/_src/dynamics/inertia.py (_articulated_inertia_body) and
// bolt/_src/dynamics/acceleration.py (_udot_inward_body, _udot_outward_body). Templated on the joint's dof count, so
// H, PH, D, G, DI are ND-column matrices instead of zero-padded 6x6 ones; the sums run over the same terms in the same
// order (the padded entries only ever add exact zeros).
#pragma once

#include "spatial.cuh"

namespace bolt {

template <int ND> struct DofMat {
    typedef wp::mat_t<6, ND, float> m6n;
    typedef wp::mat_t<ND, ND, float> mnn;
    typedef wp::vec_t<ND, float> vn;
};

// D^-1 for the supported joint sizes (math.invert_upper_left)
__device__ inline wp::mat_t<1, 1, float> invert(const wp::mat_t<1, 1, float>& D) {
    wp::mat_t<1, 1, float> out;
    out.data[0][0] = 1.0f / D.data[0][0];
    return out;
}
__device__ inline wp::mat_t<2, 2, float> invert(const wp::mat_t<2, 2, float>& D) { return wp::inverse(D); }
__device__ inline wp::mat_t<3, 3, float> invert(const wp::mat_t<3, 3, float>& D) { return wp::inverse(D); }
__device__ inline wp::mat_t<4, 4, float> invert(const wp::mat_t<4, 4, float>& D) { return wp::inverse(D); }
__device__ inline wp::mat_t<6, 6, float> invert(const wp::mat_t<6, 6, float>& D) { return invert_mat66(D); }

template <int ND> __device__ inline typename DofMat<ND>::m6n load_cols(const spatial_vector* __restrict__ cols) {
    typename DofMat<ND>::m6n M;
#pragma unroll
    for (int i = 0; i < ND; ++i) {
        spatial_vector c = cols[i];
#pragma unroll
        for (int r = 0; r < 6; ++r) M.data[r][i] = c[r];
    }
    return M;
}

// ND columns of a square ND x ND matrix, zero-padded to spatial vectors (math.store_mat66)
template <int ND> __device__ inline void store_cols_nn(const typename DofMat<ND>::mnn& M, spatial_vector* out) {
#pragma unroll
    for (int i = 0; i < ND; ++i) {
        spatial_vector c;
#pragma unroll
        for (int r = 0; r < ND; ++r) c[r] = M.data[r][i];
        out[i] = c;
    }
}

template <int ND> __device__ inline void store_cols_6n(const typename DofMat<ND>::m6n& M, spatial_vector* out) {
#pragma unroll
    for (int i = 0; i < ND; ++i) {
        spatial_vector c;
#pragma unroll
        for (int r = 0; r < 6; ++r) c[r] = M.data[r][i];
        out[i] = c;
    }
}

// inertia._articulated_inertia_body after the children were added to P: P+, and G, DI stored by column. armature,
// damping: the dofs'. IMPLICIT_DAMPING (m.opt.implicit_damping) adds h damping to D's diagonal after the armature
template <int ND, bool IMPLICIT_DAMPING>
__device__ inline ArticulatedInertia abi_body(const ArticulatedInertia& P, const spatial_vector* __restrict__ H_cols,
                                              const float* armature, const float* damping, float h,
                                              spatial_vector* G_out, spatial_vector* DI_out) {
    typedef typename DofMat<ND>::m6n m6n;
    typedef typename DofMat<ND>::mnn mnn;
    m6n H = load_cols<ND>(H_cols);
    m6n PH;
#pragma unroll
    for (int i = 0; i < ND; ++i) {
        spatial_vector h_i;
#pragma unroll
        for (int r = 0; r < 6; ++r) h_i[r] = H.data[r][i];
        spatial_vector ph = articulated_mul(P, h_i);
#pragma unroll
        for (int r = 0; r < 6; ++r) PH.data[r][i] = ph[r];
    }
    mnn D = wp::mul(wp::transpose(H), PH);
#pragma unroll
    for (int i = 0; i < ND; ++i) {
        D.data[i][i] += armature[i];
        if (IMPLICIT_DAMPING) D.data[i][i] += h * damping[i];
    }
    mnn DI = invert(D);
    m6n G = wp::mul(PH, DI);
    mat66 G_PH_T = wp::mul(G, wp::transpose(PH));
    mat33 inertia, mass_moment, unused, mass;
    extract_33_blocks(G_PH_T, inertia, mass_moment, unused, mass);
    ArticulatedInertia GPH;
    GPH.M = mass;
    GPH.J = inertia;
    GPH.F = mass_moment;
    ArticulatedInertia PPlus = articulated_sub(P, GPH);
    PPlus.M = symmetrize(PPlus.M);
    PPlus.J = symmetrize(PPlus.J);
    store_cols_6n<ND>(G, G_out);
    store_cols_nn<ND>(DI, DI_out);
    return PPlus;
}

// No dofs: P+ = P (inertia.py still symmetrizes it)
__device__ inline ArticulatedInertia abi_body_nodof(const ArticulatedInertia& P) {
    ArticulatedInertia PPlus = P;
    PPlus.M = symmetrize(PPlus.M);
    PPlus.J = symmetrize(PPlus.J);
    return PPlus;
}

// acceleration._udot_inward_body after the children were added to z: eps (zero-padded) and z+.
// f: the mobilizer's generalized forces
template <int ND>
__device__ inline spatial_vector udot_inward(const spatial_vector& z, const float* f,
                                             const spatial_vector* __restrict__ H_cols,
                                             const spatial_vector* __restrict__ G_cols, spatial_vector& eps_out) {
    typedef typename DofMat<ND>::m6n m6n;
    typedef typename DofMat<ND>::vn vn;
    m6n H = load_cols<ND>(H_cols);
    m6n G = load_cols<ND>(G_cols);
    vn fv;
#pragma unroll
    for (int i = 0; i < ND; ++i) fv[i] = f[i];
    vn eps = wp::sub(fv, wp::mul(wp::transpose(H), z));
    spatial_vector e;
#pragma unroll
    for (int i = 0; i < ND; ++i) e[i] = eps[i];
    eps_out = e;
    return wp::add(z, wp::mul(G, eps));
}

// acceleration._udot_outward_body: udot (out) and the body's acceleration
template <int ND>
__device__ inline spatial_vector udot_outward(const spatial_vector& APlus, const spatial_vector& eps_padded,
                                              const spatial_vector& coriolis,
                                              const spatial_vector* __restrict__ H_cols,
                                              const spatial_vector* __restrict__ G_cols,
                                              const spatial_vector* __restrict__ DI_cols, float* udot_out) {
    typedef typename DofMat<ND>::m6n m6n;
    typedef typename DofMat<ND>::mnn mnn;
    typedef typename DofMat<ND>::vn vn;
    m6n H = load_cols<ND>(H_cols);
    m6n G = load_cols<ND>(G_cols);
    mnn DI;
#pragma unroll
    for (int i = 0; i < ND; ++i) {
        spatial_vector c = DI_cols[i];
#pragma unroll
        for (int r = 0; r < ND; ++r) DI.data[r][i] = c[r];
    }
    vn eps;
#pragma unroll
    for (int i = 0; i < ND; ++i) eps[i] = eps_padded[i];
    vn udot = wp::sub(wp::mul(DI, eps), wp::mul(wp::transpose(G), APlus));
#pragma unroll
    for (int i = 0; i < ND; ++i) udot_out[i] = udot[i];
    return wp::add(wp::add(APlus, wp::mul(H, udot)), coriolis);
}

}  // namespace bolt
