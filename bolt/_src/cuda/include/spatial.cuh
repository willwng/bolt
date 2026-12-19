// Spatial algebra of the fused skeleton kernels, on Warp's native types (wp::vec3, wp::quat, wp::transform, ...)
// so the arithmetic is the one the Warp kernels use. Mirrors bolt/_src/math.py: same conventions (spatial vectors are
// (angular, linear), ArticulatedInertia is [[J, F], [F^T, M]]) and the same order of operations.
#pragma once

#include "builtin.h"

namespace bolt {

using wp::mat33;
using wp::quat;
using wp::spatial_vector;
using wp::transform;
using wp::vec3;
typedef wp::mat_t<6, 6, float> mat66;

constexpr float BOLT_MINVAL = 1.0e-15f;
constexpr float BOLT_SIG_REAL = 1.0e-6f;

// bolt.types.MobilizerType
enum MobType : int {
    MOB_WORLD = 0, MOB_WELD = 1, MOB_FREE = 2, MOB_PIN = 3, MOB_SLIDER = 4, MOB_UNIVERSAL = 5, MOB_GIMBAL = 6,
    MOB_BEAM = 7, MOB_ELLIPSOID = 8, MOB_BALL = 9, MOB_CUSTOM = 10,
};

// Whether a model's set of mobilizer types (a bit per MobType: the generated MOB_TYPES) has type t. The code of the
// types a model doesn't have is compiled out
__host__ __device__ constexpr bool has_mob(unsigned types, int t) { return (types >> t) & 1u; }

// bolt.types.SpatialInertia: mass, COM offset p and unit inertia G about the body origin, all in ground (52 bytes)
struct SpatialInertia {
    float m;
    vec3 p;
    mat33 G;
};

// bolt.types.ArticulatedInertia: [[J, F], [F^T, M]] (108 bytes)
struct ArticulatedInertia {
    mat33 M;
    mat33 J;
    mat33 F;
};

static_assert(sizeof(SpatialInertia) == 52, "SpatialInertia layout");
static_assert(sizeof(ArticulatedInertia) == 108, "ArticulatedInertia layout");
static_assert(sizeof(transform) == 28, "transform layout");
static_assert(sizeof(spatial_vector) == 24, "spatial_vector layout");

__device__ inline spatial_vector sv(const vec3& top, const vec3& bottom) {
    return spatial_vector(top, bottom);
}

__device__ inline vec3 col3(const mat33& m, int c) { return vec3(m.data[0][c], m.data[1][c], m.data[2][c]); }

// math.quat_from_three_angle_axes
__device__ inline quat quat_from_three_angle_axes(float q0, float q1, float q2, const vec3& ax0, const vec3& ax1,
                                                  const vec3& ax2) {
    quat qloc0 = wp::quat_from_axis_angle(ax0, q0);
    quat qloc1 = wp::quat_from_axis_angle(ax1, q1);
    quat qloc2 = wp::quat_from_axis_angle(ax2, q2);
    return wp::mul(wp::mul(qloc0, qloc1), qloc2);
}

// math.quat_from_xyz (body-fixed x-y-z)
__device__ inline quat quat_from_xyz(float q0, float q1, float q2) {
    return quat_from_three_angle_axes(q0, q1, q2, vec3(1.0f, 0.0f, 0.0f), vec3(0.0f, 1.0f, 0.0f),
                                      vec3(0.0f, 0.0f, 1.0f));
}

// math.mul_body_xyz_N: the body-fixed x-y-z angles' rates of the angular velocity w (cosxy, sinxy: of angles 0 and 1)
__device__ inline vec3 mul_body_xyz_N(const wp::vec2& cosxy, const wp::vec2& sinxy, float oocosy, const vec3& w) {
    const float s0 = sinxy[0], c0 = cosxy[0], s1 = sinxy[1];
    const float t = (s0 * w[1] - c0 * w[2]) * oocosy;
    return vec3(w[0] + t * s1, c0 * w[1] + s0 * w[2], -t);
}

// math.mul_body_xyz_NT
__device__ inline vec3 mul_body_xyz_NT(const wp::vec2& cosxy, const wp::vec2& sinxy, float oocosy, const vec3& q) {
    const float s0 = sinxy[0], c0 = cosxy[0], s1 = sinxy[1];
    const float t = (q[0] * s1 - q[2]) * oocosy;
    return vec3(q[0], c0 * q[1] + t * s0, s0 * q[1] - t * c0);
}

// math.mul_body_xyz_N_inv
__device__ inline vec3 mul_body_xyz_N_inv(const wp::vec2& cosxy, const wp::vec2& sinxy, const vec3& qdot) {
    const float s0 = sinxy[0], c0 = cosxy[0], s1 = sinxy[1], c1 = cosxy[1];
    const float c1q2 = c1 * qdot[2];
    return vec3(qdot[0] + s1 * qdot[2], c0 * qdot[1] - s0 * c1q2, s0 * qdot[1] + c0 * c1q2);
}

// math.trans_from_three_shift_axes
__device__ inline vec3 trans_from_three_shift_axes(float q0, float q1, float q2, const vec3& ax0, const vec3& ax1,
                                                   const vec3& ax2) {
    vec3 p0 = wp::mul(q0, ax0);
    vec3 p1 = wp::mul(q1, ax1);
    vec3 p2 = wp::mul(q2, ax2);
    return wp::add(wp::add(p0, p1), p2);
}

// math.rotate_spatial_vec
__device__ inline spatial_vector rotate_spatial_vec(const quat& q, const spatial_vector& x) {
    return sv(wp::quat_rotate(q, wp::spatial_top(x)), wp::quat_rotate(q, wp::spatial_bottom(x)));
}

// math.reexpress_inertia
__device__ inline mat33 reexpress_inertia(const mat33& inert, const quat& q) {
    mat33 R = wp::quat_to_matrix(q);
    return wp::mul(wp::mul(wp::transpose(R), inert), R);
}

// math.multiply_phi
__device__ inline spatial_vector multiply_phi(const vec3& phi, const spatial_vector& x) {
    vec3 w = wp::spatial_top(x), v = wp::spatial_bottom(x);
    return sv(wp::add(w, wp::cross(phi, v)), v);
}

// math.multiply_phi_transpose
__device__ inline spatial_vector multiply_phi_transpose(const vec3& phi, const spatial_vector& x) {
    vec3 w = wp::spatial_top(x), v = wp::spatial_bottom(x);
    return sv(w, wp::add(v, wp::cross(w, phi)));
}

// math.multiply_spatial_inertia
__device__ inline spatial_vector multiply_spatial_inertia(const SpatialInertia& Mk, const spatial_vector& x) {
    vec3 w = wp::spatial_top(x), v = wp::spatial_bottom(x);
    return wp::mul(Mk.m, sv(wp::add(wp::mul(Mk.G, w), wp::cross(Mk.p, v)), wp::sub(v, wp::cross(Mk.p, w))));
}

// math.spatial_inertia_to_articulated_inertia
__device__ inline ArticulatedInertia spatial_to_articulated(const SpatialInertia& Mk) {
    ArticulatedInertia P;
    P.M = wp::mul(Mk.m, wp::identity<3, float>());
    P.J = wp::mul(Mk.m, Mk.G);
    P.F = wp::skew(wp::mul(Mk.m, Mk.p));
    return P;
}

// math.articulated_inertia_mul
__device__ inline spatial_vector articulated_mul(const ArticulatedInertia& P, const spatial_vector& x) {
    vec3 w = wp::spatial_top(x), v = wp::spatial_bottom(x);
    return sv(wp::add(wp::mul(P.J, w), wp::mul(P.F, v)), wp::add(wp::mul(wp::transpose(P.F), w), wp::mul(P.M, v)));
}

// math.articulated_inertia_shift
__device__ inline ArticulatedInertia articulated_shift(const ArticulatedInertia& P, const vec3& s) {
    mat33 sx = wp::skew(s);
    mat33 sxM = wp::mul(sx, P.M);
    ArticulatedInertia out;
    out.M = P.M;
    out.F = wp::add(P.F, sxM);
    out.J = wp::sub(wp::add(wp::sub(P.J, wp::mul(P.F, sx)), wp::mul(sx, wp::transpose(P.F))), wp::mul(sxM, sx));
    return out;
}

__device__ inline ArticulatedInertia articulated_add(const ArticulatedInertia& a, const ArticulatedInertia& b) {
    ArticulatedInertia out;
    out.M = wp::add(a.M, b.M);
    out.J = wp::add(a.J, b.J);
    out.F = wp::add(a.F, b.F);
    return out;
}

__device__ inline ArticulatedInertia articulated_sub(const ArticulatedInertia& a, const ArticulatedInertia& b) {
    ArticulatedInertia out;
    out.M = wp::sub(a.M, b.M);
    out.J = wp::sub(a.J, b.J);
    out.F = wp::sub(a.F, b.F);
    return out;
}

// math.symmetrize
__device__ inline mat33 symmetrize(const mat33& m) { return wp::mul(0.5f, wp::add(m, wp::transpose(m))); }

// math.extract_33_blocks of a 6x6 matrix [[A, B], [C, D]]
__device__ inline void extract_33_blocks(const mat66& m, mat33& A, mat33& B, mat33& C, mat33& D) {
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
            A.data[i][j] = m.data[i][j];
            B.data[i][j] = m.data[i][j + 3];
            C.data[i][j] = m.data[i + 3][j];
            D.data[i][j] = m.data[i + 3][j + 3];
        }
}

// math.invert_mat66 (block inversion)
__device__ inline mat66 invert_mat66(const mat66& m) {
    mat33 A, B, C, D;
    extract_33_blocks(m, A, B, C, D);
    mat33 D_inv = wp::inverse(D);
    mat33 BD_inv = wp::mul(B, D_inv);
    mat33 BD_inv_C = wp::mul(BD_inv, C);
    mat33 schur = wp::sub(A, BD_inv_C);
    mat33 schur_inv = wp::inverse(schur);
    mat33 D_inv_C = wp::mul(D_inv, C);
    mat33 TL = schur_inv;
    mat33 TR = wp::sub(mat33(0.0f), wp::mul(schur_inv, BD_inv));
    mat33 BL = wp::sub(mat33(0.0f), wp::mul(D_inv_C, schur_inv));
    mat33 BR = wp::add(D_inv, wp::mul(wp::mul(D_inv_C, schur_inv), BD_inv));
    mat66 out;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
            out.data[i][j] = TL.data[i][j];
            out.data[i][j + 3] = TR.data[i][j];
            out.data[i + 3][j] = BL.data[i][j];
            out.data[i + 3][j + 3] = BR.data[i][j];
        }
    return out;
}

// math.calc_unnormalized_quaternion_N: q_dot (xyzw) = N(q) w
__device__ inline wp::vec4 quaternion_N_mul(const quat& q, const vec3& w) {
    float e0 = 0.5f * q.w, e1 = 0.5f * q.x, e2 = 0.5f * q.y, e3 = 0.5f * q.z;
    typedef wp::mat_t<4, 3, float> mat43;
    const float n[4][3] = {{e0, e3, -e2}, {-e3, e0, e1}, {e2, -e1, e0}, {-e1, -e2, -e3}};
    mat43 N;
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 3; ++j) N.data[i][j] = n[i][j];
    return wp::mul(N, w);
}

}  // namespace bolt
