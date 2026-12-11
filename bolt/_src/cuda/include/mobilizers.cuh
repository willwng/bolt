// Mobilizer kinematics of one body, mirroring bolt/_src/kinematics/mobilizers.py (calcX_FM,
// calc_across_joint_velocity_jacobian, calc_across_joint_velocity_jacobian_dot, multiply_by_N), and the custom-joint
// functions of bolt/_src/kinematics/custom_joints.py.
// Every type but the 5-dof custom joints (spec.check_supported rejects them). The functions take the model's set of
// types (TYPES, see has_mob): a type it doesn't have isn't compiled in.
// UNIVERSAL, GIMBAL, BEAM and ELLIPSOID keep a value of their coordinates in scratch slot 0 for the velocity stage
// (mobilizers.calcX_FM's mob_scratch_out[0]); BEAM and ELLIPSOID read the Model's mob_extra_info (extra).
// Per-dof loops run to 6 with a guard instead of to ndof, so the per-dof values stay in registers.
#pragma once

#include "spatial.cuh"

namespace bolt {

// Index of the custom-joint function values in the mobilizer scratch (bolt.consts.IDX_SCRATCH_*)
constexpr int SCR_ROT_F = 0, SCR_ROT_DF = 1, SCR_ROT_D2F = 2, SCR_TRANS_F = 3, SCR_TRANS_DF = 4, SCR_TRANS_D2F = 5;

// --- custom-joint functions: value, first and second derivative ---

// custom_joints._eval_lin_fn
__device__ inline vec3 eval_linear(float m, float b, float q) { return vec3(m * q + b, m, 0.0f); }

// custom_joints._eval_poly_fn (Horner's method)
__device__ inline vec3 eval_poly(const float* __restrict__ coeff, int num, float q) {
    float f = 0.0f, df = 0.0f, d2f = 0.0f;
    for (int i = 0; i < num; ++i) {
        float c = coeff[i];
        d2f = d2f * q + df;
        df = df * q + f;
        f = f * q + c;
    }
    d2f *= 2.0f;
    return vec3(f, df, d2f);
}

// custom_joints._eval_spline_fn (natural cubic spline, linear extrapolation)
__device__ inline vec3 eval_spline(const vec3* __restrict__ xy_y2, int num, float q) {
    vec3 pt_first = xy_y2[0], pt_last = xy_y2[num - 1];
    if (q <= pt_first[0]) {
        float x0 = pt_first[0], y0 = pt_first[1], y2_0 = pt_first[2];
        vec3 pt1 = xy_y2[1];
        float x1 = pt1[0], y1 = pt1[1], y2_1 = pt1[2];
        float h = x1 - x0;
        float df = 0.0f;
        if (h > BOLT_SIG_REAL)
            df = (y1 - y0) / h - (h / 6.0f) * (2.0f * y2_0 + y2_1);
        float f = y0 + df * (q - x0);
        return vec3(f, df, 0.0f);
    }
    if (q >= pt_last[0]) {
        float x1 = pt_last[0], y1 = pt_last[1], y2_1 = pt_last[2];
        vec3 pt0 = xy_y2[num - 2];
        float x0 = pt0[0], y0 = pt0[1], y2_0 = pt0[2];
        float h = x1 - x0;
        float df = 0.0f;
        if (h > BOLT_SIG_REAL)
            df = (y1 - y0) / h + (h / 6.0f) * (y2_0 + 2.0f * y2_1);
        float f = y1 + df * (q - x1);
        return vec3(f, df, 0.0f);
    }
    int low = 0, high = num - 1;
    while (low < high - 1) {
        int mid = low + (high - low) / 2;
        if (xy_y2[mid][0] <= q)
            low = mid;
        else
            high = mid;
    }
    vec3 pt0 = xy_y2[low], pt1 = xy_y2[high];
    float x0 = pt0[0], y0 = pt0[1], y2_0 = pt0[2];
    float x1 = pt1[0], y1 = pt1[1], y2_1 = pt1[2];
    float h = x1 - x0;
    if (h > BOLT_SIG_REAL) {
        float a = (x1 - q) / h;
        float b = (q - x0) / h;
        float f = a * y0 + b * y1 + ((h * h) / 6.0f) * ((a * a * a - a) * y2_0 + (b * b * b - b) * y2_1);
        float df = (y1 - y0) / h - (h / 6.0f) * ((3.0f * a * a - 1.0f) * y2_0 - (3.0f * b * b - 1.0f) * y2_1);
        float d2f = a * y2_0 + b * y2_1;
        return vec3(f, df, d2f);
    }
    return vec3(y0, 0.0f, 0.0f);
}

// --- mobilizers ---

// The custom joint's 6 axes and the relative dof of each function (-1: constant)
struct CustomAxes {
    vec3 ax[6];
    int dof[6];
};

// The mobilizers with angles for coordinates and a Jacobian that moves with them, kept in their scratch slot 0
constexpr unsigned ANGLE_MOBS = 1u << MOB_UNIVERSAL | 1u << MOB_GIMBAL | 1u << MOB_BEAM | 1u << MOB_ELLIPSOID;

// mobilizers.calcX_FM. scratch: the custom joint's function values (in), or the slot-0 value of the other types (out)
template <unsigned TYPES>
__device__ inline transform calc_X_FM(int type, const float* __restrict__ q, const vec3& extra, const CustomAxes& cst,
                                      vec3* scratch) {
    switch (type) {
        case MOB_FREE: {
            quat r = wp::normalize(quat(q[0], q[1], q[2], q[3]));
            return transform(vec3(q[4], q[5], q[6]), r);
        }
        case MOB_PIN:
            return transform(vec3(), wp::quat_from_axis_angle(vec3(0.0f, 0.0f, 1.0f), q[0]));
        case MOB_SLIDER:
            return transform(wp::mul(q[0], vec3(1.0f, 0.0f, 0.0f)), wp::quat_identity<float>());
        case MOB_BALL:
            return transform(vec3(), wp::normalize(quat(q[0], q[1], q[2], q[3])));
        case MOB_CUSTOM: {
            vec3 f_rot = scratch[SCR_ROT_F], f_trans = scratch[SCR_TRANS_F];
            quat r = quat_from_three_angle_axes(f_rot[0], f_rot[1], f_rot[2], cst.ax[0], cst.ax[1], cst.ax[2]);
            vec3 p = trans_from_three_shift_axes(f_trans[0], f_trans[1], f_trans[2], cst.ax[3], cst.ax[4], cst.ax[5]);
            return transform(p, r);
        }
        case MOB_UNIVERSAL:
            if constexpr (has_mob(TYPES, MOB_UNIVERSAL)) {
                const vec3 axis1(0.0f, 1.0f, 0.0f);
                quat r = wp::mul(wp::quat_from_axis_angle(vec3(1.0f, 0.0f, 0.0f), q[0]),
                                 wp::quat_from_axis_angle(axis1, q[1]));
                scratch[0] = wp::quat_rotate(r, axis1);  // the second axis in F
                return transform(vec3(), r);
            }
            break;
        case MOB_GIMBAL:  // body-fixed x-y-z
            if constexpr (has_mob(TYPES, MOB_GIMBAL)) {
                scratch[0] = vec3(q[0], q[1], q[2]);
                return transform(vec3(), quat_from_xyz(q[0], q[1], q[2]));
            }
            break;
        case MOB_BEAM:  // a gimbal with the beam's deflection (extra: length, deflection and displacement coefficients)
            if constexpr (has_mob(TYPES, MOB_BEAM)) {
                const float theta_sq = q[0] * q[0] + q[1] * q[1];
                const vec3 p(q[1] * extra[1], -q[0] * extra[1], extra[0] - extra[2] * theta_sq);
                scratch[0] = vec3(q[0], q[1], q[2]);
                return transform(p, quat_from_xyz(q[0], q[1], q[2]));
            }
            break;
        case MOB_ELLIPSOID:  // a gimbal on the ellipsoid of semi-axes extra, the body's z axis its normal n
            if constexpr (has_mob(TYPES, MOB_ELLIPSOID)) {
                const quat r = quat_from_xyz(q[0], q[1], q[2]);
                const vec3 n = wp::quat_rotate(r, vec3(0.0f, 0.0f, 1.0f));
                scratch[0] = n;
                return transform(vec3(extra[0] * n[0], extra[1] * n[1], extra[2] * n[2]), r);
            }
            break;
        default:
            break;
    }
    return transform(vec3(), wp::quat_identity<float>());  // WORLD, WELD
}

// The custom joint's W (body-fixed rotation axes, rotated) and the first two rotation quaternions
__device__ inline mat33 custom_W(const CustomAxes& cst, const vec3& f_rot, vec3& w2, vec3& w3) {
    quat R_F1 = wp::quat_from_axis_angle(cst.ax[0], f_rot[0]);
    quat R_F2 = wp::mul(R_F1, wp::quat_from_axis_angle(cst.ax[1], f_rot[1]));
    w2 = wp::quat_rotate(R_F1, cst.ax[1]);
    w3 = wp::quat_rotate(R_F2, cst.ax[2]);
    return wp::matrix_from_cols(cst.ax[0], w2, w3);
}

// mobilizers.calc_across_joint_velocity_jacobian: H_FM[0..ndof)
template <unsigned TYPES>
__device__ inline void calc_H_FM(int type, int ndof, const vec3& extra, const CustomAxes& cst, const vec3* scratch,
                                 spatial_vector* H_FM) {
    switch (type) {
        case MOB_UNIVERSAL:
            if constexpr (has_mob(TYPES, MOB_UNIVERSAL)) {
                H_FM[0] = sv(vec3(1.0f, 0.0f, 0.0f), vec3());
                H_FM[1] = sv(scratch[0], vec3());
            }
            break;
        case MOB_GIMBAL:
        case MOB_BEAM:
            if constexpr (has_mob(TYPES, MOB_GIMBAL) || has_mob(TYPES, MOB_BEAM)) {
                const float c0 = wp::cos(scratch[0][0]), c1 = wp::cos(scratch[0][1]);
                const float s0 = wp::sin(scratch[0][0]), s1 = wp::sin(scratch[0][1]);
                H_FM[0] = sv(vec3(1.0f, 0.0f, 0.0f), vec3());
                H_FM[1] = sv(vec3(0.0f, c0, s0), vec3());
                H_FM[2] = sv(vec3(s1, -s0 * c1, c0 * c1), vec3());
                if (has_mob(TYPES, MOB_BEAM) && type == MOB_BEAM) {  // the deflection's
                    H_FM[0] = sv(wp::spatial_top(H_FM[0]), vec3(0.0f, -extra[1], -2.0f * extra[2] * scratch[0][0]));
                    H_FM[1] = sv(wp::spatial_top(H_FM[1]), vec3(extra[1], 0.0f, -2.0f * extra[2] * scratch[0][1]));
                }
            }
            break;
        case MOB_ELLIPSOID:
            if constexpr (has_mob(TYPES, MOB_ELLIPSOID)) {
                const vec3 n = scratch[0];
                H_FM[0] = sv(vec3(1.0f, 0.0f, 0.0f), vec3(0.0f, -n[2] * extra[1], n[1] * extra[2]));
                H_FM[1] = sv(vec3(0.0f, 1.0f, 0.0f), vec3(n[2] * extra[0], 0.0f, -n[0] * extra[2]));
                H_FM[2] = sv(vec3(0.0f, 0.0f, 1.0f), vec3(-n[1] * extra[0], n[0] * extra[1], 0.0f));
            }
            break;
        case MOB_FREE:
            H_FM[0] = sv(vec3(1.0f, 0.0f, 0.0f), vec3());
            H_FM[1] = sv(vec3(0.0f, 1.0f, 0.0f), vec3());
            H_FM[2] = sv(vec3(0.0f, 0.0f, 1.0f), vec3());
            H_FM[3] = sv(vec3(), vec3(1.0f, 0.0f, 0.0f));
            H_FM[4] = sv(vec3(), vec3(0.0f, 1.0f, 0.0f));
            H_FM[5] = sv(vec3(), vec3(0.0f, 0.0f, 1.0f));
            break;
        case MOB_PIN:
            H_FM[0] = sv(vec3(0.0f, 0.0f, 1.0f), vec3());
            break;
        case MOB_SLIDER:
            H_FM[0] = sv(vec3(), vec3(1.0f, 0.0f, 0.0f));
            break;
        case MOB_BALL:
            H_FM[0] = sv(vec3(1.0f, 0.0f, 0.0f), vec3());
            H_FM[1] = sv(vec3(0.0f, 1.0f, 0.0f), vec3());
            H_FM[2] = sv(vec3(0.0f, 0.0f, 1.0f), vec3());
            break;
        case MOB_CUSTOM: {
            // [W dF_rot; A dF_trans] a column at a time, like hdot_column: the 3x6 dF matrices, filled at the
            // functions' dofs, are indexed dynamically and land in local memory
            const vec3 df_rot = scratch[SCR_ROT_DF], df_trans = scratch[SCR_TRANS_DF];
            vec3 w2, w3;
            const mat33 W = custom_W(cst, scratch[SCR_ROT_F], w2, w3);
            const mat33 A = wp::matrix_from_cols(cst.ax[3], cst.ax[4], cst.ax[5]);
#pragma unroll
            for (int i = 0; i < 6; ++i)
                if (i < ndof) {
                    vec3 f_rot, f_trans;
#pragma unroll
                    for (int r = 0; r < 3; ++r) {
                        f_rot[r] = cst.dof[r] == i ? df_rot[r] : 0.0f;
                        f_trans[r] = cst.dof[r + 3] == i ? df_trans[r] : 0.0f;
                    }
                    H_FM[i] = sv(wp::mul(W, f_rot), wp::mul(A, f_trans));
                }
            break;
        }
        default:  // WORLD, WELD: no dofs
            break;
    }
}

// mobilizers.calc_across_joint_velocity_jacobian_dot, a column (dof) at a time: the per-body part, then each
// column. Column i of the products W dF/dq, ... sums the same terms in the same order as the matrix products do,
// without the 3x6 matrices (and their registers). FREE, PIN, SLIDER, BALL: constant H_FM, HDot_FM = 0
struct HDotContext {
    mat33 W, WDot, A;
};

// The custom joint's W, WDot and A. qv0, qv1: the mobilizer's first two velocities, H_FM0 / H_FM1 its first two
// columns (only the rotations' first three dofs move W: mobilizers.py's assumption)
__device__ inline HDotContext hdot_context(const CustomAxes& cst, const vec3* scratch, float qv0, float qv1,
                                           const spatial_vector& H_FM0, const spatial_vector& H_FM1, int ndof) {
    HDotContext c;
    vec3 w2, w3;
    c.W = custom_W(cst, scratch[SCR_ROT_F], w2, w3);
    c.A = wp::matrix_from_cols(cst.ax[3], cst.ax[4], cst.ax[5]);
    spatial_vector v1 = wp::mul(H_FM0, qv0);
    spatial_vector v2 = v1;
    if (ndof > 1) v2 = wp::add(v2, wp::mul(H_FM1, qv1));
    c.WDot = wp::matrix_from_cols(vec3(), wp::cross(wp::spatial_top(v1), w2), wp::cross(wp::spatial_top(v2), w3));
    return c;
}

// Column i of the custom joint's HDot_FM: [W d2F_rot qdot + WDot dF_rot; A d2F_trans qdot], qv_i = qvel of dof i
__device__ inline spatial_vector hdot_column(const HDotContext& c, const CustomAxes& cst, const vec3* scratch,
                                             float qv_i, int i) {
    const vec3 df_rot = scratch[SCR_ROT_DF], d2f_rot = scratch[SCR_ROT_D2F], d2f_trans = scratch[SCR_TRANS_D2F];
    vec3 fq_rot, f_rot, fq_trans;
#pragma unroll
    for (int r = 0; r < 3; ++r) {
        fq_rot[r] = cst.dof[r] == i ? d2f_rot[r] * qv_i : 0.0f;
        f_rot[r] = cst.dof[r] == i ? df_rot[r] : 0.0f;
        fq_trans[r] = cst.dof[r + 3] == i ? d2f_trans[r] * qv_i : 0.0f;
    }
    return sv(wp::add(wp::mul(c.W, fq_rot), wp::mul(c.WDot, f_rot)), wp::mul(c.A, fq_trans));
}

// Column i of the ANGLE_MOBS' HDot_FM. s0: the scratch slot 0, qv0, qv1: the first two dofs' velocities, w_FM: V_FM's
// angular velocity
template <unsigned TYPES>
__device__ inline spatial_vector angles_hdot_column(int type, const vec3& extra, const vec3& s0, float qv0, float qv1,
                                                    const vec3& w_FM, int i) {
    switch (type) {
        case MOB_UNIVERSAL:  // the second axis turns with the first
            if constexpr (has_mob(TYPES, MOB_UNIVERSAL))
                if (i == 1) return sv(wp::cross(w_FM, s0), vec3());
            break;
        case MOB_GIMBAL:
        case MOB_BEAM:
            if constexpr (has_mob(TYPES, MOB_GIMBAL) || has_mob(TYPES, MOB_BEAM)) {
                const float c0 = wp::cos(s0[0]), c1 = wp::cos(s0[1]);
                const float sn0 = wp::sin(s0[0]), sn1 = wp::sin(s0[1]);
                const float dc0 = -sn0 * qv0, dc1 = -sn1 * qv1;  // the derivatives of c0, c1, sn0, sn1
                const float ds0 = c0 * qv0, ds1 = c1 * qv1;
                vec3 top, bottom;
                if (i == 1) top = vec3(0.0f, dc0, ds0);
                if (i == 2) top = vec3(ds1, -ds0 * c1 - sn0 * dc1, dc0 * c1 + c0 * dc1);
                if (has_mob(TYPES, MOB_BEAM) && type == MOB_BEAM && i < 2)
                    bottom = vec3(0.0f, 0.0f, -2.0f * extra[2] * (i == 0 ? qv0 : qv1));
                return sv(top, bottom);
            }
            break;
        case MOB_ELLIPSOID:  // the normal's rate
            if constexpr (has_mob(TYPES, MOB_ELLIPSOID)) {
                const vec3 nd = wp::cross(w_FM, s0);
                if (i == 0) return sv(vec3(), vec3(0.0f, -nd[2] * extra[1], nd[1] * extra[2]));
                if (i == 1) return sv(vec3(), vec3(nd[2] * extra[0], 0.0f, -nd[0] * extra[2]));
                return sv(vec3(), vec3(-nd[1] * extra[0], nd[0] * extra[1], 0.0f));
            }
            break;
        default:
            break;
    }
    return spatial_vector();
}

// The ELLIPSOID's N (u, the angular velocity in F, to its body-fixed x-y-z angles' rates), N^T and N^-1, at angles q
// (mobilizers.multiply_by_N, multiply_by_N_transpose, multiply_by_N_inv)
__device__ inline vec3 ellipsoid_N(const float* q, const vec3& u) {
    return mul_body_xyz_N(wp::vec2(wp::cos(q[0]), wp::cos(q[1])), wp::vec2(wp::sin(q[0]), wp::sin(q[1])),
                          1.0f / wp::cos(q[1]), u);
}
__device__ inline vec3 ellipsoid_NT(const float* q, const vec3& f) {
    return mul_body_xyz_NT(wp::vec2(wp::cos(q[0]), wp::cos(q[1])), wp::vec2(wp::sin(q[0]), wp::sin(q[1])),
                           1.0f / wp::cos(q[1]), f);
}
__device__ inline vec3 ellipsoid_N_inv(const float* q, const vec3& qdot) {
    return mul_body_xyz_N_inv(wp::vec2(wp::cos(q[0]), wp::cos(q[1])), wp::vec2(wp::sin(q[0]), wp::sin(q[1])), qdot);
}

// mobilizers.multiply_by_N: qdot[0..nq) of the mobilizer from its q and u
template <unsigned TYPES>
__device__ inline void multiply_by_N(int type, int ndof, const float* __restrict__ q, const float* qv, float* qdot) {
    if (has_mob(TYPES, MOB_ELLIPSOID) && type == MOB_ELLIPSOID) {
        const vec3 dq = ellipsoid_N(q, vec3(qv[0], qv[1], qv[2]));
        qdot[0] = dq[0];
        qdot[1] = dq[1];
        qdot[2] = dq[2];
    } else if (type == MOB_FREE || type == MOB_BALL) {
        wp::vec4 dq = quaternion_N_mul(quat(q[0], q[1], q[2], q[3]), vec3(qv[0], qv[1], qv[2]));
        qdot[0] = dq[0];
        qdot[1] = dq[1];
        qdot[2] = dq[2];
        qdot[3] = dq[3];
        if (type == MOB_FREE) {
            qdot[4] = qv[3];
            qdot[5] = qv[4];
            qdot[6] = qv[5];
        }
    } else {
#pragma unroll
        for (int i = 0; i < 6; ++i)
            if (i < ndof) qdot[i] = qv[i];
    }
}

}  // namespace bolt
