// Mobilizer kinematics of one body, mirroring bolt/_src/kinematics/mobilizers.py (calcX_FM,
// calc_across_joint_velocity_jacobian, calc_across_joint_velocity_jacobian_dot, multiply_by_N), and the custom-joint
// functions of bolt/_src/kinematics/custom_joints.py.
// Supported here: WORLD, WELD, FREE, PIN, SLIDER, BALL and CUSTOM (spec.check_supported rejects the others).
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

// mobilizers.calcX_FM. scratch: the custom joint's function values (in), or the slot-0 value of the other types (out)
__device__ inline transform calc_X_FM(int type, const float* __restrict__ q, const CustomAxes& cst, vec3* scratch) {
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
        default:  // WORLD, WELD
            return transform(vec3(), wp::quat_identity<float>());
    }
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
__device__ inline void calc_H_FM(int type, int ndof, const CustomAxes& cst, const vec3* scratch,
                                 spatial_vector* H_FM) {
    switch (type) {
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

// mobilizers.multiply_by_N: qdot[0..nq) of the mobilizer from its q and u
__device__ inline void multiply_by_N(int type, int ndof, const float* __restrict__ q, const float* qv, float* qdot) {
    if (type == MOB_FREE || type == MOB_BALL) {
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
