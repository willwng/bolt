// The fused muscle kernel's point paths (muscle_pt_group): their lengths and lengthening speeds, their forces on the
// bodies and on the moving points' coordinates, and their moment arms. One warp per world, its lanes over the world's
// paths, then over its bodies, coordinates or dofs, with the sites' forces in the world's shared memory, summed in a
// fixed order instead of with atomics. Mirrors point_path.py (_compute_path_kernel, apply_muscle_force_to_bodies,
// _apply_unit_muscle_force_one_muscle_kernel, copy_ufrc_into_moment_arm), the sites' kinematics of
// position._site_local_to_global and velocity._site_global_velocity, and post.compute_muscle_moments.
//
// Included by muscle_kernel.cuh, after MusArgs and MusShared. The generated model header's point path tables
// (muscle_spec.PointPathSpec) are placeholders without point paths (NPT == 0), whose code is compiled out.
#pragma once

namespace bolt {

constexpr float COND_PATH_POINT_RANGE_TOL = 1.0e-5f;  // bolt.consts

// A world's point path forces: each local site's (the sum of its segments' tension * direction) and each moving point's
// generalized forces (per axis, its Jacobian row . its force)
struct PtShared {
    vec3 frc[mmodel::NPS > 0 ? mmodel::NPS : 1];
    float mov[mmodel::NMOV > 0 ? 3 * mmodel::NMOV : 1];
};

// With OBS, in the info staging's memory once the contraction is done: the local sites' positions in ground, and one
// path's moment arms in mobility (ufrc) and coordinate (qfrc) space
struct PtObsShared {
    vec3 pos[mmodel::NPS > 0 ? mmodel::NPS : 1];
    float ufrc[mmodel::NV > 0 ? mmodel::NV : 1];
    float qfrc[mmodel::NQ];
};

// point_path.site_is_active of local site k: a conditional point only within its coordinate's range
__device__ inline bool site_is_active(const MusArgs& a, const MusShared& s, int k) {
    if constexpr (mmodel::NCOND == 0) return true;
    const int q = mmodel::SITE_COND[k];
    if (q < 0) return true;
    const float x = s.qpos[q];
    const wp::vec2 range = a.site_cond_range[mmodel::SITE_ID[k]];
    return x >= range[0] - COND_PATH_POINT_RANGE_TOL && x <= range[1] + COND_PATH_POINT_RANGE_TOL;
}

// Local site k's location in its body's frame (position._site_local_to_global): a moving point's from its location
// functions, and if jac, the rows of its Jacobian (the derivatives of its ground position by the functions'
// coordinates). R_GB: its body's orientation
__device__ inline vec3 site_station(const MusArgs& a, int w, int k, const quat& R_GB, mat33* jac = nullptr) {
    const int site = mmodel::SITE_ID[k];
    if constexpr (mmodel::NMOV > 0) {
        const int t = mmodel::SITE_MOV[k];
        if (t >= 0) {
            const vec3* fn = a.cst_fn_output + w * mmodel::NFN;
            const vec3 fx = fn[mmodel::MOV_FN[3 * t]], fy = fn[mmodel::MOV_FN[3 * t + 1]],
                       fz = fn[mmodel::MOV_FN[3 * t + 2]];
            const transform X_BF = a.site_moving_X_BF[site];
            if (jac) {
                const mat33 R_GF = wp::quat_to_matrix(wp::mul(R_GB, wp::transform_get_rotation(X_BF)));
                const vec3 rows[3] = {wp::mul(fx[1], col3(R_GF, 0)), wp::mul(fy[1], col3(R_GF, 1)),
                                      wp::mul(fz[1], col3(R_GF, 2))};
                for (int i = 0; i < 3; ++i)
                    for (int j = 0; j < 3; ++j) jac->data[i][j] = rows[i][j];
            }
            return wp::transform_point(X_BF, vec3(fx[0], fy[0], fz[0]));
        }
    }
    return a.site_offset[site];
}

__device__ inline vec3 jac_row(const mat33& jac, int i) { return vec3(jac.data[i][0], jac.data[i][1], jac.data[i][2]); }

// _compute_path_kernel: the world's point paths' lengths and lengthening speeds (s.length, s.velocity), a lane per
// path, from the active sites' positions and velocities in ground (velocity._site_global_velocity)
__device__ inline void pt_paths(const MusArgs& a, int w, int lane, MusShared& s) {
    for (int p = lane; p < mmodel::NPT; p += 32) {
        const int k0 = mmodel::PT_LOC0[p], n = mmodel::PT_NUM[p];
        float length = 0.0f, velocity = 0.0f;
        bool first = true;  // no previous active site
        vec3 p1, v1;
        for (int k = k0; k < k0 + n; ++k) {
            if (!site_is_active(a, s, k)) continue;
            const int b = mmodel::SITE_BODY[k];
            const transform X_GB = a.mob_X_GB[w * mmodel::NB + b];
            const quat R_GB = wp::transform_get_rotation(X_GB);
            mat33 jac;
            const vec3 rel = wp::quat_rotate(R_GB, site_station(a, w, k, R_GB, &jac));
            const vec3 p2 = wp::add(wp::transform_get_translation(X_GB), rel);
            const spatial_vector V_GB = a.body_V_GB[w * mmodel::NB + b];
            vec3 v2 = wp::add(wp::spatial_bottom(V_GB), wp::cross(wp::spatial_top(V_GB), rel));
            if (mmodel::NMOV > 0 && mmodel::SITE_MOV[k] >= 0) {  // moving points also move relative to their body
                const int t = mmodel::SITE_MOV[k];
                for (int i = 0; i < 3; ++i)
                    v2 = wp::add(v2, wp::mul(jac_row(jac, i), s.qdot[mmodel::MOV_Q[3 * t + i]]));
            }
            if (!first) {
                const vec3 diff = wp::sub(p2, p1);
                const float dist = wp::length(diff);
                if (dist >= BOLT_MINVAL) {
                    const vec3 direction = wp::div(diff, dist);
                    length += dist;
                    velocity += wp::dot(wp::sub(v2, v1), direction);
                }
            }
            p1 = p2;
            v1 = v2;
            first = false;
        }
        const int m = mmodel::PT_MUSCLE[p];
        s.length[m] = length;
        s.velocity[m] = velocity;
    }
}

// apply_muscle_force_to_bodies' forces, a lane per path: each active segment's tension * direction on its first site
// and minus that on its second, summed per site (pt.frc), then the moving points' generalized forces
// (apply_moving_site_force, pt.mov). UNIT: for a unit tension (_apply_unit_muscle_force_one_muscle_kernel), also
// storing the sites' positions (pos: zero for the inactive ones)
template <bool UNIT>
__device__ inline void pt_site_forces(const MusArgs& a, int w, int lane, const MusShared& s, PtShared& pt, vec3* pos) {
    for (int p = lane; p < mmodel::NPT; p += 32) {
        const int k0 = mmodel::PT_LOC0[p], n = mmodel::PT_NUM[p];
        const float tension = UNIT ? 1.0f : s.actuation[mmodel::PT_MUSCLE[p]];
        for (int k = k0; k < k0 + n; ++k) pt.frc[k] = vec3();
        int k1 = -1;  // the previous active site
        vec3 p1;
        for (int k = k0; k < k0 + n; ++k) {
            if (!site_is_active(a, s, k)) {
                if constexpr (UNIT) pos[k] = vec3();
                continue;
            }
            const transform X_GB = a.mob_X_GB[w * mmodel::NB + mmodel::SITE_BODY[k]];
            const quat R_GB = wp::transform_get_rotation(X_GB);
            const vec3 p2 =
                wp::add(wp::transform_get_translation(X_GB), wp::quat_rotate(R_GB, site_station(a, w, k, R_GB)));
            if constexpr (UNIT) pos[k] = p2;
            if (k1 >= 0) {
                const vec3 diff = wp::sub(p2, p1);
                const float dist = wp::length(diff);
                if (dist >= BOLT_MINVAL) {
                    const vec3 f = wp::mul(tension, wp::div(diff, dist));
                    pt.frc[k1] = wp::add(pt.frc[k1], f);
                    pt.frc[k] = wp::sub(pt.frc[k], f);
                }
            }
            k1 = k;
            p1 = p2;
        }
        if constexpr (mmodel::NMOV > 0) {
            for (int k = k0; k < k0 + n; ++k) {
                const int t = mmodel::SITE_MOV[k];
                if (t < 0) continue;
                mat33 jac;
                site_station(a, w, k, wp::transform_get_rotation(a.mob_X_GB[w * mmodel::NB + mmodel::SITE_BODY[k]]),
                             &jac);
                for (int i = 0; i < 3; ++i) pt.mov[3 * t + i] = wp::dot(jac_row(jac, i), pt.frc[k]);
            }
        }
    }
}

// The bodies' muscle forces (body_F_muscle: the point paths are its only contributions, so it is assigned), a lane
// per body: its sites' forces and their moments about its origin, in site order
__device__ inline void pt_body_forces(const MusArgs& a, int w, int lane, const PtShared& pt) {
    for (int b = lane; b < mmodel::NB; b += 32) {
        spatial_vector F;
        const int j0 = mmodel::BODY_SITE_ADR[b], j1 = mmodel::BODY_SITE_ADR[b + 1];
        if (j0 < j1) {
            const quat R_GB = wp::transform_get_rotation(a.mob_X_GB[w * mmodel::NB + b]);
            for (int j = j0; j < j1; ++j) {
                const int k = mmodel::BODY_SITES[j];
                const vec3 f = pt.frc[k];
                const vec3 rel = wp::quat_rotate(R_GB, site_station(a, w, k, R_GB));
                F = wp::add(F, sv(wp::cross(rel, f), f));
            }
        }
        a.body_F_muscle[w * mmodel::NB + b] = F;
    }
}

// mobilizers.multiply_by_N_inv_transpose of one mobilizer: its coordinates' forces qf from its dofs' uf
__device__ inline void multiply_by_N_inv_transpose(int type, int ndof, const float* q, const float* uf, float* qf) {
    if (has_mob(mmodel::MOB_TYPES, MOB_ELLIPSOID) && type == MOB_ELLIPSOID) {  // math.mul_body_xyz_NInvT
        const float c0 = wp::cos(q[0]), c1 = wp::cos(q[1]), s0 = wp::sin(q[0]), s1 = wp::sin(q[1]);
        const float w0 = uf[0], w1 = uf[1], w2 = uf[2];
        qf[0] = w0;
        qf[1] = c0 * w1 + s0 * w2;
        qf[2] = s1 * w0 - s0 * c1 * w1 + c0 * c1 * w2;
    } else if ((has_mob(mmodel::MOB_TYPES, MOB_FREE) || has_mob(mmodel::MOB_TYPES, MOB_BALL)) &&
               (type == MOB_FREE || type == MOB_BALL)) {
        // math.calc_unnormalized_quaternion_N_inv (3x4) of the quaternion (x, y, z, w)
        const float e0 = 2.0f * q[3], e1 = 2.0f * q[0], e2 = 2.0f * q[1], e3 = 2.0f * q[2];
        const float n[3][4] = {{e0, -e3, e2, -e1}, {e3, e0, -e1, -e2}, {-e2, e1, e0, -e3}};
        wp::mat_t<3, 4, float> N_inv;
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 4; ++j) N_inv.data[i][j] = n[i][j];
        const wp::vec4 f = wp::mul(wp::transpose(N_inv), vec3(uf[0], uf[1], uf[2]));
        for (int i = 0; i < 4; ++i) qf[i] = f[i];
        if (type == MOB_FREE)
            for (int i = 0; i < 3; ++i) qf[4 + i] = uf[3 + i];
    } else {
        for (int i = 0; i < ndof; ++i) qf[i] = uf[i];
    }
}

// compute_muscle_moments of the point paths (their muscle_moment_arm rows, every coordinate), path by path: the
// generalized forces of a unit tension. J^T F a lane per dof: the sites' forces and their moments about the dof's
// body's origin, over the sites on its subtree (operators.multiply_by_jacobian_transpose shifts the bodies' forces up
// the tree); then N^-T a lane per body (forces.ufrc_to_qfrc), plus the moving points' forces
// (copy_ufrc_into_moment_arm), and coupled on the coordinate couplers (constraints.couple_moment_arms)
__device__ inline void pt_moment_arms(const MusArgs& a, int w, int lane, const MusShared& s, PtShared& pt,
                                      PtObsShared& o) {
    pt_site_forces<true>(a, w, lane, s, pt, o.pos);
    constexpr int NW = (mmodel::NB + 31) / 32, NDSLOT = mmodel::NV > 0 ? (mmodel::NV + 31) / 32 : 1;
    spatial_vector H[NDSLOT];  // the lane's dofs lane + 32 j: their Jacobians, bodies and bodies' origins
    int body[NDSLOT];
    vec3 origin[NDSLOT];
#pragma unroll
    for (int j = 0; j < NDSLOT; ++j) {
        const int d = lane + 32 * j;
        body[j] = d < mmodel::NV ? mmodel::DOF_BODY[d] : 0;
        if (d < mmodel::NV) {
            H[j] = a.mob_H[w * mmodel::NV + d];
            origin[j] = wp::transform_get_translation(a.mob_X_GB[w * mmodel::NB + body[j]]);
        }
    }
    __syncwarp();
#pragma unroll 1
    for (int p = 0; p < mmodel::NPT; ++p) {
        const int k0 = mmodel::PT_LOC0[p], n = mmodel::PT_NUM[p];
#pragma unroll
        for (int j = 0; j < NDSLOT; ++j) {
            const int d = lane + 32 * j;
            if (d >= mmodel::NV) continue;
            const unsigned bit = 1u << (body[j] % 32);
            vec3 trq, frc;
            for (int k = k0; k < k0 + n; ++k) {
                if (!(mmodel::ANC[mmodel::SITE_BODY[k] * NW + body[j] / 32] & bit)) continue;
                const vec3 f = pt.frc[k];
                trq = wp::add(trq, wp::cross(wp::sub(o.pos[k], origin[j]), f));
                frc = wp::add(frc, f);
            }
            o.ufrc[d] = wp::dot(wp::spatial_top(H[j]), trq) + wp::dot(wp::spatial_bottom(H[j]), frc);
        }
        __syncwarp();
        for (int b = lane; b < mmodel::NB; b += 32)
            multiply_by_N_inv_transpose(mmodel::TYPE[b], mmodel::NDOF[b], s.qpos + mmodel::QADR[b],
                                        o.ufrc + mmodel::DADR[b], o.qfrc + mmodel::QADR[b]);
        __syncwarp();
        if ((mmodel::NMOV > 0 || mmodel::NCPL > 0) && lane == 0) {
            if constexpr (mmodel::NMOV > 0) {
                for (int k = k0; k < k0 + n; ++k) {
                    const int t = mmodel::SITE_MOV[k];
                    if (t >= 0)
                        for (int i = 0; i < 3; ++i) o.qfrc[mmodel::MOV_Q[3 * t + i]] += pt.mov[3 * t + i];
                }
            }
            // About an independent coordinate, its dependents move along at their slopes; about a dependent one, the
            // independent's per unit of its motion (kept at a zero slope)
            const vec3* fn = a.cst_fn_output + w * mmodel::NFN + mmodel::NFN - mmodel::NCPL;
            auto slope = [&](int k) { return a.coupler_scale[k] * fn[k][1]; };
            for (int k = 0; k < mmodel::NCPL; ++k)
                o.qfrc[mmodel::CPL_INDEP_Q[k]] += slope(k) * o.qfrc[mmodel::CPL_DEP_Q[k]];
            for (int k = 0; k < mmodel::NCPL; ++k)
                if (fabsf(slope(k)) > 1.0e-6f) o.qfrc[mmodel::CPL_DEP_Q[k]] = o.qfrc[mmodel::CPL_INDEP_Q[k]] / slope(k);
        }
        __syncwarp();
        float* arm = a.muscle_moment_arm + (w * mmodel::NM + mmodel::PT_MUSCLE[p]) * mmodel::NQ;
        for (int q = lane; q < mmodel::NQ; q += 32) arm[q] = o.qfrc[q];
        __syncwarp();
    }
}

}  // namespace bolt
