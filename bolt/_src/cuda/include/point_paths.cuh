// The fused muscle kernel's point paths (muscle_pt_group): their lengths and lengthening speeds, their forces on the
// bodies and on the moving points' coordinates, and their moment arms. One warp per world, its lanes over the world's
// paths, then over chunks of its bodies' sites and its bodies, with the bodies' poses and the sites' forces in the
// world's shared memory, summed in fixed orders instead of with atomics. Mirrors point_path.py (_compute_path_kernel,
// apply_muscle_force_to_bodies, _apply_unit_muscle_force_one_muscle_kernel, copy_ufrc_into_moment_arm), the sites'
// kinematics of position._site_local_to_global and velocity._site_global_velocity, and post.compute_muscle_moments.
//
// Included by muscle_kernel.cuh, after MusArgs and MusShared. The generated model header's point path tables
// (muscle_spec.PointPathSpec) are placeholders without point paths (NPT == 0), whose code is compiled out.
#pragma once

namespace bolt {

constexpr float COND_PATH_POINT_RANGE_TOL = 1.0e-5f;  // bolt.consts

// A world's bodies' poses and velocities, and its point path forces: each local site's (the sum of its segments'
// tension * direction), each moving point's generalized forces (per axis, its Jacobian row . its force) and the
// bodies' partial sums
struct PtShared {
    transform X_GB[mmodel::NB > 0 ? mmodel::NB : 1];
    spatial_vector V_GB[mmodel::NB > 0 ? mmodel::NB : 1];
    vec3 frc[mmodel::NPS > 0 ? mmodel::NPS : 1];
    float mov[mmodel::NMOV > 0 ? 3 * mmodel::NMOV : 1];
    spatial_vector part[mmodel::NCHUNK > 0 ? mmodel::NCHUNK : 1];  // the bodies' forces, per chunk of their sites
};

// With OBS, in the info staging's memory once the contraction is done: the local sites' positions in ground
struct PtObsShared {
    vec3 pos[mmodel::NPS > 0 ? mmodel::NPS : 1];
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
// path, from the active sites' positions and velocities in ground (velocity._site_global_velocity). Leaves each
// segment's direction at its second site in pt.frc (zero at the other sites), for pt_site_forces
__device__ inline void pt_paths(const MusArgs& a, int w, int lane, MusShared& s, PtShared& pt) {
    for (int p = lane; p < mmodel::NPT; p += 32) {
        const int k0 = mmodel::PT_LOC0[p], n = mmodel::PT_NUM[p];
        float length = 0.0f, velocity = 0.0f;
        bool first = true;  // no previous active site
        vec3 p1, v1;
        for (int k = k0; k < k0 + n; ++k) {
            pt.frc[k] = vec3();
            if (!site_is_active(a, s, k)) continue;
            const int b = mmodel::SITE_BODY[k];
            const transform X_GB = pt.X_GB[b];
            const quat R_GB = wp::transform_get_rotation(X_GB);
            mat33 jac;
            const vec3 rel = wp::quat_rotate(R_GB, site_station(a, w, k, R_GB, &jac));
            const vec3 p2 = wp::add(wp::transform_get_translation(X_GB), rel);
            const spatial_vector V_GB = pt.V_GB[b];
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
                    pt.frc[k] = direction;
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

// apply_moving_site_force of a path's moving points (its local sites k0..k0 + n): per axis, the Jacobian row . the
// point's force (pt.mov)
__device__ inline void pt_moving_forces(const MusArgs& a, int w, int k0, int n, PtShared& pt) {
    if constexpr (mmodel::NMOV > 0) {
        for (int k = k0; k < k0 + n; ++k) {
            const int t = mmodel::SITE_MOV[k];
            if (t < 0) continue;
            mat33 jac;
            site_station(a, w, k, wp::transform_get_rotation(pt.X_GB[mmodel::SITE_BODY[k]]), &jac);
            for (int i = 0; i < 3; ++i) pt.mov[3 * t + i] = wp::dot(jac_row(jac, i), pt.frc[k]);
        }
    }
}

// apply_muscle_force_to_bodies' forces, a lane per path: each active segment's tension * direction on its first site
// and minus that on its second, summed per site in pt.frc, in place of the directions pt_paths left there; then the
// moving points' generalized forces
__device__ inline void pt_site_forces(const MusArgs& a, int w, int lane, const MusShared& s, PtShared& pt) {
    for (int p = lane; p < mmodel::NPT; p += 32) {
        const int k0 = mmodel::PT_LOC0[p], n = mmodel::PT_NUM[p];
        const float tension = s.actuation[mmodel::PT_MUSCLE[p]];
        int k1 = -1;  // the previous active site
        for (int k = k0; k < k0 + n; ++k) {
            if (!site_is_active(a, s, k)) continue;
            const vec3 f = wp::mul(tension, pt.frc[k]);  // (zero for a degenerate segment)
            if (k1 >= 0) pt.frc[k1] = wp::add(pt.frc[k1], f);
            pt.frc[k] = wp::neg(f);
            k1 = k;
        }
        pt_moving_forces(a, w, k0, n, pt);
    }
}

// pt_site_forces for a unit tension (_apply_unit_muscle_force_one_muscle_kernel) from the sites' positions, which it
// stores in pos (zero for the inactive sites)
__device__ inline void pt_unit_forces(const MusArgs& a, int w, int lane, const MusShared& s, PtShared& pt, vec3* pos) {
    for (int p = lane; p < mmodel::NPT; p += 32) {
        const int k0 = mmodel::PT_LOC0[p], n = mmodel::PT_NUM[p];
        for (int k = k0; k < k0 + n; ++k) pt.frc[k] = vec3();
        int k1 = -1;  // the previous active site
        vec3 p1;
        for (int k = k0; k < k0 + n; ++k) {
            if (!site_is_active(a, s, k)) {
                pos[k] = vec3();
                continue;
            }
            const transform X_GB = pt.X_GB[mmodel::SITE_BODY[k]];
            const quat R_GB = wp::transform_get_rotation(X_GB);
            const vec3 p2 =
                wp::add(wp::transform_get_translation(X_GB), wp::quat_rotate(R_GB, site_station(a, w, k, R_GB)));
            pos[k] = p2;
            if (k1 >= 0) {
                const vec3 diff = wp::sub(p2, p1);
                const float dist = wp::length(diff);
                if (dist >= BOLT_MINVAL) {
                    const vec3 f = wp::div(diff, dist);
                    pt.frc[k1] = wp::add(pt.frc[k1], f);
                    pt.frc[k] = wp::sub(pt.frc[k], f);
                }
            }
            k1 = k;
            p1 = p2;
        }
        pt_moving_forces(a, w, k0, n, pt);
    }
}

// The bodies' muscle forces (body_F_muscle: the point paths are its only contributions, so it is assigned): the sites'
// forces and their moments about their body's origin, summed a chunk of a body's sites per lane, then a body's chunks
// per lane, in site order
__device__ inline void pt_body_forces(const MusArgs& a, int w, int lane, PtShared& pt) {
    for (int c = lane; c < mmodel::NCHUNK; c += 32) {
        const quat R_GB = wp::transform_get_rotation(pt.X_GB[mmodel::CHUNK_BODY[c]]);
        spatial_vector F;
        for (int j = mmodel::CHUNK_ADR[c]; j < mmodel::CHUNK_ADR[c + 1]; ++j) {
            const int k = mmodel::BODY_SITES[j];
            const vec3 f = pt.frc[k];
            const vec3 rel = wp::quat_rotate(R_GB, site_station(a, w, k, R_GB));
            F = wp::add(F, sv(wp::cross(rel, f), f));
        }
        pt.part[c] = F;
    }
    __syncwarp();
    for (int b = lane; b < mmodel::NB; b += 32) {
        spatial_vector F;
        for (int c = mmodel::BODY_CHUNK_ADR[b]; c < mmodel::BODY_CHUNK_ADR[b + 1]; ++c) F = wp::add(F, pt.part[c]);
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

// compute_muscle_moments of the point paths (their muscle_moment_arm rows, every coordinate), a lane per path: the
// generalized forces of a unit tension. Per body, J^T F for its dofs: the sites' forces and their moments about its
// origin, over the path's sites on its subtree (operators.multiply_by_jacobian_transpose shifts the bodies' forces up
// the tree), then N^-T (forces.ufrc_to_qfrc); plus the moving points' forces (copy_ufrc_into_moment_arm), and coupled
// on the coordinate couplers (constraints.couple_moment_arms)
__device__ inline void pt_moment_arms(const MusArgs& a, int w, int lane, const MusShared& s, PtShared& pt,
                                      PtObsShared& o) {
    pt_unit_forces(a, w, lane, s, pt, o.pos);
    __syncwarp();
    for (int p = lane; p < mmodel::NPT; p += 32) {
        const int k0 = mmodel::PT_LOC0[p], n = mmodel::PT_NUM[p];
        float* arm = a.muscle_moment_arm + (w * mmodel::NM + mmodel::PT_MUSCLE[p]) * mmodel::NQ;
        for (int b = 0; b < mmodel::NB; ++b) {
            const int ndof = mmodel::NDOF[b], dadr = mmodel::DADR[b];
            if (ndof == 0) continue;
            vec3 trq, frc;
            const unsigned sites = mmodel::SUBTREE[p * mmodel::NB + b];
            if (sites) {
                const vec3 origin = wp::transform_get_translation(pt.X_GB[b]);
                for (unsigned left = sites; left; left &= left - 1) {
                    const int k = k0 + __ffs(left) - 1;
                    const vec3 f = pt.frc[k];
                    trq = wp::add(trq, wp::cross(wp::sub(o.pos[k], origin), f));
                    frc = wp::add(frc, f);
                }
            }
            float uf[6];
#pragma unroll
            for (int i = 0; i < 6; ++i) {
                uf[i] = 0.0f;
                if (sites && i < ndof) {
                    const spatial_vector H = a.mob_H[w * mmodel::NV + dadr + i];
                    uf[i] = wp::dot(wp::spatial_top(H), trq) + wp::dot(wp::spatial_bottom(H), frc);
                }
            }
            multiply_by_N_inv_transpose(mmodel::TYPE[b], ndof, s.qpos + mmodel::QADR[b], uf, arm + mmodel::QADR[b]);
        }
        if constexpr (mmodel::NMOV > 0) {
            for (int k = k0; k < k0 + n; ++k) {
                const int t = mmodel::SITE_MOV[k];
                if (t >= 0)
                    for (int i = 0; i < 3; ++i) arm[mmodel::MOV_Q[3 * t + i]] += pt.mov[3 * t + i];
            }
        }
        // About an independent coordinate, its dependents move along at their slopes; about a dependent one, the
        // independent's per unit of its motion (kept at a zero slope)
        if constexpr (mmodel::NCPL > 0) {
            const vec3* fn = a.cst_fn_output + w * mmodel::NFN + mmodel::NFN - mmodel::NCPL;
            auto slope = [&](int k) { return a.coupler_scale[k] * fn[k][1]; };
            for (int k = 0; k < mmodel::NCPL; ++k) arm[mmodel::CPL_INDEP_Q[k]] += slope(k) * arm[mmodel::CPL_DEP_Q[k]];
            for (int k = 0; k < mmodel::NCPL; ++k)
                if (fabsf(slope(k)) > 1.0e-6f) arm[mmodel::CPL_DEP_Q[k]] = arm[mmodel::CPL_INDEP_Q[k]] / slope(k);
        }
    }
}

}  // namespace bolt
