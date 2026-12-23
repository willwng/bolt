// The fused skeleton kernels: for the kinematics one warp per world, lane l owns bodies l, l + 32, ... (its slots
// k < NSLOT: one up to 32 bodies); for the dynamics DYN_WPW worlds per warp (dyn_world). The tree is swept one level at
// a time (a lane's bodies of the level in order) with a __syncwarp() between levels and the values other lanes read
// (parent and child poses, velocities, inertias) in the world's shared memory. Every Data field the replaced Warp
// kernels write is written, with the same values,
// except the articulated-body intermediates nothing else reads (body_P, body_PPlus, body_eps, body_zPlus), and the
// outputs only the observations read, which only the OBSERVE variants write (kin_kernel<true>, dyn_world<true>).
//
// Include after the generated model header, which defines namespace model: the sizes (NB, NQ, NV, NLEV, NFN, NCST,
// NSCR, WPB, NSLOT; the dynamics' DYN_WPW, DYN_WARPS, NDI), the level offsets LEV_OFF, LEV_BEGIN into the bodies
// listed level by level LEV_BODY (LEV_IDENTITY: the bodies are numbered so, and LEV_BODY is unused; a scene's bodies
// are numbered object by object) and the widest level's bodies LEV_MAXW, and the per-body tables LEVEL, PARENT, TYPE, QADR,
// DADR, NDOF, CST, FREE_ON_GROUND, DYN_BODY (DynBody), children lists (ABA: the Model's body_children, CHILD_I their
// indices in their level; SUB: by parent id, including the roots under ground), the function counts, the set of
// mobilizer types MOB_TYPES, and the coordinate couplers' (NCPL, their functions the last NCPL) coordinates' and dofs'
// addresses CPL_INDEP_Q, CPL_INDEP_D, CPL_DEP_Q, CPL_DEP_D, and the number of moving path point functions the substeps
// write (NMOVFN, before the couplers').
#pragma once

#include <type_traits>

#include "aba.cuh"
#include "mobilizers.cuh"

namespace bolt {

// Kinematics arguments: Model tables and Data fields, in the order args.py packs them
struct KinArgs {
    // Data in (out: the projection's dependent coordinates and speeds)
    const bool* integration_done;
    float* qpos;
    float* qvel;
    // Model: custom-joint functions
    const int* linear_fn_adr;
    const int* linear_fn_qpos_adr;
    const wp::vec2* linear_fn_mb;
    const int* const_fn_adr;
    const float* const_fn_c;
    const int* poly_fn_adr;
    const int* poly_fn_qpos_adr;
    const float* poly_fn_coeff;
    const int* poly_fn_coeff_adr;
    const int* poly_fn_coeff_num;
    const int* spline_fn_adr;
    const int* spline_fn_qpos_adr;
    const vec3* spline_fn_xy_y2s;
    const int* spline_fn_xys_adr;
    const int* spline_fn_xys_num;
    const vec3* cst_txfm_axes;
    const int* cst_txfm_dof;
    // Model: bodies
    const transform* mob_X_PF;
    const transform* mob_X_MB;
    const vec3* mob_extra_info;
    const float* body_mass;
    const vec3* body_mass_center;
    const mat33* body_unit_inertia;
    // Data out (position)
    vec3* cst_fn_output;
    vec3* mob_scratch;
    transform* mob_X_FM;
    transform* mob_X_PB;
    transform* mob_X_GB;
    spatial_vector* mob_H_FM;
    spatial_vector* mob_H;
    vec3* mob_phi;
    vec3* body_COM_G;
    SpatialInertia* body_Mk_G;
    vec3* subtree_com;
    float* subtree_mass;
    // Data out (velocity)
    float* qdot;
    spatial_vector* body_V_FM;
    spatial_vector* body_V_PB_G;
    spatial_vector* body_V_GB;
    spatial_vector* mob_HDot_FM;
    spatial_vector* mob_HDot;
    spatial_vector* body_VD_PB_G;
    spatial_vector* body_gyro_force;
    spatial_vector* mob_coriolis_acc;
    spatial_vector* body_total_coriolis_acc;
    spatial_vector* body_total_centrifugal_force;
    // Model: coordinate couplers (the projection's)
    const float* coupler_scale;
};

// Dynamics arguments
struct DynArgs {
    // Data in
    const bool* integration_done;
    const float* ufrc_total;
    const spatial_vector* body_F;
    const SpatialInertia* body_Mk_G;
    const vec3* mob_phi;
    const spatial_vector* mob_H;
    const spatial_vector* mob_coriolis_acc;
    const spatial_vector* body_gyro_force;
    const float* actual_step_size;  // (implicit damping)
    const mat66* body_C_contact;    // (implicit friction damping)
    // Model
    const float* dof_armature;
    const float* dof_damping;  // (implicit damping)
    // Data out. Not the articulated-body intermediates body_P, body_PPlus, body_eps and body_zPlus, which only the
    // per-stage kernels read: here they stay in registers and shared memory
    spatial_vector* mob_G;
    spatial_vector* mob_DI;
    spatial_vector* body_articulated_centrifugal_force;
    float* qacc;
    spatial_vector* body_A_GB;
    // Coordinate couplers: Data in, Model
    const float* qvel;
    const vec3* cst_fn_output;
    const float* coupler_scale;
    float* coupler_rhs;  // primal multipliers for an observed solve
};

// Loops over the tree levels from begin, root to tips (for_levels) or tips to begin (for_levels_down), calling f(l)
// with the warp synchronized after each level. Not unrolled: an unrolled sweep inlines the per-body work once per
// level, and the code outgrows the instruction cache
template <typename F> __device__ __forceinline__ void for_levels(int begin, F&& f) {
#pragma unroll 1
    for (int l = begin; l < model::NLEV; ++l) {
        f(l);
        __syncwarp();
    }
}
template <typename F> __device__ __forceinline__ void for_levels_down(int begin, F&& f) {
#pragma unroll 1
    for (int l = model::NLEV - 1; l >= begin; --l) {
        f(l);
        __syncwarp();
    }
}

// Stores N values from shared to global memory, the warp's lanes strided over their words: coalesced, where each lane
// storing its own value would stride the warp's stores by sizeof(T). Unrolled, so the stores don't wait on each
// other's loads. After a __syncwarp (src from other lanes)
template <int N, typename T> __device__ inline void warp_store(T* dst, const T* src, int lane) {
    static_assert(sizeof(T) % 4 == 0, "warp_store copies 4-byte words");
    constexpr int n = N * int(sizeof(T) / 4);
    const float* from = reinterpret_cast<const float*>(src);
    float* to = reinterpret_cast<float*>(dst);
#pragma unroll
    for (int i = 0; i < n; i += 32)
        if (i + lane < n) to[i + lane] = from[i + lane];
}

// The per-body outputs of each stage, staged for warp_store
struct KinPosOut {
    SpatialInertia Mk[model::NB];
    vec3 phi[model::NB];
};
struct KinVelOut {
    spatial_vector gyro[model::NB];
    spatial_vector coriolis[model::NB];
};

struct KinShared {
    transform X_GB[model::NB];
    spatial_vector V_GB[model::NB];
    spatial_vector H_FM[model::NV > 0 ? model::NV : 1];  // the Jacobians, from the position to the velocity stage
    spatial_vector H[model::NV > 0 ? model::NV : 1];
    // What is alive in turn: the custom-joint function values (until the mobilizers have them), the position
    // stage's outputs, the subtree sums, the velocity stage's outputs, the total coriolis accelerations
    union {
        vec3 fn[model::NCST * 6 > 0 ? model::NCST * 6 : 1];
        KinPosOut pos;
        struct {
            vec3 com[model::NB];
            float mass[model::NB];
        } sub;
        KinVelOut vel;
        spatial_vector tca[model::NB];
    };
};

// A world's dynamics in shared memory: the per-dof arrays, copied in (H, ufrc) or out (G, DI, qacc) by the world's
// lanes at once, so the sweeps never wait on global memory, and what the sweeps pass between levels. A body's P+ and
// z+ are stored shifted to its parent (by its phi), so siblings shift in parallel and the parent only adds them up (the
// same operations as the per-stage kernels, where the parent shifts each child), by the body's index in its level, in
// the row of its level's parity: a level's sweep reads its children's row and overwrites the other one, whose values
// its parents' level has read (and likewise the accelerations A, from the root). Small: the worlds a multiprocessor
// runs at once share its shared memory
struct DynShared {
    static constexpr int NCPL = model::NCPL > 0 ? model::NCPL : 1;
    spatial_vector H[model::NV];
    spatial_vector G[model::NV];
    float DI[model::NDI > 0 ? model::NDI : 1];  // a body's ndof^2 floats (store_nn) at its DynBody::diadr
    float eps[model::NV];  // the generalized forces ufrc, replaced by eps in the inward pass
    float qacc[model::NV];
    // The P+ until the inward pass is done, then the coordinate couplers' solves (dyn_world): for each coupler k,
    // Y_k = M^-1 G^T e_k (eps_k until its outward pass) and its body accelerations A_k, then each coupler's scale
    // f'(q_indep) and the multipliers
    union {
        ArticulatedInertia PPlus[2][model::LEV_MAXW];
        struct {
            spatial_vector A[NCPL][model::NB];
            float Y[NCPL][model::NV];
            float scale_df[NCPL];
            float lambda[NCPL];
        } cpl;
    };
    spatial_vector zPlus[2][model::LEV_MAXW];
    spatial_vector A[2][model::LEV_MAXW];  // the outward pass's accelerations
};

// Evaluates every function (custom joints, moving sites, couplers), lanes strided over each kind, keeping the
// custom-joint ones in shared memory and writing the couplers' (the projection and the dynamics read them), the
// moving path points' if the point paths have any (the muscles read them) and, if OBS, all the others to
// cst_fn_output. custom_joints.evaluate_cst_functions
template <bool OBS> __device__ inline void eval_functions(const KinArgs& a, int w, int lane, KinShared& s) {
    const float* q = a.qpos + w * model::NQ;
    vec3* out = a.cst_fn_output + w * model::NFN;
    auto put = [&](int fid, const vec3& v) {
        if (OBS || (model::NCPL > 0 && fid >= model::NFN - model::NCPL) ||
            (model::NMOVFN > 0 && fid >= model::NFN - model::NCPL - model::NMOVFN))
            out[fid] = v;
        if (fid < model::NCST * 6) s.fn[fid] = v;
    };
    for (int i = lane; i < model::NLINFN; i += 32) {
        wp::vec2 mb = a.linear_fn_mb[i];
        put(a.linear_fn_adr[i], eval_linear(mb[0], mb[1], q[a.linear_fn_qpos_adr[i]]));
    }
    for (int i = lane; i < model::NCONSTFN; i += 32) put(a.const_fn_adr[i], vec3(a.const_fn_c[i], 0.0f, 0.0f));
    for (int i = lane; i < model::NPOLYFN; i += 32)
        put(a.poly_fn_adr[i], eval_poly(a.poly_fn_coeff + a.poly_fn_coeff_adr[i], a.poly_fn_coeff_num[i],
                                        q[a.poly_fn_qpos_adr[i]]));
    for (int i = lane; i < model::NSPLINEFN; i += 32)
        put(a.spline_fn_adr[i], eval_spline(a.spline_fn_xy_y2s + a.spline_fn_xys_adr[i], a.spline_fn_xys_num[i],
                                            q[a.spline_fn_qpos_adr[i]]));
}

// constraints.project: q_dep = scale f(q_indep), u_dep = scale f'(q_indep) u_indep, from the couplers' functions
// (eval_functions wrote them), lanes strided over the couplers. No coupler's independent coordinate is another's
// dependent one (create_model.pack_couplers), so the order doesn't matter
__device__ inline void project(const KinArgs& a, int w, int lane) {
    float* u = a.qvel + w * model::NV;
    for (int k = lane; k < model::NCPL; k += 32) {
        const vec3 fn = a.cst_fn_output[w * model::NFN + model::NFN - model::NCPL + k];
        const float scale = a.coupler_scale[k];
        a.qpos[w * model::NQ + model::CPL_DEP_Q[k]] = scale * fn[0];
        u[model::CPL_DEP_D[k]] = scale * fn[1] * u[model::CPL_INDEP_D[k]];
    }
}

// A lane's body in its slot k: b = lane + 32 k, and its model constants (zeros past the last body, active = false)
struct Body {
    int b, lev, type, qadr, dadr, ndof, cid, pid;
    bool active;
};

__device__ inline Body body_of(int lane, int k) {
    Body y;
    y.b = lane + 32 * k;
    y.active = y.b < model::NB;
    y.lev = y.active ? model::LEVEL[y.b] : -1;
    y.type = 0, y.qadr = 0, y.dadr = 0, y.ndof = 0, y.cid = -1, y.pid = 0;
    if (y.active) {
        y.type = model::TYPE[y.b], y.qadr = model::QADR[y.b], y.dadr = model::DADR[y.b], y.ndof = model::NDOF[y.b];
        y.cid = model::CST[y.b], y.pid = model::PARENT[y.b];
    }
    return y;
}

// Calls f(k) for each of a lane's slots k, in order (one slot up to 32 bodies)
template <typename F> __device__ __forceinline__ void for_slots(F&& f) {
#pragma unroll
    for (int k = 0; k < model::NSLOT; ++k) f(k);
}

// Per-body position state the velocity stage reuses (the Jacobians are in shared memory)
struct BodyPos {
    vec3 r_MB_F;  // X_MB's translation in F
    vec3 phi;
    SpatialInertia Mk;
    vec3 scratch[6];
    vec3 extra;  // mob_extra_info (BEAM, ELLIPSOID)
    CustomAxes cst;
};

__device__ inline void load_custom_axes(const KinArgs& a, int cid, CustomAxes& cst) {
#pragma unroll
    for (int i = 0; i < 6; ++i) {
        cst.ax[i] = cid >= 0 ? a.cst_txfm_axes[cid * 6 + i] : vec3();
        cst.dof[i] = cid >= 0 ? a.cst_txfm_dof[cid * 6 + i] : -1;
    }
}

// realize_position's skeleton kernels: evaluate_cst_functions, prepare_cst_joint, calc_mobilizer_X_FM,
// calc_body_transforms, joint_velocity_jacobian, joint_independent_kinematics, com_pos (OBS: see kin_kernel).
// PROJECT: realize_position's project onto the coordinate couplers, then the functions of the projected coordinates
template <bool OBS, bool PROJECT>
__device__ inline void kin_position(const KinArgs& a, int w, int lane, KinShared& s, BodyPos (&bps)[model::NSLOT]) {
    eval_functions<OBS>(a, w, lane, s);
    __syncwarp();
    if constexpr (PROJECT && model::NCPL > 0) {
        project(a, w, lane);
        __syncwarp();
        eval_functions<OBS>(a, w, lane, s);
        __syncwarp();
    }
    Body ys[model::NSLOT];
    for_slots([&](int k) { ys[k] = body_of(lane, k); });

    // Mobilizer transforms and across-joint Jacobians (lane-local), and X_PB
    transform X_FMs[model::NSLOT], X_PBs[model::NSLOT];
    for_slots([&](int k) {
        const auto [b, lev, type, qadr, dadr, ndof, cid, pid, active] = ys[k];
        BodyPos& bp = bps[k];
        load_custom_axes(a, cid, bp.cst);
        if constexpr (has_mob(model::MOB_TYPES, MOB_BEAM) || has_mob(model::MOB_TYPES, MOB_ELLIPSOID))
            bp.extra = active ? a.mob_extra_info[b] : vec3();
        transform& X_FM = X_FMs[k];
        if (active) {
            vec3* scratch_out = a.mob_scratch + (w * model::NB + b) * model::NSCR;
#pragma unroll
            for (int i = 0; i < 6; ++i) bp.scratch[i] = vec3();
            if (type == MOB_CUSTOM) {
                // _fetch_fn_into_cst
#pragma unroll
                for (int i = 0; i < 3; ++i) {
                    vec3 rot = s.fn[6 * cid + i], trans = s.fn[6 * cid + 3 + i];
                    bp.scratch[SCR_ROT_F][i] = rot[0];
                    bp.scratch[SCR_ROT_DF][i] = rot[1];
                    bp.scratch[SCR_ROT_D2F][i] = rot[2];
                    bp.scratch[SCR_TRANS_F][i] = trans[0];
                    bp.scratch[SCR_TRANS_DF][i] = trans[1];
                    bp.scratch[SCR_TRANS_D2F][i] = trans[2];
                }
                if constexpr (OBS && model::NSCR >= 6) {
#pragma unroll
                    for (int i = 0; i < 6; ++i) scratch_out[i] = bp.scratch[i];
                }
            }
            X_FM = calc_X_FM<model::MOB_TYPES>(type, a.qpos + w * model::NQ + qadr, bp.extra, bp.cst, bp.scratch);
            if (OBS && model::NSCR >= 1 && has_mob(model::MOB_TYPES & ANGLE_MOBS, type))
                scratch_out[0] = bp.scratch[0];
            if (OBS) a.mob_X_FM[w * model::NB + b] = X_FM;
            spatial_vector H_FM[6];
            calc_H_FM<model::MOB_TYPES>(type, ndof, bp.extra, bp.cst, bp.scratch, H_FM);
#pragma unroll
            for (int i = 0; i < 6; ++i)
                if (i < ndof) {
                    s.H_FM[dadr + i] = H_FM[i];
                    if (OBS) a.mob_H_FM[w * model::NV + dadr + i] = H_FM[i];
                }
        }

        // Body transforms (_body_transforms): X_PB lane-parallel, then X_GB level by level
        transform& X_PB = X_PBs[k];
        X_PB = wp::transform_identity<float>();
        if (active && b > 0) {
            transform X_PF = model::FREE_ON_GROUND[b] ? wp::transform_identity<float>() : a.mob_X_PF[b];
            X_PB = wp::mul(wp::mul(X_PF, X_FM), a.mob_X_MB[b]);
        }
        if (OBS && active) a.mob_X_PB[w * model::NB + b] = X_PB;
    });
    if (lane == 0) s.X_GB[0] = wp::transform_identity<float>();
    __syncwarp();
    for_levels(1, [&](int l) {
        for_slots([&](int k) {
            const auto [b, lev, type, qadr, dadr, ndof, cid, pid, active] = ys[k];
            if (active && lev == l) s.X_GB[b] = wp::mul(s.X_GB[pid], X_PBs[k]);
        });
    });
    warp_store<model::NB>(a.mob_X_GB + w * model::NB, s.X_GB, lane);

    vec3 coms[model::NSLOT];  // (OBS)
    for_slots([&](int k) {
        const auto [b, lev, type, qadr, dadr, ndof, cid, pid, active] = ys[k];
        BodyPos& bp = bps[k];
        if (!active) return;
        const transform X_GP = s.X_GB[pid];
        const transform X_GB = s.X_GB[b];
        // H_PB_G (_parent_to_child_joint_velocity_jacobian_in_ground)
        quat R_GF = wp::mul(wp::transform_get_rotation(X_GP), wp::transform_get_rotation(a.mob_X_PF[b]));
        bp.r_MB_F =
            wp::quat_rotate(wp::transform_get_rotation(X_FMs[k]), wp::transform_get_translation(a.mob_X_MB[b]));
#pragma unroll
        for (int i = 0; i < 6; ++i)
            if (i < ndof) {
                const spatial_vector H_FM_i = s.H_FM[dadr + i];
                spatial_vector H_MB_F = sv(vec3(), wp::neg(wp::cross(bp.r_MB_F, wp::spatial_top(H_FM_i))));
                const spatial_vector H_i = rotate_spatial_vec(R_GF, wp::add(H_FM_i, H_MB_F));
                s.H[dadr + i] = H_i;
            }
        // _joint_independent_kinematics (not ground)
        if (b > 0) {
            bp.phi = wp::quat_rotate(wp::transform_get_rotation(X_GP), wp::transform_get_translation(X_PBs[k]));
            quat R_GB = wp::transform_get_rotation(X_GB);
            mat33 G_Bo_G = reexpress_inertia(a.body_unit_inertia[b], wp::quat_inverse(R_GB));
            vec3 p_BBc_G = wp::quat_rotate(R_GB, a.body_mass_center[b]);
            bp.Mk.m = a.body_mass[b];
            bp.Mk.p = p_BBc_G;
            bp.Mk.G = G_Bo_G;
            s.pos.phi[b] = bp.phi;
            s.pos.Mk[b] = bp.Mk;
            if (OBS) {
                coms[k] = wp::add(wp::transform_get_translation(X_GB), p_BBc_G);
                a.body_COM_G[w * model::NB + b] = coms[k];
            }
        } else if (OBS) {
            coms[k] = a.body_COM_G[w * model::NB];
        }
    });
    __syncwarp();
    warp_store<model::NV>(a.mob_H + w * model::NV, s.H, lane);
    // (not the ground's: never written)
    warp_store<model::NB - 1>(a.mob_phi + w * model::NB + 1, s.pos.phi + 1, lane);
    warp_store<model::NB - 1>(a.body_Mk_G + w * model::NB + 1, s.pos.Mk + 1, lane);
    if constexpr (!OBS) return;
    __syncwarp();
    for_slots([&](int k) {
        const int b = ys[k].b;
        if (ys[k].active) {
            s.sub.com[b] = wp::mul(coms[k], a.body_mass[b]);
            s.sub.mass[b] = a.body_mass[b];
        }
    });
    __syncwarp();

    // Subtree centers of mass, deepest level first (_subtree_com: a parent adds its children in decreasing id order)
    for_levels_down(0, [&](int l) {
        for_slots([&](int k) {
            const auto [b, lev, type, qadr, dadr, ndof, cid, pid, active] = ys[k];
            if (active && lev == l) {
                vec3 c = s.sub.com[b];
                float m = s.sub.mass[b];
                for (int j = model::SUB_ADR[b + 1] - 1; j >= model::SUB_ADR[b]; --j) {
                    int child = model::SUB_CHILDREN[j];
                    c = wp::add(c, s.sub.com[child]);
                    m = m + s.sub.mass[child];
                }
                if (b == 0 && model::GROUND_SELF_PARENT) {  // ground is its own parent: it adds itself last
                    c = wp::add(c, c);
                    m = m + m;
                }
                s.sub.com[b] = c;
                s.sub.mass[b] = m;
            }
        });
    });
    for_slots([&](int k) {
        const int b = ys[k].b;
        if (ys[k].active) {
            float m = s.sub.mass[b];
            vec3 c = s.sub.com[b];
            if (m != 0.0f) c = wp::div(c, m);
            a.subtree_com[w * model::NB + b] = c;
            a.subtree_mass[w * model::NB + b] = m;
        }
    });
}

// Per-body velocity state between the velocity stage's sweeps
struct BodyVel {
    float qv[6];
    spatial_vector V_PB_G, gyro, A;
};

// realize_velocity's skeleton kernels: calc_q_dot, compute_body_velocities, joint_velocity_jacobian_dot,
// compute_parent_to_child_accelerations, joint_independent_kinematics_vel (gyroscopic, coriolis, centrifugal)
template <bool OBS>
__device__ inline void kin_velocity(const KinArgs& a, int w, int lane, KinShared& s,
                                    const BodyPos (&bps)[model::NSLOT]) {
    Body ys[model::NSLOT];
    for_slots([&](int k) { ys[k] = body_of(lane, k); });
    BodyVel bvs[model::NSLOT];
    spatial_vector V_FMs[model::NSLOT];
    for_slots([&](int k) {
        const auto [b, lev, type, qadr, dadr, ndof, cid, pid, active] = ys[k];
        float* qv = bvs[k].qv;
#pragma unroll
        for (int i = 0; i < 6; ++i) qv[i] = (active && i < ndof) ? a.qvel[w * model::NV + dadr + i] : 0.0f;
        const spatial_vector* H_FM = s.H_FM + dadr;
        const spatial_vector* H = s.H + dadr;
        const float* u = a.qvel + w * model::NV + dadr;

        spatial_vector &V_FM = V_FMs[k], &V_PB_G = bvs[k].V_PB_G;
        if (active) {
            // qdot = N u
            float qd[7];
            multiply_by_N<model::MOB_TYPES>(type, ndof, a.qpos + w * model::NQ + qadr, qv, qd);
            int nq = model::NQPOS[b];
#pragma unroll
            for (int i = 0; i < 7; ++i)
                if (i < nq) a.qdot[w * model::NQ + qadr + i] = qd[i];
            // _compute_body_velocities
#pragma unroll 1
            for (int i = 0; i < ndof; ++i) {
                V_FM = wp::add(V_FM, wp::mul(H_FM[i], u[i]));
                V_PB_G = wp::add(V_PB_G, wp::mul(H[i], u[i]));
            }
            if (OBS) {
                a.body_V_FM[w * model::NB + b] = V_FM;
                a.body_V_PB_G[w * model::NB + b] = V_PB_G;
            }
            if (b == 0) s.V_GB[0] = a.body_V_GB[w * model::NB];  // never written: keeps its (zero) value
        }
    });
    __syncwarp();

    // V_GB, level by level (_compute_body_velocities_in_ground)
    for_levels(1, [&](int l) {
        for_slots([&](int k) {
            const auto [b, lev, type, qadr, dadr, ndof, cid, pid, active] = ys[k];
            if (active && lev == l)
                s.V_GB[b] = wp::add(multiply_phi_transpose(bps[k].phi, s.V_GB[pid]), bvs[k].V_PB_G);
        });
    });
    warp_store<model::NB>(a.body_V_GB + w * model::NB, s.V_GB, lane);

    for_slots([&](int k) {
        const auto [b, lev, type, qadr, dadr, ndof, cid, pid, active] = ys[k];
        const BodyPos& bp = bps[k];
        BodyVel& bv = bvs[k];
        const float* qv = bv.qv;
        const spatial_vector* H_FM = s.H_FM + dadr;
        const spatial_vector* H = s.H + dadr;
        const float* u = a.qvel + w * model::NV + dadr;
        spatial_vector VD_PB_G;
        if (active && b > 0) {
            // _gyroscopic_forces
            vec3 w_GB = wp::spatial_top(s.V_GB[b]);
            bv.gyro = wp::mul(bp.Mk.m,
                              sv(wp::cross(w_GB, wp::mul(bp.Mk.G, w_GB)), wp::cross(w_GB, wp::cross(w_GB, bp.Mk.p))));
            s.vel.gyro[b] = bv.gyro;
        }
        if (!active) return;
        // HDot_FM (_across_joint_velocity_jacobian_dot) and HDot_PB_G
        // (_parent_to_child_joint_velocity_jacobian_in_ground_dot), a column at a time
        const bool custom = type == MOB_CUSTOM;
        HDotContext hc;
        if (custom) hc = hdot_context(bp.cst, bp.scratch, qv[0], qv[1], H_FM[0], ndof > 1 ? H_FM[1] : spatial_vector(),
                                      ndof);
        const transform X_GP = s.X_GB[pid];
        quat R_GF = wp::mul(wp::transform_get_rotation(X_GP), wp::transform_get_rotation(a.mob_X_PF[b]));
        vec3 w_GF = wp::spatial_top(s.V_GB[pid]);
        const vec3 r_MB_F = bp.r_MB_F;
        vec3 w_FM = wp::spatial_top(V_FMs[k]);
        vec3 w_FM_x_r_MB_f = wp::cross(w_FM, r_MB_F);
#pragma unroll 1
        for (int i = 0; i < ndof; ++i) {
            const float qv_i = u[i];
            const spatial_vector HDot_FM_i =
                custom ? hdot_column(hc, bp.cst, bp.scratch, qv_i, i)
                       : angles_hdot_column<model::MOB_TYPES>(type, bp.extra, bp.scratch[0], qv[0], qv[1], w_FM, i);
            if (OBS) a.mob_HDot_FM[w * model::NV + dadr + i] = HDot_FM_i;
            const spatial_vector H_FM_i = H_FM[i], H_i = H[i];
            vec3 H_FM_i_0 = wp::spatial_top(H_FM_i), HDot_FM_i_0 = wp::spatial_top(HDot_FM_i);
            spatial_vector HDot_MB_F_i =
                sv(vec3(), wp::sub(wp::neg(wp::cross(r_MB_F, HDot_FM_i_0)), wp::cross(w_FM_x_r_MB_f, H_FM_i_0)));
            vec3 H_i_0 = wp::spatial_top(H_i), H_i_1 = wp::spatial_bottom(H_i);
            spatial_vector HDot_i = wp::add(rotate_spatial_vec(R_GF, wp::add(HDot_FM_i, HDot_MB_F_i)),
                                            sv(wp::cross(w_GF, H_i_0), wp::cross(w_GF, H_i_1)));
            if (OBS) a.mob_HDot[w * model::NV + dadr + i] = HDot_i;
            // _compute_parent_to_child_accelerations
            VD_PB_G = wp::add(VD_PB_G, wp::mul(HDot_i, qv_i));
        }
        if (OBS) a.body_VD_PB_G[w * model::NB + b] = VD_PB_G;

        if (b > 0) {
            // _coriolis_acceleration's own part (every velocity is known: no level sweep)
            spatial_vector V_GB = s.V_GB[b], V_GP = s.V_GB[pid];
            vec3 w_GP = wp::spatial_top(V_GP);
            bv.A = sv(wp::spatial_top(VD_PB_G),
                      wp::add(wp::spatial_bottom(VD_PB_G),
                              wp::cross(w_GP, wp::sub(wp::spatial_bottom(V_GB), wp::spatial_bottom(V_GP)))));
            s.vel.coriolis[b] = bv.A;
        }
    });
    __syncwarp();
    warp_store<model::NB - 1>(a.body_gyro_force + w * model::NB + 1, s.vel.gyro + 1, lane);
    warp_store<model::NB - 1>(a.mob_coriolis_acc + w * model::NB + 1, s.vel.coriolis + 1, lane);
    if constexpr (!OBS) return;
    __syncwarp();
    if (lane == 0) s.tca[0] = a.body_total_coriolis_acc[w * model::NB];  // never written
    __syncwarp();

    // Total coriolis accelerations, level by level (_coriolis_acceleration)
    for_levels(1, [&](int l) {
        for_slots([&](int k) {
            const auto [b, lev, type, qadr, dadr, ndof, cid, pid, active] = ys[k];
            if (active && lev == l) {
                spatial_vector tca = wp::add(multiply_phi_transpose(bps[k].phi, s.tca[pid]), bvs[k].A);
                s.tca[b] = tca;
                a.body_total_coriolis_acc[w * model::NB + b] = tca;
            }
        });
    });

    // _centrifugal_forces (not ground)
    for_slots([&](int k) {
        const int b = ys[k].b;
        if (ys[k].active && b > 0)
            a.body_total_centrifugal_force[w * model::NB + b] =
                wp::add(multiply_spatial_inertia(bps[k].Mk, s.tca[b]), bvs[k].gyro);
    });
}

// The kinematics of a world (lane: its bodies lane + 32 k, s: the world's shared memory): realize_position's and
// realize_velocity's skeleton kernels
template <bool OBS, bool PROJECT>
__device__ inline void kin_world(const KinArgs& a, int w, int lane, KinShared& s) {
    BodyPos bps[model::NSLOT];
    kin_position<OBS, PROJECT>(a, w, lane, s, bps);
    __syncwarp();
    kin_velocity<OBS>(a, w, lane, s, bps);
}

// OBS: every output. Otherwise (the substeps) only what the later stages read: qdot, mob_X_GB, body_V_GB and the
// moving path points' cst_fn_output (muscles), mob_X_GB and body_V_GB (forces), mob_H, mob_phi, body_Mk_G,
// mob_coriolis_acc, body_gyro_force and the couplers' cst_fn_output (dynamics). PROJECT: first projects qpos and qvel
// onto the coordinate couplers (kin_position)
template <bool OBS, bool PROJECT = false> __device__ inline void kin_kernel(const KinArgs& a, int nworld) {
    // Raw storage: the Warp types have constructors, which __shared__ variables can't run
    static_assert(sizeof(KinShared) * model::WPB <= 48 * 1024, "skeleton_spec's WPB: too much shared memory");
    __shared__ __align__(16) unsigned char storage[sizeof(KinShared) * model::WPB];
    const int w = blockIdx.x * model::WPB + threadIdx.x / 32;
    if (w >= nworld || a.integration_done[w]) return;  // uniform per warp
    kin_world<OBS, PROJECT>(a, w, threadIdx.x % 32, reinterpret_cast<KinShared*>(storage)[threadIdx.x / 32]);
}

// --- dynamics ---

template <int N> constexpr bool has_dof_count = (model::DOF_MASK & (1u << N)) != 0;
template <int N> constexpr bool propagate = (model::CHILD_DOF_MASK & (1u << N)) != 0;

// One body's ABI step, dispatched on its dof count (h: the implicit damping's step)
__device__ inline ArticulatedInertia abi_dispatch(int ndof, const ArticulatedInertia& P, const spatial_vector* H,
                                                  const float* arm, const float* damp, float h, spatial_vector* G,
                                                  float* DI) {
    constexpr bool ID = model::IMPLICIT_DAMPING;
    if (has_dof_count<1> && ndof == 1) return abi_body<1, ID, propagate<1>>(P, H, arm, damp, h, G, DI);
    if (has_dof_count<2> && ndof == 2) return abi_body<2, ID, propagate<2>>(P, H, arm, damp, h, G, DI);
    if (has_dof_count<3> && ndof == 3) return abi_body<3, ID, propagate<3>>(P, H, arm, damp, h, G, DI);
    if (has_dof_count<4> && ndof == 4) return abi_body<4, ID, propagate<4>>(P, H, arm, damp, h, G, DI);
    if (has_dof_count<6> && ndof == 6) return abi_body<6, ID, propagate<6>>(P, H, arm, damp, h, G, DI);
    return abi_body_nodof(P);
}

// inertia._initialize_articulated_inertia's implicit contact damping: the body's contact damping matrix scaled by the
// step h, as an articulated inertia (its blocks [[J, F], [., M]])
__device__ inline ArticulatedInertia contact_damping_inertia(float h, const mat66& C) {
    mat33 J, F, unused, M;
    extract_33_blocks(wp::mul(h, C), J, F, unused, M);
    ArticulatedInertia out;
    out.M = M;
    out.J = J;
    out.F = F;
    return out;
}

__device__ inline spatial_vector inward_dispatch(int ndof, const spatial_vector& z, const float* f,
                                                 const spatial_vector* H, const spatial_vector* G,
                                                 spatial_vector& eps) {
    if (has_dof_count<1> && ndof == 1) return udot_inward<1>(z, f, H, G, eps);
    if (has_dof_count<2> && ndof == 2) return udot_inward<2>(z, f, H, G, eps);
    if (has_dof_count<3> && ndof == 3) return udot_inward<3>(z, f, H, G, eps);
    if (has_dof_count<4> && ndof == 4) return udot_inward<4>(z, f, H, G, eps);
    if (has_dof_count<6> && ndof == 6) return udot_inward<6>(z, f, H, G, eps);
    eps = spatial_vector();
    return z;
}

__device__ inline spatial_vector outward_dispatch(int ndof, const spatial_vector& APlus, const spatial_vector& eps,
                                                  const spatial_vector& a, const spatial_vector* H,
                                                  const spatial_vector* G, const float* DI, float* udot) {
    if (has_dof_count<1> && ndof == 1) return udot_outward<1>(APlus, eps, a, H, G, DI, udot);
    if (has_dof_count<2> && ndof == 2) return udot_outward<2>(APlus, eps, a, H, G, DI, udot);
    if (has_dof_count<3> && ndof == 3) return udot_outward<3>(APlus, eps, a, H, G, DI, udot);
    if (has_dof_count<4> && ndof == 4) return udot_outward<4>(APlus, eps, a, H, G, DI, udot);
    if (has_dof_count<6> && ndof == 6) return udot_outward<6>(APlus, eps, a, H, G, DI, udot);
    return wp::add(APlus, a);  // H udot = 0
}

// The dynamics' warps: DYN_WPW worlds each (DYN_LPW lanes per world), so the level sweeps, a few bodies wide, keep more
// lanes busy than one world could. A world's lane j has the bodies j, j + DYN_LPW, ... of each level in the sweeps, and
// of the whole tree in the per-body work
constexpr int DYN_LPW = 32 / model::DYN_WPW;
static_assert(DYN_LPW * model::DYN_WPW == 32, "skeleton_spec's DYN_WPW: a power of two");

// The lane index of a done world's lanes: past every loop's end, so they only join the warp's synchronizations
constexpr int NO_LANE = 1 << 20;

// A body's constants in the sweeps, from one load of model::DYN_BODY: its dofs, its DI's address (DynShared::DI), its
// children's (ABA_CHILDREN), its parent's index in its level
struct DynBody {
    int b, i, dadr, ndof, diadr, ch_begin, ch_end, parent_i;  // (i: b's index in its level)
};

// Calls f(y) for the bodies y of level l of a world's lane j
template <typename F> __device__ __forceinline__ void for_level_bodies(int l, int j, F&& f) {
    const int begin = model::LEV_BEGIN[l], end = model::LEV_BEGIN[l + 1];
#pragma unroll 1
    for (int i = j; i < end - begin; i += DYN_LPW) {
        const int b = model::LEV_IDENTITY ? begin + i : model::LEV_BODY[begin + i];
        const int4 t = model::DYN_BODY[b];
        f(DynBody{b, i, t.x, t.y & 0xff, t.y >> 8, t.z & 0xffff, t.z >> 16, t.w});
    }
}

// Copies the N elements of a world's array, the world's lanes (j) striding over its floats (coalesced). Unrolled, so
// all the loads are in flight at once
template <int N, typename T>
__device__ inline void world_copy(T* __restrict__ dst, const T* __restrict__ src, int j) {
    static_assert(sizeof(T) % sizeof(float) == 0, "world_copy copies floats");
    constexpr int n = N * int(sizeof(T) / sizeof(float));
    float* d = reinterpret_cast<float*>(dst);
    const float* s = reinterpret_cast<const float*>(src);
#pragma unroll
    for (int i = 0; i < n; i += DYN_LPW)
        if (i + j < n) d[i + j] = s[i + j];
}

// A body's eps (s: its dofs' entries), zero-padded
__device__ inline spatial_vector load_eps(const float* s, int ndof) {
    spatial_vector e;
#pragma unroll
    for (int i = 0; i < 6; ++i) e[i] = i < ndof ? s[i] : 0.0f;
    return e;
}
__device__ inline void store_eps(float* s, int ndof, const spatial_vector& e) {
#pragma unroll
    for (int i = 0; i < 6; ++i)
        if (i < ndof) s[i] = e[i];
}

// Solve M x = rhs with the current H, G and packed DI, no bias forces, and a stationary ground (B[0] = 0).
// x holds eps until the outward sweep. B is the body response, in shared memory for couplers or global for gradients.
template <typename RHS>
__device__ inline void solve_mass(const DynArgs& a, int w, int j, DynShared& s, float* x, spatial_vector* B,
                                  RHS&& rhs) {
    for_levels_down(1, [&](int l) {
        for_level_bodies(l, j, [&](const DynBody& y) {
            const int dadr = y.dadr;
            float f[6];
#pragma unroll
            for (int r = 0; r < 6; ++r) f[r] = r < y.ndof ? rhs(dadr + r) : 0.0f;
            spatial_vector z;
            for (int ch = y.ch_begin; ch < y.ch_end; ++ch)
                z = wp::add(z, s.zPlus[(l + 1) & 1][model::CHILD_I[ch]]);
            spatial_vector eps;
            spatial_vector zPlus = inward_dispatch(y.ndof, z, f, s.H + dadr, s.G + dadr, eps);
            store_eps(x + dadr, y.ndof, eps);
            if (l > 1) s.zPlus[l & 1][y.i] = multiply_phi(a.mob_phi[w * model::NB + y.b], zPlus);
        });
    });
    for_levels(1, [&](int l) {
        for_level_bodies(l, j, [&](const DynBody& y) {
            const int dadr = y.dadr;
            spatial_vector APlus =
                multiply_phi_transpose(a.mob_phi[w * model::NB + y.b], B[model::PARENT[y.b]]);
            B[y.b] = outward_dispatch(y.ndof, APlus, load_eps(x + dadr, y.ndof), spatial_vector(),
                                      s.H + dadr, s.G + dadr, s.DI + y.diadr, x + dadr);
        });
    });
}

// Project the primal acceleration (C a = b) or the adjoint (C lambda = 0) using the same Schur complement.
template <bool OBSERVE, bool ADJOINT>
__device__ inline void correct_couplers(const DynArgs& a, int w, int j, DynShared& s, spatial_vector* body_acc,
                                        float* multipliers) {
    if constexpr (model::NCPL > 0) {
        // constraints.constrain_accelerations (the P+ are done: s.cpl is free). Y_k: the solve of the generalized
        // force G^T e_k (1 on the dependent dof, -scale f'(q_indep) on the independent one) with no bias forces and the
        // ground still, reusing G and DI
        constexpr int NCPL = DynShared::NCPL;
        const vec3* fn = a.cst_fn_output + w * model::NFN + model::NFN - NCPL;  // (the couplers' functions come last)
        for (int k = j; k < NCPL; k += DYN_LPW) s.cpl.scale_df[k] = a.coupler_scale[k] * fn[k][1];
        if (j == 0) {
#pragma unroll 1
            for (int k = 0; k < NCPL; ++k) s.cpl.A[k][0] = spatial_vector();
        }
        __syncwarp();
#pragma unroll 1
        for (int k = 0; k < NCPL; ++k) {
            const int dep = model::CPL_DEP_D[k], indep = model::CPL_INDEP_D[k];
            solve_mass(a, w, j, s, s.cpl.Y[k], s.cpl.A[k], [&](int i) {
                return i == dep ? 1.0f : i == indep ? -s.cpl.scale_df[k] : 0.0f;
            });
        }
        // (G Y) lambda = G udot_0 - b, the bias b = scale f''(q_indep) u_indep^2, by _coupler_solve's Gaussian
        // elimination (G M^-1 G^T is symmetric positive definite: no pivoting), on one lane
        if (j == 0) {
            const float* u = a.qvel + w * model::NV;
            float GY[NCPL][NCPL], rhs[NCPL];
#pragma unroll
            for (int k = 0; k < NCPL; ++k) {
                const int dep = model::CPL_DEP_D[k], indep = model::CPL_INDEP_D[k];
                const float sdf = s.cpl.scale_df[k];
#pragma unroll
                for (int i = 0; i < NCPL; ++i) GY[k][i] = s.cpl.Y[i][dep] - sdf * s.cpl.Y[i][indep];
                rhs[k] = s.qacc[dep] - sdf * s.qacc[indep];
                if constexpr (!ADJOINT) rhs[k] -= a.coupler_scale[k] * fn[k][2] * u[indep] * u[indep];
            }
#pragma unroll
            for (int p = 0; p < NCPL; ++p)
#pragma unroll
                for (int r = p + 1; r < NCPL; ++r) {
                    const float factor = GY[r][p] / GY[p][p];
#pragma unroll
                    for (int c = p; c < NCPL; ++c) GY[r][c] = GY[r][c] - factor * GY[p][c];
                    rhs[r] = rhs[r] - factor * rhs[p];
                }
#pragma unroll
            for (int p = NCPL - 1; p >= 0; --p) {
                float x = rhs[p];
#pragma unroll
                for (int c = p + 1; c < NCPL; ++c) x -= GY[p][c] * rhs[c];
                s.cpl.lambda[p] = rhs[p] = x / GY[p][p];
                if constexpr (OBSERVE) multipliers[w * NCPL + p] = rhs[p];
            }
        }
        __syncwarp();
        // udot = udot_0 - Y lambda, and likewise the bodies' accelerations
        for (int i = j; i < model::NV; i += DYN_LPW) {
            float x = s.qacc[i];
#pragma unroll 1
            for (int k = 0; k < NCPL; ++k) x -= s.cpl.lambda[k] * s.cpl.Y[k][i];
            s.qacc[i] = x;
        }
        if (OBSERVE) {  // (the outward pass's lane wrote the body's body_A_GB)
            for (int l = 1; l < model::NLEV; ++l)
                for_level_bodies(l, j, [&](const DynBody& y) {
                    spatial_vector& A = body_acc[w * model::NB + y.b];
#pragma unroll 1
                    for (int k = 0; k < NCPL; ++k) A = wp::sub(A, wp::mul(s.cpl.lambda[k], s.cpl.A[k][y.b]));
                });
        }
        __syncwarp();
    }
}

// The articulated-body solve of a world (j: its lane, NO_LANE for a done world's, s: its shared memory):
// realize_articulated_body_inertia, then calc_udot's solve_udot, then, with coordinate couplers,
// constraints.constrain_accelerations. Writes qacc; with OBSERVE also the intermediates only the user API and
// post-processing read (mob_G, mob_DI, body_articulated_centrifugal_force, body_A_GB, coupler_rhs). With
// implicit damping (model::IMPLICIT_DAMPING, IMPLICIT_FRICTION_DAMPING): for a step of
// implicit_step_scale * actual_step_size. The ground (body 0, the only body of level 0) has no dofs and no parent: the
// sweeps skip it
template <bool OBSERVE>
__device__ inline void dyn_world(const DynArgs& a, int w, int j, DynShared& s, float implicit_step_scale) {
    float h = 0.0f;  // the implicit damping's step
    if constexpr (model::IMPLICIT_DAMPING || model::IMPLICIT_FRICTION_DAMPING)
        if (j != NO_LANE) h = a.actual_step_size[w] * implicit_step_scale;
    world_copy<model::NV>(s.H, a.mob_H + w * model::NV, j);
    world_copy<model::NV>(s.eps, a.ufrc_total + w * model::NV, j);
    if (j == 0) s.A[0][0] = a.body_A_GB[w * model::NB];  // the ground's: -gravity without explicit gravity
    __syncwarp();

    // Deepest level first, a body after its children: the inertias (_initialize_articulated_inertia: M, + h C with
    // implicit friction damping; then add the children's P+, then P+, G, DI: _articulated_inertia_body), then
    // _articulated_body_velocity and the inward pass (_udot_inward_body: z = c - F, add the children's z+, then eps,
    // z+). The levels' P+ and z+ alternate between two rows of the world's shared memory
    for_levels_down(1, [&](int l) {
        for_level_bodies(l, j, [&](const DynBody& y) {
            const int bw = w * model::NB + y.b, dadr = y.dadr;
            ArticulatedInertia P = spatial_to_articulated(a.body_Mk_G[bw]);
            if constexpr (model::IMPLICIT_FRICTION_DAMPING)
                P = articulated_add(P, contact_damping_inertia(h, a.body_C_contact[bw]));
            for (int ch = y.ch_begin; ch < y.ch_end; ++ch)
                P = articulated_add(P, s.PPlus[(l + 1) & 1][model::CHILD_I[ch]]);
            ArticulatedInertia PPlus = abi_dispatch(y.ndof, P, s.H + dadr, a.dof_armature + dadr, a.dof_damping + dadr,
                                                    h, s.G + dadr, s.DI + y.diadr);
            const vec3 phi = a.mob_phi[bw];
            if (l > 1) s.PPlus[l & 1][y.i] = articulated_shift(PPlus, phi);
            spatial_vector c = wp::add(articulated_mul(P, a.mob_coriolis_acc[bw]), a.body_gyro_force[bw]);
            if (OBSERVE) a.body_articulated_centrifugal_force[bw] = c;
            spatial_vector z = wp::sub(c, a.body_F[bw]);
            for (int ch = y.ch_begin; ch < y.ch_end; ++ch) z = wp::add(z, s.zPlus[(l + 1) & 1][model::CHILD_I[ch]]);
            spatial_vector eps;
            spatial_vector zPlus = inward_dispatch(y.ndof, z, s.eps + dadr, s.H + dadr, s.G + dadr, eps);
            store_eps(s.eps + dadr, y.ndof, eps);
            if (l > 1) s.zPlus[l & 1][y.i] = multiply_phi(phi, zPlus);
        });
    });

    // Outward pass (_udot_outward_body)
    for_levels(1, [&](int l) {
        for_level_bodies(l, j, [&](const DynBody& y) {
            const int bw = w * model::NB + y.b, dadr = y.dadr;
            const spatial_vector coriolis = a.mob_coriolis_acc[bw];
            spatial_vector APlus = multiply_phi_transpose(a.mob_phi[bw], s.A[(l - 1) & 1][y.parent_i]);
            const spatial_vector A = outward_dispatch(y.ndof, APlus, load_eps(s.eps + dadr, y.ndof), coriolis,
                                                      s.H + dadr, s.G + dadr, s.DI + y.diadr, s.qacc + dadr);
            s.A[l & 1][y.i] = A;
            if (OBSERVE) a.body_A_GB[bw] = A;
        });
    });

    correct_couplers<OBSERVE, false>(a, w, j, s, a.body_A_GB, a.coupler_rhs);
    world_copy<model::NV>(a.qacc + w * model::NV, s.qacc, j);
    if (OBSERVE) {
        world_copy<model::NV>(a.mob_G + w * model::NV, s.G, j);
        for (int l = 1; l < model::NLEV; ++l)  // DI's columns, zero-padded
            for_level_bodies(l, j, [&](const DynBody& y) {
                for (int i = 0; i < y.ndof; ++i) {
                    spatial_vector col;
                    for (int r = 0; r < y.ndof; ++r) col[r] = s.DI[y.diadr + i * y.ndof + r];
                    a.mob_DI[w * model::NV + y.dadr + i] = col;
                }
            });
    }
}

template <bool OBSERVE>
__device__ inline void dyn_kernel(const DynArgs& a, int nworld, float implicit_step_scale) {
    constexpr int NW = model::DYN_WARPS * model::DYN_WPW;  // the block's worlds
    static_assert(sizeof(DynShared) * NW <= 48 * 1024, "skeleton_spec's DYN_WARPS: too much shared memory");
    __shared__ __align__(16) unsigned char storage[sizeof(DynShared) * NW];
    const int i = threadIdx.x / DYN_LPW, w = blockIdx.x * NW + i;
    const bool live = w < nworld && !a.integration_done[w];
    if (__all_sync(0xffffffffu, !live)) return;  // (uniform per warp)
    dyn_world<OBSERVE>(a, w, live ? threadIdx.x % DYN_LPW : NO_LANE, reinterpret_cast<DynShared*>(storage)[i],
                       implicit_step_scale);
}

}  // namespace bolt
