// The fused muscle kernel uses WPB warps per block. Small batches of function paths can use the entire block
// for one world during integration. Otherwise each warp owns a world. The block's lanes run over the function-path
// muscles of its worlds (paths, moment arms), then each warp's lanes over its world's point paths (point_paths.cuh),
// then over its muscles (activation, contraction), then over its point paths' sites and bodies (body forces) and over
// its coordinates (generalized muscle forces), summed in fixed orders instead of with atomics. The world's
// coordinates and the path results stay in shared memory. Mirrors function_path.muscle_fn_path,
// point_path.muscle_point_path, activation.activation_dynamics, contraction.contraction_dynamics,
// function_path.apply_muscle_force_fn and point_path.apply_muscle_force_pt, and with OBS the point paths' moment arms
// of post.compute_muscle_moments. With DYN, also what the adaptive Euler attempts read of the fiber states' derivatives
// beyond their values (FiberStep), for the integrator options that need it.
//
// Include after the generated model header (namespace mmodel: NM, NQ, WPB, NFNE, ACTIVATION_DGF, the coordinate-sorted
// force entries QF_ADR / QF_MUSCLE, the contraction order ORDER and the point path tables) and the integrator options
// (namespace imodel, pipeline.py). The generated source then defines fn_paths().
#pragma once

#include <type_traits>

#include "muscles.cuh"

namespace bolt {

struct MusArgs {
    // Data in
    const int* nintegrating;
    const bool* integration_done;
    const float* qpos;
    const float* qdot;
    const float* m_excitations;
    const float* m_act;
    const float* m_state;
    uint32_t* rng_state;
    // Model
    const MuscleMetadata* muscle_metadata;
    // Data out
    float* muscle_length;
    float* muscle_velocity;
    float* muscle_moment_arm;
    MuscleLengthInfo* muscle_length_info;
    FiberVelocityInfo* muscle_velocity_info;
    MuscleDynamicsInfo* muscle_dynamics_info;
    float* m_act_dot;
    float* m_state_dot;
    float* muscle_actuation;
    float* muscle_passive_length_multiplier;
    float* muscle_active_length_multiplier;
    float* muscle_active_velocity_multiplier;
    float* muscle_actuation_active;
    float* muscle_actuation_passive;
    float* muscle_norm_fiber_length;
    float* muscle_norm_fiber_velocity;
    float* qfrc_muscle;
    // Point paths: Data in, Model, Data out
    const transform* mob_X_GB;
    const spatial_vector* body_V_GB;
    const spatial_vector* mob_H;  // (the moment arms)
    const vec3* cst_fn_output;  // (moving points, couplers)
    const vec3* site_offset;
    const transform* site_moving_X_BF;
    const wp::vec2* site_cond_range;
    const float* coupler_scale;
    spatial_vector* body_F_muscle;
    // The integrator's (the pipeline's array; null when no option needs it)
    FiberStep* fiber_step;
};

// Whether the attempt kernels read the fiber states' FiberStep: the linearly implicit fiber update's J and sdot_t
constexpr bool FIBER_STEP = imodel::LINEARLY_IMPLICIT_FIBERS;

struct MusShared {
    bool active;  // the world is in range and still integrating
    float qpos[mmodel::NQ];
    float qdot[mmodel::NQ];
    float length[mmodel::NM];
    float velocity[mmodel::NM];
    float actuation[mmodel::NM];
    // The moment arms per force entry (a function path's coordinate), the entries sorted by coordinate
    float entry[mmodel::NFNE > 0 ? mmodel::NFNE : 1];
};

// The muscles' MuscleParams (load_muscle_params' rows), which bolt_muscle_params computes from the Model's
// muscle_metadata when the pipeline is built (reinitialize_model rebuilds it after the metadata change)
__device__ float4 muscle_params_table[MUSCLE_ROWS * mmodel::NM];

// With OBS: one round's (32 muscles') info structs, copied out as contiguous words: stored field by field from each
// lane, the array-of-structs rows would scatter every store over 32 records
struct MusInfoShared {
    MuscleLengthInfo li[32];
    FiberVelocityInfo vi[32];
    MuscleDynamicsInfo di[32];
};

}  // namespace bolt

#include "point_paths.cuh"  // (on MusArgs and MusShared)

namespace bolt {

// Copies n consecutive structs from shared to global memory word by word, the warp's lanes over the words. skip: a
// word index within the struct to leave as it is in global memory (-1: none)
template <typename T>
__device__ inline void copy_out(const T* __restrict__ src, T* __restrict__ dst, int n, int lane, int skip = -1) {
    static_assert(sizeof(T) % 4 == 0, "word copy");
    constexpr int W = sizeof(T) / 4;
    const uint32_t* s = reinterpret_cast<const uint32_t*>(src);
    uint32_t* d = reinterpret_cast<uint32_t*>(dst);
    for (int t = lane; t < n * W; t += 32)
        if (t % W != skip) d[t] = s[t];
}

// Copies n consecutive structs from global to shared memory word by word, the warp's lanes over the words
template <typename T> __device__ inline void copy_in(const T* __restrict__ src, T* __restrict__ dst, int n, int lane) {
    static_assert(sizeof(T) % 4 == 0, "word copy");
    const uint32_t* s = reinterpret_cast<const uint32_t*>(src);
    uint32_t* d = reinterpret_cast<uint32_t*>(dst);
    for (int t = lane; t < n * int(sizeof(T) / 4); t += 32) d[t] = s[t];
}

// Stores one function-path muscle's path quantities (_compute_path_kernel's outputs; the length and velocity reach
// global memory from the contraction loop, with DYN). fn: the muscle's column of its group's table (rows of stride n:
// its id, then its coordinates, then its force entries' positions). The moment arms reach global memory only with OBS
template <bool OBS>
__device__ inline void store_fn_path(const MusArgs& a, int w, MusShared& s, const int* fn, int n, int dim,
                                     float length, const float* df_dq) {
    const int m = fn[0];
    float velocity = 0.0f;
    float* arm = a.muscle_moment_arm + (w * mmodel::NM + m) * mmodel::NQ;
    for (int i = 0; i < dim; ++i) {
        const int q = fn[(1 + i) * n];
        if constexpr (OBS) arm[q] = -df_dq[i];
        s.entry[fn[(1 + dim + i) * n]] = -df_dq[i];
        velocity += df_dq[i] * s.qdot[q];
    }
    s.length[m] = length;
    s.velocity[m] = velocity;
}

// Generated: the function paths of the block's worlds (sh[0..WPB)), group by group of (dimension, order). The block's
// warps share them: each lane evaluates one (world, muscle) of a group, so the groups of a few muscles fill warps too
template <bool OBS> __device__ void fn_paths(const MusArgs& a, int w0, int warp, int lane, MusShared* sh);
template <bool OBS> __device__ void fn_paths_split(const MusArgs& a, int w0, int warp, int lane, MusShared* sh);

// DYN: the outputs the dynamics read (paths, activation and fiber derivatives, actuation) and the muscle forces
// (qfrc_muscle, and with point paths body_F_muscle). OBS: the observations only the user API and post-processing read
// (moment arms, the length, velocity and dynamics infos, the force multipliers and parts). The integrators' substeps
// run DYN only, then one OBS pass after the step writes the observations of its final state. The OBS pass leaves the
// dynamics outputs alone: rerunning DYN would add the forces twice, and its rounding (another compilation of the same
// code, with other fused multiply-adds) would make them differ from the ones the step used where the muscle curves are
// ill-conditioned. pt: the point paths' forces; pt_obs (with OBS) aliases info
template <bool DYN, bool OBS, bool SPLIT = false>
__device__ inline void muscles_world(const MusArgs& a, int w, int lane, MusShared& s, MusInfoShared* info,
                                     PtShared* pt, PtObsShared* pt_obs) {
    // Activation and contraction dynamics in id order with OBS (whose info staging copies
    // out 32 consecutive muscles), else in mmodel::ORDER, where the rigid tendons (no fiber velocity solve) come last,
    // so fewer rounds mix the two branches
    constexpr int stride = SPLIT ? 32 * mmodel::WPB : 32;
    for (int base = 0; base < mmodel::NM; base += stride) {
        if (base + lane < mmodel::NM) {
            const int m = OBS ? base + lane : mmodel::ORDER[base + lane];
            const int i = w * mmodel::NM + m;
            const MuscleParams mm = load_muscle_params(muscle_params_table, mmodel::NM, m);
            const float length = s.length[m], velocity = s.velocity[m];
            const float activation = a.m_act[i];
            const float excitation = a.m_excitations[i];
            float activation_dot = 0.0f;
            if constexpr (DYN) {
                a.muscle_length[i] = length;
                a.muscle_velocity[i] = velocity;
                activation_dot = mmodel::ACTIVATION_DGF
                                     ? activation_derivative_dgf(activation, excitation, mm.activation_time_const,
                                                                 mm.deactivation_time_const,
                                                                 mm.activation_dynamics_smoothing)
                                     : activation_derivative_millard(activation, excitation, mm.activation_time_const,
                                                                     mm.deactivation_time_const);
                a.m_act_dot[i] = activation_dot;
            }

            ContractionOut o = contraction(mm, length, velocity, activation, a.m_state[i], a.rng_state);
            if constexpr (OBS) {
                MuscleLengthInfo& li = info->li[lane];  // every field but fiber_state_clamped
                li.fiber_length = o.li.fiber_length;
                li.fiber_length_along_tendon = o.li.fiber_length_along_tendon;
                li.norm_fiber_length = o.li.norm_fiber_length;
                li.tendon_length = o.li.tendon_length;
                li.norm_tendon_length = o.li.norm_tendon_length;
                li.tendon_strain = o.li.tendon_strain;
                li.pennation_angle = o.li.pennation_angle;
                li.cos_pennation_angle = o.li.cos_pennation_angle;
                li.sin_pennation_angle = o.li.sin_pennation_angle;
                li.fiber_passive_force_length_multiplier = o.li.fiber_passive_force_length_multiplier;
                li.fiber_active_force_length_multiplier = o.li.fiber_active_force_length_multiplier;
                li.tendon_force_multiplier = o.li.tendon_force_multiplier;
                info->vi[lane] = o.vi;
                info->di[lane] = o.di;
            }

            // _set_state
            if constexpr (DYN) {
                a.muscle_actuation[i] = o.di.tendon_force;
                s.actuation[m] = o.di.tendon_force;
                a.m_state_dot[i] = mm.ignore_tendon_compliance ? 0.0f : o.vi.fiber_velocity / mm.optimal_fiber_length;
            }
            if constexpr (DYN && FIBER_STEP) {  // (a rigid tendon has no fiber state)
                if (!mm.ignore_tendon_compliance) {
                    FiberStep f{};
                    if constexpr (imodel::LINEARLY_IMPLICIT_FIBERS) {
                        const wp::vec2 jt = fiber_state_jacobian(mm, o, activation, activation_dot, velocity);
                        f.jac = jt[0];
                        f.dot_t = jt[1];
                    }
                    a.fiber_step[i] = f;
                }
            }
            if constexpr (OBS) {
                a.muscle_norm_fiber_length[i] = o.li.norm_fiber_length;
                a.muscle_norm_fiber_velocity[i] = o.vi.fiber_velocity / mm.optimal_fiber_length;
                a.muscle_passive_length_multiplier[i] = o.li.fiber_passive_force_length_multiplier;
                a.muscle_active_length_multiplier[i] = o.li.fiber_active_force_length_multiplier;
                a.muscle_active_velocity_multiplier[i] = o.vi.fiber_force_velocity_multiplier;
                a.muscle_actuation_passive[i] = mm.max_isometric_force * o.li.fiber_passive_force_length_multiplier;
                a.muscle_actuation_active[i] = o.di.active_fiber_force;
            }
        }
        __syncwarp();
        if constexpr (OBS) {
            const int n = min(32, mmodel::NM - base), i0 = w * mmodel::NM + base;
            copy_out(info->li, a.muscle_length_info + i0, n, lane, offsetof(MuscleLengthInfo, fiber_state_clamped) / 4);
            copy_out(info->vi, a.muscle_velocity_info + i0, n, lane);
            copy_out(info->di, a.muscle_dynamics_info + i0, n, lane);
            __syncwarp();
        }
    }

    if constexpr (SPLIT) __syncthreads();  // actuation is consumed by all warps

    // The point paths' forces on their sites, then on the bodies (body_F_muscle) and the moving points' coordinates
    if constexpr (DYN && mmodel::NPT > 0) {
        pt_site_forces(a, w, lane, s, *pt);
        __syncwarp();
        pt_body_forces(a, w, lane, *pt);
    }

    // Generalized forces: of the function-path muscles, q_force = sum of actuation * moment arm, over the muscles in
    // id order (apply_muscle_force_fn adds them with atomics, skipping zeros), then of the moving points in their
    // order. These are its only contributions: assigned, so reset_forces needn't zero it. The entries are sorted by
    // coordinate, so each lane's sum reads consecutive moment arms
    if constexpr (DYN) {
        for (int q = lane; q < mmodel::NQ; q += stride) {
            float sum = 0.0f;
            for (int k = mmodel::QF_ADR[q]; k < mmodel::QF_ADR[q + 1]; ++k) {
                const float f = s.entry[k] * s.actuation[mmodel::QF_MUSCLE[k]];
                if (f != 0.0f) sum += f;
            }
            if constexpr (mmodel::NMOV > 0)
                for (int k = mmodel::QM_ADR[q]; k < mmodel::QM_ADR[q + 1]; ++k) sum += pt->mov[mmodel::QM_ENTRY[k]];
            a.qfrc_muscle[w * mmodel::NQ + q] = sum;
        }
    }

    // The point paths' moment arms, in the info staging's memory
    if constexpr (OBS && mmodel::NPT > 0) {
        __syncwarp();
        pt_moment_arms(a, w, lane, s, *pt, *pt_obs);
    }
}

// With OBS and point paths, a world's info staging, which the moment arms reuse once the contraction is done
struct MusObsPtShared {
    alignas(4) unsigned char bytes[sizeof(PtObsShared) > sizeof(MusInfoShared) ? sizeof(PtObsShared)
                                                                               : sizeof(MusInfoShared)];
};
using MusObsShared = std::conditional_t<(mmodel::NPT > 0), MusObsPtShared, MusInfoShared>;

// The block's shared memory: each world's MusShared, then with point paths its PtShared, then with OBS its info staging
template <bool DYN, bool OBS> __device__ inline void muscles_kernel(const MusArgs& a, int nworld) {
    constexpr int PT = mmodel::NPT > 0 ? sizeof(PtShared) : 0;
    constexpr int INFO = OBS ? sizeof(MusObsShared) : 0;
    static_assert((sizeof(MusShared) + PT + INFO) * mmodel::WPB <= 48 * 1024, "muscle_spec's WPB: too much shared");
    constexpr int worlds = DYN && !OBS && mmodel::SPLIT_LIMIT < 0 ? 1 : mmodel::WPB;
    __shared__ __align__(16) unsigned char storage[(sizeof(MusShared) + PT + INFO) * worlds];
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    if constexpr (DYN && !OBS && mmodel::SPLIT_LIMIT != 0) {
        // Use a block per world for the tail. The counter only selects a
        // schedule, integration_done remains authoritative for every world.
        if (worlds == 1 || *a.nintegrating <= mmodel::SPLIT_LIMIT) {
            const int w = blockIdx.x;
            if (w >= nworld || a.integration_done[w]) return;
            auto& s = *reinterpret_cast<MusShared*>(storage);
            if (threadIdx.x == 0) s.active = true;
            for (int q = threadIdx.x; q < mmodel::NQ; q += blockDim.x) {
                s.qpos[q] = a.qpos[w * mmodel::NQ + q];
                s.qdot[q] = a.qdot[w * mmodel::NQ + q];
            }
            __syncthreads();
            fn_paths_split<false>(a, w, warp, lane, &s);
            __syncthreads();
            muscles_world<true, false, true>(a, w, threadIdx.x, s, nullptr, nullptr, nullptr);
            return;
        }
    }
    const int w0 = blockIdx.x * mmodel::WPB, w = w0 + warp;
    if (w0 >= nworld) return;
    MusShared* sh = reinterpret_cast<MusShared*>(storage);
    MusShared& s = sh[warp];
    PtShared* pt = PT ? reinterpret_cast<PtShared*>(storage + sizeof(MusShared) * mmodel::WPB) + warp : nullptr;
    MusObsShared* info = OBS ? reinterpret_cast<MusObsShared*>(storage + (sizeof(MusShared) + PT) * mmodel::WPB)
                                  + warp : nullptr;

    const bool active = w < nworld && !a.integration_done[w];  // uniform per warp
    if (lane == 0) s.active = active;
    if (active) {
        for (int q = lane; q < mmodel::NQ; q += 32) {
            s.qpos[q] = a.qpos[w * mmodel::NQ + q];
            s.qdot[q] = a.qdot[w * mmodel::NQ + q];
        }
        if constexpr (mmodel::NPT > 0) {
            copy_in(a.mob_X_GB + w * mmodel::NB, pt->X_GB, mmodel::NB, lane);
            copy_in(a.body_V_GB + w * mmodel::NB, pt->V_GB, mmodel::NB, lane);
            __syncwarp();
        }
    }
    // Path tasks span warps. Only retire a whole block before the next barrier.
    if (!__syncthreads_or(active)) return;
    fn_paths<OBS>(a, w0, warp, lane, sh);
    if constexpr (mmodel::NPT > 0)
        if (active) pt_paths(a, w, lane, s, *pt);
    __syncthreads();
    if (!active) return;
    muscles_world<DYN, OBS>(a, w, lane, s, reinterpret_cast<MusInfoShared*>(info), pt,
                            reinterpret_cast<PtObsShared*>(info));
}

}  // namespace bolt
