// The fused adaptive Euler integrator: an attempt's bookkeeping as two kernels around the fused stages' fwd, one warp
// per world. pre: the target time, saving y0, the full step to y1, the half step from y0; [fwd(0.5)]; post: the second
// half step, the error, the step size, restore on rejection; [fwd]. With implicit damping, pre is split in three around
// the dynamics of the full and the half step (attempt_pre's parts). pre and post end with the actuators' activation
// dynamics of the state they leave (actuators._compute_activation_dot), so the attempt's fwd skips that kernel.
// A world reaching the step's end is done from the next attempt on (its fwd still realizes the final state):
// attempt_pre, or step_done after the last attempt, finishes it.
// Mirrors integrate/euler_adaptive.py (attempt_adaptive_step), integrate/common.py (advance) and
// integrate/adaptive_common.py (target time, error scales and norms, step size controller, restore, done). The
// stateful contacts' states are saved and restored with the rest, but are not in the error norm. With
// imodel::LINEARLY_IMPLICIT_FIBERS, the stiff fibers take the linearly implicit update of
// common._next_muscle_state_linearly_implicit, from the J and sdot_t the muscle kernel computed with sdot (FiberStep).
//
// Each lane keeps its share of the world's state in registers (LaneState): an attempt kernel reads the state, the
// derivatives and the save slots once, and writes each of its results once.
//
// Include after the skeleton (model), muscle (mmodel) and force (fmodel) generated sources.
#pragma once

#include "force_kernel.cuh"
#include "muscle_kernel.cuh"

namespace bolt {

struct IntArgs {
    // Data: state and its derivatives
    double* time;
    float* qpos;
    float* qvel;
    float* m_state;
    float* m_act;
    float* a_act;
    const float* qacc;
    const float* m_state_dot;
    const float* m_act_dot;
    float* a_act_dot;
    const float* a_excitations;
    float* qfrc_muscle;
    vec3* stl_contact_state;
    const vec3* stl_contact_state_dot;
    // Data: integrator
    const double* next_time;
    float* step_size;
    float* prev_error;
    bool* step_accepted;
    int* steps_attempted;
    float* actual_step_size;
    float* error;
    bool* integration_done;
    bool* integration_failed;
    // Model
    const MuscleMetadata* muscle_metadata;
    const ActuatorMetadata* actuator_metadata;
    const float* qvel_weights;
    const float* z_weights;
    const StatefulContact* stl_contact;
    // The muscle kernel's (FiberStep: null when no option needs it)
    const FiberStep* fiber_step;
};

// m.opt's step size controller and error norm
struct IntOptions {
    float accuracy, safety, min_shrink, max_grow, min_step_size, max_step_size, hysteresis_low, hysteresis_high;
    float pi_alpha, pi_beta;
    int pi_controller, use_inf_norm;
};

constexpr int NM = mmodel::NM, NA = fmodel::NACT, NS = fmodel::NSTL, NQ = model::NQ, NV = model::NV,
              NZ = 2 * NM + NA, NSLOT = model::NSLOT;

// A world's integrated state (a save slot)
struct State {
    double time;
    float qpos[NQ];
    float qvel[NV];
    float m_state[NM];
    float m_act[NM];
    float a_act[NA > 0 ? NA : 1];
    vec3 stl_contact_state[NS > 0 ? NS : 1];
};

// What an attempt keeps between its kernels, per world (global memory). finished: post accepted the step that reaches
// next_time
struct AttemptScratch {
    State y0, y1;
    double t1;
    float h;
    int limited, finished;
};

// --- a lane's share of a world's state ---

// The slots of an n-array a lane holds: its elements lane + 32 k
__host__ __device__ constexpr int slots(int n) { return n > 0 ? (n + 31) / 32 : 1; }

// The model constants a lane needs, read once (the kernels' stores could alias them, so the compiler would read them
// again after each): the mobilizers of its bodies lane + 32 k (slot k: none past NB, no coordinates or dofs), and its
// slots' bounds
struct LaneModel {
    int type[NSLOT], qadr[NSLOT], dadr[NSLOT], nq[NSLOT], nu[NSLOT];
    float m_act_lo[slots(NM)], m_act_hi[slots(NM)], fiber_lo[slots(NM)], fiber_hi[slots(NM)];
    bool rigid_tendon[slots(NM)];
    float a_act_lo[slots(NA)], a_act_hi[slots(NA)], tau[slots(NA)];
    float settle_velocity[slots(NS)];
};

__device__ inline LaneModel load_model(const IntArgs& a, int lane) {
    LaneModel lm;
#pragma unroll
    for (int k = 0; k < NSLOT; ++k) {
        const bool mob = lane + 32 * k < model::NB;
        const int b = mob ? lane + 32 * k : 0;
        lm.type[k] = mob ? model::TYPE[b] : -1;
        lm.qadr[k] = model::QADR[b];
        lm.dadr[k] = model::DADR[b];
        lm.nq[k] = mob ? model::NQPOS[b] : 0;
        lm.nu[k] = mob ? model::NDOF[b] : 0;
    }
#pragma unroll
    for (int k = 0; k < slots(NM); ++k) {
        const MuscleMetadata& mm = a.muscle_metadata[lane + 32 * k < NM ? lane + 32 * k : 0];
        lm.m_act_lo[k] = mm.min_activation;
        lm.m_act_hi[k] = mm.max_activation;
        lm.fiber_lo[k] = mm.min_norm_fiber_length;
        lm.fiber_hi[k] = mm.max_norm_fiber_length;
        lm.rigid_tendon[k] = mm.ignore_tendon_compliance;
    }
#pragma unroll
    for (int k = 0; k < slots(NA); ++k) {
        if constexpr (NA == 0) {
            lm.a_act_lo[k] = lm.a_act_hi[k] = lm.tau[k] = 0.0f;
            continue;
        }
        const ActuatorMetadata& am = a.actuator_metadata[lane + 32 * k < NA ? lane + 32 * k : 0];
        lm.a_act_lo[k] = am.min_activation;
        lm.a_act_hi[k] = am.max_activation;
        lm.tau[k] = am.activation_time_constant;
    }
#pragma unroll
    for (int k = 0; k < slots(NS); ++k)
        lm.settle_velocity[k] = lane + 32 * k < NS ? a.stl_contact[lane + 32 * k].settle_velocity : 1.0f;
    return lm;
}

// A lane's share of a world's state, in registers: its slots of the flat arrays and its mobilizers' coordinates and
// dofs' velocities (copies of other lanes' qvel slots)
struct LaneState {
    double time;
    float qvel[slots(NV)], m_state[slots(NM)], m_act[slots(NM)], a_act[slots(NA)];
    vec3 stl[slots(NS)];  // the stateful contacts' (K, p0)
    float q[NSLOT][7], u[NSLOT][6];
};

// The derivatives matching a LaneState (udot: the mobilizers' dofs' accelerations), and with the linearly implicit
// fiber update, the fiber states' J and sdot_t (FiberStep)
struct LaneDeriv {
    float qacc[slots(NV)], m_state_dot[slots(NM)], m_act_dot[slots(NM)], a_act_dot[slots(NA)];
    vec3 stl_dot[slots(NS)];  // the stateful contacts' (|p0 - p0_last|, p0)
    float udot[NSLOT][6];
    float fiber_jac[slots(NM)], fiber_dot_t[slots(NM)];
};

// Where a world's state lives: the Data's arrays at world w, or a save slot
struct StateRef {
    double* time;
    float *qpos, *qvel, *m_state, *m_act, *a_act;
    vec3* stl;
};

__device__ inline StateRef data_state(const IntArgs& a, int w) {
    return {a.time + w,       a.qpos + w * NQ,  a.qvel + w * NV, a.m_state + w * NM,
            a.m_act + w * NM, a.a_act + w * NA, a.stl_contact_state + w * NS};
}

__device__ inline StateRef slot_state(State& s) {
    return {&s.time, s.qpos, s.qvel, s.m_state, s.m_act, s.a_act, s.stl_contact_state};
}

template <int N, typename T>
__device__ inline void load_slots(T (&x)[slots(N)], const T* p, int lane) {
#pragma unroll
    for (int k = 0; k < slots(N); ++k) x[k] = lane + 32 * k < N ? p[lane + 32 * k] : T();
}

template <int N, typename T>
__device__ inline void store_slots(T* p, const T (&x)[slots(N)], int lane) {
#pragma unroll
    for (int k = 0; k < slots(N); ++k)
        if (lane + 32 * k < N) p[lane + 32 * k] = x[k];
}

__device__ inline LaneState load(const StateRef& r, int lane, const LaneModel& lm) {
    LaneState x;
    x.time = *r.time;
    load_slots<NV>(x.qvel, r.qvel, lane);
    load_slots<NM>(x.m_state, r.m_state, lane);
    load_slots<NM>(x.m_act, r.m_act, lane);
    load_slots<NA>(x.a_act, r.a_act, lane);
    load_slots<NS>(x.stl, r.stl, lane);
#pragma unroll
    for (int k = 0; k < NSLOT; ++k) {
#pragma unroll
        for (int i = 0; i < 7; ++i) x.q[k][i] = i < lm.nq[k] ? r.qpos[lm.qadr[k] + i] : 0.0f;
#pragma unroll
        for (int i = 0; i < 6; ++i) x.u[k][i] = i < lm.nu[k] ? r.qvel[lm.dadr[k] + i] : 0.0f;
    }
    return x;
}

__device__ inline void store(const StateRef& r, int lane, const LaneModel& lm, const LaneState& x) {
    if (lane == 0) *r.time = x.time;
    store_slots<NV>(r.qvel, x.qvel, lane);
    store_slots<NM>(r.m_state, x.m_state, lane);
    store_slots<NM>(r.m_act, x.m_act, lane);
    store_slots<NA>(r.a_act, x.a_act, lane);
    store_slots<NS>(r.stl, x.stl, lane);
#pragma unroll
    for (int k = 0; k < NSLOT; ++k)
#pragma unroll
        for (int i = 0; i < 7; ++i)
            if (i < lm.nq[k]) r.qpos[lm.qadr[k] + i] = x.q[k][i];
}

__device__ inline LaneDeriv load_deriv(const IntArgs& a, int w, int lane, const LaneModel& lm) {
    LaneDeriv dx;
    load_slots<NV>(dx.qacc, a.qacc + w * NV, lane);
    load_slots<NM>(dx.m_state_dot, a.m_state_dot + w * NM, lane);
    load_slots<NM>(dx.m_act_dot, a.m_act_dot + w * NM, lane);
    load_slots<NA>(dx.a_act_dot, a.a_act_dot + w * NA, lane);
    load_slots<NS>(dx.stl_dot, a.stl_contact_state_dot + w * NS, lane);
#pragma unroll
    for (int k = 0; k < NSLOT; ++k)
#pragma unroll
        for (int i = 0; i < 6; ++i) dx.udot[k][i] = i < lm.nu[k] ? a.qacc[w * NV + lm.dadr[k] + i] : 0.0f;
    if constexpr (imodel::LINEARLY_IMPLICIT_FIBERS) {
        FiberStep f[slots(NM)];
        load_slots<NM>(f, a.fiber_step + w * NM, lane);
#pragma unroll
        for (int k = 0; k < slots(NM); ++k) {
            dx.fiber_jac[k] = f[k].jac;
            dx.fiber_dot_t[k] = f[k].dot_t;
        }
    }
    return dx;
}

// --- the integrator ---

// adaptive_common._calc_relative_scaling
__device__ inline float relative_scaling(float abs_v, float w) { return abs_v * w > 1.0f ? 1.0f / abs_v : w; }

// math.max_err: NaN and Inf first
__device__ inline float max_err(float x, float y) {
    if (isnan(x) || isnan(y)) return NAN;
    if (isinf(x) || isinf(y)) return INFINITY;
    return fmaxf(x, y);
}

// Sum (or max) over the warp, in a fixed order (xor butterfly): every lane gets it
__device__ inline float warp_reduce(float v, bool use_max) {
    for (int o = 16; o > 0; o >>= 1) {
        float u = __shfl_xor_sync(0xffffffffu, v, o);
        v = use_max ? max_err(v, u) : v + u;
    }
    return v;
}

// math.step_up: 0 to 1 as x goes from 0 to 1, with zero first and second derivatives at both ends
__device__ inline float step_up(float x) { return x * x * x * (10.0f + x * (6.0f * x - 15.0f)); }

// common.advance, symplectic: x + h dx for the activations, fiber states and velocities, the stateful contacts' new
// states, then the positions from the new velocities (mobilizers.integrate), then the time. With the linearly implicit
// fiber update, the fibers stiff on a step of h_gate (h_gate |J| > 0.5) take s + h (sdot + h sdot_t) / (1 - h J)
__device__ inline LaneState advanced(const LaneModel& lm, const LaneState& x, const LaneDeriv& dx, float h,
                                     float h_gate) {
    LaneState y = x;
#pragma unroll
    for (int k = 0; k < slots(NM); ++k) {
        y.m_act[k] = wp::clamp(x.m_act[k] + dx.m_act_dot[k] * h, lm.m_act_lo[k], lm.m_act_hi[k]);
        float sdot = dx.m_state_dot[k];
        if constexpr (imodel::LINEARLY_IMPLICIT_FIBERS)
            if (-h_gate * dx.fiber_jac[k] > 0.5f) sdot = (sdot + h * dx.fiber_dot_t[k]) / (1.0f - h * dx.fiber_jac[k]);
        y.m_state[k] = lm.rigid_tendon[k] ? 0.0f : wp::clamp(x.m_state[k] + h * sdot, lm.fiber_lo[k], lm.fiber_hi[k]);
    }
#pragma unroll
    for (int k = 0; k < slots(NA); ++k)
        y.a_act[k] = wp::clamp(x.a_act[k] + dx.a_act_dot[k] * h, lm.a_act_lo[k], lm.a_act_hi[k]);
    if constexpr (NS > 0) {  // common._next_stl_contact_state: the new anchor p0, the sliding state K from its speed
#pragma unroll
        for (int k = 0; k < slots(NS); ++k) {
            const vec3& dot = dx.stl_dot[k];
            // An anchor that didn't move is sticking (K = 0). With no time passed, the previous sliding state stays
            const float K = h > BOLT_SIG_REAL ? step_up(wp::clamp(dot[0] / h / lm.settle_velocity[k], 0.0f, 1.0f))
                                              : x.stl[k][0];
            y.stl[k] = vec3(K, dot[1], dot[2]);
        }
    }
#pragma unroll
    for (int k = 0; k < slots(NV); ++k) y.qvel[k] = x.qvel[k] + dx.qacc[k] * h;
#pragma unroll
    for (int k = 0; k < NSLOT; ++k) {
        const float* q = x.q[k];
        float *yq = y.q[k], *yu = y.u[k];
#pragma unroll
        for (int i = 0; i < 6; ++i) yu[i] = x.u[k][i] + dx.udot[k][i] * h;
        if (lm.type[k] == MOB_FREE || lm.type[k] == MOB_BALL) {
            wp::vec4 dq = quaternion_N_mul(quat(q[0], q[1], q[2], q[3]), vec3(yu[0], yu[1], yu[2]));
            quat n = wp::normalize(quat(q[0] + h * dq[0], q[1] + h * dq[1], q[2] + h * dq[2], q[3] + h * dq[3]));
            if (lm.type[k] == MOB_FREE) {
                vec3 p = wp::add(vec3(q[4], q[5], q[6]), wp::mul(h, vec3(yu[3], yu[4], yu[5])));
                yq[4] = p[0];
                yq[5] = p[1];
                yq[6] = p[2];
            }
            yq[0] = n.x;
            yq[1] = n.y;
            yq[2] = n.z;
            yq[3] = n.w;
        } else if (has_mob(model::MOB_TYPES, MOB_ELLIPSOID) && lm.type[k] == MOB_ELLIPSOID) {
            const vec3 dq = ellipsoid_N(q, vec3(yu[0], yu[1], yu[2]));
#pragma unroll
            for (int i = 0; i < 3; ++i) yq[i] = q[i] + h * dq[i];
        } else {
#pragma unroll
            for (int i = 0; i < 6; ++i)
                if (i < lm.nu[k]) yq[i] = q[i] + h * yu[i];
        }
    }
    y.time = x.time + h;
    return y;
}

// The error norm's weights (m.opt.qvel_weights, z_weights) of a lane's slots and its mobilizers' dofs
struct LaneWeights {
    float dof[NSLOT][6];
    float qvel[slots(NV)], m_state[slots(NM)], m_act[slots(NM)], a_act[slots(NA)];
};

__device__ inline LaneWeights load_weights(const IntArgs& a, int lane, const LaneModel& lm) {
    LaneWeights wt;
#pragma unroll
    for (int k = 0; k < NSLOT; ++k)
#pragma unroll
        for (int i = 0; i < 6; ++i) wt.dof[k][i] = i < lm.nu[k] ? a.qvel_weights[lm.dadr[k] + i] : 0.0f;
    load_slots<NV>(wt.qvel, a.qvel_weights, lane);
    load_slots<NM>(wt.m_state, a.z_weights, lane);
    load_slots<NM>(wt.m_act, a.z_weights + NM, lane);
    load_slots<NA>(wt.a_act, a.z_weights + 2 * NM, lane);
    return wt;
}

// The error of state x against y1 (adaptive_common.compute_error): the qpos difference weighted in mobility space
// (mobilizers.scale_dq: N W N^-1), the velocities and the muscle / actuator states by their scales at y0
// INF: the infinity norm (m.opt.use_inf_norm), else the RMS
template <bool INF>
__device__ inline float state_error(int lane, const LaneModel& lm, const LaneWeights& wt, const LaneState& x,
                                   const LaneState& y1, const LaneState& y0) {
    float eq = 0.0f, ev = 0.0f, ez = 0.0f;
    auto acc = [&](float& e, float v) { e = INF ? max_err(e, fabsf(v)) : e + v * v; };
#pragma unroll
    for (int k = 0; k < NSLOT; ++k) {  // per mobilizer: N (W (N^-1 dq)), N and N^-1 at x's qpos
        if (lane + 32 * k >= model::NB) continue;
        const int type = lm.type[k], ndof = lm.nu[k];
        const float *q = x.q[k], *w = wt.dof[k];
        float dq[7];
#pragma unroll
        for (int i = 0; i < 7; ++i) dq[i] = q[i] - y1.q[k][i];
        if (type == MOB_FREE || type == MOB_BALL) {
            // calc_unnormalized_quaternion_N_inv (e = 2 q), then the weights, then N
            float e0 = 2.0f * q[3], e1 = 2.0f * q[0], e2 = 2.0f * q[1], e3 = 2.0f * q[2];
            float u0 = e0 * dq[0] - e3 * dq[1] + e2 * dq[2] - e1 * dq[3];
            float u1 = e3 * dq[0] + e0 * dq[1] - e1 * dq[2] - e2 * dq[3];
            float u2 = -e2 * dq[0] + e1 * dq[1] + e0 * dq[2] - e3 * dq[3];
            vec3 uw(u0 * w[0], u1 * w[1], u2 * w[2]);
            wp::vec4 qd = quaternion_N_mul(quat(q[0], q[1], q[2], q[3]), uw);
            for (int i = 0; i < 4; ++i) acc(eq, qd[i]);
            if (type == MOB_FREE)
                for (int i = 0; i < 3; ++i) acc(eq, dq[4 + i] * w[3 + i]);
        } else if (has_mob(model::MOB_TYPES, MOB_ELLIPSOID) && type == MOB_ELLIPSOID) {
            const vec3 u = ellipsoid_N_inv(q, vec3(dq[0], dq[1], dq[2]));
            const vec3 qd = ellipsoid_N(q, vec3(u[0] * w[0], u[1] * w[1], u[2] * w[2]));
            for (int i = 0; i < 3; ++i) acc(eq, qd[i]);
        } else {
#pragma unroll
            for (int i = 0; i < 6; ++i)
                if (i < ndof) acc(eq, dq[i] * w[i]);
        }
    }
#pragma unroll
    for (int k = 0; k < slots(NV); ++k) {
        const int i = lane + 32 * k;
        if (i < NV) acc(ev, (x.qvel[k] - y1.qvel[k]) * relative_scaling(fabsf(y0.qvel[k]), wt.qvel[k]));
    }
#pragma unroll
    for (int k = 0; k < slots(NM); ++k) {
        const int i = lane + 32 * k;
        if (i >= NM) continue;
        acc(ez, (x.m_state[k] - y1.m_state[k]) * relative_scaling(fabsf(y0.m_state[k]), wt.m_state[k]));
        acc(ez, (x.m_act[k] - y1.m_act[k]) * relative_scaling(fabsf(y0.m_act[k]), wt.m_act[k]));
    }
#pragma unroll
    for (int k = 0; k < slots(NA); ++k) {
        const int i = lane + 32 * k;
        if (i >= NA) continue;
        acc(ez, (x.a_act[k] - y1.a_act[k]) * relative_scaling(fabsf(y0.a_act[k]), wt.a_act[k]));
    }
    eq = warp_reduce(eq, INF);
    ev = warp_reduce(ev, INF);
    ez = warp_reduce(ez, INF);
    if (!INF) {
        eq = sqrtf(eq / float(NQ));
        ev = sqrtf(ev / float(NV));
        ez = NZ > 0 ? sqrtf(ez / float(NZ)) : 0.0f;
    }
    return max_err(max_err(eq, ev), NZ > 0 ? ez : 0.0f);
}

// adaptive_common._adjust_step_size: the new step size, and whether the step is accepted
__device__ inline float adjust_step_size(const IntOptions& o, float h, float error, bool limited, float& prev_error,
                                         bool& accepted) {
    const float err_order = 2.0f;
    float new_h;
    if (isinf(error) || isnan(error))
        new_h = h * o.min_shrink;
    else if (fabsf(error) < BOLT_MINVAL)
        new_h = h * o.max_grow;
    else if (o.pi_controller) {
        bool prev_rejected = !accepted;
        new_h = o.safety * h * powf(o.accuracy / error, o.pi_alpha / err_order);
        if (error <= o.accuracy && prev_error > 0.0f) new_h *= powf(prev_error / o.accuracy, o.pi_beta / err_order);
        if (prev_rejected) new_h = fminf(new_h, h);
    } else {
        new_h = o.safety * h * powf(o.accuracy / error, 1.0f / err_order);
    }
    if (new_h > h && (limited || new_h < o.hysteresis_high * h)) new_h = h;
    if (new_h < h) new_h = error <= o.accuracy ? h : fminf(new_h, o.hysteresis_low * h);
    new_h = fminf(new_h, o.max_grow * h);
    new_h = fmaxf(new_h, o.min_shrink * h);
    new_h = wp::clamp(new_h, o.min_step_size, o.max_step_size);
    accepted = isfinite(error) && error <= o.accuracy;
    if (accepted) prev_error = fmaxf(error, 1.0e-4f * o.accuracy);
    return new_h;
}

// Writes state x after the actuators' activation dynamics (actuators._compute_activation_dot: with no time constant
// the activation is the excitation)
__device__ inline void store_with_activation_dot(const IntArgs& a, int w, int lane, const LaneModel& lm, LaneState x,
                                                 const float (&excitation)[slots(NA)]) {
    float a_act_dot[slots(NA)];
#pragma unroll
    for (int k = 0; k < slots(NA); ++k) {
        if (lm.tau[k] == 0.0f) x.a_act[k] = excitation[k];
        a_act_dot[k] = lm.tau[k] == 0.0f ? 0.0f : (excitation[k] - x.a_act[k]) / lm.tau[k];
    }
    store_slots<NA>(a.a_act_dot + w * NA, a_act_dot, lane);
    store(data_state(a, w), lane, lm, x);
}

// adaptive_common._check_done_integrating, for a world whose last attempt reached next_time
__device__ inline void finish(const IntArgs& a, int w, AttemptScratch& s) {
    if (!a.integration_failed[w]) a.time[w] = a.next_time[w];
    a.integration_done[w] = true;
    s.finished = 0;
}

// The attempt kernels read everything first, before their branches and __syncwarp: one round trip to memory

// attempt_pre's parts: the target time and saving y0, the full step to y1, the first half step. Without implicit
// damping, one kernel does them all (PRE_ALL); with it, the accelerations depend on the step, so each step's dynamics
// run between the parts (euler_adaptive.attempt_adaptive_step's implicit_accelerations)
constexpr int PRE_TARGET = 1, PRE_FULL = 2, PRE_HALF = 4, PRE_ALL = PRE_TARGET | PRE_FULL | PRE_HALF;

template <int PARTS> __device__ inline void attempt_pre(const IntArgs& a, int w, int lane, AttemptScratch& s) {
    constexpr bool target = PARTS & PRE_TARGET, full = PARTS & PRE_FULL, half = PARTS & PRE_HALF;
    // Retired worlds need no state or derivative loads. Only the first
    // attempt after the final realization has bookkeeping left to do.
    if (a.integration_done[w]) return;
    if (s.finished) {
        __syncwarp();
        if (target && lane == 0) {
            finish(a, w, s);
            a.actual_step_size[w] = 0.0f;
        }
        return;
    }
    const LaneModel lm = load_model(a, lane);
    const LaneState y0 = load(data_state(a, w), lane, lm);
    LaneDeriv dy0;
    if (full || half) dy0 = load_deriv(a, w, lane, lm);
    float excitation[slots(NA)];
    if (half) load_slots<NA>(excitation, a.a_excitations + w * NA, lane);
    const double t0 = y0.time, t_max = target ? a.next_time[w] : 0.0, hs = target ? a.step_size[w] : 0.0;
    float h = target ? 0.0f : s.h;
    __syncwarp();  // every lane has read the state (the mobilizer lanes, other lanes' velocities) before it changes
    int limited = 0;
    double t1 = 0.0;
    if (target) {
        if (t_max < t0 + 0.95f * hs) {
            limited = 1;
            t1 = t_max;
        } else if (t_max > t0 + 1.001f * hs) {
            t1 = t0 + hs;
        } else {
            t1 = t_max;
        }
        h = t1 - t0;
        store(slot_state(s.y0), lane, lm, y0);
    }
    if (full) store(slot_state(s.y1), lane, lm, advanced(lm, y0, dy0, h, h));
    if (half) store_with_activation_dot(a, w, lane, lm, advanced(lm, y0, dy0, 0.5f * h, 0.5f * h), excitation);
    if (target && lane == 0) {
        a.actual_step_size[w] = h;
        a.steps_attempted[w] += 1;
        s.t1 = t1;
        s.h = h;
        s.limited = limited;
    }
}

// nintegrating: capture_while's condition, less the worlds this attempt finishes
__device__ inline void attempt_post(const IntArgs& a, const IntOptions& o, int w, int lane, AttemptScratch& s,
                                    int* nintegrating) {
    if (a.integration_done[w]) return;  // warp-uniform
    const bool limited = s.limited;
    const LaneModel lm = load_model(a, lane);
    const LaneState mid = load(data_state(a, w), lane, lm), y0 = load(slot_state(s.y0), lane, lm),
                    y1 = load(slot_state(s.y1), lane, lm);
    const LaneDeriv dmid = load_deriv(a, w, lane, lm);
    const LaneWeights wt = load_weights(a, lane, lm);
    float excitation[slots(NA)];
    load_slots<NA>(excitation, a.a_excitations + w * NA, lane);
    const double t1 = s.t1, t_max = a.next_time[w];
    const float h = s.h, step_size = a.step_size[w];
    float prev_error = a.prev_error[w];
    bool accepted = a.step_accepted[w];
    LaneState x = advanced(lm, mid, dmid, 0.5f * h, 0.5f * h);
    x.time = t1;
    const float error = o.use_inf_norm ? state_error<true>(lane, lm, wt, x, y1, y0)
                                       : state_error<false>(lane, lm, wt, x, y1, y0);
    const float new_h = adjust_step_size(o, step_size, error, limited, prev_error, accepted);
    const bool valid = isfinite(h) && isfinite(t_max) && (h > 0 || (h == 0 && t_max == y0.time));
    const bool exhausted = a.steps_attempted[w] >= 100000 && (!accepted || t1 < t_max);
    const bool failed = !valid || exhausted || (!accepted && new_h >= step_size);
    accepted = accepted && !failed;
    __syncwarp();
    store_with_activation_dot(a, w, lane, lm, accepted ? x : y0, excitation);
    if (lane == 0) {
        a.step_size[w] = new_h;
        a.error[w] = error;
        if (accepted) a.prev_error[w] = prev_error;
        a.integration_failed[w] = failed;
        a.step_accepted[w] = accepted;
        if (failed || (accepted && t1 >= t_max)) {
            s.finished = 1;
            atomicAdd(nintegrating, -1);
        }
    }
}

// After the step's last attempt: finishes the worlds it brought to next_time
__device__ inline void step_done(const IntArgs& a, int w, AttemptScratch& s) {
    if (s.finished) finish(a, w, s);
}

}  // namespace bolt
