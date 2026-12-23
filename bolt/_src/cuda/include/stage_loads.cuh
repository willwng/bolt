// Contiguous inputs and generalized forces for a packed adaptive Euler stage.
// KIND and QADR use the same rotation ownership as euler_adjoint.cuh.
#pragma once
#include "euler_adjoint.cuh"

namespace bolt::euler {

struct Fields {
    float *q, *v, *qdot, *activation, *fiber, *motor, *contact;
};

struct LoadParams {
    const float *stiffness, *rest, *damping, *motor_force, *motor_time;
};

__device__ inline vec3 read3(const float* p) { return vec3(p[0], p[1], p[2]); }

// N maps angular speeds to coordinate rates. Its transpose maps coordinate
// forces to torques. One lane owns all components of a rotation.
__device__ inline void rate_map(int kind, const float* q, const float* v, float* qdot) {
    if (!kind) {
        *qdot = *v;
    } else if (kind == 1) {
        const auto dq = quaternion_N_mul(quat(q[0], q[1], q[2], q[3]), read3(v));
        for (int k = 0; k < 4; ++k) qdot[k] = dq[k];
    } else {
        const wp::vec2 c(cosf(q[0]), cosf(q[1])), s(sinf(q[0]), sinf(q[1]));
        const auto dq = mul_body_xyz_N(c, s, 1.f/c[1], read3(v));
        for (int k = 0; k < 3; ++k) qdot[k] = dq[k];
    }
}

__device__ inline vec3 force_map(int kind, const float* q, const float* f) {
    if (!kind) return vec3(*f, 0.f, 0.f);
    if (kind == 1)
        return (read3(f)*q[3] + wp::cross(read3(q), read3(f)) - read3(q)*f[3])*.5f;
    const wp::vec2 c(cosf(q[0]), cosf(q[1])), s(sinf(q[0]), sinf(q[1]));
    return mul_body_xyz_NT(c, s, 1.f/c[1], read3(f));
}

// The posture derivative of f^T N(q) v appears in both pullbacks.
__device__ inline void posture_bar(int kind, const float* q, const float* v, const float* f, float* dq) {
    if (kind == 1) {
        const vec3 g = (wp::cross(read3(f), read3(v)) - read3(v)*f[3])*.5f;
        for (int k = 0; k < 3; ++k) dq[k] += g[k];
        dq[3] += .5f*wp::dot(read3(f), read3(v));
    } else if (kind == 2) {
        const float sx = sinf(q[0]), cx = cosf(q[0]), sy = sinf(q[1]), cy = cosf(q[1]);
        const float t = (sx*v[1] - cx*v[2])/cy, dt = (f[0]*sy - f[2])/cy;
        dq[0] += dt*(cx*v[1] + sx*v[2]) - f[1]*t*cy;
        dq[1] += f[0]*t*cy + dt*t*sy;
    }
}

template<bool REV>
__device__ inline void transfer(float* packed, float* field, int k) {
    if constexpr (REV) packed[k] = field[k];
    else field[k] = packed[k];
}

template<bool REV>
__device__ void unpack(float* x, Fields a, float* dx) {
    const int w = blockIdx.x, lane = threadIdx.x;
    x += w*WIDTH;
    float* packed = REV ? dx + w*WIDTH : x;
    for (int i = lane; i < NV; i += blockDim.x) {
        const int kind = KIND[i], j = QADR[i];
        if (kind < 0) continue;
        float* q = a.q + w*NQ + j;
        float* v = a.v + w*NV + i;
        for (int k = 0; k < (kind == 1 ? 4 : kind ? 3 : 1); ++k) transfer<REV>(packed+j, q, k);
        for (int k = 0; k < (kind ? 3 : 1); ++k) transfer<REV>(packed+V+i, v, k);
        if constexpr (NM > 0) {
            float* rate = a.qdot + w*NQ + j;
            if constexpr (REV) {
                const vec3 dv = force_map(kind, x+j, rate);
                for (int k = 0; k < (kind ? 3 : 1); ++k) packed[V+i+k] += dv[k];
                posture_bar(kind, x+j, x+V+i, rate, packed+j);
            } else rate_map(kind, x+j, x+V+i, rate);
        }
    }
    for (int i = lane; i < NM; i += blockDim.x) {
        transfer<REV>(packed+A, a.activation+w*NM, i);
        transfer<REV>(packed+S, a.fiber+w*NM, i);
    }
    for (int i = lane; i < NA; i += blockDim.x) transfer<REV>(packed+M, a.motor+w*NA, i);
    for (int i = lane; i < 3*NC; i += blockDim.x) transfer<REV>(packed+C, a.contact+w*3*NC, i);
}

extern "C" __global__ void bolt_stage_inputs(float* x, Fields out) { unpack<false>(x, out, nullptr); }
extern "C" __global__ void bolt_stage_inputs_adjoint(float* x, Fields seeds, float* dx) {
    unpack<true>(x, seeds, dx);
}

struct Loads {
    const float *q, *v, *force, *motor, *limits, *control;
    int initial;
};

struct LoadBars {
    float *q, *v, *force, *motor, *control;
};

template<bool REV>
__device__ void loads(LoadParams m, Loads a, float* tau, LoadBars b) {
    const int w = blockIdx.x;
    const float* u = a.control + w*NU;
    tau += w*NV;
    if constexpr (REV && NM > 0)
        for (int j = threadIdx.x; j < NM; j += blockDim.x) b.control[w*NU+j] = 0.f;

    for (int i = threadIdx.x; i < NV; i += blockDim.x) {
        const int kind = KIND[i], j = QADR[i];
        if (kind < 0) continue;
        const int qi = w*NQ + j;
        vec3 active;
        if constexpr (REV) {
            if (kind == 1) b.q[qi+3] = 0.f;
            if constexpr (NM > 0) rate_map(kind, a.q+qi, tau+i, b.force+qi);
        } else if constexpr (NM > 0) active = force_map(kind, a.q+qi, a.force+qi);

        for (int k = 0; k < (kind ? 3 : 1); ++k) {
            const int d = i+k, index = w*NV+d;
            float motor = 0.f;
            for (int r = MOTOR_ADR[d]; r < MOTOR_ADR[d+1]; ++r) {
                const int id = MOTOR_ID[r], slot = w*NA+id;
                const bool instant = a.initial && m.motor_time[id] == 0.f;
                if constexpr (REV) {
                    const float g = 2.f*m.motor_force[id]*tau[d];
                    b.motor[slot] = instant ? 0.f : g;
                    b.control[w*NU+PRIMARY+id] = instant ? g : 0.f;
                } else {
                    const float value = instant ? u[PRIMARY+id] : a.motor[slot];
                    motor += (value-.5f)*2.f*m.motor_force[id];
                }
            }
            if constexpr (REV) {
                b.q[qi+k] = -m.stiffness[d]*tau[d];
                b.v[index] = -m.damping[d]*tau[d];
                if constexpr (!NM) b.control[w*NU+d] = tau[d];
            } else {
                const float passive = m.stiffness[d]*(m.rest[d]-a.q[qi+k]) - m.damping[d]*a.v[index];
                tau[d] = ((NM ? active[k] : u[d]) + motor) + (passive + (a.limits ? a.limits[index] : 0.f));
            }
        }
        if constexpr (REV && NM > 0) posture_bar(kind, a.q+qi, tau+i, a.force+qi, b.q+qi);
    }
}

extern "C" __global__ void bolt_stage_loads(LoadParams m, Loads a, float* out) {
    loads<false>(m, a, out, {});
}
extern "C" __global__ void bolt_stage_loads_adjoint(LoadParams m, Loads a, float* seed, LoadBars b) {
    loads<true>(m, a, seed, b);
}
}  // namespace bolt::euler
