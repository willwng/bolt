// Polynomial muscle stages for differentiable rollouts. One block owns a tile of worlds.
#pragma once
#include "muscles.cuh"
#include <type_traits>

namespace bolt {
namespace muscle_adjoint {
using namespace mmodel;

// Two float4 rows per muscle. Along with tension, save just the potentially
// nonzero entries of the local Jacobian. The reverse pass needs no Newton solve.
struct alignas(16) Partials {
    float force, force_L, force_V, force_a;
    float force_s, rate_L, rate_a, rate_s;
};

__device__ inline Partials linearize(const MuscleParams& m, const ContractionOut& o, float L, float V, float a) {
    Partials p = {};
    p.force = o.di.tendon_force;
    const float opt = m.optimal_fiber_length, slack = m.tendon_slack_length, f0 = m.max_isometric_force;
    const float s = o.li.norm_fiber_length, c = o.li.cos_pennation_angle, sn = o.li.sin_pennation_angle;
    const float v = o.vi.norm_fiber_velocity, fv = o.vi.fiber_force_velocity_multiplier;
    const float fal = o.li.fiber_active_force_length_multiplier, fpe = o.li.fiber_passive_force_length_multiplier;
    const float dc = o.li.pennation_angle < M_MAX_PENNATION_ANGLE && s > m.min_norm_fiber_length ?
                     sn * sn / (s * c) : 0.f;
    const float dfal = dgf::active_force_length_derivative(s, m.active_force_width_scale);
    const float dfpe = dgf::passive_force_derivative(fpe, m.strain_at_one_norm_force, m.passive_offset, m.passive_denom);
    const float slope = a * fal * dgf::force_velocity_derivative(v) + m.fiber_damping;
    if (m.ignore_tendon_compliance) {
        if (o.di.fiber_force <= 0.f) return p;
        p.force_a = c * f0 * fal * fv;
        float force_c = o.di.fiber_force;
        if (o.li.tendon_length >= slack - BOLT_SIG_REAL) {
            const float vmax = m.v_max * opt, force_v = c * f0 * slope;
            p.force_V = force_v * c / vmax;
            force_c += force_v * V / vmax;
        }
        const float l = o.li.fiber_length;
        if (l > m.min_norm_fiber_length * opt && l < m.max_norm_fiber_length * opt)
            p.force_L = (c * f0 * (a * dfal * fv + dfpe) + force_c * dc) * (L - slack) / (l * opt);
        return p;
    }

    // Implicit derivative of G = c (a fal fv + fpe + beta v) - fse = 0.
    const float se_L = dgf::tendon_force_derivative(o.li.tendon_force_multiplier) / slack;
    const float se_s = -se_L * opt * (c + s * dc);
    p.force_L = f0 * se_L;
    p.force_s = f0 * se_s;
    if (o.li.fiber_state_clamped) return p;
    const float inv = m.fiber_damping > 0.f ? 1.f / (c * slope) :
        coshf((fv - dgf::D4) / dgf::D1) / (dgf::D1 * dgf::D2 * c * a * fal);
    const float scale = m.v_max * inv;
    p.rate_L = scale * se_L;
    p.rate_a = -scale * c * fal * fv;
    p.rate_s = -scale * (c * (a * dfal * fv + dfpe) + dc * (a * fal * fv + fpe + m.fiber_damping * v) - se_s);
    return p;
}

struct Forward {
    float length[WORLDS * NM], speed[WORLDS * NM];
    float arm[WORLDS * NFNE], tension[WORLDS * NM];
};
struct Reverse {
    const Partials* partials;
    const float *force, *rate, *length, *speed;
    float *activation, *fiber;
    float *dq, *dv;
};

template<int D, int P>
__device__ inline float polynomial(const float* coeff, int n, const float (&qp)[D][P], float (&df)[D]);

template<int D, int P>
__device__ inline void derivatives(const float* coeff, int n, const float (&qp)[D][P],
                                   float (&df)[D], float (&h)[D][D]);

template<int D, int P, int N, typename Stage>
__device__ inline void path(Stage& b, const float* q, const float* v, int first, int w,
                            const int* fn, const float* coeff) {
    float qp[D][P], df[D] = {};
    const int j = (first + w) * NM + fn[0];
    const int offset = (first + w) * NQ;
    q += offset;
    v += offset;
#pragma unroll
    for (int i = 0; i < D; ++i) {
        qp[i][0] = 1.f;
#pragma unroll
        for (int k = 1; k < P; ++k) qp[i][k] = qp[i][k-1] * q[fn[(1+i)*N]];
    }
    if constexpr (std::is_same_v<Stage, Forward>) {
        const float L = polynomial(coeff, N, qp, df);
        float speed = 0.f;
#pragma unroll
        for (int i = 0; i < D; ++i) {
            speed += df[i] * v[fn[(1+i)*N]];
            b.arm[w * NFNE + fn[(1+D+i)*N]] = -df[i];
        }
        b.length[w * NM + fn[0]] = L;
        b.speed[w * NM + fn[0]] = speed;
    } else {
        const Partials p = b.partials[j];
        float h[D][D] = {};
        derivatives(coeff, N, qp, df, h);
        float f = 0.f;
#pragma unroll
        for (int i = 0; i < D; ++i) f -= df[i] * b.force[offset + fn[(1+i)*N]];
        const float r = b.rate[j];
        const float l = b.length[j] + f * p.force_L + (r == 0.f ? 0.f : r * p.rate_L);
        const float u = b.speed[j] + f * p.force_V;
        b.activation[j] = f * p.force_a + (r == 0.f ? 0.f : r * p.rate_a);
        b.fiber[j] = f * p.force_s + (r == 0.f ? 0.f : r * p.rate_s);

        // V = grad(L).qdot, Q = -F grad(L). Both need the same Hessian.
        float direction[D], hv[D] = {};
#pragma unroll
        for (int i = 0; i < D; ++i) {
            const int k = fn[(1+i)*N];
            direction[i] = u * v[k] - p.force * b.force[offset + k];
        }
#pragma unroll
        for (int i = 0; i < D; ++i) {
#pragma unroll
            for (int k = i; k < D; ++k) {
                hv[i] += h[i][k] * direction[k];
                if (i != k) hv[k] += h[i][k] * direction[i];
            }
        }
#pragma unroll
        for (int i = 0; i < D; ++i) {
            const int k = w * NFNE + fn[(1+D+i)*N];
            b.dq[k] = l * df[i] + hv[i];
            b.dv[k] = u * df[i];
        }
    }
}

template<typename Stage>
__device__ void paths(Stage& b, const float* q, const float* v, int first);

extern "C" __global__ void bolt_muscle_stage(const MuscleMetadata* metadata, const float* q, const float* v,
        const float* activation, const float* fiber, float* force, float* rate, float* length, float* speed,
        Partials* partials) {
    __shared__ Forward b;
    const int first = blockIdx.x * WORLDS;
    paths(b, q, v, first);
    __syncthreads();
    for (int i = threadIdx.x; i < WORLDS * NM; i += blockDim.x) {
        const int m = ORDER[i % NM], k = (i / NM) * NM + m, j = first * NM + k;
        const float L = b.length[k], V = b.speed[k], a = activation[j];
        length[j] = L;
        speed[j] = V;
        const MuscleParams mm = muscle_params(metadata[m]);
        const auto o = contraction(mm, L, V, a, fiber ? fiber[j] : 0.f, nullptr);
        b.tension[k] = o.di.tendon_force;
        rate[j] = mm.ignore_tendon_compliance ? 0.f : o.vi.fiber_velocity / mm.optimal_fiber_length;
        if (partials) partials[j] = linearize(mm, o, L, V, a);
    }
    __syncthreads();
    for (int i = threadIdx.x; i < WORLDS * NQ; i += blockDim.x) {
        const int w = i / NQ, axis = i % NQ;
        float sum = 0.f;
        for (int k = QF_ADR[axis]; k < QF_ADR[axis+1]; ++k)
            sum += b.arm[w * NFNE + k] * b.tension[w * NM + QF_MUSCLE[k]];
        force[first * NQ + i] = sum;
    }
}

extern "C" __global__ void bolt_muscle_stage_adjoint(const float* q, const float* v, const Partials* partials,
        const float* force, const float* rate, const float* length, const float* speed,
        float* dq, float* dv, float* da, float* ds) {
    __shared__ float xbar[WORLDS * NFNE], vbar[WORLDS * NFNE];
    Reverse b{partials, force, rate, length, speed, da, ds, xbar, vbar};
    const int first = blockIdx.x * WORLDS;
    paths(b, q, v, first);
    __syncthreads();
    for (int i = threadIdx.x; i < WORLDS * NQ; i += blockDim.x) {
        const int w = i / NQ, axis = i % NQ;
        float x = 0.f, y = 0.f;
        for (int k = QF_ADR[axis]; k < QF_ADR[axis+1]; ++k) {
            x += xbar[w * NFNE + k];
            y += vbar[w * NFNE + k];
        }
        dq[first * NQ + i] = x;
        dv[first * NQ + i] = y;
    }
}
}  // namespace muscle_adjoint
}  // namespace bolt
