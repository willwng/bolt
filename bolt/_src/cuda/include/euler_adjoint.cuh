// One packed symplectic Euler update, and its pullback at fixed step size.
// The layout is the same as the accepted-step tape in diff_integrator.py.
#pragma once
#include "muscles.cuh"

namespace bolt::euler {
constexpr int V = NQ, A = V + NV, S = A + NM, M = S + NM, C = M + NA, WIDTH = C + 3 * NC;
constexpr int PRIMARY = NM ? NM : NV, NU = PRIMARY + NA;

struct Inputs {
    const MuscleMetadata* muscles;
    const float *tau, *minimum, *maximum, *settle;
    const float *x, *u, *dt, *acc, *rate, *length, *speed, *update;
};

struct Bars {
    const float* seed;
    float *x, *u, *acc, *rate, *length, *speed, *update;
};

__device__ inline float clamp_bar(float x, float lo, float hi, float bar) {
    return x >= lo && x <= hi ? bar : 0.f;
}

// Second derivative of a Gaussian with affine width, before rescaling x.
__device__ inline float gaussian_second(float x, float b1, float b2, float b3, float b4) {
    const float w = b3 + b4*x, z = b2-x, k = (b3 + b2*b4)/(w*w*w);
    return dgf::gaussian_like(x, b1, b2, w*w) * k * (z*z*k - 1.f - 3.f*b4*z/w);
}

__device__ inline float active_second(float s, float width) {
    using namespace dgf;
    const float x = (s-1.f)/width + 1.f;
    return (gaussian_second(x, B11, B21, B31, B41) + gaussian_second(x, B12, B22, B32, B42)
          + gaussian_second(x, B13, B23, B33, B43)) / (width*width);
}

struct FiberBars {
    float a, adot, s, rate, length, speed;
};

// The equilibrium solve has its own VJP in muscle_adjoint.cuh. Here rate is
// an independent input, including in the Jacobian and drift coefficients.
template<bool REV>
__device__ inline float fiber_step(const MuscleParams& m, float s, float rate, float L, float speed,
                                   float a, float adot, float h, float seed, FiberBars& b) {
    const float opt = m.optimal_fiber_length, slack = m.tendon_slack_length, lo = m.min_norm_fiber_length;
    const float v = rate / m.v_max;
    ContractionOut o = {};
    float phi = 0.f;
    if (m.optimal_pennation_angle > 1.e-8f) {
        const float z = m.height / (fmaxf(s, lo) * opt);
        phi = z < sinf(M_MAX_PENNATION_ANGLE) ? asinf(z) : M_MAX_PENNATION_ANGLE;
    }
    const float c = cosf(phi), sn = sinf(phi);
    o.li.norm_fiber_length = s;
    o.li.cos_pennation_angle = c;
    o.li.sin_pennation_angle = sn;
    const float fal = dgf::active_force_length(s, m.active_force_width_scale, m.b33_2);
    const float fpe = dgf::passive_force(s, m.strain_at_one_norm_force, m.passive_offset, m.passive_denom);
    const float fse = dgf::tendon_force((L - s*opt*c) / slack);
    const float fv = dgf::force_velocity(v);
    o.li.fiber_active_force_length_multiplier = fal;
    o.li.fiber_passive_force_length_multiplier = fpe;
    o.li.tendon_force_multiplier = fse;
    o.vi.norm_fiber_velocity = v;
    o.vi.fiber_force_velocity_multiplier = fv;
    const auto jt = fiber_state_jacobian(m, o, a, adot, speed);
    const bool stiff = -h * jt[0] > .5f;
    const float denom = 1.f - h * jt[0];
    const float r = stiff ? (rate + h * jt[1]) / denom : rate;
    const float raw = s + h*r;
    if constexpr (REV) {
        const float g = clamp_bar(raw, lo, m.max_norm_fiber_length, seed);
        b.s = g;
        b.rate = h*g;
        if (!stiff || g == 0.f) return raw;

        // J = -vmax Gs/Gv, drift = -vmax (GL speed + Ga adot)/Gv.
        // Pull back both ratios together, then differentiate the residual slopes.
        b.rate /= denom;
        const float drift_bar = h*b.rate, jac_bar = drift_bar*r;
        const float dfal = dgf::active_force_length_derivative(s, m.active_force_width_scale);
        const float dfpe = dgf::passive_force_derivative(fpe, m.strain_at_one_norm_force,
                                                         m.passive_offset, m.passive_denom);
        const float dfse = dgf::tendon_force_derivative(fse), dfv = dgf::force_velocity_derivative(v);
        const float beta = m.fiber_damping, slope = a*fal*dfv + beta, Gv = slope*c;
        const float gs = -m.v_max*jac_bar/Gv, gt = -m.v_max*drift_bar/Gv;
        const float gv = -(jac_bar*jt[0] + drift_bar*jt[1])/Gv;
        const bool tilted = s > lo && sn > 0.f && c > BOLT_SIG_REAL;
        const float dphi = tilted ? -sn/(c*s) : 0.f;
        const float proj = tilted ? 1.f/c : c;
        const float F = a*fal*fv + fpe + beta*v;
        const float f_bar = -gs*sn*dphi;
        const float ga = gt*adot;
        b.speed = -gt*dfse/slack;
        b.adot = gt*fal*fv*c;
        b.a = gs*dfal*fv*c + f_bar*fal*fv + gv*fal*dfv*c;
        const float fal_bar = f_bar*a*fv + gv*a*dfv*c + ga*fv*c;
        const float fv_bar = gs*a*dfal*c + f_bar*a*fal + ga*fal*c;
        const float z = dgf::D2*v + dgf::D3;
        const float ddfv = -dfv*dgf::D2*z/(1.f + z*z);
        b.rate += (fv_bar*dfv + f_bar*beta + gv*a*fal*c*ddfv)/m.v_max;
        const float se_bar = (gs*opt*proj - gt*speed) / slack;
        b.length = se_bar*dgf::tendon_stiffness()*dfse/slack;
        b.s += fal_bar*dfal + f_bar*dfpe - b.length*opt*c
             + gs*c*(a*fv*active_second(s, m.active_force_width_scale) + dfpe*dgf::KPE/m.strain_at_one_norm_force);
        float c_bar = gs*(a*dfal*fv + dfpe) + gv*slope + ga*fal*fv - b.length*s*opt;
        float sn_bar = -gs*F*dphi;
        if (tilted) {
            const float dp_bar = -gs*F*sn;
            sn_bar -= dp_bar/(c*s);
            c_bar -= dp_bar*dphi/c + gs*dfse*opt/(slack*c*c);
            b.s -= dp_bar*dphi/s;
        } else {
            c_bar += gs*dfse*opt/slack;
        }
        if (s > lo && phi < M_MAX_PENNATION_ANGLE)
            b.s += (sn_bar*c - c_bar*sn)*dphi;
    }
    return raw;
}

template<bool REV>
__device__ inline void muscle(const Inputs& in, int w, int i, float h, float* out, const Bars& b) {
    const auto& m = in.muscles[i];
    const int x = w*WIDTH + i, u = w*NU + i, j = w*NM + i;
    const float a = in.x[x+A], delta = in.u[u] - a;
    const float k = .5f + 1.5f*a, ta = m.activation_time_const, td = m.deactivation_time_const;
    float adot, da, de;
    if constexpr (DGF) {
        const float t = tanhf(m.activation_dynamics_smoothing*delta);
        const float up = (.5f*t + .5f)/(ta*k), down = (.5f - .5f*t)*k/td;
        adot = (up + down)*delta;
        de = up + down + delta*.5f*m.activation_dynamics_smoothing*(1.f-t*t)*(1.f/(ta*k) - k/td);
        da = 1.5f*delta*(down-up)/k - de;
    } else {
        const float tau = delta > 0.f ? ta*k : td/k;
        adot = delta/tau;
        de = 1.f/tau;
        da = (delta > 0.f ? -1.5f : 1.5f)*adot/k - de;
    }
    const float raw = a + h*adot;
    FiberBars f = {};
    float next = 0.f;
    if (!m.ignore_tendon_compliance) {
        const float s = in.x[x+S], rate = in.rate[j];
        if constexpr (IMPLICIT) {
            next = fiber_step<REV>(muscle_params(m), s, rate, in.length[j], in.speed[j],
                                   a, adot, h, REV ? b.seed[x+S] : 0.f, f);
        } else {
            next = s + h*rate;
            if constexpr (REV) {
                f.s = clamp_bar(next, m.min_norm_fiber_length, m.max_norm_fiber_length, b.seed[x+S]);
                f.rate = h*f.s;
            }
        }
        next = wp::clamp(next, m.min_norm_fiber_length, m.max_norm_fiber_length);
    }
    if constexpr (REV) {
        const float g = clamp_bar(raw, m.min_activation, m.max_activation, b.seed[x+A]);
        const float gadot = h*g + f.adot;
        b.x[x+A] = g + f.a + gadot*da;
        b.u[u] = gadot*de;
        b.x[x+S] = f.s;
        b.rate[j] = f.rate;
        if constexpr (IMPLICIT) {
            b.length[j] = f.length;
            b.speed[j] = f.speed;
        }
    } else {
        out[x+A] = wp::clamp(raw, m.min_activation, m.max_activation);
        out[x+S] = next;
    }
}

// One lane owns an additive coordinate or a complete rotation. The latter
// also owns the three angular speeds so the pullback needs no atomics.
template<bool REV>
__device__ inline void joint(const Inputs& in, int w, int i, float h, float* out, const Bars& b) {
    const int kind = KIND[i];
    if (kind < 0) return;
    const int q = w*WIDTH + QADR[i], v = w*WIDTH + V + i, j = w*NV + i;
    const float u = in.x[v] + h*in.acc[j];
    if (!kind) {
        if constexpr (REV) {
            b.x[q] = b.seed[q];
            b.x[v] = b.seed[v] + h*b.seed[q];
            b.acc[j] = h*b.x[v];
        } else {
            out[q] = in.x[q] + h*u;
            out[v] = u;
        }
        return;
    }

    const float y = in.x[v+1] + h*in.acc[j+1], z = in.x[v+2] + h*in.acc[j+2];
    const vec3 omega(u, y, z), p(in.x[q], in.x[q+1], in.x[q+2]);
    vec3 dw, dp;
    if (kind == 1) {
        const float r = in.x[q+3], t = .5f*h;
        const vec3 xyz = p + (omega*r + wp::cross(omega, p))*t;
        const float scalar = r - t*wp::dot(p, omega);
        const float norm = sqrtf(wp::dot(xyz, xyz) + scalar*scalar);
        const float den = fmaxf(norm, 1.e-12f);
        const vec3 unit = xyz/den;
        const float real = scalar/den;
        if constexpr (REV) {
            const vec3 g(b.seed[q], b.seed[q+1], b.seed[q+2]);
            const float gr = b.seed[q+3];
            const float proj = norm >= 1.e-12f ? wp::dot(unit,g) + real*gr : 0.f;
            const vec3 d = (g - unit*proj)/den;
            const float ds = (gr - real*proj)/den;
            dp = d + (wp::cross(d, omega) - omega*ds)*t;
            dw = (d*r + wp::cross(p, d) - p*ds)*t;
            b.x[q+3] = ds + t*wp::dot(omega, d);
        } else {
            dp = unit;
            out[q+3] = real;
        }
    } else {
        const float sx = sinf(p[0]), cx = cosf(p[0]), sy = sinf(p[1]), cy = cosf(p[1]);
        const float t = (sx*y - cx*z)/cy, r = cx*y + sx*z;
        if constexpr (REV) {
            const float gx = b.seed[q], gy = b.seed[q+1], gz = b.seed[q+2];
            const float dt = h*(gx*sy-gz)/cy;
            dp = vec3(gx + dt*r - h*gy*t*cy, gy + h*gx*t*cy + dt*t*sy, gz);
            dw = vec3(h*gx, h*gy*cx + dt*sx, h*gy*sx - dt*cx);
        } else {
            dp = p + vec3(u + t*sy, r, -t)*h;
        }
    }
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        if constexpr (REV) {
            b.x[q+k] = dp[k];
            b.x[v+k] = b.seed[v+k] + dw[k];
            b.acc[j+k] = h*b.x[v+k];
        } else {
            out[q+k] = dp[k];
            out[v+k] = omega[k];
        }
    }
}

template<bool REV>
__device__ void step(Inputs in, float* out, Bars b) {
    const int w = blockIdx.x, i = threadIdx.x;
    const float h = in.dt[w];
    for (int k = i; k < NM; k += blockDim.x) muscle<REV>(in, w, k, h, out, b);
    for (int k = i; k < NV; k += blockDim.x) {
        joint<REV>(in, w, k, h, out, b);
        if constexpr (REV && !NM) b.u[w*NU+k] = 0.f;
    }
    for (int k = i; k < NA; k += blockDim.x) {
        const int x = w*WIDTH+M+k, u = w*NU+PRIMARY+k;
        const float tau = in.tau[k], command = in.u[u], m = in.x[x];
        const float raw = tau == 0.f ? command : m + h*((command-m)/tau);
        if constexpr (REV) {
            const float g = clamp_bar(raw, in.minimum[k], in.maximum[k], b.seed[x]);
            b.u[u] = tau == 0.f ? g : h*g/tau;
            b.x[x] = g - b.u[u];
        } else out[x] = wp::clamp(raw, in.minimum[k], in.maximum[k]);
    }
    for (int k = i; k < NC; k += blockDim.x) {
        const int x = w*WIDTH+C+3*k, j = 3*(w*NC+k);
        if (!in.update) {
            for (int l = 0; l < 3; ++l) {
                if constexpr (REV) b.x[x+l] = b.seed[x+l];
                else out[x+l] = in.x[x+l];
            }
            continue;
        }
        const bool slide = h > BOLT_SIG_REAL;
        const float t = slide ? wp::clamp(in.update[j]/h/in.settle[k], 0.f, 1.f) : 0.f;
        if constexpr (REV) {
            b.x[x] = slide ? 0.f : b.seed[x];
            b.x[x+1] = b.x[x+2] = 0.f;
            b.update[j] = slide ? b.seed[x]*30.f*t*t*(1.f-t)*(1.f-t)/in.settle[k]/h : 0.f;
            b.update[j+1] = b.seed[x+1];
            b.update[j+2] = b.seed[x+2];
        } else {
            out[x] = slide ? t*t*t*(10.f+t*(6.f*t-15.f)) : in.x[x];
            out[x+1] = in.update[j+1];
            out[x+2] = in.update[j+2];
        }
    }
}
extern "C" __global__ void bolt_euler_step(Inputs in, float* out) { step<false>(in, out, {}); }
extern "C" __global__ void bolt_euler_adjoint(Inputs in, Bars b) { step<true>(in, nullptr, b); }
}  // namespace bolt::euler
