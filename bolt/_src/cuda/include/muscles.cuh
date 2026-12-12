// Muscle activation and contraction of one muscle, mirroring bolt/_src/muscle/activation.py, contraction.py
// (_contraction_dynamics_fused_kernel, _set_state, fiber_state_jacobian_dgf), force_curves.py, pennation.py and
// curves/dgf.py, with the operations in the same order (Python's x ** 2.0 is Warp's pow, so it is powf here too).
// Contraction: ContractionType.DGF only (muscle_spec.check_supported).
#pragma once

#include "spatial.cuh"

namespace bolt {

// bolt.types.MuscleMetadata (80 bytes)
struct MuscleMetadata {
    bool ignore_tendon_compliance;
    float max_isometric_force;
    float optimal_fiber_length;
    float tendon_slack_length;
    float optimal_pennation_angle;
    float fiber_damping;
    float v_max;
    float min_norm_fiber_length;
    float max_norm_fiber_length;
    float active_force_width_scale;
    float strain_at_zero_force;
    float strain_at_one_norm_force;
    float stiffness_at_low_force;
    float stiffness_at_one_norm_force;
    float curviness;
    float activation_time_const;
    float deactivation_time_const;
    float activation_dynamics_smoothing;
    float min_activation;
    float max_activation;
};

// bolt.types.MuscleLengthInfo (52 bytes)
struct MuscleLengthInfo {
    float fiber_length;
    float fiber_length_along_tendon;
    float norm_fiber_length;
    float tendon_length;
    float norm_tendon_length;
    float tendon_strain;
    float pennation_angle;
    float cos_pennation_angle;
    float sin_pennation_angle;
    float fiber_passive_force_length_multiplier;
    float fiber_active_force_length_multiplier;
    float tendon_force_multiplier;
    bool fiber_state_clamped;  // not written by the contraction kernel
};

// bolt.types.FiberVelocityInfo (32 bytes)
struct FiberVelocityInfo {
    float fiber_velocity;
    float fiber_velocity_along_tendon;
    float norm_fiber_velocity;
    float pennation_angular_velocity;
    float tendon_velocity;
    float norm_tendon_velocity;
    float fiber_force_velocity_multiplier;
    float fiber_damping_force_multiplier;
};

// bolt.types.MuscleDynamicsInfo (28 bytes)
struct MuscleDynamicsInfo {
    float fiber_force;
    float fiber_force_along_tendon;
    float norm_fiber_force;
    float active_fiber_force;
    float passive_fiber_force;
    float tendon_force;
    float norm_tendon_force;
};

static_assert(sizeof(MuscleMetadata) == 80, "MuscleMetadata layout");
static_assert(sizeof(MuscleLengthInfo) == 52, "MuscleLengthInfo layout");
static_assert(sizeof(FiberVelocityInfo) == 32, "FiberVelocityInfo layout");
static_assert(sizeof(MuscleDynamicsInfo) == 28, "MuscleDynamicsInfo layout");

// bolt.consts
constexpr float M_MIN_NORM_TENDON_FORCE = 0.0f;
constexpr float M_MAX_NORM_TENDON_FORCE = 5.0f;
constexpr float M_MAX_PENNATION_ANGLE = 1.47062891f;

// --- activation.py ---

__device__ inline float activation_derivative_dgf(float activation, float excitation, float act_tc, float deact_tc,
                                                  float smoothing) {
    float time_const_fact = 0.5f + 1.5f * activation;
    float tmp_act = 1.0f / (act_tc * time_const_fact);
    float tmp_deact = time_const_fact / deact_tc;
    float f = 0.5f * tanhf(smoothing * (excitation - activation));
    float time_const = tmp_act * (f + 0.5f) + tmp_deact * (-f + 0.5f);
    return time_const * (excitation - activation);
}

__device__ inline float activation_derivative_millard(float activation, float excitation, float act_tc,
                                                      float deact_tc) {
    float tau;
    if (excitation > activation)
        tau = act_tc * (0.5f + 1.5f * activation);
    else
        tau = deact_tc / (0.5f + 1.5f * activation);
    return (excitation - activation) / tau;
}

// --- curves/dgf.py ---
namespace dgf {
constexpr float B11 = 0.8150671134243542f, B21 = 1.055033428970575f, B31 = 0.162384573599574f,
                B41 = 0.063303448465465f;
constexpr float B12 = 0.433004984392647f, B22 = 0.716775413397760f, B32 = -0.029947116970696f,
                B42 = 0.200356847296188f;
constexpr float B13 = 0.1f, B23 = 1.0f, B33 = 0.353553390593274f, B43 = 0.0f;
constexpr float C1 = 0.200f, C2 = 1.0f, C3 = 0.200f;
constexpr float D1 = -0.3211346127989808f, D2 = -8.149f, D3 = -0.374f, D4 = 0.8825327733249912f;
constexpr float KPE = 4.0f;
constexpr float TENDON_STRAIN_AT_ONE_NORM_FORCE = 0.049f;

// width2: powf(b3 + b4 * x, 2.0f)
__device__ inline float gaussian_like(float x, float b1, float b2, float width2) {
    return b1 * expf(-0.5f * powf(x - b2, 2.0f) / width2);
}

// b33_2: powf(B33, 2.0f) (MuscleParams), the third curve's width: B43 is 0, and b3 + 0 * x is b3 for a finite x (with
// an infinite one, the first two curves are NaN as they were)
__device__ inline float active_force_length(float norm_fiber_length, float width_scale, float b33_2) {
    static_assert(B43 == 0.0f, "the third curve's width is constant");
    float x = (norm_fiber_length - 1.0f) / width_scale + 1.0f;
    return gaussian_like(x, B11, B21, powf(B31 + B41 * x, 2.0f)) +
           gaussian_like(x, B12, B22, powf(B32 + B42 * x, 2.0f)) + gaussian_like(x, B13, B23, b33_2);
}

// calc_gaussian_like_curve_der
__device__ inline float gaussian_like_derivative(float x, float b1, float b2, float b3, float b4) {
    float w = b3 + b4 * x;
    return b1 * expf(-(b2 - x) * (b2 - x) / (2.0f * w * w)) * (b2 - x) * (b3 + b2 * b4) / (w * w * w);
}

__device__ inline float active_force_length_derivative(float norm_fiber_length, float width_scale) {
    float x = (norm_fiber_length - 1.0f) / width_scale + 1.0f;
    return (gaussian_like_derivative(x, B11, B21, B31, B41) + gaussian_like_derivative(x, B12, B22, B32, B42) +
            gaussian_like_derivative(x, B13, B23, B33, B43)) /
           width_scale;
}

__device__ inline float force_velocity(float v) {
    float temp_v = D2 * v + D3;
    float sqrt_term = sqrtf(temp_v * temp_v + 1.0f);
    float temp_log_arg = temp_v >= 0.0f ? temp_v + sqrt_term : 1.0f / (sqrt_term - temp_v);
    return D1 * logf(temp_log_arg) + D4;
}

__device__ inline float force_velocity_derivative(float v) {
    float temp_v = D2 * v + D3;
    return (D1 * D2) / sqrtf(temp_v * temp_v + 1.0f);
}

__device__ inline float force_velocity_inverse(float fv) { return (sinhf(1.0f / D1 * (fv - D4)) - D3) / D2; }

__device__ inline float passive_force_offset(float min_norm_fiber_length, float e0) {
    return expf(KPE * (min_norm_fiber_length - 1.0f) / e0);
}

// offset, denom: passive_force_offset, and expf(KPE) - offset (MuscleParams)
__device__ inline float passive_force(float norm_fiber_length, float e0, float offset, float denom) {
    return (expf(KPE * (norm_fiber_length - 1.0f) / e0) - offset) / denom;
}

// calc_passive_force_multiplier_derivative, from passive_force's value fpe (offset, denom: passive_force's)
__device__ inline float passive_force_derivative(float fpe, float e0, float offset, float denom) {
    return (KPE / e0) * (fpe + offset / denom);
}

__device__ inline float tendon_stiffness() {
    return logf((1.0f + C3) / C1) / (1.0f + TENDON_STRAIN_AT_ONE_NORM_FORCE - C2);
}

__device__ inline float tendon_force(float norm_tendon_length) {  // clamped
    float tmp = C1 * expf(tendon_stiffness() * (norm_tendon_length - C2)) - C3;
    return wp::clamp(tmp, M_MIN_NORM_TENDON_FORCE, M_MAX_NORM_TENDON_FORCE);
}

// calc_clamped_tendon_force_multiplier_derivative, from tendon_force's value fse: zero at the clamps
__device__ inline float tendon_force_derivative(float fse) {
    return fse <= M_MIN_NORM_TENDON_FORCE || fse >= M_MAX_NORM_TENDON_FORCE ? 0.0f : tendon_stiffness() * (fse + C3);
}
}  // namespace dgf

// A muscle's parameters as the contraction reads them: the MuscleMetadata fields it uses, then the terms of the curves
// and the pennation that depend only on them, computed once per pipeline (muscle_params) by the very expressions the
// contraction used to evaluate per call, so the results are the same. MUSCLE_ROWS float4 rows, which the kernel loads
// from a table of rows by muscle, so that a warp's loads of a row are contiguous
struct alignas(16) MuscleParams {
    float max_isometric_force;
    float optimal_fiber_length;
    float tendon_slack_length;
    float optimal_pennation_angle;
    float fiber_damping;
    float v_max;
    float min_norm_fiber_length;
    float max_norm_fiber_length;
    float active_force_width_scale;
    float strain_at_one_norm_force;
    float activation_time_const;
    float deactivation_time_const;
    float activation_dynamics_smoothing;
    float ignore_tendon_compliance;  // 1 or 0
    float height;  // optimal_fiber_length * sinf(optimal_pennation_angle): the pennated fiber's constant height
    float passive_offset;  // dgf::passive_force's offset and denominator
    float passive_denom;
    float b33_2;  // powf(dgf::B33, 2.0f), the third active force-length curve's squared width (the same for all)
    float unused[2];
};
constexpr int MUSCLE_ROWS = sizeof(MuscleParams) / sizeof(float4);

__device__ inline MuscleParams muscle_params(const MuscleMetadata& mm) {
    MuscleParams p;
    p.max_isometric_force = mm.max_isometric_force;
    p.optimal_fiber_length = mm.optimal_fiber_length;
    p.tendon_slack_length = mm.tendon_slack_length;
    p.optimal_pennation_angle = mm.optimal_pennation_angle;
    p.fiber_damping = mm.fiber_damping;
    p.v_max = mm.v_max;
    p.min_norm_fiber_length = mm.min_norm_fiber_length;
    p.max_norm_fiber_length = mm.max_norm_fiber_length;
    p.active_force_width_scale = mm.active_force_width_scale;
    p.strain_at_one_norm_force = mm.strain_at_one_norm_force;
    p.activation_time_const = mm.activation_time_const;
    p.deactivation_time_const = mm.deactivation_time_const;
    p.activation_dynamics_smoothing = mm.activation_dynamics_smoothing;
    p.ignore_tendon_compliance = mm.ignore_tendon_compliance ? 1.0f : 0.0f;
    p.height = mm.optimal_fiber_length * sinf(mm.optimal_pennation_angle);
    p.passive_offset = dgf::passive_force_offset(mm.min_norm_fiber_length, mm.strain_at_one_norm_force);
    p.passive_denom = expf(dgf::KPE) - p.passive_offset;
    // (b3 + b4 * x of a run-time x, as active_force_length evaluated it: the compiler could fold powf(B33, 2.0f) to
    // another rounding than the device's powf)
    p.b33_2 = powf(dgf::B33 + dgf::B43 * mm.min_norm_fiber_length, 2.0f);
    p.unused[0] = p.unused[1] = 0.0f;
    return p;
}

// Muscle m's MuscleParams from the table of rows (row r of muscle m at r * nm + m), and back
__device__ inline MuscleParams load_muscle_params(const float4* __restrict__ table, int nm, int m) {
    MuscleParams p;
    float4* rows = reinterpret_cast<float4*>(&p);
#pragma unroll
    for (int r = 0; r < MUSCLE_ROWS; ++r) rows[r] = table[r * nm + m];
    return p;
}

__device__ inline void store_muscle_params(float4* table, int nm, int m, const MuscleParams& p) {
    const float4* rows = reinterpret_cast<const float4*>(&p);
    for (int r = 0; r < MUSCLE_ROWS; ++r) table[r * nm + m] = rows[r];
}

// --- force_curves.calc_damped_norm_fiber_velocity (DGF curves) ---
__device__ inline float damped_norm_fiber_velocity(float f_iso, float a, float fal, float fpe, float fse, float beta,
                                                   float cos_phi, uint32_t* rng_state, float& fv_out) {
    const int max_iter = 20;
    float tol = fmaxf(1e-10f * f_iso, BOLT_SIG_REAL * 100.0f);
    float err = 1e10f;
    int i = 0;
    // undamped estimate as initial guess
    float fv = (fse / fmaxf(cos_phi, 0.01f) - fpe) / (fmaxf(a, 0.01f) * fmaxf(fal, 0.01f));
    float v = dgf::force_velocity_inverse(fv);
    v = wp::clamp(v, -1.0f, 1.0f);
    while (fabsf(err) > tol && i < max_iter) {
        fv = dgf::force_velocity(v);
        float fvDer = dgf::force_velocity_derivative(v);
        float fiber_force = f_iso * (a * fal * fv + fpe + beta * v);
        err = fiber_force * cos_phi - fse * f_iso;
        float df = f_iso * (a * fal * fvDer + beta);
        float derr = df * cos_phi;
        if (fabsf(err) > tol && fabsf(derr) > BOLT_SIG_REAL) {
            v = v + (-err / derr);
        } else if (fabsf(derr) < BOLT_SIG_REAL) {
            // Perturb the solution if we lost rank: shouldn't happen
            uint32_t state = rng_state[0];  // a copy, as Warp's generated code passes it (randf advances it)
            float perturbation = 2.0f * wp::randf(state) - 1.0f;
            atomicAdd(rng_state, 1u);
            v = v + perturbation * 0.05f;
        }
        i += 1;
    }
    fv_out = fv;
    return v;
}

// --- contraction._contraction_dynamics_fused_kernel, then _set_state ---
struct ContractionOut {
    MuscleLengthInfo li;
    FiberVelocityInfo vi;
    MuscleDynamicsInfo di;
};

__device__ inline ContractionOut contraction(const MuscleParams& mm, float path_length, float path_velocity,
                                             float activation, float m_state, uint32_t* rng_state) {
    ContractionOut o;
    float fiber_length, norm_fiber_length;
    if (mm.ignore_tendon_compliance) {  // rigid tendon: pennation.calc_fiber_length, then clamped
        float minimum_fiber_length = mm.min_norm_fiber_length * mm.optimal_fiber_length;
        float fiber_length_AT = path_length - mm.tendon_slack_length;
        float minimum_AT = minimum_fiber_length * cosf(M_MAX_PENNATION_ANGLE);
        if (fiber_length_AT >= minimum_AT) {
            // h * h + fiber_length_AT * fiber_length_AT, with the fused multiply-add the compiler chose when the
            // height was computed here (with the height loaded, it fuses the other product)
            fiber_length = sqrtf(__fmaf_rn(fiber_length_AT, fiber_length_AT, __fmul_rn(mm.height, mm.height)));
        } else {
            fiber_length = minimum_fiber_length;
        }
        fiber_length = wp::clamp(fiber_length, mm.min_norm_fiber_length * mm.optimal_fiber_length,
                                 mm.max_norm_fiber_length * mm.optimal_fiber_length);
        norm_fiber_length = fiber_length / mm.optimal_fiber_length;
    } else {  // elastic tendon: the state is the (clamped) normalized fiber length
        norm_fiber_length = m_state;
        fiber_length = norm_fiber_length * mm.optimal_fiber_length;
    }

    const float min_norm_fiber_length = mm.min_norm_fiber_length;
    // pennation.calc_pennation_angle, the geometry at the clamped length so the angle is continuous at the minimum
    // Unpennated, the angle is 0, whose cosine, sine and tangent are exactly 1, 0 and 0
    const bool pennated = mm.optimal_pennation_angle > 1e-8f;
    float pennation_angle = 0.0f, cos_pa = 1.0f, sin_pa = 0.0f;
    if (pennated) {
        float max_sin = sinf(M_MAX_PENNATION_ANGLE);
        float fl = fmaxf(norm_fiber_length, min_norm_fiber_length) * mm.optimal_fiber_length;
        float sin_phi = mm.height / fl;
        pennation_angle = sin_phi < max_sin ? asinf(sin_phi) : M_MAX_PENNATION_ANGLE;
        cos_pa = cosf(pennation_angle);
        sin_pa = sinf(pennation_angle);
    }
    float fiber_length_along_tendon = fiber_length * cos_pa;
    float tendon_length = path_length - fiber_length_along_tendon;
    float norm_tendon_length = tendon_length / mm.tendon_slack_length;
    float tendon_strain = norm_tendon_length - 1.0f;
    float fpl = dgf::passive_force(norm_fiber_length, mm.strain_at_one_norm_force, mm.passive_offset, mm.passive_denom);
    float fal = dgf::active_force_length(norm_fiber_length, mm.active_force_width_scale, mm.b33_2);
    float ftl = dgf::tendon_force(norm_tendon_length);

    // velocity
    float v_max_ms = mm.v_max * mm.optimal_fiber_length;
    float norm_fiber_velocity, fv_mult;
    if (mm.ignore_tendon_compliance) {
        if (tendon_length < mm.tendon_slack_length - BOLT_SIG_REAL) {  // buckling tendon
            norm_fiber_velocity = 0.0f;
            fv_mult = 1.0f;
        } else {
            float dlce = (path_velocity - 0.0f) * cos_pa;
            norm_fiber_velocity = dlce / v_max_ms;
            fv_mult = dgf::force_velocity(norm_fiber_velocity);
        }
    } else if (mm.fiber_damping > 0.0f) {
        norm_fiber_velocity = damped_norm_fiber_velocity(mm.max_isometric_force, activation, fal, fpl, ftl,
                                                         mm.fiber_damping, cos_pa, rng_state, fv_mult);
    } else {
        float fv = (ftl / cos_pa - fpl) / (activation * fal);
        norm_fiber_velocity = dgf::force_velocity_inverse(fv);
        fv_mult = fv;
    }

    float fiber_velocity = norm_fiber_velocity * v_max_ms;
    float pennation_angular_velocity = pennated ? -(fiber_velocity / fiber_length) * tanf(pennation_angle) : 0.0f;
    float fiber_velocity_along_tendon = fiber_velocity * cos_pa - fiber_length * sin_pa * pennation_angular_velocity;
    float tendon_velocity = path_velocity - fiber_velocity * cos_pa + fiber_length * sin_pa * pennation_angular_velocity;
    float norm_tendon_velocity = tendon_velocity / mm.tendon_slack_length;

    // pennation.is_fiber_state_clamped
    bool clamped = (norm_fiber_length <= min_norm_fiber_length && norm_fiber_velocity < 0.0f) ||
                   (norm_fiber_length < min_norm_fiber_length);
    if (clamped) {
        norm_fiber_velocity = 0.0f;
        fiber_velocity = 0.0f;
        fiber_velocity_along_tendon = 0.0f;
        pennation_angular_velocity = 0.0f;
        tendon_velocity = path_velocity;
        norm_tendon_velocity = tendon_velocity / mm.tendon_slack_length;
        fv_mult = 1.0f;
    }

    // dynamics
    float fm = 0.0f, aFm = 0.0f, p1Fm = 0.0f, p2Fm = 0.0f, pFm = 0.0f, fmAT = 0.0f;
    if (!clamped) {
        aFm = mm.max_isometric_force * activation * fal * fv_mult;
        p1Fm = mm.max_isometric_force * fpl;
        p2Fm = mm.max_isometric_force * mm.fiber_damping * norm_fiber_velocity;
        pFm = p1Fm + p2Fm;
        fm = aFm + pFm;
        if (mm.ignore_tendon_compliance && fm < 0.0f) {
            fm = 0.0f;
            p2Fm = -aFm - p1Fm;
            pFm = p1Fm + p2Fm;
        }
        fmAT = fm * cos_pa;
    }
    float fse = mm.ignore_tendon_compliance ? fmAT / mm.max_isometric_force : ftl;

    o.li.fiber_length = fiber_length;
    o.li.pennation_angle = pennation_angle;
    o.li.cos_pennation_angle = cos_pa;
    o.li.sin_pennation_angle = sin_pa;
    o.li.norm_fiber_length = norm_fiber_length;
    o.li.fiber_length_along_tendon = fiber_length_along_tendon;
    o.li.tendon_length = tendon_length;
    o.li.norm_tendon_length = norm_tendon_length;
    o.li.tendon_strain = tendon_strain;
    o.li.fiber_passive_force_length_multiplier = fpl;
    o.li.fiber_active_force_length_multiplier = fal;
    o.li.tendon_force_multiplier = ftl;

    o.vi.fiber_velocity = fiber_velocity;
    o.vi.fiber_velocity_along_tendon = fiber_velocity_along_tendon;
    o.vi.norm_fiber_velocity = norm_fiber_velocity;
    o.vi.pennation_angular_velocity = pennation_angular_velocity;
    o.vi.tendon_velocity = tendon_velocity;
    o.vi.norm_tendon_velocity = norm_tendon_velocity;
    o.vi.fiber_force_velocity_multiplier = fv_mult;
    o.vi.fiber_damping_force_multiplier = mm.fiber_damping * norm_fiber_velocity;

    o.di.fiber_force = fm;
    o.di.fiber_force_along_tendon = fmAT;
    o.di.norm_fiber_force = fm / mm.max_isometric_force;
    o.di.active_fiber_force = aFm;
    o.di.passive_fiber_force = pFm;
    o.di.tendon_force = fse * mm.max_isometric_force;
    o.di.norm_tendon_force = fse;
    return o;
}

// --- the fiber state's derivatives for the adaptive Euler attempts ---

// What the attempt kernels read of a compliant fiber's state derivative sdot besides its value, from the contraction
// that computed it: J = d sdot / ds and sdot_t = d sdot / dt at fixed s (the linearly implicit fiber update), and
// whether sdot has a kink there (Richardson extrapolation leaves the fiber out)
struct FiberStep {
    float jac, dot_t;
    int kink;
};
static_assert(sizeof(FiberStep) == 12, "FiberStep layout (pipeline.py allocates 3 words per muscle)");

// contraction.is_fiber_pinned
__device__ inline bool fiber_pinned(const MuscleParams& mm, const ContractionOut& o) {
    return o.li.norm_fiber_length <= mm.min_norm_fiber_length && o.vi.norm_fiber_velocity == 0.0f;
}

// x, opaque to the compiler: no expression of it merges with (or changes the fused multiply-adds of) the code that
// computed it
__device__ inline float opaque(float x) {
    asm volatile("" : "+f"(x));
    return x;
}

// contraction.fiber_state_jacobian_dgf: (J, sdot_t) of an elastic tendon's fiber. On opaque copies of the contraction's
// outputs: else the compiler fuses some of the contraction's products differently, which moves where the fiber
// velocity solve stops
__device__ inline wp::vec2 fiber_state_jacobian(const MuscleParams& mm, const ContractionOut& o, float activation,
                                                float activation_dot, float path_velocity) {
    if (fiber_pinned(mm, o)) return wp::vec2(0.0f, 0.0f);
    const float s = opaque(o.li.norm_fiber_length), v = opaque(o.vi.norm_fiber_velocity);
    const float cphi = opaque(o.li.cos_pennation_angle), sphi = opaque(o.li.sin_pennation_angle);
    const float fal = opaque(o.li.fiber_active_force_length_multiplier);
    const float fpe = opaque(o.li.fiber_passive_force_length_multiplier);
    const float fv = opaque(o.vi.fiber_force_velocity_multiplier), beta = mm.fiber_damping, a = opaque(activation);

    const float dfal = dgf::active_force_length_derivative(s, mm.active_force_width_scale);
    const float dfpe = dgf::passive_force_derivative(fpe, mm.strain_at_one_norm_force, mm.passive_offset,
                                                     mm.passive_denom);
    const float dfse = dgf::tendon_force_derivative(opaque(o.li.tendon_force_multiplier));
    const float dfv = dgf::force_velocity_derivative(v);

    float dphi = 0.0f, dscos = cphi;
    if (s > mm.min_norm_fiber_length && sphi > 0.0f && cphi > BOLT_SIG_REAL) {
        dphi = -(sphi / cphi) / s;
        dscos = 1.0f / cphi;
    }

    const float F = a * fal * fv + fpe + beta * v;
    const float Gv = (a * fal * dfv + beta) * cphi;
    if (fabsf(Gv) < BOLT_SIG_REAL) return wp::vec2(0.0f, 0.0f);
    const float dlt = -(mm.optimal_fiber_length / mm.tendon_slack_length) * dscos;
    const float Gs = (a * dfal * fv + dfpe) * cphi - F * sphi * dphi - dfse * dlt;
    const float GL = -dfse / mm.tendon_slack_length;
    const float Ga = fal * fv * cphi;
    return wp::vec2(-mm.v_max * Gs / Gv, -mm.v_max * (GL * path_velocity + Ga * activation_dot) / Gv);
}

}  // namespace bolt
