// The fused force kernel: one warp per world. Collision of the model's candidate geom pairs and their Hunt-Crossley
// forces (lanes over pairs, then summed per body in pair order instead of with atomics), the stateful contacts (lanes
// over contacts, summed the same way), gravity, joint springs and dampers, coordinate limit forces, actuators, the
// muscles' generalized forces in mobility space (N^T qfrc_muscle), the body / mobility force totals, and with implicit
// friction damping the bodies' contact damping matrices (body_C_contact, for the dynamics). Mirrors
// realize_forces (forces.py, hunt_crossley.py, stateful_contacts.py, limit_force.py, actuators.py) with
// collision_driver.collision before it. The force parts (body_F_gravity, body_F_contact, the ufrc_ parts) are
// observations, written only with OBS: the dynamics and the integrator read the totals and the state derivatives
//
// Include after the generated model header (namespace fmodel: sizes, geom and pair tables, the stateful contacts'
// bodies and sites, the per-dof limit and actuator lists, the set of mobilizer types MOB_TYPES).
#pragma once

#include "contacts.cuh"
#include "mobilizers.cuh"

namespace bolt {

// bolt.types.CoordinateLimitForce (32 bytes)
struct CoordinateLimitForce {
    wp::vec2 qpos_range;
    int qpos_adr;
    int dof_adr;
    wp::vec2 stiffness;
    float damping;
    float transition;
};
// bolt.types.ActuatorMetadata (24 bytes)
struct ActuatorMetadata {
    float optimal_force;
    float activation_time_constant;
    int coordinate;
    float default_activation;
    float min_activation;
    float max_activation;
};
static_assert(sizeof(CoordinateLimitForce) == 32, "CoordinateLimitForce layout");
static_assert(sizeof(ActuatorMetadata) == 24, "ActuatorMetadata layout");

struct FrcArgs {
    // Data in
    const bool* integration_done;
    const float* qpos;
    const float* qvel;
    const float* a_act;
    const transform* mob_X_GB;
    const spatial_vector* body_V_GB;
    const float* qfrc_muscle;
    const spatial_vector* body_F_muscle;
    const spatial_vector* body_F_applied;
    const float* ufrc_applied;
    const vec3* stl_contact_state;
    // Model
    const transform* geom_X_loc;
    const vec3* geom_size;
    const vec3* geom_friction;
    const float* geom_stiffness;
    const float* geom_dissipation;
    const float* geom_transition_velocity;
    const int* geom_priority;
    const float* body_mass;
    const vec3* body_mass_center;
    const float* qpos_spring_rest;
    const float* dof_stiffness;
    const float* dof_damping;
    const CoordinateLimitForce* coordinate_limit_force;
    const ActuatorMetadata* actuator_metadata;
    const StatefulContact* stl_contact;
    const vec3* site_offset;
    // Data out
    spatial_vector* body_F_gravity;
    spatial_vector* body_F_contact;
    spatial_vector* body_F;
    float* ufrc_spring;
    float* ufrc_damper;
    float* ufrc_limit;
    float* ufrc_actuator;
    float* ufrc_muscle;
    float* ufrc_total;
    vec3* stl_contact_state_dot;
    mat66* body_C_contact;  // (implicit friction damping)
};

struct FrcShared {
    Geom geom[fmodel::NGEOM > 0 ? fmodel::NGEOM : 1];
    float spring[fmodel::NV];
    float muscle[fmodel::NV];
    float limit[fmodel::NLIMIT > 0 ? fmodel::NLIMIT : 1];
    float actuator[fmodel::NACT > 0 ? fmodel::NACT : 1];
    unsigned short near[fmodel::NPAIR > 0 ? fmodel::NPAIR : 1];  // the pairs bounds_overlap keeps, in pair order
};
static_assert(fmodel::NPAIR <= 65536, "FrcShared::near holds pair indices as 16 bits");

// math.step_function
__device__ inline float step_function(float x, float t0, float t1, float v0, float v1) {
    if (x <= t0) return v0;
    if (x >= t1) return v1;
    float t = (x - t0) / (t1 - t0);
    float s = t * t * (3.0f - 2.0f * t);
    return v0 + s * (v1 - v0);
}

// collision_primitive.contact_params, by geom priority
__device__ inline void contact_params(const FrcArgs& a, int g1, int g2, wp::vec_t<5, float>& friction,
                                      float& stiffness, float& dissipation, float& transition_velocity) {
    int p1 = a.geom_priority[g1], p2 = a.geom_priority[g2];
    vec3 f;
    if (p1 == p2) {
        f = wp::max(a.geom_friction[g1], a.geom_friction[g2]);
        stiffness = fmaxf(a.geom_stiffness[g1], a.geom_stiffness[g2]);
        dissipation = fmaxf(a.geom_dissipation[g1], a.geom_dissipation[g2]);
        transition_velocity = fmaxf(a.geom_transition_velocity[g1], a.geom_transition_velocity[g2]);
    } else {
        int g = p1 > p2 ? g1 : g2;
        f = a.geom_friction[g];
        stiffness = a.geom_stiffness[g];
        dissipation = a.geom_dissipation[g];
        transition_velocity = a.geom_transition_velocity[g];
    }
    friction = wp::vec_t<5, float>(0.0f);
    friction[0] = f[0];
    friction[1] = f[1];
    friction[2] = f[2];
}

// Lane src's v, to every lane
template <unsigned N>
__device__ inline wp::vec_t<N, float> shfl(const wp::vec_t<N, float>& v, int src) {
    wp::vec_t<N, float> out;
    for (unsigned i = 0; i < N; ++i) out.c[i] = __shfl_sync(0xffffffffu, v.c[i], src);
    return out;
}

__device__ inline mat33 shfl(const mat33& m, int src) {
    mat33 out;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) out.data[i][j] = __shfl_sync(0xffffffffu, m.data[i][j], src);
    return out;
}

// A body's contact damping matrix (hunt_crossley's body_C_contact): the sum of its contacts'
// math.point_damper_matrix [[TL, TR], [TR^T, C]], by block (the sum of the TR^T is the transpose of the TRs' sum)
struct ContactDamping {
    mat33 TL, TR, C;
};

// Adds math.point_damper_matrix(r, C)
__device__ inline void add_point_damper(ContactDamping& K, const vec3& r, const mat33& C) {
    const mat33 rx = wp::skew(r);
    K.TL = wp::add(K.TL, wp::mul(wp::mul(wp::transpose(rx), C), rx));
    K.TR = wp::add(K.TR, wp::mul(rx, C));
    K.C = wp::add(K.C, C);
}

__device__ inline mat66 damping_matrix(const ContactDamping& K) {
    mat66 out;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
            out.data[i][j] = K.TL.data[i][j];
            out.data[i][j + 3] = K.TR.data[i][j];
            out.data[i + 3][j] = K.TR.data[j][i];
            out.data[i + 3][j + 3] = K.C.data[i][j];
        }
    return out;
}

// mobilizers.multiply_by_N_transpose of one mobilizer
__device__ inline void multiply_by_N_transpose(int type, int ndof, const float* __restrict__ q,
                                               const float* __restrict__ qf, float* uf) {
    if (has_mob(fmodel::MOB_TYPES, MOB_ELLIPSOID) && type == MOB_ELLIPSOID) {
        const vec3 u = ellipsoid_NT(q, vec3(qf[0], qf[1], qf[2]));
        uf[0] = u[0];
        uf[1] = u[1];
        uf[2] = u[2];
    } else if (type == MOB_FREE || type == MOB_BALL) {
        float e0 = 0.5f * q[3], e1 = 0.5f * q[0], e2 = 0.5f * q[1], e3 = 0.5f * q[2];
        // N^T (3x4) of calc_unnormalized_quaternion_N, rows: N's columns
        const float n[4][3] = {{e0, e3, -e2}, {-e3, e0, e1}, {e2, -e1, e0}, {-e1, -e2, -e3}};
        wp::mat_t<4, 3, float> N;
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 3; ++j) N.data[i][j] = n[i][j];
        vec3 u = wp::mul(wp::transpose(N), wp::vec4(qf[0], qf[1], qf[2], qf[3]));
        uf[0] = u[0];
        uf[1] = u[1];
        uf[2] = u[2];
        if (type == MOB_FREE) {
            uf[3] = qf[4];
            uf[4] = qf[5];
            uf[5] = qf[6];
        }
    } else {
        for (int i = 0; i < ndof; ++i) uf[i] = qf[i];
    }
}

// flags: FRC_EXPLICIT_GRAVITY | FRC_LINEAR_STOP (m.opt)
constexpr int FRC_EXPLICIT_GRAVITY = 1, FRC_LINEAR_STOP = 2;

// One world's forces (the lanes over pairs, bodies (lane + 32 j), dofs, limits and actuators), with the world's
// shared memory s
template <bool OBS>
__device__ inline void forces_world(const FrcArgs& a, int w, int lane, FrcShared& s, vec3 gravity, int flags) {
    const transform* X_GB = a.mob_X_GB + w * fmodel::NB;
    const spatial_vector* V_GB = a.body_V_GB + w * fmodel::NB;

    // Geom poses (position._geom_local_to_global, collision_primitive.geom_collision_pair)
    for (int g = lane; g < fmodel::NGEOM; g += 32)
        s.geom[g] = make_geom(fmodel::GEOM_TYPE[g], X_GB[fmodel::GEOM_BODY[g]], a.geom_X_loc[g], a.geom_size[g]);
    __syncwarp();

    // The mobility forces first, as they don't depend on the contacts. Per body: joint springs, N^T qfrc_muscle (the
    // mobilizer's dofs)
    for (int i = lane; i < fmodel::NV; i += 32) s.spring[i] = 0.0f;
    __syncwarp();
#pragma unroll
    for (int j = 0; j < fmodel::NSLOT; ++j) {  // the lane's bodies lane + 32 j
        const int b = lane + 32 * j;
        if (b >= fmodel::NB) continue;
        const int type = fmodel::TYPE[b], qadr = fmodel::QADR[b], dadr = fmodel::DADR[b], ndof = fmodel::NDOF[b];
        const float* q = a.qpos + w * fmodel::NQ;
        if (type != MOB_FREE && type != MOB_BALL)  // forces._spring_jnt_passive
            for (int i = 0; i < ndof; ++i)
                s.spring[dadr + i] = -a.dof_stiffness[dadr + i] * (q[qadr + i] - a.qpos_spring_rest[qadr + i]);
        multiply_by_N_transpose(type, ndof, q + qadr, a.qfrc_muscle + w * fmodel::NQ + qadr, s.muscle + dadr);
    }
    // Limits and actuators
    for (int l = lane; l < fmodel::NLIMIT; l += 32) {  // limit_force._process_limit_forces
        const CoordinateLimitForce lf = a.coordinate_limit_force[l];
        const float q = a.qpos[w * fmodel::NQ + lf.qpos_adr], qdot = a.qvel[w * fmodel::NV + lf.dof_adr];
        const float q_low = lf.qpos_range[0], q_up = lf.qpos_range[1];
        float force;
        if (flags & FRC_LINEAR_STOP) {
            if (q >= q_low && q <= q_up)
                force = 0.0f;
            else if (q > q_up)
                force = fminf(-lf.stiffness[1] * (q - q_up) * (1.0f + lf.damping * qdot), 0.0f);
            else
                force = fmaxf(-lf.stiffness[0] * (q - q_low) * (1.0f - lf.damping * qdot), 0.0f);
        } else {
            float weight_up = step_function(q, q_up, q_up + lf.transition, 0.0f, 1.0f);
            float weight_low = step_function(q, q_low - lf.transition, q_low, 1.0f, 0.0f);
            float K_up = weight_up * lf.stiffness[1];
            float K_low = weight_low * lf.stiffness[0];
            float f_up = -K_up * (q - q_up);
            float f_low = K_low * (q_low - q);
            float f_damp = -lf.damping * (weight_up + weight_low) * qdot;
            force = f_up + f_low + f_damp;
        }
        s.limit[l] = force;
    }
    for (int i = lane; i < fmodel::NACT; i += 32) {  // actuators._ufrc_actuators
        const ActuatorMetadata am = a.actuator_metadata[i];
        s.actuator[i] = (a.a_act[w * fmodel::NACT + i] - 0.5f) * 2.0f * am.optimal_force;
    }
    __syncwarp();

    // Mobility force totals: applied + muscle + actuator + limit + spring + damper (forces._mob_f_accumulate)
    for (int d = lane; d < fmodel::NV; d += 32) {
        const int i = w * fmodel::NV + d;
        float limit = 0.0f, actuator = 0.0f;
        for (int k = fmodel::LIM_ADR[d]; k < fmodel::LIM_ADR[d + 1]; ++k) limit += s.limit[fmodel::LIM_ID[k]];
        for (int k = fmodel::ACT_ADR[d]; k < fmodel::ACT_ADR[d + 1]; ++k) actuator += s.actuator[fmodel::ACT_ID[k]];
        // (a product rounded on its own, not fused into the total: the same total with OBS or without)
        const float damper = __fmul_rn(-a.dof_damping[d], a.qvel[i]);
        const float spring = s.spring[d], muscle = s.muscle[d];
        if constexpr (OBS) {
            a.ufrc_spring[i] = spring;
            a.ufrc_damper[i] = damper;
            a.ufrc_limit[i] = limit;
            a.ufrc_actuator[i] = actuator;
            a.ufrc_muscle[i] = muscle;
        }
        a.ufrc_total[i] = a.ufrc_applied[i] + muscle + actuator + limit + spring + damper;
    }

    // The broadphase: the candidate pairs whose bounds overlap, compacted in pair order (most pairs are far apart, so
    // the collisions then take a round or two instead of one per 32 candidates)
    int nnear = 0;
    for (int base = 0; base < fmodel::NPAIR; base += 32) {
        const int p = base + lane;
        const bool near = p < fmodel::NPAIR && bounds_overlap(fmodel::GEOM_TYPE[fmodel::PAIR_G1[p]],
                                                              fmodel::GEOM_TYPE[fmodel::PAIR_G2[p]],
                                                              s.geom[fmodel::PAIR_G1[p]], s.geom[fmodel::PAIR_G2[p]]);
        const unsigned mask = __ballot_sync(0xffffffffu, near);
        if (near) s.near[nnear + __popc(mask & ((1u << lane) - 1u))] = p;
        nnear += __popc(mask);
    }
    __syncwarp();

    // The near pairs, by rounds of 32: their contacts and Hunt-Crossley forces, each pushing contact's forces on its
    // two bodies computed by its lane, then broadcast to the bodies' lanes (body b on lane b % 32, in its slot b / 32)
    // and added in a fixed order: deterministic sums, without atomics. The order is the one of the candidate pairs by
    // groups of 32 (sorted by type pair): a group's first contacts in pair order, then its second ones. So a round
    // takes whole groups, and adds by group. With implicit friction damping, the contacts' damping matrices the same
    // way, to each of their moving bodies (a contact of two, e.g. the feet, damps each as if the other were ground)
    spatial_vector contact[fmodel::NSLOT];
    ContactDamping damping[fmodel::NSLOT];
    for (int base = 0; base < nnear;) {
        // The round's pairs: the near pairs from base up to the end of the last group that fits whole
        const int i = base + lane;
        const int p = i < nnear ? s.near[i] : -1;
        const bool group_end = i < nnear && (i + 1 == nnear || s.near[i + 1] / 32 != p / 32);
        const int nround = 32 - __clz(__ballot_sync(0xffffffffu, group_end));  // (a group has at most 32 pairs)
        base += nround;
        int n = 0, b1 = 0, b2 = 0;
        Contact c[2];
        float curvature, stiffness, dissipation, transition_velocity;
        wp::vec_t<5, float> friction;
        if (lane < nround) {
            const int g1 = fmodel::PAIR_G1[p], g2 = fmodel::PAIR_G2[p];
            n = collide(fmodel::GEOM_TYPE[g1], fmodel::GEOM_TYPE[g2], s.geom[g1], s.geom[g2], c, curvature);
            if ((n > 0 && c[0].dist < 0.0f) || (n > 1 && c[1].dist < 0.0f)) {
                b1 = fmodel::GEOM_BODY[g1];
                b2 = fmodel::GEOM_BODY[g2];
                contact_params(a, g1, g2, friction, stiffness, dissipation, transition_velocity);
            }
        }
        // Empty groups require no broadcasts. If no second point penetrates,
        // all first points can run together in their original pair order.
        unsigned first = __ballot_sync(0xffffffffu, n > 0 && c[0].dist < 0.0f);
        unsigned second = __ballot_sync(0xffffffffu, n > 1 && c[1].dist < 0.0f);
        while (first | second) {
            unsigned group = first;
            if (second) {
                const int index = __shfl_sync(0xffffffffu, p, __ffs(first | second) - 1) / 32;
                group = __ballot_sync(0xffffffffu, p / 32 == index);
            }
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                const unsigned pending = group & (k == 0 ? first : second);
                if (!pending) continue;
                spatial_vector F1, F2;
                vec3 force;
                mat33 C;
                const bool push = (pending & (1u << lane)) &&
                                  hunt_crossley(c[k], curvature, friction, stiffness, dissipation, transition_velocity,
                                                X_GB[b1], V_GB[b1], X_GB[b2], V_GB[b2], force,
                                                fmodel::IMPLICIT_FRICTION_DAMPING ? &C : nullptr);
                if (push) {
                    F1 = force_at_location(X_GB[b1], c[k].pos, wp::neg(force));
                    F2 = force_at_location(X_GB[b2], c[k].pos, force);
                }
                for (unsigned mask = __ballot_sync(0xffffffffu, push); mask; mask &= mask - 1) {
                    const int src = __ffs(mask) - 1;
                    const int src_b1 = __shfl_sync(0xffffffffu, b1, src), src_b2 = __shfl_sync(0xffffffffu, b2, src);
                    const spatial_vector src_F1 = shfl(F1, src);
                    const spatial_vector src_F2(shfl(wp::spatial_top(F2), src), wp::neg(wp::spatial_bottom(src_F1)));
#pragma unroll
                    for (int j = 0; j < fmodel::NSLOT; ++j) {
                        if (lane + 32 * j == src_b1) contact[j] = wp::add(contact[j], src_F1);
                        if (lane + 32 * j == src_b2) contact[j] = wp::add(contact[j], src_F2);
                    }
                    if constexpr (fmodel::IMPLICIT_FRICTION_DAMPING) {  // (not the ground's: body 0)
                        const vec3 src_pos = shfl(c[k].pos, src);
                        const mat33 src_C = shfl(C, src);
#pragma unroll
                        for (int j = 0; j < fmodel::NSLOT; ++j) {
                            const int b = lane + 32 * j;
                            if (b != 0 && (b == src_b1 || b == src_b2))
                                add_point_damper(damping[j], wp::sub(src_pos, wp::transform_get_translation(X_GB[b])),
                                                 src_C);
                        }
                    }
                }
            }
            first &= ~group;
            second &= ~group;
        }
    }
    // Then the stateful contacts, a lane each, 32 at a time: their state derivatives, and their forces broadcast to
    // their bodies' lanes and added in contact order (stateful_contacts._process_contacts)
    if constexpr (fmodel::NSTL > 0) {
        for (int base = 0; base < fmodel::NSTL; base += 32) {
            const int k = base + lane, body = k < fmodel::NSTL ? fmodel::STL_BODY[k] : -1;
            spatial_vector F;
            if (body >= 0) {
                const StatefulContact c = a.stl_contact[k];
                const int i = w * fmodel::NSTL + k;
                vec3 state_dot;
                const vec3 f = stateful_contact(c, a.site_offset[fmodel::STL_SITE[k]], X_GB[body], V_GB[body],
                                                a.stl_contact_state[i], state_dot);
                a.stl_contact_state_dot[i] = state_dot;
                F = spatial_vector(wp::cross(wp::quat_rotate(wp::transform_get_rotation(X_GB[body]), c.station_B), f),
                                   f);  // math.apply_force_to_body_point
            }
            for (unsigned mask = __ballot_sync(0xffffffffu, body >= 0); mask; mask &= mask - 1) {
                const int src = __ffs(mask) - 1;
                const int src_body = __shfl_sync(0xffffffffu, body, src);
                const spatial_vector src_F = shfl(F, src);
#pragma unroll
                for (int j = 0; j < fmodel::NSLOT; ++j)
                    if (lane + 32 * j == src_body) contact[j] = wp::add(contact[j], src_F);
            }
        }
    }

    // Body forces: gravity + contact + muscle + applied (forces._body_frc_accumulate)
#pragma unroll
    for (int j = 0; j < fmodel::NSLOT; ++j) {
        const int b = lane + 32 * j;
        if (b >= fmodel::NB) continue;
        const int i = w * fmodel::NB + b;
        spatial_vector grav;  // (gravity as the ground's acceleration without explicit gravity: world_acceleration)
        if (flags & FRC_EXPLICIT_GRAVITY) {  // forces._gravity (math.apply_force_to_body_point)
            const float mass = a.body_mass[b];  // (the products rounded on their own: see damper)
            vec3 frc(__fmul_rn(mass, gravity[0]), __fmul_rn(mass, gravity[1]), __fmul_rn(mass, gravity[2]));
            vec3 trq = wp::cross(wp::quat_rotate(wp::transform_get_rotation(X_GB[b]), a.body_mass_center[b]), frc);
            grav = spatial_vector(trq, frc);
        }
        if constexpr (OBS) {
            a.body_F_gravity[i] = grav;
            a.body_F_contact[i] = contact[j];
        }
        if constexpr (fmodel::IMPLICIT_FRICTION_DAMPING) a.body_C_contact[i] = damping_matrix(damping[j]);
        a.body_F[i] = wp::add(wp::add(wp::add(grav, contact[j]), a.body_F_muscle[i]), a.body_F_applied[i]);
    }
}

template <bool OBS> __device__ inline void forces_kernel(const FrcArgs& a, int nworld, vec3 gravity, int flags) {
    __shared__ __align__(16) unsigned char storage[sizeof(FrcShared) * fmodel::WPB];
    const int w = blockIdx.x * fmodel::WPB + threadIdx.x / 32;
    if (w >= nworld || a.integration_done[w]) return;  // uniform per warp
    forces_world<OBS>(a, w, threadIdx.x % 32, reinterpret_cast<FrcShared*>(storage)[threadIdx.x / 32], gravity, flags);
}

}  // namespace bolt
