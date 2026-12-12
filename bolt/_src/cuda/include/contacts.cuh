// Primitive collisions and the Hunt-Crossley contact force, mirroring bolt/_src/contact/collision_primitive.py (the
// pair wrappers, contact_params, geom_collision_pair), collision_primitive_core.py and hunt_crossley.py.
// Pairs: plane-sphere, plane-capsule, sphere-sphere, sphere-capsule, capsule-capsule (force_spec.check_supported).
#pragma once

#include "spatial.cuh"

namespace bolt {

// bolt.types.GeomType
enum GeomTypeId : int { GEOM_PLANE = 0, GEOM_SPHERE = 2, GEOM_CAPSULE = 3 };

// What the collisions read of collision_primitive.Geom (from geom_collision_pair): the position, the size and one
// column of the rotation, the plane's normal (column 1) or the capsule's axis (column 2)
struct __align__(16) Geom {
    vec3 pos;
    vec3 axis;
    float size[2];
};

__device__ inline Geom make_geom(int type, const transform& X_GB, const transform& X_loc, const vec3& size) {
    transform X = wp::mul(X_GB, X_loc);
    mat33 rot = wp::quat_to_matrix(wp::transform_get_rotation(X));
    const int col = type == GEOM_PLANE ? 1 : 2;
    Geom g;
    g.pos = wp::transform_get_translation(X);
    g.axis = vec3(rot.data[0][col], rot.data[1][col], rot.data[2][col]);
    g.size[0] = size[0];
    g.size[1] = size[1];
    return g;
}

// A contact: what the Hunt-Crossley force reads of it (frame[0] is the normal: math.make_frame normalizes it). Only
// the dist of a contact that doesn't push (dist >= 0) is computed: the force reads nothing else of it
struct Contact {
    float dist;
    vec3 pos;
    vec3 normal;
};

// The broadphase's bounds test of a pair (type1 <= type2): whether the geoms' bounding spheres (a plane's: its half
// space) come within BOUNDS_MARGIN of each other. A pair it rejects has no contact with dist < 0 (the margin covers
// collide's rounding), so skipping its collision changes no force
constexpr float BOUNDS_MARGIN = 1.0e-3f;

__device__ inline bool bounds_overlap(int type1, int type2, const Geom& g1, const Geom& g2) {
    const float r2 = type2 == GEOM_CAPSULE ? g2.size[0] + g2.size[1] : g2.size[0];  // (a capsule's half length)
    const vec3 d = wp::sub(g2.pos, g1.pos);
    if (type1 == GEOM_PLANE) return wp::dot(d, g1.axis) - r2 < BOUNDS_MARGIN;
    const float r = (type1 == GEOM_CAPSULE ? g1.size[0] + g1.size[1] : g1.size[0]) + r2 + BOUNDS_MARGIN;
    return wp::dot(d, d) < r * r;
}

// collision_primitive_core.plane_sphere
__device__ inline float plane_sphere(const vec3& n, const vec3& plane_pos, const vec3& sphere_pos, float r, vec3& pos) {
    float dist = wp::dot(wp::sub(sphere_pos, plane_pos), n) - r;
    pos = wp::sub(sphere_pos, wp::mul(n, r + 0.5f * dist));
    return dist;
}

// collision_primitive_core.sphere_sphere (pos and n only when dist < 0)
__device__ inline float sphere_sphere(const vec3& pos1, float r1, const vec3& pos2, float r2, vec3& pos, vec3& n) {
    vec3 dir = wp::sub(pos2, pos1);
    float len = wp::length(dir);
    float dist = len - (r1 + r2);
    if (dist < 0.0f) {
        n = len == 0.0f ? vec3(1.0f, 0.0f, 0.0f) : wp::div(dir, len);
        pos = wp::add(pos1, wp::mul(n, r1 + 0.5f * dist));
    }
    return dist;
}

// collision_primitive_core.closest_segment_point
__device__ inline vec3 closest_segment_point(const vec3& a, const vec3& b, const vec3& pt) {
    vec3 ab = wp::sub(b, a);
    float t = wp::dot(wp::sub(pt, a), ab) / (wp::dot(ab, ab) + 1e-6f);
    return wp::add(a, wp::mul(wp::clamp(t, 0.0f, 1.0f), ab));
}

// The contacts of a pair (up to 2), as the pair wrappers produce them. Returns their number (inactive ones included:
// the force skips dist >= 0, so their pos and normal are left out)
__device__ inline int collide(int type1, int type2, const Geom& g1, const Geom& g2, Contact* c, float& curvature) {
    if (type1 == GEOM_PLANE && type2 == GEOM_SPHERE) {
        c[0].dist = plane_sphere(g1.axis, g1.pos, g2.pos, g2.size[0], c[0].pos);
        if (c[0].dist < 0.0f) c[0].normal = wp::normalize(g1.axis);
        curvature = g2.size[0];
        return 1;
    }
    if (type1 == GEOM_PLANE && type2 == GEOM_CAPSULE) {
        const vec3 n = g1.axis;
        vec3 seg = wp::mul(g2.axis, g2.size[1]);
        c[0].dist = plane_sphere(n, g1.pos, wp::add(g2.pos, seg), g2.size[0], c[0].pos);
        c[1].dist = plane_sphere(n, g1.pos, wp::sub(g2.pos, seg), g2.size[0], c[1].pos);
        c[0].normal = c[1].normal = n;  // the plane-capsule frame's first row is n itself
        curvature = g2.size[0];
        return 2;
    }
    if (type1 == GEOM_SPHERE && type2 == GEOM_SPHERE) {
        vec3 n;
        c[0].dist = sphere_sphere(g1.pos, g1.size[0], g2.pos, g2.size[0], c[0].pos, n);
        if (c[0].dist < 0.0f) c[0].normal = wp::normalize(n);
        curvature = sqrtf(g1.size[0] * g2.size[0]);
        return 1;
    }
    if (type1 == GEOM_SPHERE && type2 == GEOM_CAPSULE) {
        vec3 seg = wp::mul(g2.axis, g2.size[1]);
        vec3 pt = closest_segment_point(wp::sub(g2.pos, seg), wp::add(g2.pos, seg), g1.pos);
        vec3 n;
        c[0].dist = sphere_sphere(g1.pos, g1.size[0], pt, g2.size[0], c[0].pos, n);
        if (c[0].dist < 0.0f) c[0].normal = wp::normalize(n);
        curvature = sqrtf(g1.size[0] * g2.size[0]);
        return 1;
    }
    // capsule-capsule (collision_primitive_core.capsule_capsule)
    curvature = sqrtf(g1.size[0] * g2.size[0]);
    c[0].dist = c[1].dist = INFINITY;
    c[0].pos = c[1].pos = vec3();
    c[0].normal = c[1].normal = vec3();
    vec3 axis1 = wp::mul(g1.axis, g1.size[1]);
    vec3 axis2 = wp::mul(g2.axis, g2.size[1]);
    vec3 dif = wp::sub(g1.pos, g2.pos);
    float ma = wp::dot(axis1, axis1);
    float mb = -wp::dot(axis1, axis2);
    float mc = wp::dot(axis2, axis2);
    float u = -wp::dot(axis1, dif);
    float v = wp::dot(axis2, dif);
    float det = ma * mc - mb * mb;
    const float r1 = g1.size[0], r2 = g2.size[0];
    vec3 pos, n;  // sphere_sphere's, when dist < 0
    if (fabsf(det) >= BOLT_MINVAL) {
        float inv_det = 1.0f / det;
        float x1 = (mc * u - mb * v) * inv_det;
        float x2 = (ma * v - mb * u) * inv_det;
        if (x1 > 1.0f) {
            x1 = 1.0f;
            x2 = (v - mb) / mc;
        } else if (x1 < -1.0f) {
            x1 = -1.0f;
            x2 = (v + mb) / mc;
        }
        if (x2 > 1.0f) {
            x2 = 1.0f;
            x1 = wp::clamp((u - mb) / ma, -1.0f, 1.0f);
        } else if (x2 < -1.0f) {
            x2 = -1.0f;
            x1 = wp::clamp((u + mb) / ma, -1.0f, 1.0f);
        }
        vec3 vec1 = wp::add(g1.pos, wp::mul(axis1, x1));
        vec3 vec2 = wp::add(g2.pos, wp::mul(axis2, x2));
        float dist = sphere_sphere(vec1, r1, vec2, r2, pos, n);
        if (dist <= 0.0f) {
            c[0].dist = dist;
            c[0].pos = pos;
            c[0].normal = n;
        }
    } else {
        int count = 0;
        auto test = [&](const vec3& vec1, const vec3& vec2) {
            float dist = sphere_sphere(vec1, r1, vec2, r2, pos, n);
            if (dist <= 0.0f) {
                c[count].dist = dist;
                c[count].pos = pos;
                c[count].normal = n;
                count += 1;
            }
        };
        test(wp::add(g1.pos, axis1), wp::add(g2.pos, wp::mul(axis2, wp::clamp((v - mb) / mc, -1.0f, 1.0f))));
        test(wp::sub(g1.pos, axis1), wp::add(g2.pos, wp::mul(axis2, wp::clamp((v + mb) / mc, -1.0f, 1.0f))));
        if (count < 2)
            test(wp::add(g1.pos, wp::mul(axis1, wp::clamp((u - mb) / ma, -1.0f, 1.0f))), wp::add(g2.pos, axis2));
        if (count < 2)
            test(wp::add(g1.pos, wp::mul(axis1, wp::clamp((u + mb) / ma, -1.0f, 1.0f))), wp::sub(g2.pos, axis2));
    }
    for (int k = 0; k < 2; ++k)  // make_frame
        if (c[k].dist < 0.0f) c[k].normal = wp::normalize(c[k].normal);
    return 2;
}

// math.find_station_velocity_in_ground, from the station's ground location
__device__ inline vec3 station_velocity(const transform& X_GB, const spatial_vector& V_GB, const vec3& station) {
    vec3 r = wp::quat_rotate(wp::transform_get_rotation(X_GB), station);
    return wp::add(wp::spatial_bottom(V_GB), wp::cross(wp::spatial_top(V_GB), r));
}

// hunt_crossley._process_contacts_hc's implicit friction damping of a contact: the damping matrix C of the friction
// force f_friction(v_t) at the contact point (its slope in the slip velocity), from the normal force f. Along the slip,
// the slope's magnitude: on the falling (Stribeck) branch, a zero damper would let a light body slip into sticking
__device__ inline mat33 friction_damping(float f, float f_friction, const vec3& normal, const vec3& v_t, float v_slip,
                                         float us, float ud, float uv, float transition_velocity) {
    const mat33 T = wp::sub(wp::identity<3, float>(), wp::outer(normal, normal));
    if (!(v_slip > BOLT_MINVAL))  // the slope at zero slip, in all directions
        return wp::mul(f * ((ud + 2.0f * (us - ud)) / transition_velocity + uv), T);
    const float vr = v_slip / transition_velocity;
    const float q = 1.0f / (1.0f + vr * vr);
    float slope = f * uv;
    if (vr < 1.0f)
        slope += f / transition_velocity * (ud + 2.0f * (us - ud) * q * (1.0f - 2.0f * vr * vr * q));
    else
        slope -= f / transition_velocity * 4.0f * (us - ud) * vr * q * q;
    const vec3 t_hat = wp::div(v_t, v_slip);
    const mat33 along = wp::outer(t_hat, t_hat);
    return wp::add(wp::mul(fabsf(slope), along), wp::mul(f_friction / v_slip, wp::sub(T, along)));
}

// hunt_crossley._process_contacts_hc's force on body2 (body1 gets its opposite), or false when it doesn't push.
// damping (with implicit friction damping; else null): out, its friction_damping
__device__ inline bool hunt_crossley(const Contact& c, float curvature, const wp::vec_t<5, float>& friction,
                                     float stiffness, float dissipation, float transition_velocity,
                                     const transform& X1, const spatial_vector& V1, const transform& X2,
                                     const spatial_vector& V2, vec3& force, mat33* damping = nullptr) {
    float depth = -c.dist;
    if (depth < 0.0f) return false;
    const vec3 normal = c.normal;
    const float us = friction[0], ud = friction[1], uv = friction[2];
    const vec3 location = c.pos;
    float k = 0.5f * stiffness;
    float fH = (4.0f / 3.0f) * k * depth * sqrtf(curvature * k * depth);
    vec3 station1 = wp::transform_point(wp::transform_inverse(X1), location);
    vec3 station2 = wp::transform_point(wp::transform_inverse(X2), location);
    vec3 v1 = station_velocity(X1, V1, station1);
    vec3 v2 = station_velocity(X2, V2, station2);
    vec3 v = wp::sub(v1, v2);
    float v_n = wp::dot(v, normal);
    vec3 v_t = wp::sub(v, wp::mul(v_n, normal));
    float f = fH * (1.0f + 1.5f * dissipation * v_n);
    if (f <= 0.0f) return false;
    force = wp::mul(f, normal);
    float v_slip = wp::length(v_t);
    float f_friction = 0.0f;
    if (v_slip > BOLT_MINVAL) {
        float v_rel = v_slip / transition_velocity;
        f_friction = f * (fminf(v_rel, 1.0f) * (ud + 2.0f * (us - ud) / (1.0f + v_rel * v_rel)) + uv * v_slip);
        force = wp::add(force, wp::div(wp::mul(f_friction, v_t), v_slip));
    }
    if (damping) *damping = friction_damping(f, f_friction, normal, v_t, v_slip, us, ud, uv, transition_velocity);
    return true;
}

// math.apply_force_to_body_point, with the station recomputed from the ground location as the Warp kernel does
__device__ inline spatial_vector force_at_location(const transform& X_GB, const vec3& location, const vec3& force) {
    vec3 station = wp::transform_point(wp::transform_inverse(X_GB), location);
    vec3 trq = wp::cross(wp::quat_rotate(wp::transform_get_rotation(X_GB), station), force);
    return spatial_vector(trq, force);
}

// --- stateful contacts (stateful_contacts.py): a station of a body against a contact plane, with a friction state ---

// bolt.types.StatefulContact (96 bytes)
struct StatefulContact {
    transform contact_plane_transform;
    vec3 shape_parameters;
    float normal_viscosity;
    float max_normal_force;
    float friction_elasticity;
    float friction_viscosity;
    float settle_velocity;
    float initial_mu_static;
    float initial_mu_kinetic;
    float margin;
    bool use_exp_force;
    int siteid;
    int bodyid;
    vec3 station_B;
};
static_assert(sizeof(StatefulContact) == 96, "StatefulContact layout");

// stateful_contacts.compute_normal_force
__device__ inline float stl_normal_force(float pz, float vz, const vec3& shape_params, float kv_norm,
                                         float max_normal_force, bool use_exp_force) {
    if (use_exp_force) {
        const float d0 = shape_params[0], d1 = shape_params[1], d2 = shape_params[2];
        float fz_elas = d1 * wp::exp(-d2 * (pz - d0));
        float fz_damp = -kv_norm * vz * fz_elas;
        return wp::clamp(fz_elas + fz_damp, 0.0f, max_normal_force);
    }
    const float k = 0.5f * wp::pow(max_normal_force, 2.0f / 3.0f), c = kv_norm;
    const float radius = shape_params[0];
    const float cf = 1e-5f, bd = 300.0f, bv = 50.0f;  // the smoothing constants
    const float indentation = -pz, v_n = -vz;
    float fh_pos = (4.0f / 3.0f) * k * wp::sqrt(radius * k) *
                   wp::pow(wp::sqrt(indentation * indentation + cf), 3.0f / 2.0f);
    float fh_smooth = fh_pos * (1.0f / 2.0f + (1.0f / 2.0f) * wp::tanh(bd * indentation));
    float fhc_pos = fh_smooth * (1.0f + (3.0f / 2.0f) * c * v_n);
    return fhc_pos * (1.0f / 2.0f + (1.0f / 2.0f) * wp::tanh(bv * (v_n + (2.0f / (3.0f * c)))));
}

// stateful_contacts.compute_friction: the friction force, and the new anchor point p0
__device__ inline wp::vec2 stl_friction(wp::vec2& p0, const wp::vec2& pxy, const wp::vec2& vxy, float fxy_limit,
                                        float K, float kp_fric, float kv_fric) {
    // Model 1: pure damping (when sliding, K = 1)
    const float fxy_limit_sqr = fxy_limit * fxy_limit;
    wp::vec2 fric_damp_mod1_P = wp::mul(-kv_fric, vxy), fric_damp_mod2_P = wp::mul(-kv_fric, vxy);
    if (wp::length_sq(fric_damp_mod1_P) > fxy_limit_sqr)
        fric_damp_mod1_P = wp::mul(fxy_limit, wp::normalize(fric_damp_mod1_P));
    // Model 2: damped linear spring
    wp::vec2 fric_elas_mod2_P = wp::mul(-kp_fric, wp::sub(pxy, p0));
    wp::vec2 fric_mod2_P = wp::add(fric_elas_mod2_P, fric_damp_mod2_P);
    float fxy_mod2_sqr = wp::length_sq(fric_mod2_P);
    if (fxy_mod2_sqr > fxy_limit_sqr) {
        float scale = fxy_limit / wp::sqrt(fxy_mod2_sqr);
        fric_elas_mod2_P = wp::mul(fric_elas_mod2_P, scale);
        fric_damp_mod2_P = wp::mul(fric_damp_mod2_P, scale);
    }
    // Blend models 1 and 2 by K
    wp::vec2 fric_elas_P = wp::mul(fric_elas_mod2_P, 1.0f - K);
    wp::vec2 fric_damp_P = wp::add(fric_damp_mod2_P, wp::mul(wp::sub(fric_damp_mod1_P, fric_damp_mod2_P), K));
    // p0 consistent with the elastic component
    p0 = wp::add(pxy, wp::div(fric_elas_P, kp_fric));
    return wp::add(fric_elas_P, fric_damp_P);
}

// stateful_contacts._process_contacts of the contact c at station_B of its body (the site's offset), with the state
// (K, p0): its force on the body in ground, and the state derivative it writes (|p0 - p0_last|, p0)
__device__ inline vec3 stateful_contact(const StatefulContact& c, const vec3& station_B, const transform& X_GB,
                                        const spatial_vector& V_GB, const vec3& state, vec3& state_dot) {
    const transform& X_GP = c.contact_plane_transform;
    const quat R_GP = wp::transform_get_rotation(X_GP);
    // The site's position and velocity (position._site_local_to_global, velocity._site_global_velocity) in the plane
    const vec3 p_G = wp::add(wp::transform_get_translation(X_GB),
                             wp::quat_rotate(wp::transform_get_rotation(X_GB), station_B));
    const vec3 p_P = wp::transform_point(wp::transform_inverse(X_GP), p_G);
    const float pz = p_P[2] - c.margin;
    const wp::vec2 pxy(p_P[0], p_P[1]);
    const vec3 v_P = wp::quat_rotate(wp::quat_inverse(R_GP), station_velocity(X_GB, V_GB, station_B));
    const float vz = v_P[2];
    const wp::vec2 vxy(v_P[0], v_P[1]);

    const float fz = stl_normal_force(pz, vz, c.shape_parameters, c.normal_viscosity, c.max_normal_force,
                                      c.use_exp_force);
    const float K = state[0];
    const wp::vec2 p0_last(state[1], state[2]);
    wp::vec2 p0 = p0_last, fric_P;
    const float mu = c.initial_mu_static - K * (c.initial_mu_static - c.initial_mu_kinetic);
    const float fxy_limit = mu * fz;
    if (fxy_limit < BOLT_SIG_REAL) {
        fric_P = wp::vec2(0.0f);
        p0 = pxy;
    } else {
        fric_P = stl_friction(p0, pxy, vxy, fxy_limit, K, c.friction_elasticity, c.friction_viscosity);
    }
    state_dot = vec3(wp::length(wp::sub(p0, p0_last)), p0[0], p0[1]);
    return wp::quat_rotate(R_GP, vec3(fric_P[0], fric_P[1], fz));
}

}  // namespace bolt
