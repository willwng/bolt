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

// hunt_crossley._process_contacts_hc's force on body2 (body1 gets its opposite), or false when it doesn't push
__device__ inline bool hunt_crossley(const Contact& c, float curvature, const wp::vec_t<5, float>& friction,
                                     float stiffness, float dissipation, float transition_velocity,
                                     const transform& X1, const spatial_vector& V1, const transform& X2,
                                     const spatial_vector& V2, vec3& force) {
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
    if (v_slip > BOLT_MINVAL) {
        float v_rel = v_slip / transition_velocity;
        float f_friction = f * (fminf(v_rel, 1.0f) * (ud + 2.0f * (us - ud) / (1.0f + v_rel * v_rel)) + uv * v_slip);
        force = wp::add(force, wp::div(wp::mul(f_friction, v_t), v_slip));
    }
    return true;
}

// math.apply_force_to_body_point, with the station recomputed from the ground location as the Warp kernel does
__device__ inline spatial_vector force_at_location(const transform& X_GB, const vec3& location, const vec3& force) {
    vec3 station = wp::transform_point(wp::transform_inverse(X_GB), location);
    vec3 trq = wp::cross(wp::quat_rotate(wp::transform_get_rotation(X_GB), station), force);
    return spatial_vector(trq, force);
}

}  // namespace bolt
