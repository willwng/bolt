// Pullback of diff_hunt_crossley._pairs. One lane replays one fixed pair,
// differentiating only the selected closest features and active force law.
#pragma once
#include "contacts.cuh"

namespace bolt::hc {
using wp::dot;
using wp::cross;
using wp::outer;
using wp::mul;
using wp::spatial_top;
using wp::spatial_bottom;

struct Inputs {
    const int2* pairs;
    const int *types, *bodies;
    const vec3 *offset, *axis, *size, *material, *friction;
    const transform* poses;
    const spatial_vector *velocity, *force_bar;
    const mat66* damping_bar;
    transform* pose_bar;
    spatial_vector* velocity_bar;
};

struct Pair {
    int i, j;
    vec3 material, friction;
};

// K = J^T C J, J = [-skew(r), I]. C is symmetric. Only the symmetric
// part of the upstream seed contributes, even for a nonsymmetric loss.
__device__ inline void damper(const mat66& seed, vec3 r, const mat33& C, vec3& dr, mat33& dC) {
    const vec3 e[] = {vec3(1,0,0), vec3(0,1,0), vec3(0,0,1)};
    const vec3 J[] = {cross(e[0], r), cross(e[1], r), cross(e[2], r), e[0], e[1], e[2]};
#pragma unroll
    for (int i = 0; i < 6; ++i) {
        vec3 column;
#pragma unroll
        for (int j = 0; j < 6; ++j)
            column += J[j] * (.5f * (seed.data[i][j] + seed.data[j][i]));
        dC += outer(column, J[i]);
        if (i < 3) dr += cross(mul(C, column), e[i]) * 2.f;
    }
}

struct ContactBars {
    vec3 point, normal;
    float dist;
};

template<bool IMPLICIT>
__device__ bool force(const Inputs& a, Pair pair, vec3 point, vec3 n, float dist, ContactBars& b) {
    if (dist >= 0.f) return false;
    const int i = pair.i, j = pair.j;
    const vec3 r1 = point - a.poses[i].p, r2 = point - a.poses[j].p;
    const auto vi = a.velocity[i], vj = a.velocity[j];
    const vec3 v = (spatial_bottom(vi) + cross(spatial_top(vi), r1))
                 - (spatial_bottom(vj) + cross(spatial_top(vj), r2));
    const float vn = dot(v,n), diss = 1.5f * pair.material[1];
    const float elastic = pair.material[0] * (-dist) * sqrtf(-dist);
    const float fn = elastic * (1.f + diss * vn);
    if (fn <= 0.f) return false;
    const vec3 vt = v - n*vn;
    const float speed = wp::length(vt), t = pair.material[2], rel = speed/t;
    const float ud = pair.friction[1], uv = pair.friction[2], delta = pair.friction[0] - ud;
    const float q = 1.f/(1.f + rel*rel), denom = fmaxf(speed,t);
    const float mu = ud + 2.f*delta*q, transverse = mu/denom + uv;
    const vec3 direction = n + vt*transverse, f = direction*fn;

    // Pull back the equal and opposite wrenches at the two body origins.
    const auto gi = a.force_bar[i], gj = a.force_bar[j];
    const vec3 df = spatial_bottom(gj) + cross(spatial_top(gj),r2)
                  - spatial_bottom(gi) - cross(spatial_top(gi),r1);
    vec3 dr1 = cross(spatial_top(gi), f), dr2 = cross(f, spatial_top(gj));
    float dfn = dot(df, direction), dt = fn*dot(df,vt), ds = 0.f;
    vec3 dn = df*fn, dvt = dn*transverse;

    if constexpr (IMPLICIT) {
        const mat33 tangent = wp::identity<3,float>() - outer(n,n);
        const bool slip = speed > BOLT_MINVAL;
        const vec3 unit = slip ? vt/speed : vec3();
        const mat33 along = outer(unit,unit);
        const float slope = rel < 1.f ? uv + (ud + 2.f*delta*q*(1.f-2.f*rel*rel*q))/t
                                      : uv - 4.f*delta*rel*q*q/t;
        const float radial = fabsf(slope) - transverse;
        const float zero = (ud + 2.f*delta)/t + uv;
        const mat33 C = (slip ? tangent*transverse + along*radial : tangent*zero)*fn;
        mat33 g;
        if (i % NB) damper(a.damping_bar[i], r1, C, dr1, g);
        if (j % NB) damper(a.damping_bar[j], r2, C, dr2, g);
        const vec3 gn = mul(g,n);
        const float gt = g.data[0][0] + g.data[1][1] + g.data[2][2] - dot(n,gn);
        dn -= gn*(2.f*fn*(slip ? transverse : zero));
        if (slip) {
            const vec3 gu = mul(g,unit);
            const float ga = dot(unit,gu);
            dfn += gt*transverse + ga*radial;
            dt += fn*(gt-ga);
            dvt += (gu - unit*ga)*(2.f*fn*radial/speed);
            // Differentiate the magnitude of the longitudinal friction slope.
            const float second = rel < 1.f ? 4.f*delta*rel*q*q*(4.f*rel*rel*q-3.f)/(t*t)
                                           : 4.f*delta*q*q*(4.f*rel*rel*q-1.f)/(t*t);
            ds += fn*ga*(slope < 0.f ? -second : second);
        } else dfn += gt*zero;
    }
    if (speed > 0.f) {
        const float derivative = -4.f*delta*rel*q*q/(t*denom) - (speed > t ? mu/(denom*denom) : 0.f);
        dvt += vt*((ds + dt*derivative)/speed);
    }
    const float dvn = dfn*elastic*diss - dot(dvt,n);
    const vec3 dv = dvt + n*dvn;
    b.normal = dn - dvt*vn + v*dvn;
    b.dist = 1.5f*dfn*fn/dist;
    dr1 += cross(dv, spatial_top(vi));
    dr2 -= cross(dv, spatial_top(vj));
    b.point = dr1 + dr2;
    wp::atomic_add(&a.pose_bar[i].p, -dr1);
    wp::atomic_add(&a.pose_bar[j].p, -dr2);
    wp::atomic_add(a.velocity_bar+i, spatial_vector(cross(r1,dv), dv));
    wp::atomic_add(a.velocity_bar+j, spatial_vector(cross(dv,r2), -dv));
    return true;
}

// Both capsules and spheres reduce to a contact between two chosen centers.
template<bool IMPLICIT>
__device__ inline bool spheres(const Inputs& a, Pair pair, vec3 p, vec3 q, float ra, float rb,
                               vec3& dp, vec3& dq, int& count) {
    vec3 point, n;
    const float d = sphere_sphere(p,ra,q,rb,point,n);
    if (d > 0.f) return false;
    ++count;  // Tangency also consumes one of the two parallel capsule slots.
    ContactBars b;
    if (d == 0.f || !force<IMPLICIT>(a,pair,point,n,d,b)) return false;
    const float len = wp::length(q-p);
    if (len > 0.f) {
        const vec3 dn = b.normal + b.point*(ra+.5f*d);
        dq = n*(b.dist + .5f*dot(n,b.point)) + (dn - n*dot(n,dn))/len;
    }
    dp = b.point - dq;
    return true;
}

struct GeometryBars {
    vec3 p, q, u, v;
};

// Endpoints are fixed. Free stations solve [A B; B C] [x y]^T = [U V]^T.
// Solve its transpose on just the free coordinates to propagate station seeds.
template<bool IMPLICIT>
__device__ bool capsules(const Inputs& a, Pair pair, vec3 p, vec3 q, vec3 u, vec3 v,
                         float ra, float rb, GeometryBars& b) {
    const vec3 diff = p-q;
    const float A = dot(u,u), B = -dot(u,v), C = dot(v,v), U = -dot(u,diff), V = dot(v,diff);
    const float det = A*C-B*B;
    const bool parallel = fabsf(det) < BOLT_MINVAL;
    int count = 0;
    bool active = false;
    for (int k = 0; k < (parallel ? 4 : 1) && count < 2; ++k) {
        float x, y;
        bool free_x = true, free_y = true;
        if (!parallel) {
            const float inv = 1.f/det;
            x = (C*U-B*V)*inv;
            y = (A*V-B*U)*inv;
            if (fabsf(x) > 1.f) {
                free_x = false;
                x = copysignf(1.f,x);
                y = (V-B*x)/C;
            }
            if (fabsf(y) > 1.f) {
                free_y = false;
                y = copysignf(1.f,y);
                x = (U-B*y)/A;
                free_x = fabsf(x) <= 1.f;
                x = wp::clamp(x,-1.f,1.f);
            }
        } else {
            const float end = k%2 ? -1.f : 1.f;
            x = k < 2 ? end : (U-B*end)/A;
            y = k < 2 ? (V-B*end)/C : end;
            free_x = k >= 2 && fabsf(x) <= 1.f;
            free_y = k < 2 && fabsf(y) <= 1.f;
            x = wp::clamp(x,-1.f,1.f);
            y = wp::clamp(y,-1.f,1.f);
        }
        vec3 da, db;
        if (!spheres<IMPLICIT>(a,pair,p+u*x,q+v*y,ra,rb,da,db,count)) continue;
        active = true;
        const float gx = dot(da,u), gy = dot(db,v);
        const float gu = free_x ? (free_y ? (C*gx-B*gy)/det : gx/A) : 0.f;
        const float gv = free_y ? (free_x ? (A*gy-B*gx)/det : gy/C) : 0.f;
        const vec3 dd = v*gv - u*gu;
        const float mix = gu*y + gv*x;
        b.p += da + dd;
        b.q += db - dd;
        b.u += da*x - diff*gu - u*(2.f*gu*x) + v*mix;
        b.v += db*y + diff*gv - v*(2.f*gv*y) + u*mix;
    }
    return active;
}

template<bool IMPLICIT>
__device__ void backward(Inputs a, int total) {
    const int id = blockIdx.x*blockDim.x + threadIdx.x;
    if (id >= total) return;
    const int k = id % NP, base = (id/NP)*NB;
    const int l = a.pairs[k].x, r = a.pairs[k].y;
    const int i = base + a.bodies[l], j = base + a.bodies[r];
    const transform X = a.poses[i], Y = a.poses[j];
    const vec3 p = wp::transform_point(X,a.offset[l]), q = wp::transform_point(Y,a.offset[r]);
    const int left = a.types[l], right = a.types[r];
    const vec3 u = wp::quat_rotate(X.q,a.axis[l]), v = wp::quat_rotate(Y.q,a.axis[r]);
    const float ra = a.size[l][0], rb = a.size[r][0];
    const Pair pair = {i, j, a.material[k], a.friction[k]};
    GeometryBars b;
    if (left == GEOM_PLANE) {
        bool active = false;
        for (int h = 0; h < (right == GEOM_CAPSULE ? 2 : 1); ++h) {
            const float sign = h ? -1.f : 1.f;
            const vec3 center = q + v*sign;
            vec3 point;
            const float dist = plane_sphere(u,p,center,rb,point);
            ContactBars g;
            if (!force<IMPLICIT>(a,pair,point,u,dist,g)) continue;
            active = true;
            const float dd = g.dist - .5f*dot(g.point,u);
            b.u += g.normal - g.point*(rb+.5f*dist) + (center-p)*dd;
            b.p -= u*dd;
            b.q += g.point + u*dd;
            b.v += (g.point + u*dd)*sign;
        }
        if (!active) return;
    } else {
        // Bound by the actual rotated half axes, including for perturbed poses.
        const float radius = ra + rb + wp::length(u) + wp::length(v) + BOUNDS_MARGIN;
        if (dot(q-p,q-p) > radius*radius) return;
        if (left == GEOM_CAPSULE) {
            if (!capsules<IMPLICIT>(a,pair,p,q,u,v,ra,rb,b)) return;
        } else {
            const vec3 center = right == GEOM_CAPSULE ? closest_segment_point(q-v,q+v,p) : q;
            int count = 0;
            if (!spheres<IMPLICIT>(a,pair,p,center,ra,rb,b.p,b.q,count)) return;
            if (right == GEOM_CAPSULE) {
                const vec3 start = q-v, axis = (q+v)-start;
                const float den = dot(axis,axis) + 1.e-6f, t = dot(p-start,axis)/den;
                const float g = t >= 0.f && t <= 1.f ? dot(axis,b.q)/den : 0.f;
                const vec3 da = b.q*wp::clamp(t,0.f,1.f) + (p-start-axis*(2.f*t))*g;
                b.p += axis*g;
                b.q -= axis*g;
                b.v = da*2.f - b.q;
            }
        }
    }
    vec3 unused;
    quat dx, dy;
    wp::adj_quat_rotate(X.q,a.offset[l],dx,unused,b.p);
    wp::adj_quat_rotate(X.q,a.axis[l],dx,unused,b.u);
    wp::adj_quat_rotate(Y.q,a.offset[r],dy,unused,b.q);
    wp::adj_quat_rotate(Y.q,a.axis[r],dy,unused,b.v);
    wp::atomic_add(a.pose_bar+i, transform(b.p,dx));
    wp::atomic_add(a.pose_bar+j, transform(b.q,dy));
}

extern "C" __global__ void bolt_hc_adjoint(Inputs a, int total) { backward<false>(a,total); }
extern "C" __global__ void bolt_hc_damping_adjoint(Inputs a, int total) { backward<true>(a,total); }
}  // namespace bolt::hc
