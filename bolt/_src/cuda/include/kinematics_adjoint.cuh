// Pull back an observed skeleton evaluation or the pose/velocity outputs used by contacts.
// One warp owns a world. Each child writes its contribution to its parent in its own slot.
#pragma once
#include "skeleton.cuh"

namespace bolt {

struct KinBars {
    const spatial_vector *H, *gyro, *coriolis;
    const SpatialInertia* Mk;
    const vec3 *phi, *fn;
    const transform* X;
    const spatial_vector* V;
    float *q, *u;
};

struct KinReverse {
    spatial_vector V[model::NB];
    transform X[model::NB];
    spatial_vector H[model::NV];  // across-joint columns in F
    vec3 fn[model::NCST ? 6 * model::NCST : 1];
};

using wp::add;
using wp::cross;
using wp::dot;
using wp::mul;
using wp::spatial_bottom;
using wp::spatial_top;
using wp::sub;

// Pull back the rotation product R0 R1 R2 and the two moving angular axes.
// The axis bars include both the H and HDot contributions.
__device__ inline vec3 rotation_bars(const vec3& angles, vec3 x, vec3 y, vec3 z, quat dr, vec3 dy, vec3 dz) {
    quat r0 = wp::quat_from_axis_angle(x, angles[0]), r1 = wp::quat_from_axis_angle(y, angles[1]);
    quat r2 = wp::quat_from_axis_angle(z, angles[2]), r01 = mul(r0, r1);
    quat d0, d1, d2, d01;
    vec3 unused, da;
    wp::adj_mul(r01, r2, d01, d2, dr);
    wp::adj_quat_rotate(r01, z, d01, unused, dz);
    wp::adj_mul(r0, r1, d0, d1, d01);
    wp::adj_quat_rotate(r0, y, d0, unused, dy);
    wp::adj_quat_from_axis_angle(x, angles[0], unused, da[0], d0);
    wp::adj_quat_from_axis_angle(y, angles[1], unused, da[1], d1);
    wp::adj_quat_from_axis_angle(z, angles[2], unused, da[2], d2);
    return da;
}

// For column i the HDot_FM seed is u[i] * dD. The direct derivative of
// HDot_G * u with respect to its multiplier u is already in du.
__device__ inline void custom_bars(const KinArgs& a, Body y, const vec3* f, const float* u,
                                   const spatial_vector* H, spatial_vector* dH, spatial_vector dD,
                                   transform dx, float* du, vec3* df) {
    CustomAxes axes;
    load_custom_axes(a, y.cid, axes);
    vec3 w2, w3;
    const mat33 W = custom_W(axes, f[SCR_ROT_F], w2, w3);
    vec3 omega1 = mul(spatial_top(H[0]), u[0]);
    vec3 omega2 = y.ndof > 1 ? add(omega1, mul(spatial_top(H[1]), u[1])) : omega1;
    vec3 dw[3], do1, do2;
    // WDot = [0, omega1 x w2, omega2 x w3]. Reverse before consuming dH.
#pragma unroll
    for (int r = 1; r < 3; ++r) {
        int i = axes.dof[r];
        if (i >= 0) {
            vec3 seed = mul(spatial_top(dD), f[SCR_ROT_DF][r] * u[i]);
            wp::adj_cross(r == 1 ? omega1 : omega2, col3(W, r), r == 1 ? do1 : do2, dw[r], seed);
        }
    }
    do1 += do2;
    dH[0] += sv(mul(do1, u[0]), vec3());
    du[0] += dot(do1, spatial_top(H[0]));
    if (y.ndof > 1) {
        dH[1] += sv(mul(do2, u[1]), vec3());
        du[1] += dot(do2, spatial_top(H[1]));
    }
#pragma unroll
    for (int r = 0; r < 3; ++r) {
        int i = axes.dof[r];
        if (i >= 0) {
            vec3 axis = col3(W, r), wd;
            if (r) wd = cross(r == 1 ? omega1 : omega2, axis);
            const vec3 h = spatial_top(dH[i]), d = spatial_top(dD);
            const float dd = u[i] * dot(d, axis) * f[SCR_ROT_D2F][r];
            du[i] += dd;
            dw[r] += add(mul(h, f[SCR_ROT_DF][r]), mul(d, f[SCR_ROT_D2F][r] * u[i] * u[i]));
            df[r] = vec3(0.f, dot(h, axis) + u[i] * dot(d, wd), u[i] * u[i] * dot(d, axis));
        }
        int j = axes.dof[r + 3];
        if (j >= 0) {
            vec3 axis = axes.ax[r + 3];
            float t = dot(spatial_bottom(dD), axis);
            du[j] += u[j] * f[SCR_TRANS_D2F][r] * t;
            df[r + 3] = vec3(dot(dx.p, axis), dot(spatial_bottom(dH[j]), axis), u[j] * u[j] * t);
        }
    }
    vec3 dr = rotation_bars(f[SCR_ROT_F], axes.ax[0], axes.ax[1], axes.ax[2], dx.q, dw[1], dw[2]);
#pragma unroll
    for (int r = 0; r < 3; ++r) df[r][0] = dr[r];
}

__device__ inline void joint_bars(const KinArgs& a, Body y, int w, KinReverse& s, transform dx,
                                  spatial_vector dD, float* dq, float* du) {
    const int b = y.b, type = y.type, k = w * model::NB + b;
    const float* q = a.qpos + w * model::NQ + y.qadr;
    const float* u = a.qvel + w * model::NV + y.dadr;
    const vec3* f = a.mob_scratch + k * model::NSCR;
    const spatial_vector* H = a.mob_H_FM + w * model::NV + y.dadr;
    spatial_vector* dH = s.H + y.dadr;
    vec3 x(1, 0, 0), Y(0, 1, 0), z(0, 0, 1), unused;
    if (type == MOB_CUSTOM) {
        if constexpr (model::NCST > 0)
            custom_bars(a, y, f, u, H, dH, dD, dx, du, s.fn + 6 * y.cid);
    } else if (type == MOB_FREE || type == MOB_BALL) {
        quat g;
        wp::adj_normalize(quat(q[0], q[1], q[2], q[3]), g, dx.q);
        for (int i = 0; i < 4; ++i) dq[i] = g[i];
        if (type == MOB_FREE)
            for (int i = 0; i < 3; ++i) dq[4 + i] = dx.p[i];
    } else if (type == MOB_PIN) {
        wp::adj_quat_from_axis_angle(z, q[0], unused, dq[0], dx.q);
    } else if (type == MOB_SLIDER) {
        dq[0] = dx.p[0];
    } else if constexpr (model::MOB_TYPES & ANGLE_MOBS) {
        if (!y.ndof) return;
        vec3 extra = a.mob_extra_info[b], dw, dn, dy, dz;
        const vec3 omega = spatial_top(a.body_V_FM[k]);
        if (type == MOB_ELLIPSOID || type == MOB_UNIVERSAL) {
            // Universal: HDot[1] = omega x n. Ellipsoid: the translating
            // columns are diag(extra) (axis x n), and similarly for n_dot.
            vec3 dnd;
            if (type == MOB_UNIVERSAL) {
                dn = spatial_top(dH[1]);
                dnd = mul(spatial_top(dD), u[1]);
            } else {
                dn = wp::cw_mul(extra, dx.p);
                for (int i = 0; i < 3; ++i) {
                    vec3 axis = spatial_top(H[i]);
                    dn += cross(wp::cw_mul(extra, spatial_bottom(dH[i])), axis);
                    dnd += mul(cross(wp::cw_mul(extra, spatial_bottom(dD)), axis), u[i]);
                }
            }
            wp::adj_cross(omega, f[0], dw, dn, dnd);
            for (int i = 0; i < y.ndof; ++i) du[i] += dot(dw, spatial_top(H[i]));
            if (type == MOB_UNIVERSAL) dn += mul(dw, u[1]);
            wp::adj_quat_rotate(a.mob_X_FM[k].q, type == MOB_UNIVERSAL ? Y : z, dx.q, unused, dn);
        } else {
            // Gimbal and beam share the body-fixed XYZ rotation axes.
            vec3 w1 = spatial_top(H[1]), w2 = spatial_top(H[2]);
            vec3 o1 = mul(x, u[0]), o2 = add(o1, mul(w1, u[1])), do1, do2;
            dy = spatial_top(dH[1]);
            dz = spatial_top(dH[2]);
            wp::adj_cross(o2, w2, do2, dz, mul(spatial_top(dD), u[2]));
            wp::adj_cross(o1, w1, do1, dy, mul(spatial_top(dD), u[1]));
            dy += mul(do2, u[1]);
            du[0] += dot(x, add(do1, do2));
            du[1] += dot(w1, do2);
        }
        vec3 angles(q[0], q[1], y.ndof == 3 ? q[2] : 0.f);
        vec3 da = rotation_bars(angles, x, Y, z, dx.q, dy, dz);
        if (type == MOB_BEAM) {
            da[0] -= extra[1] * dx.p[1];
            da[1] += extra[1] * dx.p[0];
            for (int i = 0; i < 2; ++i) {
                da[i] -= 2.f * extra[2] * (q[i] * dx.p[2] + dH[i][5]);
                du[i] -= 2.f * extra[2] * u[i] * dD[5];
            }
        }
        for (int i = 0; i < y.ndof; ++i) dq[i] = da[i];
    }
}

// The derivatives of a custom function's three outputs are (f', f'', f''').
// Coupler seeds use the same table, including functions outside the joint prefix.
template<bool CONTACT>
__device__ inline void function_bars(const KinArgs& a, const KinBars& g, const KinReverse& s, int w, int lane) {
    auto scatter = [&](int id, int q, float third) {
        vec3 seed;
        if (id < 6 * model::NCST) seed = s.fn[id];
        if constexpr (!CONTACT) seed += g.fn[w * model::NFN + id];
        vec3 f = a.cst_fn_output[w * model::NFN + id];
        atomicAdd(g.q + w * model::NQ + q, dot(seed, vec3(f[1], f[2], third)));
    };
    for (int i = lane; i < model::NLINFN; i += 32)
        scatter(a.linear_fn_adr[i], a.linear_fn_qpos_adr[i], 0.f);
    for (int i = lane; i < model::NPOLYFN; i += 32) {
        int id = a.poly_fn_qpos_adr[i];
        float q = a.qpos[w * model::NQ + id], f = 0, d = 0, d2 = 0, d3 = 0;
        for (int j = 0; j < a.poly_fn_coeff_num[i]; ++j) {
            d3 = d3 * q + d2;
            d2 = d2 * q + d;
            d = d * q + f;
            f = f * q + a.poly_fn_coeff[a.poly_fn_coeff_adr[i] + j];
        }
        scatter(a.poly_fn_adr[i], id, 6.f * d3);
    }
    for (int i = lane; i < model::NSPLINEFN; i += 32) {
        int id = a.spline_fn_qpos_adr[i];
        float q = a.qpos[w * model::NQ + id], third = 0;
        const vec3* p = a.spline_fn_xy_y2s + a.spline_fn_xys_adr[i];
        int l = 0, r = a.spline_fn_xys_num[i] - 1;
        if (p[l][0] < q && q < p[r][0]) {
            while (r - l > 1) {
                int mid = (l + r) / 2;
                if (p[mid][0] <= q) l = mid;
                else r = mid;
            }
            float h = p[r][0] - p[l][0];
            if (h > BOLT_SIG_REAL) third = (p[r][2] - p[l][2]) / h;
        }
        scatter(a.spline_fn_adr[i], id, third);
    }
}

// Gyroscopic forces and the rotated COM and inertia all seed the body orientation.
__device__ inline vec3 gyro_bars(const KinArgs& a, const KinBars& g, int b, int k, quat& dx) {
    const SpatialInertia I = a.body_Mk_G[k];
    SpatialInertia dI = g.Mk[k];
    vec3 omega = spatial_top(a.body_V_GB[k]), dw, dg, dc;
    auto seed = mul(g.gyro[k], I.m);
    wp::adj_cross(omega, mul(I.G, omega), dw, dg, spatial_top(seed));
    wp::adj_cross(omega, cross(omega, I.p), dw, dc, spatial_bottom(seed));
    wp::adj_cross(omega, I.p, dw, dI.p, dc);
    dw += mul(wp::transpose(I.G), dg);
    dI.G += wp::outer(dg, omega);
    quat q = a.mob_X_GB[k].q, inv = wp::quat_inverse(q), di;
    vec3 unused;
    wp::adj_quat_rotate(q, a.body_mass_center[b], dx, unused, dI.p);
    // G = R^T U R
    mat33 R = wp::quat_to_matrix(inv), U = a.body_unit_inertia[b];
    mat33 dr = add(mul(mul(U, R), wp::transpose(dI.G)), mul(mul(wp::transpose(U), R), dI.G));
    wp::adj_quat_to_matrix(inv, di, dr);
    wp::adj_quat_inverse(q, dx, di);
    return dw;
}

struct LocalBars {
    transform X, PB, FM;
    spatial_vector V, D;
};

// Pull back the ground-frame H and HDot columns after the velocity sweep.
// H = R (h, v + h x r), HDot = R (dh, dv + dh x r + h x (omega x r)) + omega_P x H.
template<bool CONTACT>
__device__ inline void column_bars(const KinArgs& a, const KinBars& g, KinReverse& s, Body y,
                                    int w, LocalBars& local) {
    const int b = y.b, k = w * model::NB + b, p = w * model::NB + y.pid;
    const int first = w * model::NV + y.dadr;
    const auto R = mul(a.mob_X_GB[p].q, a.mob_X_PF[b].q);
    const auto r = wp::quat_rotate(a.mob_X_FM[k].q, a.mob_X_MB[b].p);
    const vec3 omega = spatial_top(a.body_V_FM[k]), parent = spatial_top(a.body_V_GB[p]);
    vec3 dr, dwr, dw, unused;
    quat dR, unused_q;
    const vec3 wr = cross(omega, r);
    spatial_vector dc;
    if constexpr (!CONTACT) {
        dc = g.coriolis[k];
        // All column seeds of HDot_FM have the same direction before scaling by u_i.
        vec3 top, bot;
        wp::adj_quat_rotate(R, vec3(), unused_q, top, spatial_top(dc));
        wp::adj_quat_rotate(R, vec3(), unused_q, bot, spatial_bottom(dc));
        local.D = sv(add(top, cross(r, bot)), bot);
    }
    for (int i = 0; i < y.ndof; ++i) {
        const int j = first + i;
        const float u = a.qvel[j];
        auto h = a.mob_H_FM[j], H = a.mob_H[j];
        auto dH = mul(local.V, u);
        float du = dot(local.V, H);
        vec3 dh, dv;
        if constexpr (!CONTACT) {
            du += dot(dc, a.mob_HDot[j]);
            dH += add(g.H[j], mul(sv(cross(spatial_top(dc), parent), cross(spatial_bottom(dc), parent)), u));
            auto hd = a.mob_HDot_FM[j];
            vec3 t = spatial_top(hd), v = add(spatial_bottom(hd), add(cross(t, r), cross(spatial_top(h), wr)));
            wp::adj_quat_rotate(R, t, dR, unused, mul(spatial_top(dc), u));
            wp::adj_quat_rotate(R, v, dR, unused, mul(spatial_bottom(dc), u));
            vec3 db = mul(spatial_bottom(local.D), u);
            dr += cross(db, t);
            wp::adj_cross(spatial_top(h), wr, dh, dwr, db);
        }
        wp::adj_quat_rotate(R, spatial_top(h), dR, dh, spatial_top(dH));
        wp::adj_quat_rotate(R, add(spatial_bottom(h), cross(spatial_top(h), r)), dR, dv, spatial_bottom(dH));
        wp::adj_cross(spatial_top(h), r, dh, dr, dv);
        s.H[y.dadr + i] = sv(dh, dv);
        if constexpr (CONTACT) g.u[j] = du;
        else g.u[j] += du;  // preserve the direct constraint contribution
    }
    if constexpr (!CONTACT) {
        wp::adj_cross(omega, r, dw, dr, dwr);
        for (int i = 0; i < y.ndof; ++i) {
            s.H[y.dadr + i] += sv(mul(dw, a.qvel[first + i]), vec3());
            g.u[first + i] += dot(dw, spatial_top(a.mob_H_FM[first + i]));
        }
    }
    wp::adj_quat_rotate(a.mob_X_FM[k].q, a.mob_X_MB[b].p, local.FM.q, unused, dr);
    wp::adj_mul(a.mob_X_GB[p].q, a.mob_X_PF[b].q, s.X[b].q, unused_q, dR);
}

template<bool CONTACT>
__device__ inline void kin_reverse(const KinArgs& a, const KinBars& g, int n) {
    constexpr int NW = model::WPB;
    __shared__ __align__(16) unsigned char storage[sizeof(KinReverse) * NW];
    static_assert(sizeof(KinReverse) <= sizeof(KinShared));
    int w = blockIdx.x * NW + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (w >= n) return;
    KinReverse& s = reinterpret_cast<KinReverse*>(storage)[threadIdx.x / 32];
    float* dq = g.q + w * model::NQ;
    float* du = g.u + w * model::NV;
    for (int i = lane; i < model::NQ; i += 32) dq[i] = 0;
    if (a.integration_done[w]) {
        if constexpr (CONTACT)
            for (int i = lane; i < model::NV; i += 32) du[i] = 0;
        return;
    }
    for (int i = lane; i < model::NCST * 6; i += 32) s.fn[i] = vec3();
    LocalBars local[model::NSLOT];
    Body bodies[model::NSLOT];
    for_slots([&](int slot) {
        Body y = bodies[slot] = body_of(lane, slot);
        if (!y.active || !y.b) return;
        int k = w * model::NB + y.b, p = w * model::NB + y.pid;
        LocalBars& l = local[slot];
        s.V[y.b] = spatial_vector();
        s.X[y.b] = transform();
        // Contact and ABA can seed the same reverse tree traversal.
        if (g.X) l.X = g.X[k];
        if (g.V) l.V = g.V[k];
        if constexpr (!CONTACT) {
            vec3 dw = gyro_bars(a, g, y.b, k, l.X.q);
            spatial_vector dc = g.coriolis[k], rel = a.body_V_PB_G[k];
            // c_linear includes omega_P x (v_B - v_P). HDot_G also
            // depends on omega_P through both rows of omega_P x H_G.
            vec3 dv = cross(spatial_bottom(dc), spatial_top(a.body_V_GB[p]));
            vec3 dp = cross(sub(spatial_bottom(a.body_V_GB[k]), spatial_bottom(a.body_V_GB[p])), spatial_bottom(dc));
            dp += add(cross(spatial_top(rel), spatial_top(dc)), cross(spatial_bottom(rel), spatial_bottom(dc)));
            l.V += sv(dw, dv);
            s.V[y.b] = sv(dp, wp::neg(dv));
        }
    });
    __syncwarp();
    for_levels_down(1, [&](int level) {
        for_slots([&](int slot) {
            Body y = bodies[slot];
            if (y.lev != level) return;
            LocalBars& l = local[slot];
            int k = w * model::NB + y.b, p = w * model::NB + y.pid;
            for (int j = model::SUB_ADR[y.b]; j < model::SUB_ADR[y.b + 1]; ++j)
                l.V += s.V[model::SUB_CHILDREN[j]];
            s.V[y.b] += multiply_phi(a.mob_phi[k], l.V);
            vec3 dphi = cross(spatial_bottom(l.V), spatial_top(a.body_V_GB[p]));
            if constexpr (!CONTACT) dphi += g.phi[k];
            wp::adj_quat_rotate(a.mob_X_GB[p].q, a.mob_X_PB[k].p, s.X[y.b].q, l.PB.p, dphi);
        });
    });
    for_slots([&](int slot) {
        Body y = bodies[slot];
        if (y.active && y.ndof) column_bars<CONTACT>(a, g, s, y, w, local[slot]);
    });
    __syncwarp();
    for_levels_down(1, [&](int level) {
        for_slots([&](int slot) {
            Body y = bodies[slot];
            if (y.lev != level) return;
            LocalBars& l = local[slot];
            for (int j = model::SUB_ADR[y.b]; j < model::SUB_ADR[y.b + 1]; ++j) {
                const auto& dx = s.X[model::SUB_CHILDREN[j]];
                l.X.p += dx.p;
                l.X.q += dx.q;
            }
            wp::adj_mul(a.mob_X_GB[w * model::NB + y.pid], a.mob_X_PB[w * model::NB + y.b], s.X[y.b], l.PB, l.X);
        });
    });
    for_slots([&](int slot) {
        Body y = bodies[slot];
        if (!y.active || !y.ndof) return;
        LocalBars& l = local[slot];
        transform pf = model::FREE_ON_GROUND[y.b] ? wp::transform_identity<float>() : a.mob_X_PF[y.b];
        transform fm = a.mob_X_FM[w * model::NB + y.b], dpm, unused;
        wp::adj_mul(mul(pf, fm), a.mob_X_MB[y.b], dpm, unused, l.PB);
        wp::adj_mul(pf, fm, unused, l.FM, dpm);
        joint_bars(a, y, w, s, l.FM, l.D, dq + y.qadr, du + y.dadr);
    });
    __syncwarp();
    function_bars<CONTACT>(a, g, s, w, lane);
}

extern "C" __global__ void __launch_bounds__(32 * model::WPB)
bolt_kin_adjoint(const __grid_constant__ KinArgs a, const __grid_constant__ KinBars g, int n) {
    kin_reverse<false>(a, g, n);
}

extern "C" __global__ void __launch_bounds__(32 * model::WPB)
bolt_contact_kin_adjoint(const __grid_constant__ KinArgs a, const __grid_constant__ KinBars g, int n) {
    kin_reverse<true>(a, g, n);
}

}  // namespace bolt
