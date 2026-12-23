"""Hunt-Crossley pair forces with a native CUDA pullback and Warp reference."""

import torch
import warp as wp
from torch.autograd.function import once_differentiable

from bolt.consts import BOLT_MINVAL
from bolt.types import GeomType

from ..math import point_damper_matrix
from ..torch_util import torch_scope
from ..warp_util import launch
from . import collision_primitive_core as core

# In the capsule determinant A*C - B*B, rounding only one product can
# send exactly parallel axes through a singular solve. Match the CUDA VJP.
wp.set_module_options({"fuse_fp": False})


@wp.func
def _velocity(v: wp.spatial_vector, r: wp.vec3):
    return wp.spatial_bottom(v) + wp.cross(wp.spatial_top(v), r)


@wp.func
def _apply(w: int, i: int, j: int, p: wp.vec3, normal: wp.vec3, dist: float,
           material: wp.vec3, friction: wp.vec3,
           poses: wp.array2d(dtype=wp.transform), velocities: wp.array2d(dtype=wp.spatial_vector),
           implicit: bool, out: wp.array2d(dtype=wp.spatial_vector), damping: wp.array2d(dtype=wp.spatial_matrix)):
    if dist >= 0.0:
        return
    r1 = p - wp.transform_get_translation(poses[w, i])
    r2 = p - wp.transform_get_translation(poses[w, j])
    v = _velocity(velocities[w, i], r1) - _velocity(velocities[w, j], r2)
    vn = wp.dot(v, normal)
    vt = v - vn * normal
    fn = material[0] * (-dist) * wp.sqrt(-dist) * (1.0 + 1.5 * material[1] * vn)
    if fn <= 0.0:
        return

    # Same continuous zero-slip limit as _HuntCrossley in diff_forces.
    speed = wp.length(vt)
    transition = material[2]
    rel = speed / transition
    q = 1.0 / (1.0 + rel * rel)
    ud, uv = friction[1], friction[2]
    delta = friction[0] - ud
    transverse = (ud + 2.0 * delta * q) / wp.max(speed, transition) + uv
    f = fn * (normal + transverse * vt)
    wp.atomic_add(out, w, i, wp.spatial_vector(wp.cross(r1, -f), -f))
    wp.atomic_add(out, w, j, wp.spatial_vector(wp.cross(r2, f), f))
    if implicit:
        tangent = wp.identity(3, dtype=float) - wp.outer(normal, normal)
        matrix = ((ud + 2.0 * delta) / transition + uv) * tangent
        if speed > BOLT_MINVAL:
            if rel < 1.0:
                slope = uv + (ud + 2.0 * delta * q * (1.0 - 2.0 * rel * rel * q)) / transition
            else:
                slope = uv - 4.0 * delta * rel * q * q / transition
            direction = vt / speed
            along = wp.outer(direction, direction)
            matrix = wp.abs(slope) * along + transverse * (tangent - along)
        if i != 0:
            wp.atomic_add(damping, w, i, point_damper_matrix(r1, fn * matrix))
        if j != 0:
            wp.atomic_add(damping, w, j, point_damper_matrix(r2, fn * matrix))


@wp.kernel(enable_backward=True)
def _pairs(pairs: wp.array(dtype=wp.vec2i), types: wp.array(dtype=int), bodies: wp.array(dtype=int),
           offsets: wp.array(dtype=wp.vec3), axes: wp.array(dtype=wp.vec3), sizes: wp.array(dtype=wp.vec3),
           materials: wp.array(dtype=wp.vec3), friction: wp.array(dtype=wp.vec3),
           poses: wp.array2d(dtype=wp.transform), velocities: wp.array2d(dtype=wp.spatial_vector),
           implicit: bool, out: wp.array2d(dtype=wp.spatial_vector), damping: wp.array2d(dtype=wp.spatial_matrix)):
    w, k = wp.tid()
    a, b = pairs[k][0], pairs[k][1]
    i, j = bodies[a], bodies[b]
    x, y = poses[w, i], poses[w, j]
    p = wp.transform_point(x, offsets[a])
    q = wp.transform_point(y, offsets[b])
    u = wp.transform_vector(x, axes[a])
    v = wp.transform_vector(y, axes[b])
    ra, rb = sizes[a][0], sizes[b][0]
    mat, mu = materials[k], friction[k]
    if types[a] == GeomType.PLANE:
        d, point = core.plane_sphere(u, p, q + v, rb)
        _apply(w, i, j, point, u, d, mat, mu, poses, velocities, implicit, out, damping)
        if types[b] == GeomType.CAPSULE:
            d2, point2 = core.plane_sphere(u, p, q - v, rb)
            _apply(w, i, j, point2, u, d2, mat, mu, poses, velocities, implicit, out, damping)
    elif types[a] == GeomType.CAPSULE:
        distances, points, normals = core.capsule_capsule(p, u, ra, 1.0, q, v, rb, 1.0)
        for slot in range(2):
            _apply(w, i, j, points[slot], normals[slot], distances[slot], mat, mu, poses, velocities,
                   implicit, out, damping)
    else:
        center = q
        if types[b] == GeomType.CAPSULE:
            center = core.closest_segment_point(q - v, q + v, p)
        dist, pos, n = core.sphere_sphere(p, ra, center, rb)
        _apply(w, i, j, pos, n, dist, mat, mu, poses, velocities, implicit, out, damping)


def prepare(m, hc, pairs, rows):
    """Pack one material per pair, including pairs with two possible contact points."""
    material = torch.cat((hc.hertz, hc.dissipation, hc.transition), 1)
    friction = torch.cat((hc.us, hc.ud, hc.uv), 1)
    index = torch.tensor(rows, device=material.device)
    params = (
        wp.array(pairs, dtype=wp.vec2i, device=m.geom_type.device), m.geom_type, m.geom_bodyid,
        wp.from_torch(hc.offset[0].contiguous(), dtype=wp.vec3), wp.from_torch(hc.axis[0], dtype=wp.vec3),
        m.geom_size, wp.from_torch(material.index_select(0, index), dtype=wp.vec3),
        wp.from_torch(friction.index_select(0, index), dtype=wp.vec3),
    )
    kernels = None
    if m.geom_type.device.is_cuda:
        from ..cuda import contact_adjoint
        kernels = contact_adjoint.prepare(m, len(pairs))
    return params, kernels


def _launch(params, poses, velocities, implicit, out, damping, bars=None):
    with torch_scope(poses.device):
        inputs = [*params, wp.from_torch(poses.detach(), dtype=wp.transform),
                  wp.from_torch(velocities.detach(), dtype=wp.spatial_vector), implicit]
        outputs = [wp.from_torch(out, dtype=wp.spatial_vector), wp.from_torch(damping, dtype=wp.spatial_matrix)]
        reverse = {}
        if bars is not None:
            dx, dv, df, dc = bars
            reverse = {
                "adjoint": True,
                "adj_inputs": [*([None] * len(params)), wp.from_torch(dx, dtype=wp.transform),
                               wp.from_torch(dv, dtype=wp.spatial_vector), False],
                "adj_outputs": [wp.from_torch(df.contiguous(), dtype=wp.spatial_vector),
                                wp.from_torch(dc.contiguous(), dtype=wp.spatial_matrix)],
            }
        launch(_pairs, (poses.shape[0], params[0].size), inputs=inputs, outputs=outputs, **reverse)


class PairForces(torch.autograd.Function):
    @staticmethod
    def forward(ctx, packed, poses, velocities, implicit):
        params, ctx.kernels = packed
        out = torch.zeros_like(velocities)
        damping = poses.new_zeros((poses.shape[0], velocities.shape[1] if implicit else 0, 6, 6))
        _launch(params, poses, velocities, implicit, out, damping)
        ctx.params, ctx.implicit = params, implicit
        # The generated Warp adjoint needs the original output arrays.
        saved = () if ctx.kernels else (out, damping)
        ctx.save_for_backward(poses, velocities, *saved)
        return out, damping

    @staticmethod
    @once_differentiable
    def backward(ctx, df, dc):
        poses, velocities, *outputs = ctx.saved_tensors
        dx, dv = torch.zeros_like(poses), torch.zeros_like(velocities)
        if ctx.kernels:
            from ..cuda import contact_adjoint
            with torch_scope(poses.device):
                contact_adjoint.launch(ctx.kernels, ctx.params, poses, velocities, ctx.implicit, dx, dv, df, dc)
        else:
            out, damping = outputs
            _launch(ctx.params, poses, velocities, ctx.implicit, out.detach(), damping.detach(), (dx, dv, df, dc))
        return None, dx, dv, None
