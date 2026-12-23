"""Torch contact forces and implicit friction damping for fixed plane, sphere and capsule geometry.

The model's filtered pair list is static. Evaluate it in batches, differentiating
the active branch of each collision and friction law. Contact onset, a switch
of closest features, and changes of friction regime can be nonsmooth.
"""

import numpy as np
import torch
import warp as wp

from bolt.consts import BOLT_MINVAL, BOLT_SIG_REAL
from bolt.types import GeomType


def _dot(a, b):
    return (a * b).sum(dim=-1, keepdim=True)


def _rotate(q, x, inverse=False):
    # Warp quaternion convention xyzw. q and x may be constants shared across worlds.
    u, w = q[..., :3], q[..., 3:]
    if inverse:
        u = -u
    return x * (2 * w * w - 1) + u * (2 * _dot(u, x)) + torch.linalg.cross(u, x) * (2 * w)


def _velocity(v, arm):
    return v[..., 3:] + torch.linalg.cross(v[..., :3], arm)


def _wrench(arm, force):
    return torch.cat((torch.linalg.cross(arm, force), force), dim=-1)


def _spheres(p, q, a, b):
    delta = q - p
    distance = torch.linalg.vector_norm(delta, dim=-1, keepdim=True)
    normal = delta / distance.clamp_min(BOLT_MINVAL)
    fallback = torch.cat((torch.ones_like(distance), torch.zeros_like(delta[..., 1:])), dim=-1)
    normal = torch.where(distance == 0, fallback, normal)
    depth = a + b - distance
    return p + normal * (a - 0.5 * depth), normal, depth


def _capsules(p, q, axis1, axis2, a, b):
    # See collision_primitive_core.capsule_capsule. Clip the line solution to each
    # segment, recomputing the opposite station whenever an endpoint is selected.
    A, B, C = _dot(axis1, axis1), -_dot(axis1, axis2), _dot(axis2, axis2)
    u, v = -_dot(axis1, p - q), _dot(axis2, p - q)
    det = A * C - B * B
    parallel = det.abs() < BOLT_MINVAL
    inv = torch.where(parallel, 1., det).reciprocal()
    x, y = (C * u - B * v) * inv, (A * v - B * u) * inv
    A, C = A.clamp_min(BOLT_MINVAL), C.clamp_min(BOLT_MINVAL)
    y = torch.where(x.abs() > 1, (v - B * x.sign()) / C, y)
    x = torch.where(y.abs() > 1, (u - B * y.sign()) / A, x)
    x, y = x.clamp(-1, 1), y.clamp(-1, 1)

    # Parallel axes use up to two of four endpoint contacts in Bolt's test order.
    # Use a fixed number of output slots and mask empty ones, including the second
    # slot for nonparallel axes. No dynamic gather of active pairs from the device.
    one = torch.ones_like(x)
    xs = torch.cat((one, -one, (u - B) / A, (u + B) / A), -1).clamp(-1, 1)
    ys = torch.cat(((v - B) / C, (v + B) / C, one, -one), -1).clamp(-1, 1)
    delta = (p - q).unsqueeze(-2) + xs.unsqueeze(-1) * axis1.unsqueeze(-2) - ys.unsqueeze(-1) * axis2.unsqueeze(-2)
    active = torch.linalg.vector_norm(delta, dim=-1) <= a + b
    order = active.cumsum(-1)
    contacts = []
    for k in (1, 2):
        use = active & (order == k)
        xx = torch.where(parallel, (use * xs).sum(-1, True), x)
        yy = torch.where(parallel, (use * ys).sum(-1, True), y)
        pos, n, depth = _spheres(p + axis1 * xx, q + axis2 * yy, a, b)
        valid = torch.where(parallel, use.any(-1, True), k == 1)
        contacts.append((pos, n, torch.where(valid, depth, 0.)))
    return contacts


def _contacts(kind, p, q, n, t, a, b):
    if kind[0] == GeomType.PLANE:
        # n is the plane's Y axis. For a capsule t is its scaled Z axis.
        points = (q + t, q - t) if kind[1] == GeomType.CAPSULE else (q,)
        out = []
        for point in points:
            depth = b - _dot(point - p, n)
            out.append((point - n * (b - 0.5 * depth), n, depth))
        return out
    if kind[0] == GeomType.CAPSULE:
        return _capsules(p, q, n, t, a, b)
    if kind[1] == GeomType.CAPSULE:
        begin, delta = q - t, (q + t) - (q - t)
        fraction = _dot(p - begin, delta) / (_dot(delta, delta) + 1e-6)
        q = begin + fraction.clamp(0, 1) * delta
    return [_spheres(p, q, a, b)]


def _point_damper(arm, matrix):
    """Lift point damping into angular-linear spatial coordinates at a body origin."""
    x, y, z = arm.unbind(-1)
    zero = torch.zeros_like(x)
    skew = torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), -1).unflatten(-1, (3, 3))
    tr = skew @ matrix
    top = torch.cat((tr @ -skew, tr), -1)
    bottom = torch.cat((tr.transpose(-1, -2), matrix), -1)
    return torch.cat((top, bottom), -2)


class _HuntCrossley:
    def __init__(self, m, tensor):
        types = m.geom_type.numpy()
        groups = {}
        for i, j in m.nxn_geom_pair_filtered.numpy():
            if types[i] > types[j]:
                i, j = j, i
            kind = (GeomType(types[i]), GeomType(types[j]))
            if kind[0] not in (GeomType.PLANE, GeomType.SPHERE, GeomType.CAPSULE) or kind[1] not in (
                    GeomType.SPHERE, GeomType.CAPSULE):
                raise NotImplementedError(f"Torch contact pair {kind[0].name}-{kind[1].name}")
            groups.setdefault(kind, []).append((i, j))

        geom_body, size = m.geom_bodyid.numpy(), m.geom_size.numpy()
        self.geom_body = tensor(geom_body).long()
        local = tensor(m.geom_X_loc.numpy())
        self.offset = local[None, :, :3]
        basis = np.zeros_like(size)
        basis[types == GeomType.PLANE, 1] = 1
        basis[types == GeomType.CAPSULE, 2] = size[types == GeomType.CAPSULE, 1]
        self.axis = _rotate(local[:, 3:], tensor(basis))[None]
        self.radius = tensor(size[:, :1])
        self.groups, rows, pair_rows = [], [], []
        for kind, pairs in groups.items():
            i, j = np.asarray(pairs).T
            self.groups.append((kind, tensor(i).long(), tensor(j).long()))
            pair_rows.extend(range(len(rows), len(rows) + len(pairs)))
            rows.extend(pairs)
            if kind[1] == GeomType.CAPSULE and kind[0] != GeomType.SPHERE:
                rows.extend(pairs)
        i, j = np.asarray(rows).T
        self.body1, self.body2 = tensor(geom_body[i]).long(), tensor(geom_body[j]).long()
        priority = m.geom_priority.numpy()

        def combine(field):
            values = field.numpy().reshape(len(types), -1)
            a, b = values[i], values[j]
            first, second = priority[i, None], priority[j, None]
            return tensor(np.where(first > second, a, np.where(first < second, b, np.maximum(a, b))))

        radius = tensor(np.where(types[i] == GeomType.PLANE, size[j, 0], np.sqrt(size[i, 0] * size[j, 0])))[:, None]
        k = 0.5 * combine(m.geom_stiffness)
        self.hertz = (4. / 3.) * k * (radius * k).sqrt()
        self.dissipation = combine(m.geom_dissipation)
        self.transition = combine(m.geom_transition_velocity)
        self.us, self.ud, self.uv = combine(m.geom_friction).split(1, dim=-1)

        self.packed = None
        # The primitive capsule solver divides by the squared half-length.
        # Keep the guarded Torch path for degenerate segments.
        if m.opt.fused and (size[types == GeomType.CAPSULE, 1] > 0).all():
            from .diff_hunt_crossley import prepare
            self.packed = prepare(m, self, [rows[r] for r in pair_rows], pair_rows)

    def _damping(self, fn, normal, vt, speed, transverse):
        # Match hunt_crossley.py, including the absolute slope on the falling branch.
        rel = speed / self.transition
        q = 1 / (1 + rel.square())
        delta = self.us - self.ud
        slope = self.uv + torch.where(
            rel < 1, self.ud + 2 * delta * q * (1 - 2 * rel.square() * q),
            -4 * delta * rel * q.square()) / self.transition
        tangent = torch.eye(3, device=vt.device, dtype=vt.dtype) - normal.unsqueeze(-1) * normal.unsqueeze(-2)
        direction = vt / speed.clamp_min(BOLT_MINVAL)
        along = direction.unsqueeze(-1) * direction.unsqueeze(-2)
        moving = slope.abs().unsqueeze(-1) * along + transverse.unsqueeze(-1) * (tangent - along)
        rest = ((self.ud + 2 * delta) / self.transition + self.uv).unsqueeze(-1) * tangent
        return fn.unsqueeze(-1) * torch.where((speed > BOLT_MINVAL).unsqueeze(-1), moving, rest)

    def __call__(self, poses, velocities, out, damping):
        X = poses[:, self.geom_body]
        pos = X[..., :3] + _rotate(X[..., 3:], self.offset.to(poses))
        axes = _rotate(X[..., 3:], self.axis.to(poses))
        contacts = []
        for kind, i, j in self.groups:
            contacts.extend(_contacts(kind, pos[:, i], pos[:, j], axes[:, i], axes[:, j],
                                      self.radius[i], self.radius[j]))
        point, normal, depth = (torch.cat(values, dim=1) for values in zip(*contacts))
        arm1, arm2 = point - poses[:, self.body1, :3], point - poses[:, self.body2, :3]
        v = _velocity(velocities[:, self.body1], arm1) - _velocity(velocities[:, self.body2], arm2)
        vn = _dot(v, normal)
        vt = v - vn * normal
        fn = self.hertz * depth.clamp_min(0).pow(1.5) * (1 + 1.5 * self.dissipation * vn).clamp_min(0)
        # min(speed / transition, 1) / speed has a finite limit at rest.
        speed = torch.linalg.vector_norm(vt, dim=-1, keepdim=True)
        mu = self.ud + 2 * (self.us - self.ud) / (1 + (speed / self.transition).square())
        transverse = mu / torch.maximum(speed, self.transition) + self.uv
        force = fn * (normal + transverse * vt)
        if damping is not None:
            matrix = self._damping(fn, normal, vt, speed, transverse)
            for body, arm in ((self.body1, arm1), (self.body2, arm2)):
                damping.index_add_(1, body, _point_damper(arm, matrix) * (body != 0)[None, :, None, None])
        out.index_add_(1, self.body1, _wrench(arm1, -force))
        out.index_add_(1, self.body2, _wrench(arm2, force))


class _Stateful:
    def __init__(self, m, tensor):
        table = m.stl_contact.numpy()
        self.body = tensor(table['bodyid']).long()
        self.station = tensor(table['station_B'])[None]
        self.plane = tensor(table['contact_plane_transform'])[None]
        self.shape = tensor(table['shape_parameters'])
        for name in ('normal_viscosity', 'max_normal_force', 'friction_elasticity', 'friction_viscosity',
                     'initial_mu_static', 'initial_mu_kinetic', 'margin', 'use_exp_force'):
            setattr(self, name, tensor(table[name])[:, None])

    def _normal(self, z, vz):
        c = self.normal_viscosity
        d0, d1, d2 = self.shape.split(1, dim=-1)
        # Avoid evaluating invalid square roots or exponentials in an unselected branch.
        radius = torch.where(self.use_exp_force, 1., d0)
        k = 0.5 * self.max_normal_force.pow(2. / 3.)
        fh = (4. / 3.) * k * (radius * k).sqrt() * (z.square() + 1e-5).pow(0.75)
        fh = fh * (0.5 - 0.5 * torch.tanh(300 * z)) * (1 - 1.5 * c * vz)
        fh = fh * (0.5 + 0.5 * torch.tanh(50 * (2. / (3. * c) - vz)))
        exponent = torch.where(self.use_exp_force, -d2 * (z - d0), 0.)
        fe = d1 * exponent.clamp_max(80).exp() * (1 - c * vz)
        return torch.where(self.use_exp_force, torch.minimum(fe.clamp_min(0), self.max_normal_force), fh)

    def __call__(self, poses, velocities, state, out):
        X = poses[:, self.body]
        arm = _rotate(X[..., 3:], self.station.to(poses))
        plane = self.plane.to(poses)
        p = _rotate(plane[..., 3:], X[..., :3] + arm - plane[..., :3], inverse=True)
        v = _rotate(plane[..., 3:], _velocity(velocities[:, self.body], arm), inverse=True)
        fz = self._normal(p[..., 2:] - self.margin, v[..., 2:])
        slide, anchor = state[..., :1], state[..., 1:]
        xy = p[..., :2]
        mu = self.initial_mu_static - slide * (self.initial_mu_static - self.initial_mu_kinetic)
        limit = mu * fz
        touching = limit >= BOLT_SIG_REAL

        def scale(force):
            length = torch.linalg.vector_norm(force, dim=-1, keepdim=True)
            return torch.where(touching, (limit / length.clamp_min(BOLT_MINVAL)).clamp_max(1.), 0.)

        damp = -self.friction_viscosity * v[..., :2]
        elastic = -self.friction_elasticity * (xy - anchor)
        s1, s2 = scale(damp), scale(elastic + damp)
        elastic = elastic * s2 * (1 - slide)
        friction = elastic + damp * (s2 + (s1 - s2) * slide)
        updated = xy + elastic / self.friction_elasticity
        force = _rotate(plane[..., 3:], torch.cat((friction, fz), dim=-1))
        out.index_add_(1, self.body, _wrench(arm, force))
        displacement = torch.linalg.vector_norm(updated - anchor, dim=-1, keepdim=True)
        return torch.cat((displacement, updated), dim=-1)


class ContactForces:
    """Explicit body wrenches and Bolt's encoded stateful anchor update. Model parameters are fixed."""

    def __init__(self, model):
        device = wp.device_to_torch(model.mob_type.device)

        def tensor(values):
            return torch.tensor(np.ascontiguousarray(values), device=device)

        self.hc = _HuntCrossley(model, tensor) if model.nxn_geom_pair_filtered.size else None
        self.stateful = _Stateful(model, tensor) if model.nstlcontact else None

    def __call__(self, poses, velocities, contact_state=None):
        return self.evaluate(poses, velocities, contact_state, False)[:2]

    def evaluate(self, poses, velocities, contact_state, implicit):
        damping = None
        if self.hc is not None and self.hc.packed is not None and poses.dtype == torch.float32:
            from .diff_hunt_crossley import PairForces
            out, matrix = PairForces.apply(self.hc.packed, poses.contiguous(), velocities.contiguous(), implicit)
            if implicit:
                damping = matrix
            if self.stateful is not None:
                # Stateful contacts accumulate in place. Preserve the saved pair output.
                out = out.clone()
        else:
            out = torch.zeros_like(velocities)
            if self.hc is not None:
                if implicit:
                    damping = velocities.new_zeros((*velocities.shape, 6))
                self.hc(poses, velocities, out, damping)
        if self.stateful is None:
            return out, poses.new_empty((poses.shape[0], 0, 3)), damping
        if contact_state is None or contact_state.shape != (poses.shape[0], self.stateful.body.numel(), 3):
            raise ValueError("Expected contact_state shaped (nworld, nstlcontact, 3)")
        return out, self.stateful(poses, velocities, contact_state, out), damping
