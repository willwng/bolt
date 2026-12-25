"""Check the Torch contact path against Bolt's collision and explicit force kernels."""

from dataclasses import replace

import numpy as np
import pytest
import torch
import warp as wp
from models import FN_PATH_FILE, stateful_contact_model

import bolt
from bolt._src.contact import collision_driver, hunt_crossley, stateful_contacts
from bolt._src.contact.diff_forces import ContactForces
from bolt._src.kinematics import position, velocity
from bolt._src.pipeline import forward
from bolt.types import GeomType


@pytest.fixture(scope="module")
def contacts(tmp_path_factory):
    path = stateful_contact_model(str(tmp_path_factory.mktemp("diff_contact")))
    lr = bolt.load_model(model_path=path, n_worlds=3, requires_visuals=False, muscle_fn_path=FN_PATH_FILE,
                         integrator=bolt.IntegratorType.EULER_FIXED, fused=False)
    m, d = lr.model, lr.data
    # Engage both feet and leave one world airborne. Mix anchor damping and elastic friction.
    q = d.qpos.numpy().copy()
    q[:, lr.qpos_id_lookup['pelvis_ty']] = [1.025, 1.035, 1.2]
    d.qpos.assign(q)
    d.qvel.assign(np.random.default_rng(0).normal(size=d.qvel.shape).astype('f') * .1)
    state = d.stl_contact_state.numpy().copy()
    state[..., 0] = .4
    state[..., 1:] += .001
    d.stl_contact_state.assign(state)
    forward.fwd(m, d)
    inputs = tuple(wp.to_torch(a).clone() for a in (d.mob_X_GB, d.body_V_GB, d.stl_contact_state))
    return m, d, inputs


def _check(m, d, poses, velocities, state):
    d.mob_X_GB.assign(wp.from_torch(poses, dtype=wp.transform))
    d.body_V_GB.assign(wp.from_torch(velocities, dtype=wp.spatial_vector))
    d.stl_contact_state.assign(wp.from_torch(state, dtype=wp.vec3))
    d.body_F_contact.zero_()
    position.attachment_kinematics(m, d)
    velocity.attachment_kinematics_vel(m, d)
    collision_driver.collision(m, d)
    hunt_crossley.contact_forces_hc(m, d)
    stateful_contacts.contact_forces(m, d)
    force, update = ContactForces(m)(poses, velocities, state)
    ref = d.body_F_contact.numpy()
    assert np.abs(ref).max() > 1
    np.testing.assert_allclose(force.cpu().numpy(), ref, atol=3e-5 * np.abs(ref).max(), rtol=0)
    np.testing.assert_allclose(update.cpu().numpy(), d.stl_contact_state_dot.numpy(), atol=1e-6, rtol=1e-5)


def test_contacts_forward(contacts):
    m, d, inputs = contacts
    _check(m, d, *inputs)
    # Exercise self-contact by packing the bodies together above the floor.
    poses, velocities, state = inputs
    poses = poses.clone()
    rng = np.random.default_rng(19)
    poses[:, 1:, :3] = torch.tensor(rng.normal(scale=.045, size=poses[:, 1:, :3].shape))
    poses[:, 1:, 1] += 1.
    quat = torch.tensor(rng.normal(size=poses[:, 1:, 3:].shape))
    poses[:, 1:, 3:] = torch.nn.functional.normalize(quat, dim=-1)
    _check(m, d, poses, velocities, state)
    assert d.body_self_cforce.numpy().max() > 0


def test_mixed_normal_laws(contacts):
    m, d, inputs = contacts
    sites = m.stl_contact.numpy().copy()
    sites["use_exp_force"][::2] = True
    sites["shape_parameters"][::2] = (0., 30., 80.)
    mixed = replace(m, stl_contact=wp.array(sites, dtype=m.stl_contact.dtype))
    _check(mixed, d, *inputs)


def test_contacts_vjp(contacts):
    m, _, inputs = contacts
    contact = ContactForces(m)
    x = [a.double().requires_grad_() for a in inputs]
    generator = torch.Generator(device=x[0].device).manual_seed(4)

    def random(a):
        return torch.randn(a.shape, dtype=a.dtype, generator=generator, device=a.device)

    weights = [random(a) for a in contact(*x)]
    weights[1] *= 1000

    def loss(args):
        return sum((w * a).sum() for w, a in zip(weights, contact(*args)))

    grads = torch.autograd.grad(loss(x), x)
    for i, g in enumerate(grads):
        direction = random(g)
        h = 1.e-7
        plus, minus = list(x), list(x)
        plus[i], minus[i] = x[i] + h * direction, x[i] - h * direction
        ref = (loss(plus) - loss(minus)) / (2 * h)
        assert ref.abs().item() > 1e-3
        torch.testing.assert_close((g * direction).sum(), ref, rtol=5.e-5, atol=1.e-5)


def test_zero_slip(contacts):
    m, _, (poses, velocities, _) = contacts
    # Evaluate the exact zero-slip slope using the x component of the ground reaction.
    contact = ContactForces(replace(m, nstlcontact=0))
    v = torch.zeros_like(velocities, dtype=torch.float64, requires_grad=True)
    direction = torch.zeros_like(v)
    direction[:, 1:, 3] = 1.

    def reaction(speed):
        force, update = contact(poses.double(), speed)
        assert update.shape == (poses.shape[0], 0, 3)
        return force[:, 0, 3].sum()

    g, = torch.autograd.grad(reaction(v), v)
    h = 1e-7
    ref = (reaction(h * direction) - reaction(-h * direction)) / (2 * h)
    assert ref > 0
    torch.testing.assert_close((g * direction).sum(), ref)


def test_unsupported_pair(contacts):
    m, _, _ = contacts
    types = m.geom_type.numpy().copy()
    types[m.nxn_geom_pair_filtered.numpy()[0, 1]] = int(GeomType.BOX)
    with pytest.raises(NotImplementedError, match="BOX"):
        ContactForces(replace(m, geom_type=wp.array(types, dtype=int)))


@pytest.mark.parametrize("at_rest", [False, True])
def test_implicit_friction_matrix(contacts, at_rest):
    model, d, (poses, velocities, state) = contacts
    m = replace(model, opt=replace(model.opt, implicit_friction_damping=True))
    if at_rest:
        velocities = torch.zeros_like(velocities)
    d.body_C_contact.zero_()
    _check(m, d, poses, velocities, state)
    forces = ContactForces(m)
    _, _, damping = forces.evaluate(poses, velocities, state, True)
    ref = wp.to_torch(d.body_C_contact)
    assert ref.abs().max() > 0
    assert not damping[:, 0].any()
    torch.testing.assert_close(damping, ref, atol=1.e-4 * ref.abs().max().item(), rtol=.0001)
    torch.testing.assert_close(damping, damping.transpose(-1, -2), atol=1.e-6 * ref.abs().max().item(), rtol=.0001)

    x = poses.double().requires_grad_()
    v = velocities.double().requires_grad_()

    def loss(q, speed):
        return forces.evaluate(q, speed, state.double(), True)[2].square().sum()

    gq, gv = torch.autograd.grad(loss(x, v), (x, v))
    assert gq.isfinite().all() and gv.isfinite().all()
    with torch.no_grad():
        for grad, arg in ((gq, x), (gv, v)):
            direction = grad / grad.norm()
            h = 1.e-7
            dq, dv = (h * direction, 0.) if arg is x else (0., h * direction)
            fd = (loss(x + dq, v + dv) - loss(x - dq, v - dv)) / (2 * h)
            torch.testing.assert_close(grad.norm(), fd, rtol=.0002, atol=1.e-5)


@pytest.mark.parametrize("implicit", [False, True])
def test_pair_kernel(contacts, implicit):
    model, _, inputs = contacts
    poses, velocities, state = [x.detach().clone() for x in inputs]
    # Keep ground contact in the first two worlds. Pack bodies together in
    # the last world to exercise the closest-feature branches above the floor.
    generator = torch.Generator(device=poses.device).manual_seed(82)
    bodies = poses[-1, 1:]
    bodies.normal_(generator=generator)
    bodies[:, :3] *= .045
    bodies[:, 1] += 1.
    bodies[:, 3:] = torch.nn.functional.normalize(bodies[:, 3:], dim=-1)
    for arg in (poses, velocities, state):
        arg.requires_grad_()
    reference = ContactForces(model)
    fused = ContactForces(replace(model, opt=replace(model.opt, fused=True)))
    x = (poses, velocities, state)
    expected = reference.evaluate(*x, implicit)
    actual = fused.evaluate(*x, implicit)
    for a, b in zip(actual, expected):
        if b is not None:
            torch.testing.assert_close(a, b, rtol=.001, atol=1.e-4 * b.abs().max().item())
    seeds = [torch.randn(y.shape, device=y.device, generator=generator) for y in expected if y is not None]

    def grads(outputs):
        return torch.autograd.grad([y for y in outputs if y is not None], x, seeds)

    for a, b in zip(grads(actual), grads(expected)):
        torch.testing.assert_close(a, b, rtol=.001, atol=1.e-4 * b.abs().max().item())


@pytest.mark.skipif(not wp.is_cuda_available(), reason="CUDA required for native contact adjoint")
@pytest.mark.parametrize("implicit", [False, True])
def test_native_pair_adjoint(contacts, implicit):
    """Isolate each geometry branch and compare directly with Warp's generated VJP."""
    from bolt._src.contact.diff_hunt_crossley import PairForces

    model, _, (poses, velocities, _) = contacts
    device = model.geom_type.device
    plane, sphere, capsule = GeomType.PLANE, GeomType.SPHERE, GeomType.CAPSULE
    pairs = [(plane, sphere), (plane, capsule), (sphere, sphere), (sphere, capsule), (capsule, capsule)]
    # A separate body pair for each feature keeps their derivatives independent.
    types = [int(t) for pair in pairs for t in pair]
    size = [(0.1, .2 if t == capsule else 0., 0.) for t in types]
    local = [(0., 0., 0., 0., 0., 0., 1.)] * len(types)
    ids = [(i, i + 1) for i in range(0, len(types), 2)]
    m = replace(model, opt=replace(model.opt, fused=True), nstlcontact=0,
                geom_priority=wp.zeros(len(types), dtype=int, device=device),
                geom_stiffness=wp.full(len(types), 10000., dtype=float, device=device),
                geom_dissipation=wp.full(len(types), .8, dtype=float, device=device),
                geom_transition_velocity=wp.full(len(types), .2, dtype=float, device=device),
                geom_friction=wp.array([(.8, .5, .01)] * len(types), dtype=wp.vec3, device=device),
                geom_type=wp.array(types, dtype=int, device=device),
                geom_size=wp.array(size, dtype=wp.vec3, device=device),
                geom_bodyid=wp.array(list(range(len(types))), dtype=int, device=device),
                geom_X_loc=wp.array(local, dtype=wp.transform, device=device),
                nxn_geom_pair_filtered=wp.array(ids, dtype=wp.vec2i, device=device))
    params, kernels = ContactForces(m).hc.packed
    assert kernels is not None
    x = torch.zeros_like(poses)
    x[..., 6] = 1.
    x[:, 1:4:2, 1] = .08
    x[:, 5:10:2, 0] = .15
    x[:, 9, 2] = .05  # parallel capsules, two active endpoints
    x[1, 7, 2] = .25  # sphere closest to a capsule endpoint
    x[1:, 9, 3] = .6
    x[1:, 9, 6] = .8  # crossing axes
    x[2, 9, 2] = .27  # first station clamped
    v = torch.zeros_like(velocities)
    transition = wp.to_torch(params[6])[:, 2]
    # Zero slip, then below and above the transition speed.
    for w, scale in ((1, .4), (2, 2.)):
        v[w, 1:4:2, 3] = scale * transition[:2]
        v[w, 5:10:2, 4] = scale * transition[2:]
    x.requires_grad_()
    v.requires_grad_()
    generator = torch.Generator(device=x.device).manual_seed(347)
    seeds = [torch.randn(v.shape, device=x.device, generator=generator)]
    if implicit:
        seeds.append(torch.randn((*v.shape, 6), device=x.device, generator=generator))

    def pullback(native):
        outputs = PairForces.apply((params, native), x, v, implicit)
        assert (outputs[0][:, :len(types)].norm(dim=-1) > 0).all()
        # Equal axes of length .2 used to produce a spurious nonzero
        # determinant with FMA. Check both endpoint reactions at zero slip.
        distance = (.15**2 + .05**2)**.5
        hertz = wp.to_torch(params[6])[-1, 0]
        reaction = hertz * (.05**1.5 + (.2 - distance)**1.5 * .15 / distance)
        torch.testing.assert_close(-outputs[0][0, 8, 3], reaction)
        return torch.autograd.grad(outputs[:len(seeds)], (x, v), seeds)

    for got, ref in zip(pullback(kernels), pullback(None)):
        torch.testing.assert_close(got, ref, rtol=.001, atol=2.e-5 * ref.abs().max().item())
