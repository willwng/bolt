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
