"""End-to-end checks for the rigid-tendon PyTorch control path."""
from dataclasses import replace

import pytest
import torch
import warp as wp
from models import FN_PATH_FILE, FN_PATH_MODEL, model_path

import bolt
import bolt.differentiable as dbolt
from bolt._src.muscle import activation
from bolt._src.pipeline import forward
from bolt.loader.allocate_data import allocate_data

DT = 0.00025
WORLDS = 4


@pytest.fixture(scope="module")
def muscles():
    lr = bolt.load_model(model_path(FN_PATH_MODEL), WORLDS, bolt.IntegratorType.EULER_FIXED, False, FN_PATH_FILE)
    m, d = lr.model, lr.data
    original = m.muscle_metadata.numpy()["ignore_tendon_compliance"].copy()
    sim = dbolt.RigidTendonDynamics(m, WORLDS)
    assert sim.model.muscle_metadata.numpy()["ignore_tendon_compliance"].all()
    assert (m.muscle_metadata.numpy()["ignore_tendon_compliance"] == original).all()
    assert all(mm.ignore_tendon_compliance == value for mm, value in zip(m.muscle_data, original))
    q = bolt.joint_positions(d).clone()
    q[:, lr.qpos_id_lookup["pelvis_ty"]] = 2.0
    generator = torch.Generator(device=q.device).manual_seed(42)
    v = .05 * torch.randn((WORLDS, m.nv), device=q.device, generator=generator)
    a = .08 + .04 * torch.rand((WORLDS, m.nmuscle), device=q.device, generator=generator)
    e = .15 + .1 * torch.rand(a.shape, device=q.device, generator=generator)
    return sim, q, v, a, e


@pytest.mark.parametrize("kind", [bolt.ActivationType.MILLARD, bolt.ActivationType.DGF])
def test_activation(muscles, kind):
    base, _, _, a, e = muscles
    m = replace(base.model, opt=replace(base.model.opt, activation_type=kind))
    sim = dbolt.RigidTendonDynamics(m, WORLDS)
    d = sim.skeleton.data
    e = e.clone()
    e[:, ::2] = .04
    d.m_act.assign(wp.from_torch(a))
    d.m_excitations.assign(wp.from_torch(e))
    activation.activation_dynamics(m, d)
    torch.testing.assert_close(sim.activation_step(a, e, DT), a + DT * wp.to_torch(d.m_act_dot))
    a, e = a.detach().requires_grad_(), e.requires_grad_()
    out = sim.activation_step(a, e, DT)
    ga, ge = torch.autograd.grad(out.sum(), (a, e))
    h = .0005
    with torch.no_grad():
        fd = (sim.activation_step(a + h, e - h, DT) - sim.activation_step(a - h, e + h, DT)) / (2 * h)
        torch.testing.assert_close(ga - ge, fd, atol=3e-5, rtol=2e-5)


def test_rigid_rollout(muscles):
    sim, q, v, a, e = muscles
    m = sim.model
    d = allocate_data(m, WORLDS, bolt.IntegratorType.EULER_FIXED)
    for field, tensor in ((d.qpos, q), (d.qvel, v), (d.m_act, a), (d.m_excitations, e)):
        field.assign(wp.from_torch(tensor.detach()))
    d.world_reset.zero_()
    forward.fwd(m, d)
    torch.testing.assert_close(sim.muscle_torques(q, v, a), wp.to_torch(d.ufrc_muscle), atol=.001, rtol=.0001)
    assert not wp.to_torch(d.body_F_contact).any()
    assert not wp.to_torch(d.ufrc_limit).any()
    bolt.rollout(m, d, DT, 4)
    for _ in range(4):
        q, v, a = sim.step(q, v, a, e, DT)
    torch.testing.assert_close(q, bolt.joint_positions(d), atol=2e-6, rtol=.0001)
    torch.testing.assert_close(v, bolt.joint_velocities(d), atol=3e-5, rtol=.0002)
    torch.testing.assert_close(a, wp.to_torch(d.m_act))


def test_excitation_gradient(muscles):
    sim, q, v, a, e = muscles
    e = e.detach().requires_grad_()
    direction = torch.sin(torch.arange(e.numel(), device=q.device).reshape(e.shape).float())

    def rollout(excitation):
        state = q, v, a
        for _ in range(5):
            state = sim.step(*state, excitation, DT)
        return state[1].square().mean(dim=1)

    grad, = torch.autograd.grad(rollout(e).sum(), e)
    with torch.no_grad():
        h = .01
        fd = (rollout(e + h * direction) - rollout(e - h * direction)) / (2 * h)
        pred = (grad * direction).sum(dim=1)
        assert pred.norm() > 0
        torch.testing.assert_close(pred, fd, atol=1e-5, rtol=.02)


def test_excitation_delay(muscles):
    sim, q, v, a, e = muscles
    q1, v1, a1 = sim.step(q, v, a, e, DT)
    q2, v2, a2 = sim.step(q, v, a, e + .1, DT)
    torch.testing.assert_close(q1, q2)
    torch.testing.assert_close(v1, v2)
    assert (a2 > a1).all()
    assert not torch.allclose(sim.muscle_torques(q1, v1, a1), sim.muscle_torques(q2, v2, a2))


def test_virtual_work(muscles):
    sim, q, v, _, _ = muscles
    q = q.clone()
    q[:, :4] = torch.nn.functional.normalize(q.new_tensor([.3, -.4, .5, .2]), dim=0)
    force = torch.arange(q.numel(), device=q.device, dtype=q.dtype).reshape_as(q).sin()
    rate = sim.skeleton._map_speed(q, v)
    tau = sim.skeleton._map_speed(q, force, transpose=True)
    torch.testing.assert_close((rate * force).sum(dim=1), (v * tau).sum(dim=1))
