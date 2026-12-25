"""Analytical ABA gradients against actual Bolt trajectories and directional differences."""
from copy import copy

import numpy as np
import opensim as osim
import pytest
import torch
import warp as wp

import bolt
import bolt.differentiable as dbolt
from bolt._src.pipeline import forward


@pytest.fixture(scope="module")
def arm(tmp_path_factory):
    model = osim.Model()
    model.setName("arm")
    parent = model.getGround()
    for i in range(2):
        body = osim.Body(f"link{i}", 1., osim.Vec3(0, -0.25, 0), osim.Inertia(.02, .02, .02))
        model.addBody(body)
        joint = osim.PinJoint(f"joint{i}", parent, osim.Vec3(0, -.5, 0), osim.Vec3(0),
                              body, osim.Vec3(0), osim.Vec3(0))
        joint.upd_coordinates(0).setName(f"q{i}")
        model.addJoint(joint)
        parent = body
    path = str(tmp_path_factory.mktemp("arm") / "arm.osim")
    model.finalizeConnections()
    model.printToXML(path)
    return bolt.load_model(path, 4, bolt.IntegratorType.EULER_FIXED, requires_visuals=False)


def _inputs(m, d):
    gen = np.random.default_rng(15)
    return [torch.tensor(gen.normal(size=(d.nworld, width)), dtype=torch.float32,
                         device=wp.device_to_torch(d.qpos.device)) for width in (m.nq, m.nv, m.nv)]


def test_torch_rollout(arm):
    m, d = arm.model, arm.data
    sim = dbolt.RigidBodyDynamics(m, d.nworld)
    inputs = _inputs(m, d)
    q, v, tau = inputs
    d.qpos.assign(q.cpu().numpy())
    d.qvel.assign(v.cpu().numpy())
    d.ufrc_applied.assign(tau.cpu().numpy())
    bolt.forward(m, d)
    a = sim.acceleration(*inputs)
    np.testing.assert_allclose(a.cpu().numpy(), d.qacc.numpy(), atol=2e-4, rtol=2e-5)

    def evaluate(q, v, tau):
        for _ in range(4):
            q, v = sim.step(q, v, tau, 0.01)
        return (q.square() + 0.25 * v.square()).sum(dim=1)

    for x in inputs:
        x.requires_grad_()
    loss = evaluate(*inputs)
    grads = torch.autograd.grad(loss.sum(), inputs)
    with torch.no_grad():
        for i, grad in enumerate(grads):
            direction = inputs[(i + 1) % 3]

            def sample(h, i=i, direction=direction):
                args = inputs.copy()
                args[i] = args[i] + h * direction
                return evaluate(*args)
            fd = (sample(.002) - sample(-.002)) / .004
            torch.testing.assert_close((grad * direction).sum(dim=1), fd, atol=.003, rtol=.003)


def test_policy_update(arm):
    sim = dbolt.RigidBodyDynamics(arm.model, arm.data.nworld)
    q0, v0, _ = _inputs(arm.model, arm.data)
    policy = torch.nn.Linear(4, 2, bias=False, device=q0.device)
    torch.nn.init.zeros_(policy.weight)

    def objective():
        q, v = q0, v0
        for _ in range(5):
            tau = policy(torch.cat((q, v), dim=1))
            q, v = sim.step(q, v, tau, .01)
        return v.square().mean()

    before = objective()
    before.backward()
    torch.optim.SGD(policy.parameters(), lr=.001).step()
    with torch.no_grad():
        assert objective() < before.detach()


def test_body_force_mask_and_reuse(arm):
    m, d = arm.model, arm.data
    rng = np.random.default_rng(23)
    seed = wp.array(rng.normal(size=d.qacc.shape).astype(np.float32), device=d.qacc.device)
    direction = rng.normal(size=(*d.body_F.shape, 6)).astype(np.float32)
    adj = bolt.allocate_adjoint(m, d, kinematics=False)
    before = d.body_F_applied.numpy().copy()

    def evaluate(h):
        d.body_F_applied.assign(before + h * direction)
        bolt.forward(m, d)
        return (d.qacc.numpy() * seed.numpy()).sum(axis=1)

    try:
        fd = (evaluate(.05) - evaluate(-.05)) / .1
        evaluate(0.)
        bolt.backward(m, d, adj, seed=seed)
        grad = adj.body_F.numpy().copy()
        np.testing.assert_allclose((grad * direction).sum(axis=(1, 2)), fd, rtol=.0002, atol=.0002)
        d.integration_done.assign(np.array([False, True, False, True]))
        bolt.forward(m, d)
        bolt.backward(m, d, adj, seed=seed)
        grad[1::2] = 0
        np.testing.assert_allclose(adj.body_F.numpy(), grad)
        with pytest.raises(ValueError, match="seed"):
            bolt.backward(m, d, adj, seed=adj.ufrc_total)
        offset = wp.to_torch(adj.mob_H).flatten()[1:1 + seed.size].view(seed.shape)
        with pytest.raises(ValueError, match="mob_H"):
            bolt.backward(m, d, adj, seed=wp.from_torch(offset))
    finally:
        d.integration_done.zero_()
        d.body_F_applied.assign(before)
        bolt.forward(m, d)


@pytest.mark.skipif(not wp.is_cuda_available(), reason="CUDA required for fused parity")
@pytest.mark.parametrize("coupled", [False, True])
def test_fused_adjoint(coupled, tmp_path):
    from models import FN_PATH_FILE, FN_PATH_MODEL, coupled_model, model_path

    path = coupled_model(str(tmp_path)) if coupled else model_path(FN_PATH_MODEL)
    lr = bolt.load_model(path, 17, bolt.IntegratorType.EULER_ADAPTIVE, requires_visuals=False,
                         muscle_fn_path=FN_PATH_FILE)
    m, d = lr.model, lr.data
    bolt.set_fused(m, d, False)
    rng = np.random.default_rng(16)
    d.qvel.assign(rng.normal(size=d.qvel.shape).astype(np.float32))
    d.integration_done.assign(np.arange(d.nworld) % 4 == 1)
    bolt.forward(m, d)
    seed = wp.array(rng.normal(size=d.qacc.shape).astype(np.float32), device=d.qacc.device)
    ref = bolt.backward(m, d, bolt.allocate_adjoint(m, d), seed=seed)
    # Hold kinematics and forces fixed to isolate the two dynamics implementations.
    bolt.set_fused(m, d, True)
    forward.implicit_accelerations(m, d, 1.)
    got = bolt.backward(m, d, bolt.allocate_adjoint(m, d), seed=seed)
    for name in ("qpos", "qvel", "ufrc_total", "body_F", "mob_H", "mob_phi", "mob_coriolis_acc", "body_I", "eta", "cst_fn_output"):
        expected = getattr(ref, name).numpy()
        if expected.size:
            np.testing.assert_allclose(getattr(got, name).numpy(), expected, err_msg=name,
                                       atol=5e-5 * max(1., np.max(np.abs(expected))), rtol=5e-5)


def test_free_body_torch_step():
    from pathlib import Path

    lr = bolt.load_model(str(Path(__file__).with_name("free_body.osim")), 4, bolt.IntegratorType.EULER_FIXED,
                         requires_visuals=False)
    m, d = lr.model, lr.data
    assert m.nq == 7
    sim = dbolt.RigidBodyDynamics(m, d.nworld)
    q, v, tau = _inputs(m, d)
    q[:, :4] = torch.nn.functional.normalize(q[:, :4], dim=1)
    q[:, 5] = 2.0  # Keep the sphere above the ground. Torch stepping excludes contact.
    tau = .01 * tau
    d.qpos.assign(q.cpu().numpy())
    d.qvel.assign(v.cpu().numpy())
    d.ufrc_applied.assign(tau.cpu().numpy())
    dt = .005
    bolt.rollout(m, d, dt, 1)
    tau.requires_grad_()
    q1, v1 = sim.step(q, v, tau, dt)
    np.testing.assert_allclose(q1.detach().cpu().numpy(), d.qpos.numpy(), atol=2e-6)
    np.testing.assert_allclose(v1.detach().cpu().numpy(), d.qvel.numpy(), atol=2e-5)
    grad, = torch.autograd.grad(q1.sum(), (tau,))
    with torch.no_grad():
        plus, _ = sim.step(q, v, tau + .01 * v, dt)
        minus, _ = sim.step(q, v, tau - .01 * v, dt)
        torch.testing.assert_close((grad * v).sum(dim=1), (plus - minus).sum(dim=1) / .02,
                                   atol=2e-5, rtol=.003)


def test_public_backward(arm):
    m, d = arm.model, arm.data
    q, v, tau = _inputs(m, d)
    for buf, x in zip((d.qpos, d.qvel, d.ufrc_applied), (q, v, tau)):
        buf.assign(wp.from_torch(x))
    adj = bolt.allocate_adjoint(m, d)
    assert isinstance(adj, bolt.Adjoint)
    bolt.forward(m, d)
    original = d.qacc.numpy().copy()
    adj.qacc.fill_(1.)
    bolt.backward(m, d, adj)
    expected = [x.numpy().copy() for x in (adj.qpos, adj.qvel, adj.ufrc_total)]
    assert np.any(expected[-1])
    np.testing.assert_array_equal(adj.qacc.numpy(), 1.)
    adj.qacc.fill_(-2.)
    bolt.backward(m, d, adj)
    for buf, first in zip((adj.qpos, adj.qvel, adj.ufrc_total), expected):
        np.testing.assert_allclose(buf.numpy(), -2 * first, atol=1e-5)
    np.testing.assert_array_equal(d.qacc.numpy(), original)
    with pytest.raises(ValueError, match="same model and data"):
        bolt.backward(m, copy(d), adj)


def test_simulator_torque(arm):
    m, d = arm.model, arm.data
    sim = dbolt.Simulator(m, d.nworld)
    state = sim.state(d)
    with pytest.raises(ValueError, match="requires muscles"):
        dbolt.RigidTendonDynamics(m, d.nworld)
    assert state.activation.shape == (d.nworld, 0)
    assert state.contact.shape == (d.nworld, 0, 3)
    tau = _inputs(m, d)[2].requires_grad_()
    assert state.integrator_state is None
    with pytest.raises(ValueError, match="adaptive integrator"):
        sim._record_schedule(state, tau, .001)
    result = sim.step(state, tau, .001)
    q, v = sim.skeleton.step(state.q, state.v, tau, .001)
    torch.testing.assert_close(result.q, q)
    torch.testing.assert_close(result.v, v)
    assert torch.autograd.grad(result.v.sum(), tau)[0].norm() > 0


@pytest.mark.parametrize("method", [bolt.IntegratorType.EULER_ADAPTIVE, bolt.IntegratorType.RK_MERSON_ADAPTIVE])
def test_adaptive_torque(arm, method):
    from dataclasses import replace

    m = replace(arm.model, opt=replace(arm.model.opt, integrator=method, accuracy=1.e-4))
    sim = dbolt.Simulator(m, arm.data.nworld)
    q, v, tau = _inputs(m, arm.data)
    tau[0].zero_()
    q[0].zero_()
    v[0].zero_()
    state = sim.state(arm.data)._replace(q=q.requires_grad_(), v=v.requires_grad_())
    tau.requires_grad_()
    result, schedule = sim._record_schedule(state, tau, .015)
    torch.testing.assert_close(schedule.steps.sum(0), tau.new_full((4,), .015))
    assert not schedule.steps.requires_grad
    if method == bolt.IntegratorType.EULER_ADAPTIVE:
        assert (schedule.attempts > (schedule.steps > 0).sum(0)).any()
    with pytest.raises(ValueError, match="schedule steps"):
        sim._replay(state, tau, schedule._replace(steps=schedule.steps.double()))
    with pytest.raises(ValueError, match="motor"):
        sim._replay(state._replace(motor=q), tau, schedule)
    replay = sim._replay(state, tau, schedule)
    torch.testing.assert_close(result.tensors, replay.tensors)
    assert not hasattr(schedule, "integrator_state")
    assert replay.integrator_state is None
    # Branch from the same snapshot after reusing the workspace, with no exported schedule.
    plain = sim.step(state, tau, .015)
    torch.testing.assert_close(plain, result)
    continued = sim.step(plain, tau, .015)
    torch.testing.assert_close(continued.integrator_state.time, state.integrator_state.time + .030)
    torch.testing.assert_close(plain.integrator_state.time, state.integrator_state.time + .015)
    grads = torch.autograd.grad(result.v.sum(), (q, v, tau))
    for x, y in zip(grads, torch.autograd.grad(replay.v.sum(), (q, v, tau))):
        torch.testing.assert_close(x, y)
    with torch.no_grad():
        delta = .003
        fd = (sim._replay(state, tau + delta, schedule).v - sim._replay(state, tau - delta, schedule).v) / (2 * delta)
        torch.testing.assert_close(fd.sum(1), grads[2].sum(1), atol=.003, rtol=.003)


def test_implicit_contact_requires_constant_step(arm):
    from dataclasses import replace

    m = replace(arm.model, opt=replace(arm.model.opt, implicit_friction_damping=True))
    sim = dbolt.RigidBodyDynamics(m, arm.data.nworld)
    q, v, tau = _inputs(m, arm.data)
    damping = q.new_zeros((arm.data.nworld, m.nbody, 6, 6))
    dt = q.new_full((arm.data.nworld, 1), .001, requires_grad=True)
    with pytest.raises(ValueError, match="constant step sizes"):
        sim.acceleration(q, v, tau, contact_damping=damping, dt=dt)


def test_adaptive_failure(arm):
    from dataclasses import replace

    opt = replace(arm.model.opt, integrator=bolt.IntegratorType.EULER_ADAPTIVE, accuracy=1e-9, min_step_size=.01)
    sim = dbolt.Simulator(replace(arm.model, opt=opt), arm.data.nworld)
    q, v, tau = _inputs(arm.model, arm.data)
    state = sim.state(arm.data)._replace(q=q, v=v)
    with pytest.raises(RuntimeError, match="Adaptive integration failed"):
        sim.step(state, tau, .01)


@pytest.mark.parametrize("adaptive", [False, True])
def test_active_joint_limit_rollout(arm, adaptive):
    from dataclasses import replace

    stop = bolt.CoordinateLimitForce()
    stop.qpos_adr = stop.dof_adr = 1
    stop.qpos_range = wp.vec2(-.15, .15)
    stop.stiffness = wp.vec2(12., 15.)
    stop.damping, stop.transition = .5, .1
    method = bolt.IntegratorType.EULER_ADAPTIVE if adaptive else bolt.IntegratorType.EULER_FIXED
    m = replace(arm.model, opt=replace(arm.model.opt, integrator=method, use_linear_stop=False),
                coordinate_limit_force=wp.array([stop], dtype=bolt.CoordinateLimitForce, device=arm.data.qpos.device),
                nlimitforce=1)
    sim = dbolt.Simulator(m, arm.data.nworld)
    state = sim.state(arm.data)
    q, v, tau = _inputs(m, arm.data)
    q[:, 1] = q.new_tensor([-.18, -.4, .21, .3])
    state = state._replace(q=q.requires_grad_(), v=v.requires_grad_())
    force = sim.limit_torques(q, v)
    assert force[:, 1].abs().min() > 0
    if adaptive:
        result, schedule = sim._record_schedule(state, tau, .002)
    else:
        result = sim.step(state, tau, .002)
        _, expected = sim.skeleton.step(q, v, tau + force, .002)
        torch.testing.assert_close(result.v, expected)

    def evaluate(x):
        return (sim._replay(x, tau, schedule) if adaptive else sim.step(x, tau, .002)).v[:, 1]

    grads = torch.autograd.grad(result.v[:, 1].sum(), (q, v))
    with torch.no_grad():
        for field, grad in zip(("q", "v"), grads):
            x = getattr(state, field)
            delta = torch.zeros_like(x)
            delta[:, 1] = .0005
            fd = (evaluate(state._replace(**{field: x + delta})) - evaluate(state._replace(**{field: x - delta}))) / .001
            torch.testing.assert_close(grad[:, 1], fd, atol=.002, rtol=.002)
