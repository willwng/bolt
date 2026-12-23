"""Fixed-step mixed muscle and contact rollouts with differentiable inputs."""
from pathlib import Path

import pytest
import torch
import warp as wp
from models import (
    FN_PATH_FILE,
    FN_PATH_MODEL,
    STANDING_PELVIS_HEIGHT,
    model_path,
    stateful_contact_model,
)

import bolt
import bolt.differentiable as dbolt

DT = .0001


def _setup(path, height, contacts):
    lr = bolt.load_model(path, 3, bolt.IntegratorType.EULER_FIXED, False, FN_PATH_FILE)
    m, d = lr.model, lr.data
    q = bolt.joint_positions(d)
    q[:, lr.qpos_id_lookup["pelvis_ty"]] = height
    bolt.joint_velocities(d)[:, lr.dof_id_lookup["pelvis_tx"]] = .12
    d.m_act.fill_(.12)
    d.m_excitations.fill_(.25)
    d.world_reset.fill_(True)
    bolt.reset(m, d)
    sim = dbolt.Simulator(m, d.nworld, contacts=contacts)
    return sim, d, wp.to_torch(d.m_excitations).clone()


@pytest.mark.parametrize("contacts", [False, True])
def test_mixed_rollout(tmp_path, contacts):
    path = stateful_contact_model(str(tmp_path)) if contacts else model_path(FN_PATH_MODEL)
    height = STANDING_PELVIS_HEIGHT[FN_PATH_MODEL] if contacts else 2.
    sim, d, excitation = _setup(path, height, contacts)
    m = sim.model
    initial = sim.state(d)
    assert not wp.to_torch(d.ufrc_limit).any()
    assert bool(wp.to_torch(d.body_F_contact).any()) == contacts
    tau, rate = sim.muscle_dynamics(initial)
    torch.testing.assert_close(tau, wp.to_torch(d.ufrc_muscle), atol=.002, rtol=.0002)
    torch.testing.assert_close(rate, wp.to_torch(d.m_state_dot), atol=.005, rtol=.002)
    if contacts:
        wrenches, _ = sim.contacts.step(initial.q, initial.v, initial.contact, DT)
        torch.testing.assert_close(wrenches, wp.to_torch(d.body_F_contact), atol=.01, rtol=.001)

    def evaluate(state, e):
        for _ in range(5):
            state = sim.step(state, e, DT)
        return state

    final = evaluate(initial, excitation)
    bolt.rollout(m, d, DT, 5)
    reference = sim.state(d)
    for name, actual, expected in zip(initial._fields, final, reference):
        torch.testing.assert_close(actual, expected, atol=.0001, rtol=.001, msg=lambda s, name=name: name + s)

    # Hold the action across substeps and perturb only elastic muscles.
    excitation.requires_grad_()
    speeds = evaluate(initial, excitation).v
    for columns in (12, m.nv):
        # Root and hips use a fixed direction. For all speeds including the fast-moving toes,
        # align signs with the gradient to limit FP32 cancellation between opposing muscles.
        grad, = torch.autograd.grad(speeds[:, :columns].square().sum(), excitation, retain_graph=columns == 12)
        direction = (torch.sin(torch.arange(excitation.numel(), device=excitation.device).reshape_as(excitation).float())
                     if columns == 12 else grad.sign())
        direction[:, ~sim._elastic] = 0
        with torch.no_grad():
            h = .06
            plus = evaluate(initial, excitation + h * direction).v[:, :columns]
            minus = evaluate(initial, excitation - h * direction).v[:, :columns]
            fd = ((plus - minus) * (plus + minus)).sum(dim=1) / (2 * h)
            pred = (grad * direction).sum(dim=1)
            assert pred.norm() > 0
            torch.testing.assert_close(pred, fd, atol=2e-6, rtol=.05)


@pytest.mark.parametrize("implicit", [False, True])
def test_contact_backprop_through_body_force(implicit):
    """Independent differentiable bounce with tangential and vertical motion."""
    path = str(Path(__file__).with_name("free_body.osim"))
    lr = bolt.load_model(path, 3, bolt.IntegratorType.EULER_FIXED, False)
    m, d = lr.model, lr.data
    m.opt.implicit_friction_damping = implicit
    sim = dbolt.RigidBodyDynamics(m, 3)
    contacts = dbolt.ContactDynamics(m, 3)
    q = bolt.joint_positions(d).clone()
    v = bolt.joint_velocities(d).clone()
    q[:, 5] = q.new_tensor([.109, .108, .107])
    v[:, 3] = .25
    v[:, 4] = -.1
    zero = torch.zeros_like(v)

    def evaluate(q, v):
        for _ in range(3):
            force, _, damping = contacts.step(q, v, None, DT, return_damping=True)
            q, v = sim.step(q, v, zero, DT, body_force=force, contact_damping=damping)
        return v

    d.qpos.assign(wp.from_torch(q))
    d.qvel.assign(wp.from_torch(v))
    bolt.rollout(m, d, DT, 3)
    q.requires_grad_()
    v.requires_grad_()
    result = evaluate(q, v)
    torch.testing.assert_close(result, bolt.joint_velocities(d), rtol=.0001, atol=.00001)
    gq, gv = torch.autograd.grad(result[:, 3:5].sum(), (q, v))
    assert gq[:, 5].abs().min() > 0
    with torch.no_grad():
        dq, dv = torch.zeros_like(q), torch.zeros_like(v)
        dq[:, 5], dv[:, 3] = 1.e-5, .001
        for plus, minus, pred in ((evaluate(q + dq, v), evaluate(q - dq, v), gq[:, 5] * 1.e-5),
                                  (evaluate(q, v + dv), evaluate(q, v - dv), gv[:, 3] * .001)):
            torch.testing.assert_close(pred, (plus - minus)[:, 3:5].sum(1) * .5, rtol=.01, atol=2.e-6)
        # A torque-only call after contact must clear the replay workspace.
        empty = q.new_zeros((q.shape[0], m.nbody, 6))
        torch.testing.assert_close(sim.acceleration(q, v, zero), sim.acceleration(q, v, zero, body_force=empty))


@pytest.mark.skipif(not wp.is_cuda_available(), reason="CUDA required for fused parity")
@pytest.mark.parametrize("adaptive,implicit", [(False, False), (True, False), (True, True)])
def test_fused_mixed_feedback(adaptive, implicit):
    """Compare a full contact rollout and its policy gradients across the two ABA backends."""
    lr = bolt.load_model(model_path(FN_PATH_MODEL), 5, bolt.IntegratorType.EULER_ADAPTIVE, False, FN_PATH_FILE)
    m, d = lr.model, lr.data
    bolt.set_fused(m, d, False)
    m.opt.implicit_friction_damping = implicit
    bolt.joint_positions(d)[:, lr.qpos_id_lookup["pelvis_ty"]] = STANDING_PELVIS_HEIGHT[FN_PATH_MODEL]
    d.m_act.fill_(.12)
    d.world_reset.fill_(True)
    bolt.reset(m, d)
    assert wp.to_torch(d.body_F_contact).abs().max() > 0
    # Put one coordinate just inside the upper stop transition after reset.
    limits = m.coordinate_limit_force.numpy().copy()
    limit = limits[0]
    limit["qpos_range"][1] = d.qpos.numpy()[0, limit["qpos_adr"]] - .01
    m.coordinate_limit_force.assign(limits)

    def evaluate():
        sim = dbolt.Simulator(m, d.nworld)
        state = sim.state(d)
        state.q.requires_grad_()
        q0 = state.q
        assert sim.limit_torques(q0, state.v).abs().max() > 0
        logits = state.q.new_full((d.nworld, sim.control_width), -1., requires_grad=True)
        integrator_state = None
        for _ in range(2 if adaptive else 5):
            excitation = torch.sigmoid(logits + state.v[:, 3:4])
            if adaptive:
                state, schedule = sim.adaptive_step(state, excitation, DT, integrator_state=integrator_state)
                integrator_state = schedule.integrator_state
            else:
                state = sim.step(state, excitation, DT)
        grads = torch.autograd.grad(state.v[:, :12].square().sum(), (logits, q0))
        return state.v, state.fiber, state.motor, grads[0][:, m.nmuscle:], *grads

    reference = evaluate()
    bolt.set_fused(m, d, True)
    actual = evaluate()
    for got, ref in zip(actual, reference):
        assert ref.abs().max() > 0
        torch.testing.assert_close(got, ref, atol=1e-4 * ref.abs().max().item(), rtol=1e-4)


@pytest.mark.parametrize("method,extrapolate", [
    (bolt.IntegratorType.EULER_ADAPTIVE, False),
    (bolt.IntegratorType.EULER_ADAPTIVE, True),
    (bolt.IntegratorType.RK_MERSON_ADAPTIVE, False),
])
def test_adaptive_muscle(tmp_path, method, extrapolate):
    lr = bolt.load_model(stateful_contact_model(str(tmp_path)), 2, method, False, FN_PATH_FILE)
    m, d = lr.model, lr.data
    m.opt.richardson_extrapolation = extrapolate
    bolt.joint_positions(d)[:, lr.qpos_id_lookup["pelvis_ty"]] = STANDING_PELVIS_HEIGHT[FN_PATH_MODEL]
    bolt.joint_velocities(d)[0, lr.dof_id_lookup["pelvis_tx"]] = .12
    d.m_act.fill_(.12)
    d.m_excitations.fill_(.25)
    d.world_reset.fill_(True)
    bolt.reset(m, d)
    sim = dbolt.Simulator(m, d.nworld)
    state = sim.state(d)
    control = wp.to_torch(d.m_excitations).clone().requires_grad_()
    result, schedule = sim.adaptive_step(state, control, .0002)
    bolt.rollout(m, d, .0002, 1)
    bolt.check_integration(d)
    for x, y in zip(result, sim.state(d)):
        torch.testing.assert_close(x, y, atol=.0001, rtol=.001)
    final, second = sim.adaptive_step(result, control, .0002, integrator_state=schedule.integrator_state)
    torch.testing.assert_close(second.integrator_state.time, torch.full_like(second.integrator_state.time, .0004))
    grad, = torch.autograd.grad(final.fiber.sum() + final.v.sum(), control)
    assert grad.isfinite().all() and grad.norm() > 0


@pytest.mark.skipif(not wp.is_cuda_available(), reason="CUDA conditional graphs required")
def test_fused_adaptive_tape(tmp_path, monkeypatch):
    """Rejected trials leave no rows, completed worlds get identity steps, and chunks replay in order."""
    from bolt._src.cuda.diff_integrator import AdaptiveEuler
    from bolt._src.integrate.diff_adaptive import IntegratorState

    lr = bolt.load_model(stateful_contact_model(str(tmp_path)), 3, bolt.IntegratorType.EULER_ADAPTIVE,
                         False, FN_PATH_FILE)
    m, d = lr.model, lr.data
    bolt.joint_positions(d)[:, lr.qpos_id_lookup["pelvis_ty"]] = STANDING_PELVIS_HEIGHT[FN_PATH_MODEL]
    bolt.joint_velocities(d)[:, lr.dof_id_lookup["pelvis_tx"]] = .12
    d.m_act.fill_(.12)
    d.world_reset.fill_(True)
    bolt.reset(m, d)
    reference = dbolt.Simulator(m, d.nworld)
    bolt.set_fused(m, d, True)
    monkeypatch.setattr(AdaptiveEuler, "capacity", 2)
    sim = dbolt.Simulator(m, d.nworld)
    initial = sim.state(d)
    initial.q.requires_grad_()
    excitation = torch.full_like(initial.activation, .28, requires_grad=True)
    history = IntegratorState.snapshot(d)
    history.step_size.copy_(initial.q.new_tensor([.01, 1.e-5, 4.e-5]))
    with torch.inference_mode():
        warmup, _ = sim.adaptive_step(initial, excitation, .0003, integrator_state=history)
    out, schedule = sim.adaptive_step(initial, excitation, .0003, integrator_state=history)
    torch.testing.assert_close(out.v, warmup.v)
    assert len(schedule.steps) > 2
    assert (schedule.steps > 0).any(dim=1).all()
    assert (schedule.steps == 0).any()
    assert (schedule.attempts > (schedule.steps > 0).sum(0)).any()
    torch.testing.assert_close(schedule.steps.sum(0), history.step_size.new_full((3,), .0003))
    torch.testing.assert_close(schedule.integrator_state.time, history.time + .0003)

    # Overwrite the runner before pulling back. Autograd owns the recorded chunks.
    replay = sim.replay(initial, excitation, schedule)
    expected = reference.replay(initial, excitation, schedule)

    def gradients(state):
        return torch.autograd.grad(state.v.square().mean() + state.fiber.mean(), (initial.q, excitation))

    ref_grads = gradients(expected)
    for actual in (out, replay):
        for x, y in zip(actual, expected):
            torch.testing.assert_close(x, y, atol=2.e-4, rtol=.001)
        for x, y in zip(gradients(actual), ref_grads):
            torch.testing.assert_close(x, y, atol=2.e-4 * y.abs().max().item(), rtol=.001)

    with pytest.raises(RuntimeError, match="Adaptive integration failed"):
        sim.adaptive_step(initial, excitation, .0003, integrator_state=history._replace(step_size=-history.step_size))
    with torch.no_grad():
        recovered, again = sim.adaptive_step(initial, excitation, .0003, integrator_state=history)
        torch.testing.assert_close(recovered.v, out.v)
        torch.testing.assert_close(again.steps, schedule.steps)
    sim.model.opt.accuracy *= .5
    with pytest.raises(ValueError, match="options changed"):
        sim.adaptive_step(initial, excitation, .0003)


@pytest.mark.parametrize("method", [bolt.IntegratorType.EULER_FIXED, bolt.IntegratorType.EULER_ADAPTIVE,
                                    bolt.IntegratorType.RK_MERSON_ADAPTIVE])
def test_motor_rollout(method):
    lr = bolt.load_model(model_path(FN_PATH_MODEL), 2, method, False, FN_PATH_FILE)
    m, d = lr.model, lr.data
    m.opt.implicit_friction_damping = True
    bolt.joint_positions(d)[:, lr.qpos_id_lookup["pelvis_ty"]] = STANDING_PELVIS_HEIGHT[FN_PATH_MODEL]
    bolt.joint_velocities(d)[:, lr.dof_id_lookup["pelvis_tx"]] = .15
    d.m_act.fill_(.12)
    d.m_excitations.fill_(.25)
    d.world_reset.fill_(True)
    bolt.reset(m, d)
    sim = dbolt.Simulator(m, d.nworld)
    initial = sim.state(d)
    assert initial.motor.shape == (2, 2)
    command = initial.motor.new_tensor([[.7, .3], [.35, .55]], requires_grad=True)
    d.a_excitations.assign(wp.from_torch(command.detach()))
    muscle = wp.to_torch(d.m_excitations).clone()
    control = torch.cat((muscle, command), 1)
    fixed = method == bolt.IntegratorType.EULER_FIXED
    if fixed:
        out = sim.step(sim.step(initial, control, DT), control, DT)
    else:
        out, schedule = sim.adaptive_step(initial, control, 2 * DT)
    bolt.rollout(m, d, DT if fixed else 2 * DT, 2 if fixed else 1)
    bolt.check_integration(d)
    assert wp.to_torch(d.body_C_contact).abs().max() > 0
    for got, expected in zip(out, sim.state(d)):
        torch.testing.assert_close(got, expected, rtol=.002, atol=.0001)
    torch.testing.assert_close(sim.motor_torques(out.motor), wp.to_torch(d.ufrc_actuator), rtol=.0002, atol=.0001)

    def loss(state):
        return state.v[:, sim._motor_dof].sum(1)

    grad, = torch.autograd.grad(loss(out).sum(), command)
    assert grad.abs().min() > 0
    with torch.no_grad():
        def evaluate(delta):
            action = torch.cat((muscle, command + delta), 1)
            if fixed:
                return loss(sim.step(sim.step(initial, action, DT), action, DT))
            return loss(sim.replay(initial, action, schedule))
        fd = (evaluate(.02) - evaluate(-.02)) / .04
        torch.testing.assert_close(grad.sum(1), fd, rtol=.02, atol=.0002)


def test_motor_time_constants_and_shared_dof():
    lr = bolt.load_model(model_path(FN_PATH_MODEL), 1, bolt.IntegratorType.EULER_FIXED, False, FN_PATH_FILE)
    m, d = lr.model, lr.data
    metadata = m.actuator_metadata.numpy().copy()
    dof = int(metadata["coordinate"][0])
    metadata["coordinate"][:] = dof
    metadata["activation_time_constant"][:] = [0., .01]
    metadata["optimal_force"][:] = [-10., 20.]
    m.actuator_metadata.assign(metadata)
    sim = dbolt.Simulator(m, 1, contacts=False)
    state = sim.state(d)
    motor = state.motor.new_tensor([[.4, .6]], requires_grad=True)
    state = state._replace(motor=motor)
    command = motor.new_tensor([[.7, .2]], requires_grad=True)
    action = torch.cat((state.activation, command), dim=1)
    out = sim.step(state, action, .001)
    torch.testing.assert_close(out.motor, motor.new_tensor([[.7, .56]]))
    torque = sim.motor_torques(out.motor)
    torch.testing.assert_close(torque[:, dof], motor.new_tensor([-1.6]))
    dm, du = torch.autograd.grad(torque.sum(), (motor, command))
    torch.testing.assert_close(dm, motor.new_tensor([[0., 36.]]))
    torch.testing.assert_close(du, motor.new_tensor([[-20., 4.]]))
    neutral = sim.step(state, state.activation, .001)
    torch.testing.assert_close(neutral.motor, motor.new_tensor([[.5, .59]]))
