"""Fixed-step mixed muscle and contact rollouts with differentiable inputs."""
from pathlib import Path

import pytest
import torch
import warp as wp
from models import (
    FN_PATH_FILE,
    FN_PATH_MODEL,
    STANDING_PELVIS_HEIGHT,
    extra_bodies_model,
    joint_types_model,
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
@pytest.mark.parametrize("implicit", [False, True])
def test_stage_adjoint(implicit):
    """Compare every Torch input gradient with the full observed dynamics adjoint."""
    from bolt._src.pipeline.backward import backward

    lr = bolt.load_model(model_path(FN_PATH_MODEL), 5, bolt.IntegratorType.EULER_ADAPTIVE, False, FN_PATH_FILE)
    m, d = lr.model, lr.data
    m.opt.implicit_friction_damping = implicit
    bolt.set_fused(m, d, True)
    system = dbolt.RigidBodyDynamics(m, d.nworld)
    q = bolt.joint_positions(d).clone()
    gen = torch.Generator(device=q.device).manual_seed(427)

    def random(*shape):
        return torch.randn(*shape, device=q.device, generator=gen)

    v = random(d.nworld, m.nv)
    tau = random(*v.shape)
    force = random(d.nworld, m.nbody, 6)
    inputs = [q, v, tau, force]
    kwargs = {}
    if implicit:
        damping = torch.diag_embed(random(*force.shape).square())
        inputs.append(damping)
        kwargs = {"contact_damping": damping, "dt": DT}
    for x in inputs:
        x.requires_grad_()
    acc = system.acceleration(q, v, tau, body_force=force, **kwargs)
    seed = random(*v.shape)
    with system._context():
        adj = backward(system.model, system.data, system.adj, seed=wp.from_torch(seed))
        bars = [adj.qpos, adj.qvel, adj.ufrc_total, adj.body_F]
        if implicit:
            bars.append(adj.body_C_contact)
        expected = [wp.to_torch(x).clone() for x in bars]
        for x in bars:
            wp.to_torch(x).fill_(float("nan"))
    for grad, ref in zip(torch.autograd.grad(acc, inputs, seed), expected):
        torch.testing.assert_close(grad, ref, rtol=2.e-5, atol=2.e-5)


@pytest.mark.skipif(not wp.is_cuda_available(), reason="CUDA required for fused parity")
@pytest.mark.parametrize("adaptive,implicit,contacts", [
    (False, False, True), (True, False, True), (True, True, True), (True, False, False),
])
def test_fused_mixed_feedback(adaptive, implicit, contacts):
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
        sim = dbolt.Simulator(m, d.nworld, contacts=contacts)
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


def _native_merson_steps(m, d, dt):
    """Run the native attempt loop eagerly to record the accepted steps for replay."""
    from bolt._src.integrate import adaptive_common, rk_adaptive
    from bolt._src.pipeline import forward
    from bolt._src.pipeline.step import increment_next_time

    forward.fwd(m, d)
    increment_next_time(m, d, dt)
    adaptive_common.begin_step(d, continuing=False)
    rows = []
    while d.nintegrating.numpy()[0]:
        rk_adaptive.attempt_adaptive_step(m, d)
        # Finished worlds have zero actual_step_size on subsequent attempts.
        h = torch.where(wp.to_torch(d.step_accepted), wp.to_torch(d.actual_step_size), 0.)
        if h.any():
            rows.append(h)
    bolt.check_integration(d)
    return torch.stack(rows)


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
    if method == bolt.IntegratorType.RK_MERSON_ADAPTIVE:
        steps = _native_merson_steps(m, d, .0002)
        torch.testing.assert_close(schedule.attempts, wp.to_torch(d.steps_attempted))
        torch.testing.assert_close(schedule.steps, steps, atol=1.e-8, rtol=.001)
        # Sliding depends on anchor displacement / last step duration. A few
        # nanoseconds of schedule drift matter on the ~2 us final step here.
        # Check all other outputs independently, then compare the full contact
        # state (including sliding) at identical accepted step sizes.
        with torch.no_grad():
            matched = sim.replay(state, control, schedule._replace(steps=steps))
        torch.testing.assert_close(matched.contact, sim.state(d).contact, atol=.0001, rtol=.001)
        actual, expected = result, sim.state(d)
        torch.testing.assert_close(actual.contact[..., 1:], expected.contact[..., 1:], atol=.0001, rtol=.001)
        actual, expected = actual[:-1], expected[:-1]
    else:
        bolt.rollout(m, d, .0002, 1)
        bolt.check_integration(d)
        actual, expected = result, sim.state(d)
    for x, y in zip(actual, expected):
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
    initial.contact.requires_grad_()

    def redundant_kinematics(*args):
        pytest.fail("adaptive contact must reuse the skeleton stage")

    def redundant_solve(*args):
        pytest.fail("reverse replay must reuse each half step's observed dynamics")

    monkeypatch.setattr(sim.contacts.kinematics, "_evaluate", redundant_kinematics)
    monkeypatch.setattr(sim.skeleton, "_evaluate", redundant_solve)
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
        loss = state.v.square().mean() + state.fiber.mean() + state.contact.square().mean()
        return torch.autograd.grad(loss, (initial.q, initial.contact, excitation))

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


@pytest.mark.skipif(not wp.is_cuda_available(), reason="CUDA required for fused parity")
@pytest.mark.parametrize("rigid,width", [(False, 1), (True, 1), (False, 2), (False, 4), (True, 4)])
def test_fused_muscle_stage(monkeypatch, rigid, width):
    """Exercise the moment-arm Hessian, rate and direct path seeds independently of the solver."""
    from bolt._src.cuda import muscle_adjoint

    # Exercise all tile sizes on small, independently perturbed batches.
    monkeypatch.setattr(muscle_adjoint, "_tile_width", lambda *_: width)
    lr = bolt.load_model(model_path(FN_PATH_MODEL), 7 * width, bolt.IntegratorType.EULER_ADAPTIVE, False, FN_PATH_FILE)
    m, d = lr.model, lr.data
    bolt.set_fused(m, d, False)
    d.m_act.fill_(.12)
    d.world_reset.fill_(True)
    bolt.reset(m, d)
    state = dbolt.Simulator(m, d.nworld, contacts=False).state(d)
    generator = torch.Generator(device=state.q.device).manual_seed(318)

    def random(x):
        return torch.randn(x.shape[::-1], device=x.device, generator=generator).T

    q = state.q + .005 * random(state.q)
    q[0] = state.q[0]  # includes zero coordinates
    inputs = [q, random(state.v), state.activation + .01 * random(state.activation)]
    if not rigid:
        inputs.append(state.fiber)
    for x in inputs:
        x.requires_grad_()

    cls = dbolt.RigidTendonDynamics if rigid else dbolt.Simulator
    reference = cls(m, d.nworld)._muscle_stage(*inputs)
    bolt.set_fused(m, d, True)
    actual = cls(m, d.nworld)._muscle_stage(*inputs)
    if rigid:
        reference, actual = reference[:1], actual[:1]
    seeds = tuple(random(x) for x in reference)
    expected = (*reference, *torch.autograd.grad(reference, inputs, seeds))
    observed = (*actual, *torch.autograd.grad(actual, inputs, seeds))
    for got, ref in zip(observed, expected):
        torch.testing.assert_close(got, ref, atol=1e-4 * ref.abs().max().item(), rtol=1e-4)


@pytest.mark.skipif(not wp.is_cuda_available(), reason="CUDA required for packed Euler")
@pytest.mark.parametrize("implicit,activation", [(True, bolt.ActivationType.DGF), (False, bolt.ActivationType.MILLARD)])
def test_packed_euler_update(tmp_path, implicit, activation):
    """Compare every state component and independent force seed, including stiff drift."""
    from bolt._src.cuda.diff_integrator import _pack
    from bolt._src.cuda.euler_adjoint import EulerStep, prepare
    from bolt._src.integrate.diff_adaptive import _euler, _Stage
    from bolt._src.muscle.diff_fiber import FiberCoefficients

    path = (stateful_contact_model(str(tmp_path)) if implicit else
            extra_bodies_model(str(tmp_path), joint_types_model(str(tmp_path))))
    sim, data, _ = _setup(path, STANDING_PELVIS_HEIGHT[FN_PATH_MODEL], True)
    sim.model.opt.linearly_implicit_fibers = implicit
    sim.model.opt.activation_type = activation
    initial = sim.state(data)
    generator = torch.Generator(device=initial.q.device).manual_seed(318)

    def random(x):
        return torch.randn(x.shape, device=x.device, generator=generator)

    h = initial.q.new_tensor([0., .0001, .002])
    initial.v.add_(random(initial.v))
    if not implicit:
        # Include off-axis quaternion and ellipsoid terms in the pullback.
        assert sim.skeleton._rotations
        initial.q.add_(.01 * random(initial.q))
    _, rate, length, speed = sim._muscle_stage(*initial[:4])
    x = _pack(initial)
    u = torch.rand((len(x), sim.control_width), device=x.device, generator=generator)
    update = random(initial.contact)
    if update.numel():
        update[..., 0] = .4 * h[:, None] * sim.contacts._settle
    inputs = [x, u, random(initial.v), rate, length.contiguous(), speed, update]
    for t in inputs:
        t.requires_grad_()
    x, u, acc, rate, length, speed, update = inputs
    parts = x.split([t.flatten(1).shape[1] for t in initial], dim=1)
    state = sim._realize_motors(dbolt.State(*parts[:-1], parts[-1].reshape_as(initial.contact)), u)
    with sim.skeleton._context():
        adot = sim._activation_rate(state.activation, u[:, :sim.primary_width])
        coeff = None
        if implicit:
            coeff = FiberCoefficients.apply(sim.model.muscle_metadata, length, speed, state.activation, adot,
                                           state.fiber, rate)
            assert (-h[:, None] * coeff[0] > .5).any()
        forces = _Stage(None, None, None, adot, rate, sim._motor_rate(state.motor, u), update, coeff)
        ref = _pack(_euler(sim, state, forces, h[:, None], h[:, None], acc)[0])
        out = EulerStep.apply(prepare(sim), x, u, h, acc, rate, length, speed, update)
        seed = random(ref)
        expected = torch.autograd.grad(ref, inputs, seed, allow_unused=True)
        actual = torch.autograd.grad(out, inputs, seed, allow_unused=True)
    torch.testing.assert_close(out, ref, atol=2.e-6, rtol=2.e-5)
    for got, want in zip(actual, expected):
        torch.testing.assert_close(got, want, atol=2.e-5, rtol=2.e-4)


@pytest.mark.skipif(not wp.is_cuda_available(), reason="CUDA required for packed stage inputs and loads")
@pytest.mark.parametrize("muscles", [True, False])
def test_packed_stage_loads(tmp_path, muscles):
    """Check both sides of N(q), passive loads and the packed state pullback."""
    from bolt._src.cuda.diff_integrator import _pack
    from bolt._src.cuda.euler_adjoint import StageInputs, StageLoads, prepare

    path = (extra_bodies_model(str(tmp_path), joint_types_model(str(tmp_path))) if muscles else
            stateful_contact_model(str(tmp_path)))
    sim, data, _ = _setup(path, STANDING_PELVIS_HEIGHT[FN_PATH_MODEL], True)
    state = sim.state(data)
    if not muscles:
        # Retain the same joints, motors and contacts but supply net torques.
        sim.model.nmuscle = 0
        sim.primary_width = sim.model.nv
        sim.control_width = sim.primary_width + sim.model.nactuator
        state = state._replace(activation=state.activation[:, :0], fiber=state.fiber[:, :0])
    # Both motors drive the same coordinate. The first is instantaneous.
    sim._motor_dof[1] = sim._motor_dof[0]
    sim._motor_time[:] = state.q.new_tensor([0., .01])
    sim._instant = sim._motor_time == 0
    sim._stiffness[sim._motor_dof[0]] = 7.
    generator = torch.Generator(device=state.q.device).manual_seed(21)

    def random(shape):
        return torch.randn(shape, device=state.q.device, generator=generator)

    x = _pack(state)
    x = (x + .1 * random(x.shape)).requires_grad_()
    u = random((len(x), sim.control_width)).requires_grad_()
    force = random(state.q.shape).requires_grad_() if muscles else None
    limits = random(state.v.shape).requires_grad_()
    inputs = (x, u, limits, force) if muscles else (x, u, limits)
    with sim.skeleton._context():
        kernels = prepare(sim)
        for initial in (True, False):
            fields = x.split([t.flatten(1).shape[1] for t in state], dim=1)
            ref = dbolt.State(*fields[:-1], fields[-1].reshape_as(state.contact))
            q, v, a, s, motor, contact = ref
            qdot = sim.skeleton._map_speed(q, v) if muscles else q[:, :0]
            active = sim.skeleton._map_speed(q, force, transpose=True) if muscles else u[:, :sim.primary_width]
            realized = sim._realize_motors(ref, u).motor if initial else motor
            spring = sim._stiffness * (sim._rest - q.index_select(1, sim._spring_idx))
            tau = active + sim.motor_torques(realized) + (spring - sim._damping * v + limits)
            expected = (q, v, qdot, a, s, motor, contact, tau)
            unpacked = StageInputs.apply(kernels, x)
            actual = StageLoads.apply(kernels, initial, *unpacked[:2], force, unpacked[5], limits, u)
            outputs = (*unpacked, actual)
            seeds = [random(t.shape) for t in expected]
            want = torch.autograd.grad(expected, inputs, seeds, materialize_grads=True)
            got = torch.autograd.grad(outputs, inputs, seeds)
            for value, target in zip((*outputs, *got), (*expected, *want)):
                torch.testing.assert_close(value, target, atol=2e-5, rtol=2e-5)
