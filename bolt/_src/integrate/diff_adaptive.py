"""Adaptive Torch rollouts with Bolt's detached Warp step-size estimator and accepted-step replay."""

import math
from typing import NamedTuple

import torch
import warp as wp
from torch.autograd.function import once_differentiable

from bolt.loader.allocate_data import allocate_data
from bolt.types import IntegratorType, MobilizerType

from ..muscle.diff_fiber import FiberCoefficients
from ..pipeline.step import check_integration, increment_next_time
from . import adaptive_common as adaptive

ADAPTIVE_METHODS = (IntegratorType.EULER_ADAPTIVE, IntegratorType.RK_MERSON_ADAPTIVE)


class IntegratorState(NamedTuple):
    """Detached per-world state of the adaptive step-size estimator."""

    time: torch.Tensor
    step_size: torch.Tensor
    prev_error: torch.Tensor
    step_accepted: torch.Tensor

    @classmethod
    def snapshot(cls, data):
        """Copy history before the next interval reuses the integration workspace."""
        return cls(*(wp.to_torch(getattr(data, name)).clone() for name in cls._fields))


class Schedule(NamedTuple):
    method: IntegratorType
    steps: torch.Tensor  # [accepted batches, worlds], zero means identity
    attempts: torch.Tensor
    integrator_state: IntegratorState


def _normalize(sim, q):
    parts = []
    start = 0
    for i, _, kind in sim.skeleton._rotations:
        if kind in (MobilizerType.FREE, MobilizerType.BALL):
            parts.extend((q[:, start:i], torch.nn.functional.normalize(q[:, i:i + 4], dim=1)))
            start = i + 4
    return torch.cat([*parts, q[:, start:]], dim=1) if parts else q


class _Stage(NamedTuple):
    """Step-size independent inputs to the acceleration solve and state update."""

    tau: torch.Tensor
    wrench: torch.Tensor | None
    damping: torch.Tensor | None
    adot: torch.Tensor
    rate: torch.Tensor
    motor_dot: torch.Tensor
    update: torch.Tensor | None
    coefficients: tuple | None

    def acceleration(self, sim, state, h):
        return sim.skeleton.acceleration(state.q, state.v, self.tau, body_force=self.wrench,
                                         contact_damping=self.damping, dt=h)


def _joint_loads(sim, state, control):
    """Generalized forces and muscle outputs, independent of contact kinematics."""
    q, v, a, fiber, motor, _ = state.tensors
    if sim.model.nmuscle:
        tau, rate, length, speed = sim._muscle_stage(q, v, a, fiber)
    else:
        tau = control[:, :sim.primary_width]
        rate = length = speed = None
    if sim.model.nactuator:
        tau = tau + sim.motor_torques(motor)
    return tau + sim._passive(q, v), rate, length, speed


def _forces(sim, state, control, *, euler):
    tau, rate, length, speed = _joint_loads(sim, state, control)
    wrench = damping = update = None
    if sim.contacts is not None:
        wrench, update, damping = sim.contacts._forces(state.q, state.v, state.contact)
    a, fiber = state.activation, state.fiber
    coefficients = None
    if sim.model.nmuscle:
        adot = sim._activation_rate(a, control[:, :sim.primary_width])
        opt = sim.model.opt
        if euler and (opt.linearly_implicit_fibers or opt.richardson_extrapolation):
            coefficients = FiberCoefficients.apply(sim.model.muscle_metadata, length, speed, a, adot, fiber, rate)
    else:
        adot, rate = a, fiber
    motor_dot = sim._motor_rate(state.motor, control)
    return _Stage(tau, wrench, damping, adot, rate, motor_dot, update, coefficients)


def _muscles(sim, a, fiber):
    if sim.model.nmuscle:
        a = torch.clamp(a, sim._min, sim._max)
        fiber = torch.where(sim._elastic, torch.clamp(fiber, sim._min_fiber, sim._max_fiber), 0.)
    return a, fiber


def _euler(sim, state, forces, h, gate, acc=None):
    if acc is None:
        acc = forces.acceleration(sim, state, h)
    contact = state.contact
    if forces.update is not None:
        contact = sim.contacts._next_state(contact, forces.update, h)
    rate, coeff = forces.rate, forces.coefficients
    if coeff is not None and sim.model.opt.linearly_implicit_fibers:
        jac, drift, _ = coeff
        stiff = -gate * jac > .5
        denom = torch.where(stiff, 1 - h * jac, 1.)
        rate = torch.where(stiff, (rate + h * drift) / denom, rate)
    a, fiber = _muscles(sim, state.activation + h * forces.adot, state.fiber + h * rate)
    motor = sim._clamp_motor(state.motor + h * forces.motor_dot)
    v = state.v + h * acc
    q = sim.skeleton._map_speed(state.q, v, dt=h)
    return type(state)(q, v, a, fiber, motor, contact), acc


def _step_doubling(sim, state, control, h, trial):
    extrap = sim.model.opt.richardson_extrapolation
    # Both estimates start at the same state. Only implicit friction
    # changes the acceleration solve when the step size is halved.
    start = _forces(sim, state, control, euler=True)
    full = acc = None
    if trial or extrap:
        full, acc = _euler(sim, state, start, h, h)
        if start.damping is not None:
            acc = None
    half_h = h * .5
    gate = h if extrap else half_h
    mid, _ = _euler(sim, state, start, half_h, gate, acc)
    midpoint = _forces(sim, mid, control, euler=True)
    half, _ = _euler(sim, mid, midpoint, half_h, gate)
    result = half
    if extrap:
        q, v, a, fiber = (2 * x - y for x, y in zip(half[:4], full[:4]))
        if sim.model.nmuscle:
            kink = start.coefficients[2].bool() | midpoint.coefficients[2].bool()
            fiber = torch.where(kink, half.fiber, fiber)
        a, fiber = _muscles(sim, a, fiber)
        result = type(state)(_normalize(sim, q), v, a, fiber, half.motor, half.contact)
    return result, half, full


def _merson(sim, state, control, h):
    def rates(y):
        forces = _forces(sim, y, control, euler=False)
        acc = forces.acceleration(sim, y, h)
        return sim.skeleton._map_speed(y.q, y.v), acc, forces.adot, forces.rate, forces.motor_dot

    def stage(divisor, *terms):
        derivatives = list(k0)
        for weight, k in terms:
            derivatives = [x + weight * y for x, y in zip(derivatives, k)]
        q, v, a, fiber, motor = (x + (h / divisor) * dx for x, dx in zip(state, derivatives))
        a, fiber = _muscles(sim, a, fiber)
        return type(state)(_normalize(sim, q), v, a, fiber, sim._clamp_motor(motor), state.contact)

    k0 = rates(state)
    k1 = rates(stage(3))
    k2 = rates(stage(6, (1, k1)))
    k3 = rates(stage(8, (3, k2)))
    estimate = stage(2, (-3, k2), (4, k3))
    k4 = rates(estimate)
    result = stage(6, (4, k3), (1, k4))
    if sim.contacts is not None and sim.model.nstlcontact:
        _, contact, _ = sim.contacts._evaluate(result.q, result.v, state.contact, h)
        result = result._replace(contact=contact)
    return result, result, estimate


def _advance(sim, method, state, control, h, *, trial=False):
    state = sim._realize_motors(state, control)
    if method == IntegratorType.EULER_ADAPTIVE:
        return _step_doubling(sim, state, control, h[:, None], trial)
    return _merson(sim, state, control, h[:, None])


def _select(mask, new, old):
    return type(old)(*(torch.where(mask.view(-1, *([1] * (x.ndim - 1))), x, y) for x, y in zip(new.tensors, old.tensors)))


class _Accepted(torch.autograd.Function):
    """Keep only accepted substep inputs. Rebuild one accepted stage graph at a time in reverse."""

    @staticmethod
    def forward(ctx, sim, method, h, result, control, *state):
        ctx.sim, ctx.method, ctx.state_type = sim, method, type(result)
        ctx.save_for_backward(h, control, *state)
        return result.tensors

    @staticmethod
    @once_differentiable
    def backward(ctx, *seeds):
        h, *inputs = ctx.saved_tensors
        with torch.enable_grad(), ctx.sim.skeleton._context():
            control, *values = [x.detach().requires_grad_() for x in inputs]
            state = ctx.state_type(*values)
            result = _advance(ctx.sim, ctx.method, state, control, h)[0]
            outputs = _select(h > 0, result, state)
            grads = torch.autograd.grad(outputs.tensors, (control, *values), seeds, allow_unused=True)
        return None, None, None, None, *grads


def _copy_state(dest, state):
    for buf, value in zip((dest.qpos, dest.qvel, dest.m_act, dest.m_state, dest.a_act), state):
        if buf.size:
            wp.copy(buf, wp.from_torch(value.detach().contiguous()))


def _workspace(sim, state, control):
    if not hasattr(sim, "_integrator_data"):
        sim._integrator_data = allocate_data(sim.model, sim.shape[0], IntegratorType.EULER_ADAPTIVE)
    if sim.model.opt.fused and not hasattr(sim, "_cuda_adaptive"):
        from ..cuda.diff_integrator import AdaptiveEuler
        # The same buffers must be writable during training after inference.
        with torch.inference_mode(False), torch.no_grad():
            sim._cuda_adaptive = AdaptiveEuler(sim, sim._integrator_data, state, control)
    return sim._integrator_data


def finish_interval(state, data, method, steps):
    """Capture the clock for the next interval, optionally exporting a replay schedule."""
    history = IntegratorState.snapshot(data)
    state = state._replace(integrator_state=history)
    if steps is None:
        return state
    return state, Schedule(method, steps, wp.to_torch(data.steps_attempted).clone(), history)


def integrate(sim, state, control, dt, record_schedule):
    """Run detached trials and differentiate only the accepted steps."""
    if not math.isfinite(dt) or dt <= 0:
        raise ValueError("dt must be finite and positive")
    m = sim.model
    method = m.opt.integrator
    integrator_state = state.integrator_state
    # Error scales use the realized motor state before the first trial.
    state = sim._realize_motors(state, control)
    d = _workspace(sim, state, control)
    if integrator_state is None:
        d.time.zero_()
        adaptive.reset_step_size_control(m, d)
    else:
        for name in IntegratorState._fields:
            src = getattr(integrator_state, name).detach()
            target = wp.to_torch(getattr(d, name))
            if src.shape != target.shape or src.dtype != target.dtype or src.device != target.device:
                raise ValueError(f"Invalid integrator_state field {name}")
            target.copy_(src)
    increment_next_time(m, d, dt)
    adaptive.begin_step(d, False)
    if m.opt.fused:
        return sim._cuda_adaptive.run(state, control, record_schedule=record_schedule)
    steps = [] if record_schedule else None
    euler = method == IntegratorType.EULER_ADAPTIVE
    while True:
        with torch.no_grad():
            adaptive.choose_target_time(m, d)
            _copy_state(d, state)
            adaptive.adjust_err_scales(m, d)
            wp.copy(d.integrator_scratch[0].time, d.time)
            h = wp.to_torch(d.actual_step_size)
            result, candidate, estimate = _advance(sim, method, state, control, h, trial=True)
            _copy_state(d, candidate)
            _copy_state(d.integrator_scratch[1], estimate)
            adaptive.compute_error(m, d, 1, scale=1. if euler else .2)
            adaptive.adjust_step_size(m, d, 2. if euler else 4.)
            accepted = wp.to_torch(d.step_accepted) & ~wp.to_torch(d.integration_done)
            accepted_h = torch.where(accepted, h, 0.)
            adaptive.check_done_integrating(m, d)
            result = _select(accepted, result, state)
        # One host synchronization per trial, independent of the number of worlds.
        any_accepted, remaining = torch.stack((accepted.any().int(), wp.to_torch(d.nintegrating)[0])).tolist()
        if any_accepted:
            if record_schedule:
                steps.append(accepted_h)
            state = type(state)(*_Accepted.apply(sim, method, accepted_h, result, control, *state.tensors))
        if not remaining:
            break
    check_integration(d)
    return finish_interval(state, d, method, torch.stack(steps) if record_schedule else None)


def replay(sim, state, control, schedule):
    if schedule.method not in ADAPTIVE_METHODS or schedule.method != sim.model.opt.integrator or schedule.steps.ndim != 2:
        raise ValueError("Schedule must match the integrator and batch size")
    sim._check(schedule.steps, "schedule steps", (len(schedule.steps), sim.shape[0]))
    if sim.model.opt.fused:
        _workspace(sim, state, control)
        state = sim._cuda_adaptive.run(state, control, schedule)
    else:
        for h in schedule.steps.detach():
            result = _advance(sim, schedule.method, state, control, h)[0]
            state = _select(h > 0, result, state)
    return state._replace(integrator_state=schedule.integrator_state)
