"""Experimental reverse-mode rigid-body and muscle dynamics for PyTorch."""

import math
from dataclasses import replace
from typing import NamedTuple

import torch
import warp as wp
from torch.autograd.function import once_differentiable
from torch.utils.checkpoint import checkpoint

from ._src.dynamics.adjoint import backward_dynamics
from ._src.dynamics.diff_limits import limit_torques
from ._src.integrate import diff_adaptive
from ._src.kinematics.adjoint import backward_kinematics
from ._src.pipeline import forward
from ._src.torch_util import torch_scope
from .consts import BOLT_SIG_REAL
from .loader.allocate_adjoint import allocate_adjoint
from .loader.allocate_data import allocate_data
from .types import ActivationType, IntegratorType, MobilizerType, MuscleMetadata


class _Acceleration(torch.autograd.Function):
    @staticmethod
    def forward(ctx, system, q, v, tau, body_force, contact_damping, dt):
        ctx.system = system
        ctx.save_for_backward(q, v, tau, body_force, contact_damping, dt)
        with system._context():
            system._evaluate(q, v, tau, body_force, contact_damping, dt)
            return wp.to_torch(system.data.qacc).clone()

    @staticmethod
    @once_differentiable
    def backward(ctx, seed):
        system = ctx.system
        with system._context():
            # The next call may have overwritten every scratch array. Replay only this stage.
            system._evaluate(*ctx.saved_tensors)
            adj = system._backward_dynamics(seed)
            backward_kinematics(system.model, system.data, adj, adj.scratch.kinematics)
            bars = (adj.qpos, adj.qvel, adj.ufrc_total, adj.body_F, adj.body_C_contact)
            return (None, *(wp.to_torch(x).clone() if needed else None
                            for x, needed in zip(bars, ctx.needs_input_grad[1:])), None)


class _Rollout:
    """Shared polynomial paths, activation and passive joint forces."""

    def __init__(self, model, nworld, *, rigid):
        self.shape = (nworld, model.nmuscle)
        if model.nmuscle:
            self._init_muscles(model, nworld, rigid)
        else:
            self.model = model
            self.skeleton = RigidBodyDynamics(model, nworld)

        # Bolt's linear springs omit free and ball joints. Map each other speed to its coordinate.
        indices = [0] * model.nv
        stiffness = wp.to_torch(model.dof_stiffness).clone()
        for kind, q, v, n in zip(model.mob_type.numpy(), model.mob_qposadr.numpy(),
                                 model.mob_dofadr.numpy(), model.mob_dofnum.numpy()):
            if kind in (MobilizerType.FREE, MobilizerType.BALL):
                stiffness[v:v + n] = 0
            elif n:
                indices[v:v + n] = range(q, q + n)
        self._spring_idx = torch.tensor(indices, device=self.skeleton.torch_device, dtype=torch.long)
        self._stiffness = stiffness
        self._rest = wp.to_torch(model.qpos_spring_rest).index_select(0, self._spring_idx)
        self._damping = wp.to_torch(model.dof_damping)

    def _init_muscles(self, model, nworld, rigid):
        from ._src.muscle.diff_contraction import CompliantTendonForce, RigidTendonForce
        from ._src.muscle.diff_paths import PolynomialPaths, check_polynomial_paths

        if model.opt.activation_type not in (ActivationType.DGF, ActivationType.MILLARD):
            raise NotImplementedError("Expected DGF or Millard activation")
        if model.opt.fused:
            check_polynomial_paths(model)
        else:
            self.paths = PolynomialPaths(model)
        device = model.mob_type.device
        # Snapshot the realized parameters, without changing the user's tendon configuration.
        metadata = model.muscle_metadata.numpy().copy()
        if rigid:
            metadata["ignore_tendon_compliance"] = True
        muscles = []
        for row in metadata:
            muscle = MuscleMetadata()
            for name in metadata.dtype.names:
                setattr(muscle, name, row[name].item())
            muscles.append(muscle)
        self.model = replace(model, opt=replace(model.opt), muscle_data=muscles,
                             muscle_metadata=wp.array(muscles, dtype=MuscleMetadata, device=device))
        self.force = RigidTendonForce(self.model) if rigid else CompliantTendonForce(self.model)
        self.skeleton = RigidBodyDynamics(self.model, nworld)

        self._muscle_kernels = None
        if self.model.opt.fused:
            from ._src.cuda import muscle_adjoint
            self._muscle_kernels = muscle_adjoint.prepare(self.model, self.skeleton.data)

        def parameter(name):
            return torch.as_tensor(metadata[name].copy(), device=self.skeleton.torch_device)

        if not rigid:
            self._elastic = ~parameter("ignore_tendon_compliance")
            self._min_fiber = parameter("min_norm_fiber_length")
            self._max_fiber = parameter("max_norm_fiber_length")
        self._act = parameter("activation_time_const")
        self._deact = parameter("deactivation_time_const")
        self._smooth = parameter("activation_dynamics_smoothing")
        self._min = parameter("min_activation")
        self._max = parameter("max_activation")

    def _check(self, x, name, shape):
        if x.shape != shape or x.dtype != torch.float32 or x.device != self.skeleton.torch_device:
            raise ValueError(f"{name} must be float32 {shape} on {self.skeleton.torch_device}")

    def activation_step(self, activation, excitation, dt):
        """Explicit activation update. Pass valid starting activations and excitations in [0, 1]."""
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be finite and positive")
        rate = self._activation_rate(activation, excitation)
        return torch.clamp(activation + dt * rate, self._min, self._max)

    def _activation_rate(self, activation, excitation):
        self._check(activation, "activation", self.shape)
        self._check(excitation, "excitation", self.shape)
        factor = .5 + 1.5 * activation
        delta = excitation - activation
        if self.model.opt.activation_type == ActivationType.DGF:
            f = .5 * torch.tanh(self._smooth * delta)
            rate = ((f + .5) / (self._act * factor) + (.5 - f) * factor / self._deact) * delta
        else:
            rate = delta / torch.where(delta > 0, self._act * factor, self._deact / factor)
        return rate

    def _muscle_stage(self, q, v, activation, fiber=None):
        self._check(q, "q", (self.shape[0], self.model.nq))
        self._check(v, "v", (self.shape[0], self.model.nv))
        self._check(activation, "activation", self.shape)
        qdot = self.skeleton._map_speed(q, v)
        if self._muscle_kernels is not None:
            from ._src.cuda.muscle_adjoint import MuscleStage
            qforce, rate, length, speed = MuscleStage.apply(
                self._muscle_kernels, self.model.muscle_metadata, q, qdot, activation, fiber)
        else:
            length, speed, arms = self.paths.compact(q, qdot)
            if fiber is None:
                force, rate = self.force(length, speed, activation), None
            else:
                force, rate = self.force(length, speed, activation, fiber)
            qforce = self.paths.generalized_force(arms, force)
        return self.skeleton._map_speed(q, qforce, transpose=True), rate, length, speed

    def limit_torques(self, q, v):
        """Generalized forces from coordinate and swing-twist limits, including stop damping."""
        self._check(q, "q", (self.shape[0], self.model.nq))
        self._check(v, "v", (self.shape[0], self.model.nv))
        return limit_torques(self.model, self.skeleton.data.integration_done, q, v)

    def _passive(self, q, v):
        spring = self._stiffness * (self._rest - q.index_select(1, self._spring_idx))
        tau = spring - self._damping * v
        if self.model.nlimitforce or self.model.nswingtwist:
            tau = tau + self.limit_torques(q, v)
        return tau


class RigidBodyDynamics:
    """
    Batched PyTorch acceleration and symplectic Euler for prescribed net torques.
    No muscle, contact, limit, spring or damper model is evaluated here.
    """

    def __init__(self, model, nworld):
        if model.ncoupler:
            raise NotImplementedError("Torch stepping does not yet differentiate coupler projection")
        if model.opt.implicit_damping:
            raise NotImplementedError("Torch stepping requires explicit joint damping")
        self.model = replace(model, opt=replace(model.opt, explicit_gravity=False))
        self.device = model.mob_type.device
        self.torch_device = torch.device(wp.device_to_torch(self.device))
        with self._context():
            self.data = allocate_data(self.model, nworld, IntegratorType.EULER_FIXED)
            self.adj = allocate_adjoint(self.model, self.data)
        # Only non-additive joints split the vectorized Euler update into segments.
        special = (MobilizerType.BALL, MobilizerType.FREE, MobilizerType.ELLIPSOID)
        self._rotations = sorted((int(q), int(v), kind) for q, v, kind in zip(
            model.mob_qposadr.numpy(), model.mob_dofadr.numpy(), model.mob_type.numpy()) if kind in special)

    def _context(self):
        return torch_scope(self.torch_device)

    def _set_motion(self, q, v):
        wp.copy(self.data.qpos, wp.from_torch(q.detach().contiguous()))
        wp.copy(self.data.qvel, wp.from_torch(v.detach().contiguous()))

    def _set_loads(self, tau, body_force, contact_damping, dt):
        m, d = self.model, self.data
        wp.copy(d.ufrc_total, wp.from_torch(tau.detach().contiguous()))
        if body_force is None:
            d.body_F.zero_()
        else:
            wp.copy(d.body_F, wp.from_torch(body_force.detach().contiguous(), dtype=wp.spatial_vector))
        if m.opt.implicit_friction_damping:
            if contact_damping is None:
                d.body_C_contact.zero_()
                d.actual_step_size.zero_()
            else:
                wp.copy(d.body_C_contact, wp.from_torch(contact_damping.detach().contiguous(), dtype=wp.spatial_matrix))
                wp.copy(d.actual_step_size, wp.from_torch(dt))

    def _evaluate(self, q, v, tau, body_force, contact_damping, dt):
        self._set_motion(q, v)
        self._set_loads(tau, body_force, contact_damping, dt)
        forward.skeleton_dynamics(self.model, self.data)

    def _backward_dynamics(self, seed):
        """Pull back the observed solve before adding any contact motion seeds."""
        seed = wp.from_torch(seed.contiguous())
        if self.model.opt.fused:
            from ._src.cuda import pipeline
            pipeline.get(self.model, self.data).stage_adjoint(self.model, self.data, seed, self.adj)
        else:
            backward_dynamics(self.model, self.data, seed, self.adj)
        return self.adj

    def acceleration(self, q, v, tau, *, body_force=None, contact_damping=None, dt=None):
        """Return qacc. Optional ground-frame wrenches at body origins are ordered (moment, force)."""
        for name, x, width in (("q", q, self.model.nq), ("v", v, self.model.nv), ("tau", tau, self.model.nv)):
            if x.shape != (self.data.nworld, width) or x.dtype != torch.float32 or x.device != self.torch_device:
                raise ValueError(f"{name} must be float32 [{self.data.nworld}, {width}] on {self.torch_device}")
        shape = (self.data.nworld, self.model.nbody, 6)
        if body_force is not None and (body_force.shape != shape or body_force.dtype != torch.float32
                                       or body_force.device != self.torch_device):
            raise ValueError(f"body_force must be float32 {shape} on {self.torch_device}")
        h = None
        if contact_damping is not None:
            if not self.model.opt.implicit_friction_damping:
                raise ValueError("contact_damping requires implicit_friction_damping")
            if (contact_damping.shape != (*shape, 6) or contact_damping.dtype != q.dtype
                    or contact_damping.device != q.device):
                raise ValueError("Expected contact_damping shaped (nworld, nbody, 6, 6) matching q dtype and device")
            if isinstance(dt, torch.Tensor):
                if dt.shape != (self.data.nworld, 1) or dt.dtype != q.dtype or dt.device != q.device:
                    raise ValueError("Expected per-world step sizes shaped (nworld, 1) matching q dtype and device")
                if dt.requires_grad:
                    raise ValueError("Implicit contact damping requires constant step sizes")
                h = dt.flatten().contiguous()
            elif dt is not None and math.isfinite(dt) and dt > 0:
                h = q.new_full((self.data.nworld,), dt)
            else:
                raise ValueError("contact_damping requires a positive dt")
        return _Acceleration.apply(self, q, v, tau, body_force, contact_damping, h)

    def step(self, q, v, tau, dt, *, body_force=None, contact_damping=None):
        """One fixed symplectic Euler step, including quaternion normalization."""
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be finite and positive")
        v_next = v + dt * self.acceleration(q, v, tau, body_force=body_force, contact_damping=contact_damping, dt=dt)
        return self._map_speed(q, v_next, dt=dt), v_next

    def _map_speed(self, q, x, *, transpose=False, dt=None):
        """Apply N(q) to speeds or its transpose to forces. With dt, integrate positions."""
        if not self._rotations:
            return x if dt is None else q + dt * x

        parts = []
        iq = ix = 0
        for a, b, kind in self._rotations:
            start = a if transpose else b
            if a > iq:
                linear = x[:, ix:start]
                parts.append(linear if dt is None else q[:, iq:a] + dt * linear)
            vec = x[:, start:start + 3]
            if kind == MobilizerType.ELLIPSOID:
                ax, ay = q[:, a], q[:, a + 1]
                sx, cx = ax.sin(), ax.cos()
                u, v, w = vec.unbind(dim=1)
                if transpose:
                    t = (u * ay.sin() - w) / ay.cos()
                    rate = torch.stack((u, cx * v + sx * t, sx * v - cx * t), dim=1)
                else:
                    t = (sx * v - cx * w) / ay.cos()
                    rate = torch.stack((u + t * ay.sin(), cx * v + sx * w, -t), dim=1)
                parts.append(rate if dt is None else q[:, a:a + 3] + dt * rate)
                iq = a + 3
            else:
                # Match calc_unnormalized_quaternion_N (xyzw, angular speed in the parent frame).
                quat = q[:, a:a + 4]
                xyz = quat[:, :3]
                if transpose:
                    scalar = x[:, start + 3:start + 4]
                    parts.append(.5 * (quat[:, 3:] * vec + torch.linalg.cross(xyz, vec) - scalar * xyz))
                else:
                    rate = .5 * torch.cat((quat[:, 3:] * vec + torch.linalg.cross(vec, xyz),
                                           -(xyz * vec).sum(dim=1, keepdim=True)), dim=1)
                    parts.append(rate if dt is None else torch.nn.functional.normalize(quat + dt * rate, dim=1))
                iq = a + 4
            ix = iq if transpose else b + 3
        if iq < q.shape[1]:
            parts.append(x[:, ix:] if dt is None else q[:, iq:] + dt * x[:, ix:])
        return torch.cat(parts, dim=1)


class RigidTendonDynamics(_Rollout):
    """Differentiable fixed-step simulation with every tendon treated as rigid."""

    def __init__(self, model, nworld):
        if not model.nmuscle:
            raise ValueError("RigidTendonDynamics requires muscles. Use Simulator for generalized forces.")
        super().__init__(model, nworld, rigid=True)

    def muscle_torques(self, q, v, activation):
        """Return muscle contributions in generalized speed coordinates, excluding passive joint forces."""
        return self._muscle_stage(q, v, activation)[0]

    def step(self, q, v, activation, excitation, dt):
        """Return updated positions, speeds and activation for one symplectic Euler substep."""
        act_next = self.activation_step(activation, excitation, dt)
        # The forward Euler force uses current activation. Excitation reaches motion on the next step.
        tau = self.muscle_torques(q, v, activation)
        q_next, v_next = self.skeleton.step(q, v, tau + self._passive(q, v), dt)
        return q_next, v_next, act_next


class ContactDynamics:
    """Differentiable contacts with optional Hunt-Crossley friction damping."""

    def __init__(self, model, nworld):
        from ._src.contact.diff_forces import ContactForces
        from ._src.contact.diff_kinematics import ContactKinematics

        self.implicit = model.opt.implicit_friction_damping
        self.forces = ContactForces(model)
        self.kinematics = ContactKinematics(model, nworld)
        self._settle = None
        if model.nstlcontact:
            settle = model.stl_contact.numpy()["settle_velocity"].copy()
            self._settle = torch.as_tensor(settle, device=wp.device_to_torch(model.mob_type.device))

    def step(self, q, v, contact_state, dt, *, return_damping=False):
        """Return body wrenches and the next (sliding fraction, anchor x, anchor y) history."""
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be finite and positive")
        result = self._evaluate(q, v, contact_state, dt)
        return result if return_damping else result[:2]

    def _evaluate(self, q, v, contact_state, dt):
        force, update, damping = self._forces(q, v, contact_state)
        return force, self._next_state(contact_state, update, dt), damping

    def _forces(self, q, v, contact_state):
        poses, velocities = self.kinematics(q, v)
        if contact_state is not None and (contact_state.device != q.device or contact_state.dtype != q.dtype):
            raise ValueError("contact_state must have the same dtype and device as q")
        # Save only body motion and friction history across steps. The static candidate list
        # includes inactive pairs, so retaining every collision intermediate is expensive.
        if torch.is_grad_enabled() and any(
                x is not None and x.requires_grad for x in (poses, velocities, contact_state)):
            return checkpoint(self.forces.evaluate, poses, velocities, contact_state, self.implicit,
                              use_reentrant=False, preserve_rng_state=False)
        return self.forces.evaluate(poses, velocities, contact_state, self.implicit)

    def _next_state(self, contact_state, update, dt):
        if self._settle is None:
            return update
        # Match _next_stl_contact_state. The anchor is a discrete update, not an Euler rate.
        if isinstance(dt, torch.Tensor):
            x = (update[..., 0] / dt.clamp_min(BOLT_SIG_REAL) / self._settle).clamp(0, 1)
            sliding = torch.where(dt > BOLT_SIG_REAL, x * x * x * (10 + x * (6 * x - 15)), contact_state[..., 0])
        elif dt > BOLT_SIG_REAL:
            x = (update[..., 0] / dt / self._settle).clamp(0, 1)
            sliding = x * x * x * (10 + x * (6 * x - 15))
        else:
            sliding = contact_state[..., 0]
        return torch.cat((sliding.unsqueeze(-1), update[..., 1:]), dim=-1)


class State(NamedTuple):
    """Batched physical state and detached adaptive integration history."""

    q: torch.Tensor
    v: torch.Tensor
    activation: torch.Tensor
    fiber: torch.Tensor
    motor: torch.Tensor
    contact: torch.Tensor
    integrator_state: diff_adaptive.IntegratorState | None = None

    @property
    def tensors(self):
        """Physical tensors in the order used by the adjoints."""
        return self[:-1]


class Simulator(_Rollout):
    """
    Differentiable fixed and adaptive steps using muscle excitations or generalized forces.

    With muscles, preserve each tendon setting. Without muscles, supply applied
    generalized forces. Both paths include joint springs and damping.

    Start from a reset Bolt state. The reset equilibrium is outside the autograd graph.
    Contacts are enabled by default. Joint limits and coordinate motors are included.
    """

    def __init__(self, model, nworld, *, contacts=True):
        super().__init__(model, nworld, rigid=False)
        has_contacts = model.nstlcontact or model.nxn_geom_pair_filtered.size
        self.contacts = ContactDynamics(self.model, nworld) if contacts and has_contacts else None

        self.primary_width = model.nmuscle or model.nv
        self.control_width = self.primary_width + model.nactuator
        if model.nactuator:
            metadata = model.actuator_metadata.numpy()

            def field(name):
                return torch.as_tensor(metadata[name].copy(), device=self.skeleton.torch_device)

            self._motor_dof = field("coordinate").long()
            self._motor_force = field("optimal_force")
            self._motor_min = field("min_activation")
            self._motor_max = field("max_activation")
            tau = field("activation_time_constant")
            self._motor_time = tau
            self._instant = tau == 0
            self._motor_tau = torch.where(self._instant, 1., tau)

    def _check_state(self, state):
        if not isinstance(state, State):
            raise TypeError("Expected a differentiable State from sim.state(data)")
        n, m = self.shape[0], self.model
        self._check(state.q, "q", (n, m.nq))
        self._check(state.v, "v", (n, m.nv))
        self._check(state.activation, "activation", self.shape)
        self._check(state.fiber, "fiber", self.shape)
        self._check(state.motor, "motor", (n, m.nactuator))
        self._check(state.contact, "contact", (n, m.nstlcontact, 3))

    def _control(self, control):
        if self.model.nactuator and control.shape == (self.shape[0], self.primary_width):
            neutral = control.new_full((self.shape[0], self.model.nactuator), .5)
            control = torch.cat((control, neutral), 1)
        self._check(control, "control", (self.shape[0], self.control_width))
        return control

    def motor_torques(self, motor):
        """Map current motor activations to generalized forces, summing shared coordinates."""
        self._check(motor, "motor", (self.shape[0], self.model.nactuator))
        result = motor.new_zeros((self.shape[0], self.model.nv))
        if self.model.nactuator:
            result.index_add_(1, self._motor_dof, (motor - .5) * 2 * self._motor_force)
        return result

    def _realize_motors(self, state, control):
        if not self.model.nactuator:
            return state
        command = control[:, self.primary_width:]
        return state._replace(motor=torch.where(self._instant, command, state.motor))

    def _motor_rate(self, motor, control):
        if not self.model.nactuator:
            return motor
        return (control[:, self.primary_width:] - motor) / self._motor_tau

    def _clamp_motor(self, motor):
        return torch.clamp(motor, self._motor_min, self._motor_max) if self.model.nactuator else motor

    def state(self, data):
        """Copy a realized Bolt state into independent Torch tensors, including friction anchors."""
        if (data.nworld != self.shape[0] or data.m_state.shape != self.shape
                or data.qpos.shape[1] != self.model.nq or data.qvel.shape[1] != self.model.nv
                or data.a_act.shape[1] != self.model.nactuator
                or data.qpos.device != self.skeleton.device
                or data.stl_contact_state.shape[1] != self.model.nstlcontact):
            raise ValueError("Data must match the model and number of worlds")
        with self.skeleton._context():
            def snapshot(array):
                if not array.size:
                    shape = (*array.shape, 3) if array.dtype == wp.vec3 else array.shape
                    return torch.empty(shape, device=self.skeleton.torch_device, dtype=torch.float32)
                return wp.to_torch(array).detach().clone()

            fields = (data.qpos, data.qvel, data.m_act, data.m_state, data.a_act, data.stl_contact_state)
            history = None
            if self.model.opt.integrator in diff_adaptive.ADAPTIVE_METHODS:
                history = diff_adaptive.IntegratorState.snapshot(data)
            return State(*(snapshot(x) for x in fields), integrator_state=history)

    def muscle_dynamics(self, state):
        """Return muscle generalized force and normalized fiber length rate."""
        if not self.model.nmuscle:
            raise ValueError("model has no muscles")
        q, v, a, fiber, _, _ = state.tensors
        self._check(fiber, "fiber", self.shape)
        return self._muscle_stage(q, v, a, fiber)[:2]

    def step(self, state, excitation, dt):
        """
        Advance using the model's integrator and return the new State.
        Adaptive steps carry the clock and step-size history in the returned state.
        """
        self._check_state(state)
        control = self._control(excitation)
        method = self.model.opt.integrator
        if method in diff_adaptive.ADAPTIVE_METHODS:
            with self.skeleton._context():
                return diff_adaptive.integrate(self, state, control, dt)
        if method != IntegratorType.EULER_FIXED:
            raise ValueError(f"Unsupported differentiable integrator: {method}")
        return self._step_fixed(state, control, dt)

    def _record_schedule(self, state, control, dt):
        """Run an adaptive interval and record its accepted steps for gradient checks."""
        self._check_state(state)
        if self.model.opt.integrator not in diff_adaptive.ADAPTIVE_METHODS:
            raise ValueError("Schedule recording requires an adaptive integrator")
        with self.skeleton._context():
            return diff_adaptive.integrate(self, state, self._control(control), dt, record_schedule=True)

    def _replay(self, state, control, schedule):
        """Evaluate physical outputs on fixed steps without advancing adaptive history."""
        self._check_state(state)
        with self.skeleton._context():
            return diff_adaptive.replay(self, state, self._control(control), schedule)

    def _step_fixed(self, state, control, dt):
        excitation = control[:, :self.primary_width]
        state = self._realize_motors(state, control)
        q, v, activation, fiber, motor, contact = state.tensors
        if self.model.nmuscle:
            next_a = self.activation_step(activation, excitation, dt)
            tau, rate = self.muscle_dynamics(state)
            next_fiber = torch.where(
                self._elastic, torch.clamp(fiber + dt * rate, self._min_fiber, self._max_fiber), 0.)
        else:
            self._check(excitation, "generalized forces", (self.shape[0], self.model.nv))
            tau, next_a, next_fiber = excitation, activation, fiber
        if self.model.nactuator:
            tau = tau + self.motor_torques(motor)
            motor = self._clamp_motor(motor + dt * self._motor_rate(motor, control))
        wrench = damping = None
        if self.contacts is not None:
            wrench, contact, damping = self.contacts.step(q, v, contact, dt, return_damping=True)
        q, v = self.skeleton.step(q, v, tau + self._passive(q, v), dt, body_force=wrench, contact_damping=damping)
        return State(q, v, next_a, next_fiber, motor, contact)
