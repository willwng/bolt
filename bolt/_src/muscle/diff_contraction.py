"""De Groote–Fregly force and analytical first derivatives for Torch rollouts."""

import torch
import warp as wp
from torch.autograd.function import once_differentiable

from bolt.consts import BOLT_SIG_REAL, M_MAX_PENNATION_ANGLE
from bolt.types import ContractionType, Model, MuscleMetadata

from ..torch_util import torch_scope
from ..warp_util import launch
from . import force_curves, pennation
from .curves import dgf

wp.set_module_options({"enable_backward": False})


@wp.func
def _rigid(mm: MuscleMetadata, L: float, V: float, a: float) -> tuple[float, wp.vec3]:
    opt = mm.optimal_fiber_length
    slack = mm.tendon_slack_length
    lo, hi = mm.min_norm_fiber_length, mm.max_norm_fiber_length
    # Match contraction._contraction_dynamics_fused_kernel's length and buckling tests in float32.
    raw = pennation.calc_fiber_length(L, opt, mm.optimal_pennation_angle, slack, lo * opt)
    fiber = pennation.clamp_fiber_length(raw, opt, lo, hi)
    s = fiber / opt
    phi = pennation.calc_pennation_angle(mm.optimal_pennation_angle, opt, s, lo)
    c = wp.cos(phi)
    vmax = pennation.get_max_contraction_velocity_in_meters_per_second(mm.v_max, opt)
    buckled = L - fiber * c < slack - BOLT_SIG_REAL
    v = 0.0
    fv = 1.0
    if not buckled:
        v = pennation.calc_fiber_velocity(c, V, 0.0) / vmax
        fv = dgf.calc_force_velocity_multiplier(v)

    fal = dgf.calc_active_force_length_multiplier(s, mm.active_force_width_scale)
    fpe = dgf.calc_passive_force_multiplier(s, lo, mm.strain_at_one_norm_force)
    f0 = mm.max_isometric_force
    fm = f0 * a * fal * fv + (f0 * fpe + f0 * mm.fiber_damping * v)
    if fm <= 0.0 or pennation.is_fiber_state_clamped(s, v, lo):
        return 0.0, wp.vec3()
    force = (fm * c / f0) * f0

    # Differentiate fm(s, v, a) * c. At fixed path speed, v also changes with pennation.
    dF_dV = 0.0
    dF_dc = fm
    if not buckled:
        dfv = dgf.calc_force_velocity_multiplier_derivative(v)
        dF_dv = c * f0 * (a * fal * dfv + mm.fiber_damping)
        dF_dV = dF_dv * c / vmax
        dF_dc += dF_dv * V / vmax

    dF_dL = 0.0
    if raw > lo * opt and raw < hi * opt:
        dfal = dgf.calc_active_force_length_multiplier_derivative(s, mm.active_force_width_scale)
        dfpe = dgf.calc_passive_force_multiplier_derivative(fpe, lo, mm.strain_at_one_norm_force)
        dF_ds = c * f0 * (a * dfal * fv + dfpe)
        if phi < M_MAX_PENNATION_ANGLE and s > lo:
            dF_ds += dF_dc * wp.sin(phi) * wp.sin(phi) / (s * c)
        dF_dL = dF_ds * (L - slack) / (fiber * opt)
    return force, wp.vec3(dF_dL, dF_dV, c * f0 * fal * fv)


@wp.kernel
def _rigid_force(
        metadata: wp.array(dtype=MuscleMetadata),
        length: wp.array2d(dtype=float),
        velocity: wp.array2d(dtype=float),
        activation: wp.array2d(dtype=float),
        force: wp.array2d(dtype=float),
        partials: wp.array2d(dtype=wp.vec3),
):
    w, j = wp.tid()
    f, df = _rigid(metadata[j], length[w, j], velocity[w, j], activation[w, j])
    force[w, j] = f
    partials[w, j] = df


class _RigidForce(torch.autograd.Function):
    @staticmethod
    def forward(ctx, op, length, velocity, activation):
        output = torch.empty(length.shape, device=length.device, dtype=length.dtype)
        partials = output.new_empty((*length.shape, 3))
        with torch_scope(length.device):
            launch(_rigid_force, dim=tuple(length.shape),
                   inputs=[op.metadata, wp.from_torch(length.detach().contiguous()),
                           wp.from_torch(velocity.detach().contiguous()), wp.from_torch(activation.detach().contiguous())],
                   outputs=[wp.from_torch(output), wp.from_torch(partials, dtype=wp.vec3)])
        ctx.save_for_backward(partials)
        return output

    @staticmethod
    @once_differentiable
    def backward(ctx, seed):
        (partials,) = ctx.saved_tensors
        return None, *(partials * seed.unsqueeze(-1)).unbind(-1)


class _ForceInputs:
    def __init__(self, model: Model):
        if model.opt.contraction_type != ContractionType.DGF:
            raise NotImplementedError("Differentiable muscle force requires DGF contraction")
        self.metadata = model.muscle_metadata
        if not model.nmuscle:
            raise ValueError("Expected a nonempty muscle model")
        self.device = torch.device(wp.device_to_torch(self.metadata.device))

    def _check(self, length, *inputs):
        if length.ndim != 2 or length.shape[1] != self.metadata.size:
            raise ValueError("Expected path lengths shaped [world, muscle]")
        for x in (length, *inputs):
            if x.shape != length.shape or x.dtype != torch.float32 or x.device != self.device:
                raise ValueError(f"Expected matching float32 tensors on {self.device}")


class RigidTendonForce(_ForceInputs):
    """Pointwise muscle force in N from path length (m), speed (m/s), and activation.

    Inputs are float32 tensors [world, muscle]. Metadata is held fixed. Gradients follow the
    active regime, with zero length derivative at the fiber clamps and zero force derivative at zero tension.
    """

    def __init__(self, model: Model):
        super().__init__(model)
        if not self.metadata.numpy()["ignore_tendon_compliance"].all():
            raise ValueError("RigidTendonForce requires all tendons rigid")

    def __call__(self, length, velocity, activation):
        self._check(length, velocity, activation)
        return _RigidForce.apply(self, length, velocity, activation)


@wp.kernel
def _mixed_force(
        metadata: wp.array(dtype=MuscleMetadata),
        length: wp.array2d(dtype=float),
        velocity: wp.array2d(dtype=float),
        activation: wp.array2d(dtype=float),
        fiber_state: wp.array2d(dtype=float),
        rng_state: wp.array(dtype=wp.uint32),
        tension: wp.array2d(dtype=float),
        state_dot: wp.array2d(dtype=float),
        dtension: wp.array2d(dtype=wp.vec4),
        drate: wp.array2d(dtype=wp.vec4),
):
    w, j = wp.tid()
    mm = metadata[j]
    L, a = length[w, j], activation[w, j]
    if mm.ignore_tendon_compliance:
        force, df = _rigid(mm, L, velocity[w, j], a)
        tension[w, j] = force
        state_dot[w, j] = 0.0
        dtension[w, j] = wp.vec4(df[0], df[1], df[2], 0.0)
        drate[w, j] = wp.vec4()
        return

    s = fiber_state[w, j]
    opt, slack = mm.optimal_fiber_length, mm.tendon_slack_length
    lo = mm.min_norm_fiber_length
    phi = pennation.calc_pennation_angle(mm.optimal_pennation_angle, opt, s, lo)
    c = wp.cos(phi)
    fse = dgf.calc_tendon_force_multiplier((L - s * opt * c) / slack, True)
    fal = dgf.calc_active_force_length_multiplier(s, mm.active_force_width_scale)
    fpe = dgf.calc_passive_force_multiplier(s, lo, mm.strain_at_one_norm_force)
    if mm.fiber_damping > 0.0:
        v, fv = force_curves.calc_damped_norm_fiber_velocity(
            mm.max_isometric_force, a, fal, fpe, fse, mm.fiber_damping, c, ContractionType.DGF, rng_state)
    else:
        # The explicit inverse solves the same residual with beta=0. It requires a * fal > 0.
        fv = force_curves.calc_undamped_fiber_force_velocity_multiplier(a, fal, fpe, fse, c)
        v = dgf.calc_force_velocity_inverse_curve(fv)

    # Pennation changes the length of the fiber projected onto the tendon.
    dc_ds = 0.0
    if phi < M_MAX_PENNATION_ANGLE and s > lo:
        dc_ds = wp.sin(phi) * wp.sin(phi) / (s * c)
    dse_dL = dgf.calc_clamped_tendon_force_multiplier_derivative(fse) / slack
    dse_ds = -dse_dL * opt * (c + s * dc_ds)
    tension[w, j] = mm.max_isometric_force * fse
    dtension[w, j] = mm.max_isometric_force * wp.vec4(dse_dL, 0.0, 0.0, dse_ds)

    if pennation.is_fiber_state_clamped(s, v, lo):
        state_dot[w, j] = 0.0
        drate[w, j] = wp.vec4()
        return
    state_dot[w, j] = v * (mm.v_max * opt) / opt

    # Implicit derivative at fixed regime, G(v) = c (a fal fv(v) + fpe + beta v) - fse = 0.
    # The elastic fiber's velocity is determined by equilibrium, independent of path speed.
    dfal = dgf.calc_active_force_length_multiplier_derivative(s, mm.active_force_width_scale)
    dfpe = dgf.calc_passive_force_multiplier_derivative(fpe, lo, mm.strain_at_one_norm_force)
    if mm.fiber_damping > 0.0:
        dfv = dgf.calc_force_velocity_multiplier_derivative(v)
        inv_Gv = 1.0 / (c * (a * fal * dfv + mm.fiber_damping))
    else:
        # Differentiate the inverse directly. Squaring a large finite velocity
        # in the forward curve derivative can overflow float32.
        inv_Gv = wp.cosh((fv - dgf.DGF_D4) / dgf.DGF_D1) / (dgf.DGF_D1 * dgf.DGF_D2 * c * a * fal)
    Gs = c * (a * dfal * fv + dfpe) + dc_ds * (a * fal * fv + fpe + mm.fiber_damping * v) - dse_ds
    drate[w, j] = (mm.v_max * inv_Gv) * wp.vec4(dse_dL, 0.0, -c * fal * fv, -Gs)


class _MixedForce(torch.autograd.Function):
    @staticmethod
    def forward(ctx, op, length, velocity, activation, fiber_state):
        tension = torch.empty(length.shape, device=length.device, dtype=length.dtype)
        rate = torch.empty_like(tension)
        dtension = tension.new_empty((*length.shape, 4))
        drate = torch.empty_like(dtension)
        with torch_scope(length.device):
            inputs = [wp.from_torch(x.detach().contiguous()) for x in (length, velocity, activation, fiber_state)]
            launch(_mixed_force, dim=tuple(length.shape), inputs=[op.metadata, *inputs, op.rng_state],
                   outputs=[wp.from_torch(tension), wp.from_torch(rate), wp.from_torch(dtension, dtype=wp.vec4),
                            wp.from_torch(drate, dtype=wp.vec4)])
        ctx.save_for_backward(dtension, drate)
        return tension, rate

    @staticmethod
    @once_differentiable
    def backward(ctx, tension_seed, rate_seed):
        dtension, drate = ctx.saved_tensors
        # Unused rate outputs must not contribute 0 * inf to a tension-only loss.
        seed = rate_seed.unsqueeze(-1)
        gradients = dtension * tension_seed.unsqueeze(-1) + torch.where(seed == 0, 0., drate * seed)
        return None, *gradients.unbind(-1)


class CompliantTendonForce(_ForceInputs):
    """DGF tension in newtons and normalized fiber length time derivative for mixed tendon models.

    The fourth input is the clamped normalized fiber length. Rigid muscles ignore it and have zero
    rate. Undamped fibers require positive activation and a finite inverse velocity. The analytical VJP
    assumes the forward equilibrium has converged within a fixed clamping regime.
    """

    def __init__(self, model: Model):
        super().__init__(model)
        md = self.metadata.numpy()
        compliant = md["ignore_tendon_compliance"] == 0
        if not (md["fiber_damping"][compliant] >= 0).all():
            raise ValueError("Compliant muscles require nonnegative fiber damping")
        undamped = compliant & (md["fiber_damping"] == 0)
        if not (md["min_activation"][undamped] > 0).all():
            raise ValueError("Undamped fibers require positive minimum activation")
        # Reserved argument of the production velocity solver. The current iteration is deterministic.
        self.rng_state = wp.zeros(1, dtype=wp.uint32, device=self.metadata.device)

    def __call__(self, length, velocity, activation, fiber_state):
        self._check(length, velocity, activation, fiber_state)
        return _MixedForce.apply(self, length, velocity, activation, fiber_state)
