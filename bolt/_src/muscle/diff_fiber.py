"""Differentiable coefficients for the stiff-fiber adaptive Euler update."""

import torch
import warp as wp
from torch.autograd.function import once_differentiable

from bolt.types import FiberVelocityInfo, MuscleLengthInfo, MuscleMetadata

from ..integrate.euler_adaptive import _at_fiber_kink
from ..warp_util import launch
from . import contraction, pennation
from .curves import dgf


@wp.kernel(enable_backward=True)
def _coefficients(
    metadata: wp.array(dtype=MuscleMetadata),
    length: wp.array2d(dtype=float),
    speed: wp.array2d(dtype=float),
    activation: wp.array2d(dtype=float),
    adot: wp.array2d(dtype=float),
    fiber: wp.array2d(dtype=float),
    rate: wp.array2d(dtype=float),
    jac: wp.array2d(dtype=float),
    drift: wp.array2d(dtype=float),
    kink: wp.array2d(dtype=float),
):
    w, j = wp.tid()
    mm = metadata[j]
    if mm.ignore_tendon_compliance:
        return
    # Reconstruct only the inputs of Bolt's coefficient calculation. The rate
    # already carries the implicit derivative of the equilibrium solve.
    s = fiber[w, j]
    opt = mm.optimal_fiber_length
    lo = mm.min_norm_fiber_length
    phi = pennation.calc_pennation_angle(mm.optimal_pennation_angle, opt, s, lo)
    c = wp.cos(phi)
    v = rate[w, j] / mm.v_max
    info = MuscleLengthInfo()
    info.norm_fiber_length = s
    info.cos_pennation_angle = c
    info.sin_pennation_angle = wp.sin(phi)
    info.fiber_active_force_length_multiplier = dgf.calc_active_force_length_multiplier(s, mm.active_force_width_scale)
    info.fiber_passive_force_length_multiplier = dgf.calc_passive_force_multiplier(s, lo, mm.strain_at_one_norm_force)
    info.tendon_force_multiplier = dgf.calc_tendon_force_multiplier((length[w, j] - s * opt * c) / mm.tendon_slack_length, True)
    # Forward contraction leaves this flag at its zero-initialized value.
    # The Jacobian separately detects pinned fibers from length and velocity.
    info.fiber_state_clamped = False
    velocity = FiberVelocityInfo()
    velocity.norm_fiber_velocity = v
    velocity.fiber_force_velocity_multiplier = dgf.calc_force_velocity_multiplier(v)
    jt = contraction.fiber_state_jacobian_dgf(mm, info, velocity, activation[w, j], adot[w, j], speed[w, j])
    jac[w, j] = jt[0]
    drift[w, j] = jt[1]
    kink[w, j] = float(_at_fiber_kink(info))


class FiberCoefficients(torch.autograd.Function):
    """Differentiate the local Jacobian and time derivative with Warp's kernel adjoint."""

    @staticmethod
    def forward(ctx, metadata, *args):
        inputs = [x.detach().contiguous() for x in args]
        outputs = [torch.zeros_like(inputs[0]) for _ in range(3)]
        launch(_coefficients, tuple(inputs[0].shape), inputs=[metadata, *map(wp.from_torch, inputs)],
               outputs=list(map(wp.from_torch, outputs)))
        ctx.muscles = metadata
        ctx.save_for_backward(*inputs, *outputs)
        ctx.mark_non_differentiable(outputs[2])
        return tuple(outputs)

    @staticmethod
    @once_differentiable
    def backward(ctx, *seeds):
        inputs, outputs = ctx.saved_tensors[:-3], ctx.saved_tensors[-3:]
        bars = [torch.zeros_like(x) for x in inputs]
        launch(_coefficients, tuple(inputs[0].shape), inputs=[ctx.muscles, *map(wp.from_torch, inputs)],
               outputs=[wp.from_torch(x.detach()) for x in outputs], adjoint=True,
               adj_inputs=[None, *map(wp.from_torch, bars)],
               adj_outputs=[wp.from_torch(x.contiguous()) for x in seeds])
        return None, *bars
