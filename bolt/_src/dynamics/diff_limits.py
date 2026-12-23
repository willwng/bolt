"""Torch pullback of Bolt's coordinate and swing-twist joint stops."""

import torch
import warp as wp
from torch.autograd.function import once_differentiable

from ..torch_util import torch_scope
from ..warp_util import launch
from . import limit_force

# Register the same force laws in a separate module so ordinary simulation
# keeps its forward-only kernels. Each stop accumulates into its target dofs.
_coordinate = wp.kernel(limit_force._process_limit_forces.func, module=__name__, enable_backward=True)
_swing_twist = wp.kernel(limit_force._process_swing_twist_limits.func, module=__name__, enable_backward=True)


def _evaluate(m, done, q, v, out, *, bars=None):
    with torch_scope(q.device):
        inputs = [done, wp.from_torch(q.detach().contiguous()), wp.from_torch(v.detach().contiguous())]
        outputs = [wp.from_torch(out.detach())]

        def apply(kernel, limits, *options):
            if not limits.size:
                return
            reverse = {}
            if bars is not None:
                dq, dv, seed = bars
                reverse = {
                    "adjoint": True,
                    "adj_inputs": [None, None, wp.from_torch(dq), wp.from_torch(dv), *([False] * len(options))],
                    "adj_outputs": [wp.from_torch(seed.contiguous())],
                }
            launch(kernel, (q.shape[0], limits.size), inputs=[limits, *inputs, *options], outputs=outputs, **reverse)

        apply(_coordinate, m.coordinate_limit_force, m.opt.use_linear_stop)
        apply(_swing_twist, m.swing_twist_limit)


class _Limits(torch.autograd.Function):
    @staticmethod
    def forward(ctx, model, done, q, v):
        out = torch.zeros_like(v, memory_format=torch.contiguous_format)
        _evaluate(model, done, q, v, out)
        ctx.model, ctx.done = model, done
        ctx.save_for_backward(q, v, out)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, seed):
        q, v, out = ctx.saved_tensors
        dq = torch.zeros_like(q, memory_format=torch.contiguous_format)
        dv = torch.zeros_like(v, memory_format=torch.contiguous_format)
        _evaluate(ctx.model, ctx.done, q, v, out, bars=(dq, dv, seed))
        return None, None, dq, dv


def limit_torques(model, done, q, v):
    """Differentiate the realized stop forces with respect to position and speed."""
    return _Limits.apply(model, done, q, v)
