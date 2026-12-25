"""Reverse stages for one realized acceleration evaluation."""

import warp as wp

from bolt.types import Adjoint, Data, Model

from ..dynamics.adjoint import _OUTPUTS, backward_dynamics
from ..kinematics.adjoint import backward_kinematics


def backward(m: Model, d: Data, adj: Adjoint, implicit_step_scale: float = 1.0, *, seed=None) -> Adjoint:
    """Pull adj.qacc through the acceleration solve and skeleton kinematics.

    An optional contiguous float32 seed matching d.qacc avoids a copy into adj.qacc.
    With kinematics=False at allocation, qpos stays zero and qvel contains only
    direct constraint contributions.
    Call after forward with the same scale, before overwriting Data. Net forces,
    contact damping and any prior constraint projection are independent inputs.
    """
    if seed is None:
        seed = adj.qacc
    kinematics = adj.scratch.kinematics
    for workspace in (adj, kinematics):
        if workspace is not None and (workspace.model is not m or workspace.data is not d):
            raise ValueError("adjoint workspace must belong to the same model and data")
    if seed.shape != d.qacc.shape or seed.dtype != wp.float32 or seed.device != d.qacc.device:
        raise ValueError("seed must match qacc shape, dtype and device")
    if not seed.is_contiguous:
        raise ValueError("seed must be contiguous")
    if seed.size:
        # Both the seed and allocated outputs are contiguous. A view can start
        # inside an output that backward_dynamics clears before reading the seed.
        end = seed.ptr + seed.shape[0] * seed.strides[0]
        for name in _OUTPUTS:
            out = getattr(adj, name)
            if out.size and out.ptr < end and seed.ptr < out.ptr + out.shape[0] * out.strides[0]:
                raise ValueError(f"seed must not overlap adj.{name}")
    with wp.ScopedDevice(d.qacc.device):
        backward_dynamics(m, d, seed, adj, implicit_step_scale)
        if kinematics is not None:
            backward_kinematics(m, d, adj, kinematics)
    return adj
