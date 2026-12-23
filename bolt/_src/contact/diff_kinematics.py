"""Differentiable world-space poses and velocities for torch contact forces."""

from types import SimpleNamespace

import torch
import warp as wp
from torch.autograd.function import once_differentiable

from bolt.loader.allocate_data import data_sizes
from bolt.loader.array_util import allocate_field
from bolt.types import Data

from ..kinematics import velocity
from ..kinematics.adjoint import allocate_kinematics_scratch, kinematics_vjp
from ..pipeline import forward
from ..torch_util import torch_scope


class _BodyMotion(torch.autograd.Function):
    @staticmethod
    def forward(ctx, fk, q, v):
        ctx.fk = fk
        ctx.save_for_backward(q, v)
        ctx.set_materialize_grads(False)
        with fk._context():
            fk._evaluate(q, v)
            return wp.to_torch(fk.data.mob_X_GB).clone(), wp.to_torch(fk.data.body_V_GB).clone()

    @staticmethod
    @once_differentiable
    def backward(ctx, pose_bar, velocity_bar):
        fk = ctx.fk
        with fk._context():
            fk._evaluate(*ctx.saved_tensors)
            seeds = {}
            if pose_bar is not None:
                seeds["mob_X_GB"] = wp.from_torch(pose_bar.contiguous(), dtype=wp.transform)
            if velocity_bar is not None:
                seeds["body_V_GB"] = wp.from_torch(velocity_bar.contiguous(), dtype=wp.spatial_vector)
            bars = kinematics_vjp(fk.scratch, seeds)
            return (None, *(wp.to_torch(bars[name]).clone() if needed else None
                            for name, needed in zip(("qpos", "qvel"), ctx.needs_input_grad[1:])))


class ContactKinematics:
    """Reusable Warp skeleton workspace. Use one instance per concurrent torch stream.

    Takes unprojected coordinates and speeds. Returns body origins and orientations
    (xyz, xyzw) and spatial velocities (angular, linear) in ground, including body 0.
    """

    def __init__(self, model, nworld):
        self.device = model.mob_type.device
        self.torch_device = torch.device(wp.device_to_torch(self.device))
        self.model = model
        # Avoid allocating another copy of the muscle, collision and ABA buffers.
        fields = ("integration_done", "qpos", "qvel", "cst_fn_output", "mob_X_GB", "mob_X_PB", "mob_X_FM",
                  "mob_H_FM", "mob_H", "mob_phi", "body_COM_G", "body_Mk_G", "body_V_GB", "body_V_PB_G", "body_V_FM")
        with self._context():
            sizes = data_sizes(model, nworld, 0)
            arrays = {name: allocate_field(Data, name, sizes) for name in fields}
            scratch = wp.zeros((nworld, model.nbody, 6 if model.njnts_cst else 3), dtype=wp.vec3)
            self.data = SimpleNamespace(nworld=nworld, mob_scratch=scratch, **arrays)
            self.scratch = allocate_kinematics_scratch(model, self.data, velocity_only=True)

    def _context(self):
        return torch_scope(self.torch_device)

    def _evaluate(self, q, v):
        wp.copy(self.data.qpos, wp.from_torch(q.detach().contiguous()))
        wp.copy(self.data.qvel, wp.from_torch(v.detach().contiguous()))
        forward._skeleton_position(self.model, self.data, project=False)
        velocity.compute_body_velocities(self.model, self.data)

    def __call__(self, q, v):
        for name, x, width in (("q", q, self.model.nq), ("v", v, self.model.nv)):
            if x.shape != (self.data.nworld, width) or x.dtype != torch.float32 or x.device != self.torch_device:
                raise ValueError(f"{name} must be float32 [{self.data.nworld}, {width}] on {self.torch_device}")
        return _BodyMotion.apply(self, q, v)
