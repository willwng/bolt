"""Packed CUDA updates for the adaptive Euler trial and accepted-step graphs."""

import ctypes
from typing import NamedTuple

import torch
from torch.autograd.function import once_differentiable

from bolt.types import ActivationType, MobilizerType

from . import build, driver, muscle_spec

_Inputs = ctypes.c_void_p * 13
_Bars = ctypes.c_void_p * 8


_Fields = ctypes.c_void_p * 7
_LoadParams = ctypes.c_void_p * 5
_LoadBars = ctypes.c_void_p * 5


class _Loads(ctypes.Structure):
    _fields_ = [(name, ctypes.c_void_p) for name in ("q", "v", "force", "motor", "limits", "control")] + [
        ("initial", ctypes.c_int)]


class _Kernels(NamedTuple):
    step: tuple
    inputs: tuple
    loads: tuple


def _ptr(x):
    return x.data_ptr() if x is not None else None


def prepare(sim):
    m = sim.model
    kinds = [0] * m.nv
    qadr = list(range(m.nv))
    for q, v, kind in sim.skeleton._rotations:
        kinds[v:v+3] = [2 if kind == MobilizerType.ELLIPSOID else 1, -1, -1]
        if kind != MobilizerType.ELLIPSOID:
            for i in range(v + 3, m.nv):
                qadr[i] += 1
        assert qadr[v] == q
    # Each speed owns all motors targeting it, in actuator order.
    groups = [[] for _ in range(m.nv)]
    if m.nactuator:
        for motor, dof in enumerate(sim._motor_dof.tolist()):
            groups[dof].append(motor)
    adr = [0]
    for group in groups:
        adr.append(adr[-1] + len(group))
    source = "\n".join([
        '#include "builtin.h"',
        "namespace bolt::euler {",
        f"constexpr int NQ={m.nq}, NV={m.nv}, NM={m.nmuscle}, NA={m.nactuator}, NC={m.nstlcontact};",
        f"constexpr bool DGF={int(m.opt.activation_type == ActivationType.DGF)};",
        f"constexpr bool IMPLICIT={int(m.opt.linearly_implicit_fibers)};",
        muscle_spec._arr("int", "KIND", kinds),
        muscle_spec._arr("int", "QADR", qadr),
        muscle_spec._arr("int", "MOTOR_ADR", adr),
        muscle_spec._arr("int", "MOTOR_ID", [i for group in groups for i in group]),
        "}",
        '#include "stage_loads.cuh"',
        "",
    ])
    device = sim.skeleton.device
    module = driver.Module(build.compile_cubin(source, device, "euler_adjoint"), device)
    forward = module.kernel("bolt_euler_step", (driver.ARG_STRUCT, driver.ARG_PTR))
    reverse = module.kernel("bolt_euler_adjoint", (driver.ARG_STRUCT, driver.ARG_STRUCT))
    motors = (sim._motor_time, sim._motor_min, sim._motor_max) if m.nactuator else (None,) * 3
    settle = sim.contacts._settle if sim.contacts is not None else None
    params = (m.muscle_metadata.ptr if m.nmuscle else None, *map(_ptr, motors), _ptr(settle))
    ptr, struct = driver.ARG_PTR, driver.ARG_STRUCT
    widths = (m.nq, m.nv, m.nq if m.nmuscle else 0, m.nmuscle, m.nmuscle, m.nactuator, 3*m.nstlcontact)
    loads = (sim._stiffness, sim._rest, sim._damping, sim._motor_force if m.nactuator else None, motors[0])
    return _Kernels(
        (forward, reverse, params, m.opt.linearly_implicit_fibers),
        (module.kernel("bolt_stage_inputs", (ptr, struct)),
         module.kernel("bolt_stage_inputs_adjoint", (ptr, struct, ptr)), widths),
        (module.kernel("bolt_stage_loads", (struct, struct, ptr)),
         module.kernel("bolt_stage_loads_adjoint", (struct, struct, ptr, struct)), _LoadParams(*map(_ptr, loads))),
    )


class StageInputs(torch.autograd.Function):
    """Unpack contiguous physics inputs and compute qdot in one launch."""

    @staticmethod
    def forward(ctx, kernels, x):
        forward, ctx.reverse, widths = kernels.inputs
        ctx.save_for_backward(x)
        fields = [x.new_empty((len(x), width)) for width in widths]
        forward.launch(len(x), 128, [x.data_ptr(), _Fields(*map(_ptr, fields))])
        fields[-1] = fields[-1].view(len(x), -1, 3)
        return tuple(fields)

    @staticmethod
    @once_differentiable
    def backward(ctx, *seeds):
        x, = ctx.saved_tensors
        dx = torch.empty_like(x)
        seeds = [s.contiguous() for s in seeds]
        ctx.reverse.launch(len(x), 128, [x.data_ptr(), _Fields(*map(_ptr, seeds)), dx.data_ptr()])
        return None, dx


class StageLoads(torch.autograd.Function):
    """Project path forces and combine motors, passive loads and limit torques."""

    @staticmethod
    def forward(ctx, kernels, initial, q, v, force, motor, limits, control):
        forward, ctx.reverse, ctx.params = kernels.loads
        ctx.initial = initial
        inputs = (q, v, force, motor, limits, control)
        ctx.save_for_backward(*inputs)
        tau = torch.empty_like(v)
        forward.launch(len(q), 64, [ctx.params, _Loads(*map(_ptr, inputs), initial), tau.data_ptr()])
        return tau

    @staticmethod
    @once_differentiable
    def backward(ctx, seed):
        q, v, force, motor, limits, control = ctx.saved_tensors
        seed = seed.contiguous()
        grads = [torch.empty_like(x) if x is not None else None for x in (q, v, force, motor, control)]
        inputs = _Loads(*map(_ptr, ctx.saved_tensors), ctx.initial)
        ctx.reverse.launch(len(q), 64, [ctx.params, inputs, seed.data_ptr(), _LoadBars(*map(_ptr, grads))])
        return None, None, *grads[:4], seed if limits is not None else None, grads[4]


class EulerStep(torch.autograd.Function):
    """Only used inside AdaptiveEuler's scoped stream with contiguous packed inputs."""

    @staticmethod
    def forward(ctx, kernels, x, u, h, acc, rate, length, speed, update):
        forward, ctx.reverse, ctx.params, implicit = kernels.step
        if not implicit:
            length = speed = None
        inputs = (x, u, h, acc, rate, length, speed, update)
        ctx.save_for_backward(*inputs)
        out = torch.empty_like(x)
        forward.launch(len(x), 128, [_Inputs(*ctx.params, *map(_ptr, inputs)), out.data_ptr()])
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, seed):
        inputs = ctx.saved_tensors
        x, u, _, *forces = inputs
        grads = [torch.empty_like(t) if t is not None else None for t in (x, u, *forces)]
        seed = seed.contiguous()
        ctx.reverse.launch(len(x), 128, [_Inputs(*ctx.params, *map(_ptr, inputs)), _Bars(_ptr(seed), *map(_ptr, grads))])
        return None, *grads[:2], None, *grads[2:]
