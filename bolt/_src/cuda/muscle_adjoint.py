"""Generated polynomial paths and DGF contraction for differentiable CUDA rollouts."""

import torch
from torch.autograd.function import once_differentiable

from bolt.tools.generate_polynomial_evaluator import polynomial_exponents

from ..torch_util import torch_scope
from . import build, driver, muscle_spec


def _polynomial(dim, order):
    # Accumulate the gradient and upper triangle together, in polynomial
    # order. This lets the compiler release each coefficient after one term.
    size = f"{dim}, {order + 1}"
    lines = [
        muscle_spec.poly_evaluator(dim, order),
        (f"template<> __device__ inline float polynomial<{size}>(const float* c, int n, "
        f"const float (&qp)[{dim}][{order + 1}], float (&df)[{dim}]) {{"),
        f"    return poly_d{dim}_o{order}(c, n, qp, df);",
        "}",
        (f"template<> __device__ inline void derivatives<{size}>(const float* c, int n, "
         f"const float (&qp)[{dim}][{order + 1}], float (&df)[{dim}], float (&h)[{dim}][{dim}]) {{"),
    ]
    for k, powers in enumerate(polynomial_exponents(dim, order)):
        for i, power in enumerate(powers):
            if not power:
                continue
            for j in range(i, dim + 1):
                # The last column denotes the first derivative alone.
                scale = power if j == dim else power * (powers[j] - (i == j))
                if not scale:
                    continue
                target = f"df[{i}]" if j == dim else f"h[{i}][{j}]"
                factors = [f"c[{k} * n]", f"{scale}.f"]
                for axis, degree in enumerate(powers):
                    degree -= (axis == i) + (axis == j)
                    if degree:
                        factors.append(f"qp[{axis}][{degree}]")
                lines.append(f"    {target} += {' * '.join(factors)};")
    return lines + ["}"]


def _source(s, worlds):
    lines = [
        '#include "builtin.h"',
        "namespace mmodel {",
        f"constexpr int NM = {s.nmuscle}, NQ = {s.nq}, NFNE = {max(1, s.qf_adr[-1])};",
        f"constexpr int WORLDS = {worlds};",
        muscle_spec._arr("int", "ORDER", s.order),
        muscle_spec._arr("int", "QF_ADR", s.qf_adr),
        muscle_spec._arr("int", "QF_MUSCLE", s.qf_muscle),
        *muscle_spec.function_tables(s),
        "}",
        '#include "muscle_adjoint.cuh"',
        "namespace bolt::muscle_adjoint {",
    ]
    for dim, order in sorted({(d, o) for d, o, _ in s.groups}):
        lines.extend(_polynomial(dim, order))
    lines += [
        "template<typename Stage> __device__ void paths(Stage& b, const float* q, const float* v, int first) {",
        "    const int lane = threadIdx.x % 32;",
    ]
    for warp, tasks in enumerate(muscle_spec._tasks(s, worlds)):
        lines.append(f"    if (threadIdx.x / 32 == {warp}) {{")
        for g, start in tasks:
            dim, order, ids = s.groups[g]
            n = len(ids)
            lines += [
                "        {",
                f"            const int item = {start} + lane, w = item / {n}, k = item % {n};",
                (f"            if (w < WORLDS) path<{dim}, {order + 1}, {n}>("
                 f"b, q, v, first, w, FN{g} + k, FNC{g} + k);"),
                "        }",
            ]
        lines.append("    }")
    return "\n".join(lines + ["}", "}", ""])


def _tile_width(spec, nworld, sm_count):
    # Fill sparse polynomial groups across worlds. Keep at least four blocks
    # per SM in the grid and limit each tile to 16 KiB of shared memory.
    entries = max(1, spec.qf_adr[-1])
    shared_bytes = 4 * max(entries + 3 * spec.nmuscle, 2 * entries)
    for width in (4, 2):
        if nworld % width == 0 and nworld >= 4 * width * sm_count and width * shared_bytes <= 16 * 1024:
            return width
    return 1


def prepare(model, data):
    spec = muscle_spec.spec_from_model(model, data)
    device = data.qpos.device
    worlds = _tile_width(spec, data.nworld, device.sm_count)
    module = driver.Module(build.compile_cubin(_source(spec, worlds), device, "muscle_adjoint_" + spec.key()), device)
    forward = module.kernel("bolt_muscle_stage", (driver.ARG_PTR,) * 10)
    backward = module.kernel("bolt_muscle_stage_adjoint", (driver.ARG_PTR,) * 11)
    return forward, backward, 32 * spec.worlds_per_block, worlds


class MuscleStage(torch.autograd.Function):
    @staticmethod
    def forward(ctx, kernels, metadata, q, qdot, activation, fiber):
        forward, ctx.reverse, ctx.threads, worlds = kernels
        ctx.blocks = len(q) // worlds
        ctx.rigid = fiber is None
        q, qdot, activation = q.contiguous(), qdot.contiguous(), activation.contiguous()
        if fiber is not None:
            fiber = fiber.contiguous()
        force = torch.empty_like(q)
        rate, length, speed = (torch.empty_like(activation) for _ in range(3))
        # Adaptive trials only record a schedule. Linearize during gradient replay.
        partials = q.new_empty((*activation.shape, 8)) if any(ctx.needs_input_grad) else None
        with torch_scope(q.device):
            forward.launch(ctx.blocks, ctx.threads, [
                metadata, q.data_ptr(), qdot.data_ptr(), activation.data_ptr(),
                None if fiber is None else fiber.data_ptr(), force.data_ptr(), rate.data_ptr(),
                length.data_ptr(), speed.data_ptr(), None if partials is None else partials.data_ptr(),
            ])
        ctx.save_for_backward(q, qdot, partials)
        return force, rate, length, speed

    @staticmethod
    @once_differentiable
    def backward(ctx, *seeds):
        q, qdot, partials = ctx.saved_tensors
        seeds = [x.contiguous() for x in seeds]
        dq, dv, da, ds = (torch.empty_like(x) for x in (q, qdot, seeds[1], seeds[1]))
        with torch_scope(q.device):
            args = (q, qdot, partials, *seeds, dq, dv, da, ds)
            ctx.reverse.launch(ctx.blocks, ctx.threads, [x.data_ptr() for x in args])
        return None, None, dq, dv, da, None if ctx.rigid else ds
