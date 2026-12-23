"""Device-controlled accepted-step recording and replay for fused adaptive Euler."""

import ctypes

import torch
import warp as wp
from torch.autograd.function import once_differentiable

from ..integrate import adaptive_common
from ..integrate.diff_adaptive import IntegratorState, Schedule, _advance
from ..pipeline.step import check_integration
from . import args, pipeline
from .driver import ARG_INT, ARG_PTR, ARG_STRUCT


def _pack(state):
    return torch.cat([x.flatten(1) for x in state], dim=1)


class _Loop:
    """Own a Torch graph's private allocation pool for the lifetime of a CUDA WHILE node."""

    def __init__(self, stream, condition, body):
        from warp._src.context import runtime

        # Torch owns temporaries (including cuBLAS workspaces). Insert the raw
        # graph as a child, since launching an executable inside capture is illegal.
        if not hasattr(torch.cuda.CUDAGraph, "raw_cuda_graph"):
            raise RuntimeError("Fused adaptive gradients require torch.cuda.CUDAGraph.raw_cuda_graph. "
                               "Upgrade PyTorch or disable fused mode.")
        self.child = torch.cuda.CUDAGraph(keep_graph=True)
        with torch.cuda.graph(self.child, stream=stream), wp.ScopedCapture(external=True) as external:
            body()
        self.external = external.graph

        def insert():
            if not runtime.core.wp_cuda_graph_insert_child_graph(
                    condition.device.context, stream.cuda_stream, ctypes.c_void_p(self.child.raw_cuda_graph())):
                raise RuntimeError(runtime.get_error_string())

        with wp.ScopedCapture() as capture:
            wp.capture_while(condition, insert)
        self.graph = capture.graph


class _Interval(torch.autograd.Function):
    """One autograd edge for the interval, independent of the number of trials."""

    @staticmethod
    def forward(ctx, runner, initial, control, result, *chunks):
        ctx.runner = runner
        ctx.save_for_backward(control, *chunks)
        return result

    @staticmethod
    @once_differentiable
    def backward(ctx, seed):
        runner = ctx.runner
        control, *chunks = ctx.saved_tensors
        with runner.sim.skeleton._context():
            dx, du = runner.reverse(chunks, control, seed)
        return None, dx, du, None, *([None] * len(chunks))


class AdaptiveEuler:
    """Static graph inputs and bounded staging space shared by sequential intervals."""

    capacity = 32

    def __init__(self, sim, d, state, control):
        self.sim, self.data = sim, d
        self.n = d.nworld
        self.state_type = type(state)
        self.widths = [x.flatten(1).shape[1] for x in state]
        self.x = control.new_empty((self.n, sum(self.widths)))
        self.u = torch.empty_like(control, memory_format=torch.contiguous_format)
        self.h = self.x.new_empty(self.n)
        self.dx, self.du = torch.empty_like(self.x), torch.empty_like(self.u)
        self.cursor = torch.zeros(5, dtype=torch.int32, device=self.x.device)
        self.condition = wp.from_torch(self.cursor[:1])
        # Pause only at the end of a full chunk, never on an all-rejected trial.
        self.tape = self.x.new_empty((self.capacity, self.n, self.x.shape[1] + 1))
        self.stream = torch.cuda.Stream(device=self.x.device)
        self.loops = {}
        self.options = self._options()
        self.pipeline = pipeline.get(sim.skeleton.model, sim.skeleton.data)
        module = self.pipeline.module
        self.accept = module.kernel("bolt_diff_accept", (ARG_STRUCT,) * 2 + (ARG_PTR,) * 8 + (ARG_INT,))
        self.commit = module.kernel("bolt_diff_commit", (ARG_PTR, ARG_PTR, ARG_INT))
        self.read = module.kernel("bolt_diff_replay", (ARG_PTR,) * 4 + (ARG_INT, ARG_INT))
        self.grid = (self.n + 3) // 4

    def _options(self):
        # Graph capture freezes kernel arguments and Python branches.
        m = self.sim.model
        return (bytes(args.IntOptions.from_model(m)), m.opt.integrator,
                m.opt.richardson_extrapolation, m.opt.linearly_implicit_fibers)

    def _check_options(self):
        if self._options() != self.options:
            raise ValueError("Adaptive options changed after CUDA capture. Create a new Simulator.")

    def unpack(self, x):
        q, v, a, fiber, motor, contact = x.split(self.widths, dim=1)
        return self.state_type(q, v, a, fiber, motor, contact.reshape(self.n, -1, 3))

    def _trial(self):
        m, d = self.sim.model, self.data
        adaptive_common.choose_target_time(m, d)
        _, half, full = _advance(self.sim, m.opt.integrator, self.unpack(self.x), self.u,
                                 wp.to_torch(d.actual_step_size), trial=True)
        y1, y2 = _pack(full), _pack(half)
        self.accept.launch(self.grid, 128, [
            args.pack(args.INT, m, d, self.pipeline), args.IntOptions.from_model(m),
            d.time1, d.artificially_limited, d.nintegrating, self.cursor.data_ptr(),
            self.x.data_ptr(), y1.data_ptr(), y2.data_ptr(), self.tape.data_ptr(), self.n,
        ])
        self.commit.launch(1, 1, [self.cursor.data_ptr(), d.nintegrating, self.capacity])

    def _step(self, x, u):
        result = _advance(self.sim, self.sim.model.opt.integrator, self.unpack(x), u, self.h)[0]
        return torch.where(self.h[:, None] > 0, _pack(result), x)

    def _replay(self, reverse):
        self.read.launch(self.grid, 128, [self.cursor.data_ptr(), self.tape.data_ptr(),
                                         self.x.data_ptr(), self.h.data_ptr(), self.n, int(reverse)])
        if reverse:
            dx, du = self._vjp()
            self.dx.copy_(dx)
            self.du.add_(du)
        else:
            self.x.copy_(self._step(self.x, self.u))
        self.cursor[:1].sub_(1)

    def _vjp(self):
        with torch.enable_grad():
            x, u = self.x.detach().requires_grad_(), self.u.detach().requires_grad_()
            return torch.autograd.grad(self._step(x, u), (x, u), self.dx)

    def _launch(self, mode):
        if mode not in self.loops:
            stream = self.stream
            current = torch.cuda.current_stream(self.x.device)
            stream.wait_stream(current)
            with torch.cuda.stream(stream), self.sim.skeleton._context():
                # Compile and initialize the local physics kernels before capture.
                self.h.fill_(1.e-5)
                if mode == "reverse":
                    self._vjp()
                else:
                    self._step(self.x, self.u)
                body = self._trial if mode == "record" else lambda: self._replay(mode == "reverse")
                self.loops[mode] = _Loop(stream, self.condition, body)
            current.wait_stream(stream)
        wp.capture_launch(self.loops[mode].graph)

    def _load(self, chunk):
        count = chunk.shape[0]
        self.cursor[:2].fill_(count)
        self.tape[:count].copy_(chunk)

    @torch.no_grad()
    def reverse(self, chunks, control, seed):
        self._check_options()
        self.u.copy_(control)
        self.dx.copy_(seed)
        self.du.zero_()
        for chunk in reversed(chunks):
            self._load(chunk)
            self._launch("reverse")
        return self.dx.clone(), self.du.clone()

    def run(self, state, control, schedule=None):
        self._check_options()
        initial = _pack(state)
        save = torch.is_grad_enabled() and (initial.requires_grad or control.requires_grad)
        chunks = []
        with torch.no_grad():
            self.x.copy_(initial)
            self.u.copy_(control)
            if schedule is None:
                d = self.data
                sizes = []
                while True:
                    self.cursor.zero_()
                    self.cursor[:1].fill_(1)
                    self._launch("record")
                    _, rows, _, remaining, failed = self.cursor.tolist()
                    if failed:
                        check_integration(d)
                    sizes.append(self.tape[:rows, :, -1].clone())
                    if save:
                        chunks.append(self.tape[:rows].clone())
                    if not remaining:
                        break
                steps = torch.cat(sizes)
                history = IntegratorState.snapshot(d)
                schedule = Schedule(self.sim.model.opt.integrator, steps, wp.to_torch(d.steps_attempted).clone(), history)
            else:
                for steps in schedule.steps.split(self.capacity):
                    self.tape[:len(steps), :, -1].copy_(steps)
                    self.cursor[:2].fill_(len(steps))
                    self._launch("replay")
                    if save:
                        chunks.append(self.tape[:len(steps)].clone())
            result = self.x.clone()
        if save:
            result = _Interval.apply(self, initial, control, result, *chunks)
        return self.unpack(result), schedule
