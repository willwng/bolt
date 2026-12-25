"""Device-controlled accepted-step recording and replay for fused adaptive Euler."""

import ctypes
import gc
from copy import copy

import torch
import warp as wp
from torch.autograd.function import once_differentiable

from ..integrate import adaptive_common
from ..integrate.diff_adaptive import finish_interval
from ..kinematics.adjoint import allocate_kinematics_scratch, backward_kinematics
from ..pipeline.step import check_integration
from . import args, euler_adjoint, pipeline
from .driver import ARG_INT, ARG_PTR, ARG_STRUCT
from .muscle_adjoint import MuscleStage


def _pack(state):
    return torch.cat([x.flatten(1) for x in state.tensors], dim=1)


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


class _StageDynamics(torch.autograd.Function):
    """One fused Euler stage. Only the reverse graph retains a local contact graph."""

    @staticmethod
    def forward(ctx, runner, initial, q, v, tau, contact, dt, full_dt):
        sim = runner.sim
        system = sim.skeleton
        # Reverse replay evaluates both halves, then consumes them in reverse
        # order before the next tape row. Keep separate observed solves only
        # for that interval. Trials and forward-only replay still use one.
        observe = any(ctx.needs_input_grad)
        scratch = runner.first_stage if observe and initial else system.adj.scratch.kinematics
        m, d = system.model, copy(scratch.data)
        d.qpos = wp.from_torch(q.detach())
        d.qvel = wp.from_torch(v.detach())
        d.ufrc_total = wp.from_torch(tau.detach())
        runner.pipeline.kinematics(m, d, observations=observe)
        wrench = damping = update = None
        motion = ()
        if sim.contacts is not None:
            poses, velocities = wp.to_torch(d.mob_X_GB), wp.to_torch(d.body_V_GB)
            if observe:
                poses.requires_grad_()
                velocities.requires_grad_()
                contact = contact.detach().requires_grad_()
                motion = (poses, velocities, contact)
            with torch.set_grad_enabled(observe):
                wrench, update, damping = sim.contacts.forces.evaluate(poses, velocities, contact, sim.contacts.implicit)
        if wrench is None:
            d.body_F.zero_()
        else:
            d.body_F = wp.from_torch(wrench.detach(), dtype=wp.spatial_vector)
        if damping is not None:
            d.body_C_contact = wp.from_torch(damping.detach(), dtype=wp.spatial_matrix)
            d.actual_step_size = wp.from_torch(dt)
        elif m.opt.implicit_friction_damping:
            d.body_C_contact.zero_()
            d.actual_step_size.zero_()

        # Use the workspace acceleration directly. A Torch-owned output held
        # by ctx.scratch.data would retain its own autograd graph.
        runner.pipeline.dynamics(m, d, observe=observe)
        acc = wp.to_torch(d.qacc)
        full_acc = None
        if full_dt is not None and damping is not None:
            # Detached error estimate. Reuse the same loads and kinematics.
            full_acc = torch.empty_like(v)
            d.qacc = wp.from_torch(full_acc)
            d.actual_step_size = wp.from_torch(full_dt)
            runner.pipeline.dynamics(m, d, observe=False)
            ctx.mark_non_differentiable(full_acc)
        if observe:
            ctx.runner = runner
            ctx.scratch = copy(scratch)
            ctx.scratch.data = d
            ctx.save_for_backward(wrench, damping, update, *motion)
        # Keep the local update's grad_fn separate from this outer autograd edge.
        return acc, None if update is None else update.detach(), full_acc

    @staticmethod
    @once_differentiable
    def backward(ctx, seed, update_bar, _full_bar):
        system = ctx.runner.sim.skeleton
        m, d, adj = system.model, ctx.scratch.data, system.adj
        wrench, damping, update, *motion = ctx.saved_tensors
        ctx.runner.pipeline.stage_adjoint(m, d, wp.from_torch(seed.contiguous()), adj)
        contact_bar = motion_bars = None
        if motion:
            outputs, seeds = [wrench], [wp.to_torch(adj.body_F)]
            if damping is not None:
                outputs.append(damping)
                seeds.append(wp.to_torch(adj.body_C_contact))
            if update.numel():
                outputs.append(update)
                seeds.append(update_bar)
            dx, dv, contact_bar = torch.autograd.grad(outputs, motion, seeds, allow_unused=True)
            motion_bars = (wp.from_torch(dx.contiguous(), dtype=wp.transform),
                           wp.from_torch(dv.contiguous(), dtype=wp.spatial_vector))
        backward_kinematics(m, d, adj, ctx.scratch, motion=motion_bars)
        return (None, None, wp.to_torch(adj.qpos).clone(), wp.to_torch(adj.qvel).clone(),
                wp.to_torch(adj.ufrc_total).clone(), contact_bar, None, None)


class AdaptiveEuler:
    """Static graph inputs and bounded staging space shared by sequential intervals."""

    capacity = 32

    def __init__(self, sim, d, state, control):
        self.sim, self.data = sim, d
        self.n = d.nworld
        self.state_type = type(state)
        self.widths = [x.flatten(1).shape[1] for x in state.tensors]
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
        self.euler = euler_adjoint.prepare(sim)
        self.pipeline = pipeline.get(sim.skeleton.model, sim.skeleton.data)
        # The controller uses only the adaptive fields of its Data. Borrow its
        # unused skeleton arrays, keeping the solver's all-active world mask.
        first = copy(d)
        first.integration_done = sim.skeleton.data.integration_done
        first.actual_step_size = sim.skeleton.data.actual_step_size
        self.first_stage = allocate_kinematics_scratch(sim.skeleton.model, first, adj=sim.skeleton.adj)
        module = self.pipeline.module
        self.accept = module.kernel("bolt_diff_accept", (ARG_STRUCT,) * 2 + (ARG_PTR,) * 8 + (ARG_INT,))
        self.commit = module.kernel("bolt_diff_commit", (ARG_PTR, ARG_PTR, ARG_INT))
        self.read = module.kernel("bolt_diff_replay", (ARG_PTR,) * 4 + (ARG_INT, ARG_INT))
        self.grid = (self.n + 3) // 4

    def _options(self):
        # Graph capture freezes kernel arguments and Python branches.
        m = self.sim.model
        return (bytes(args.IntOptions.from_model(m)), m.opt.integrator,
                m.opt.richardson_extrapolation, m.opt.linearly_implicit_fibers, m.opt.activation_type)

    def _check_options(self):
        if self._options() != self.options:
            raise ValueError("Adaptive options changed after CUDA capture. Create a new Simulator.")

    def unpack(self, x):
        q, v, a, fiber, motor, contact = x.split(self.widths, dim=1)
        return self.state_type(q, v, a, fiber, motor, contact.reshape(self.n, -1, 3))

    def _advance(self, x, u, h, *, trial=False):
        sim = self.sim
        half = .5 * h

        def stage(packed, *, initial):
            q, v, qdot, activation, fiber, motor, contact = euler_adjoint.StageInputs.apply(self.euler, packed)
            force = rate = length = speed = None
            if sim.model.nmuscle:
                force, rate, length, speed = MuscleStage.apply(
                    sim._muscle_kernels, sim.model.muscle_metadata, q, qdot, activation, fiber)
            limits = sim.limit_torques(q, v) if sim.model.nlimitforce or sim.model.nswingtwist else None
            tau = euler_adjoint.StageLoads.apply(self.euler, initial, q, v, force, motor, limits, u)
            compare = trial and initial
            acc, update, full_acc = _StageDynamics.apply(self, initial, q, v, tau, contact, half, h if compare else None)

            def advance(step, acceleration):
                return euler_adjoint.EulerStep.apply(self.euler, packed, u, step, acceleration, rate, length, speed, update)

            result = advance(half, acc)
            full = advance(h, acc if full_acc is None else full_acc) if compare else None
            return result, full

        mid, full = stage(x, initial=True)
        result, _ = stage(mid, initial=False)
        return result, full

    def _trial(self):
        m, d = self.sim.model, self.data
        adaptive_common.choose_target_time(m, d)
        y2, y1 = self._advance(self.x, self.u, wp.to_torch(d.actual_step_size), trial=True)
        self.accept.launch(self.grid, 128, [
            args.pack(args.INT, m, d, self.pipeline), args.IntOptions.from_model(m),
            d.time1, d.artificially_limited, d.nintegrating, self.cursor.data_ptr(),
            self.x.data_ptr(), y1.data_ptr(), y2.data_ptr(), self.tape.data_ptr(), self.n,
        ])
        self.commit.launch(1, 1, [self.cursor.data_ptr(), d.nintegrating, self.capacity])

    def _step(self, x, u):
        result, _ = self._advance(x, u, self.h)
        return torch.where(self.h[:, None] > 0, result, x)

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
                # Collecting an older simulator can unload its CUDA modules,
                # which invalidates an active capture. Defer cyclic GC until
                # the graph is built, preserving the caller's GC setting.
                enabled = gc.isenabled()
                gc.disable()
                try:
                    self.loops[mode] = _Loop(stream, self.condition, body)
                finally:
                    if enabled:
                        gc.enable()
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

    def run(self, state, control, schedule=None, *, record_schedule=False):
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
                    if record_schedule:
                        sizes.append(self.tape[:rows, :, -1].clone())
                    if save:
                        chunks.append(self.tape[:rows].clone())
                    if not remaining:
                        break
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
        state = self.unpack(result)
        if schedule is not None:
            return state
        return finish_interval(state, d, self.sim.model.opt.integrator, torch.cat(sizes) if record_schedule else None)
