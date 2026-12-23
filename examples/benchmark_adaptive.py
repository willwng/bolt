"""Benchmark one fused adaptive Euler interval from a reproducible initial state.

Run python -m examples.benchmark_adaptive --worlds 1024 from the repository root.
Times include host overhead and synchronize at each phase boundary. Model setup,
initial state restoration, graph capture and the loss seed are outside the timings.
"""
import argparse
from itertools import pairwise
from statistics import median
from time import perf_counter

import torch
import warp as wp

import bolt
import bolt.differentiable as dbolt
from bolt._src.torch_util import torch_scope


def timestamp():
    torch.cuda.synchronize()
    return perf_counter()


def benchmark_muscles(sim, state, repeats):
    """Isolate the force, fiber rate and their pullback inside one CUDA graph."""
    inputs = state.q, state.v, state.activation, state.fiber
    for x in inputs:
        x.requires_grad_()
    seeds = torch.randn_like(state.v), torch.randn_like(state.fiber)

    def evaluate():
        return torch.autograd.grad(sim.muscle_dynamics(state), inputs, seeds)

    benchmark_graph(evaluate, len(state.q), repeats, "muscle forward + backward")


def benchmark_contact_adjoint(sim, state, repeats):
    """Replay the body wrench and optional damping pullback at fixed body motion."""
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream), sim.skeleton._context():
        poses, velocity = sim.contacts.kinematics(state.q, state.v)
        inputs = poses.requires_grad_(), velocity.requires_grad_()
        wrench, _, damping = sim.contacts.forces.evaluate(*inputs, state.contact, sim.contacts.implicit)
        outputs = (wrench,) if damping is None else (wrench, damping)
        seeds = tuple(torch.randn_like(y) for y in outputs)

        def evaluate():
            return torch.autograd.grad(outputs, inputs, seeds, retain_graph=True)

        benchmark_graph(evaluate, len(poses), repeats, "contact backward", torch.cuda.current_stream())


def benchmark_graph(evaluate, worlds, repeats, name, stream=None):
    stream = stream or torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream), torch_scope(stream.device):
        for _ in range(3):
            evaluate()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream), wp.ScopedCapture(external=True) as _capture:
            gradients = evaluate()
        graph.replay()
        if not all(x.isfinite().all() for x in gradients):
            raise RuntimeError(f"Invalid {name} gradient")
        events = [torch.cuda.Event(enable_timing=True) for _ in range(repeats + 1)]
        events[0].record()
        for event in events[1:]:
            for _ in range(50):
                graph.replay()
            event.record()
        stream.synchronize()
        times = [a.elapsed_time(b) / 50 for a, b in pairwise(events)]
    print(f"worlds={worlds} repeats={repeats} {name} median us={1000 * median(times):.3f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worlds", type=int, default=1024)
    parser.add_argument("--dt", type=float, default=.0005)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--implicit", action="store_true", help="Enable implicit friction damping")
    stage = parser.add_mutually_exclusive_group()
    stage.add_argument("--contact-adjoint", action="store_true", help="Time only the contact force pullback")
    stage.add_argument("--muscles", action="store_true", help="Time only the muscle stage and its gradients")
    args = parser.parse_args()
    if args.worlds < 1 or args.repeats < 1:
        parser.error("worlds and repeats must be positive")
    if not wp.is_cuda_available():
        parser.error("Fused adaptive Euler requires CUDA")

    lr = bolt.load_model("data/models/example_model.osim", args.worlds, bolt.IntegratorType.EULER_ADAPTIVE,
                         False, "data/models/example_model_fn.xml", fused=False)
    m, d = lr.model, lr.data
    m.opt.implicit_friction_damping = args.implicit
    bolt.set_fused(m, d, True)
    bolt.joint_positions(d)[:, lr.qpos_id_lookup["pelvis_ty"]] = 1.033
    d.m_act.fill_(.12)
    d.world_reset.fill_(True)
    bolt.reset(m, d)
    torch.cuda.synchronize()
    sim = dbolt.Simulator(m, d.nworld)
    state = sim.state(d)
    torch.manual_seed(42)
    if args.contact_adjoint:
        return benchmark_contact_adjoint(sim, state, args.repeats)
    if args.muscles:
        return benchmark_muscles(sim, state, args.repeats)
    action = (.2 + .15 * torch.rand_like(state.activation)).requires_grad_()
    seed = torch.randn_like(state.v)
    torch.cuda.synchronize()
    wp.copy(d.m_excitations, wp.from_torch(action.detach()))
    fields = ("time", "step_size", "prev_error", "step_accepted", "qpos", "qvel",
              "m_act", "m_state", "a_act", "stl_contact_state")
    buffers = [getattr(d, name) for name in fields if getattr(d, name).size]
    saved = [wp.clone(buf) for buf in buffers]
    # Measure the incremental device footprint after setup, including Warp
    # buffers and CUDA graph pools. Run on an idle GPU for this device-wide delta.
    torch.cuda.synchronize()
    free_before = torch.cuda.mem_get_info()[0]
    samples = []
    for i in range(-3, args.repeats):
        if i == 0:
            torch.cuda.reset_peak_memory_stats()
        for buf, snapshot in zip(buffers, saved):
            wp.copy(buf, snapshot)
        start = timestamp()
        bolt.rollout(m, d, args.dt, 1)
        native = timestamp() - start
        bolt.check_integration(d)

        start = timestamp()
        out, schedule = sim.adaptive_step(state, action, args.dt)
        split = timestamp()
        grad, = torch.autograd.grad(out.v, action, seed)
        end = timestamp()
        if i >= 0:
            samples.append((native, split - start, end - split, end - start))
    peak = torch.cuda.max_memory_allocated()
    reserved = torch.cuda.max_memory_reserved()
    footprint = free_before - torch.cuda.mem_get_info()[0]
    if not grad.isfinite().all() or not grad.norm():
        raise RuntimeError("Invalid action gradient")
    native, forward, backward, total = [1000 * median(column) for column in zip(*samples)]
    print(f"{torch.cuda.get_device_name()}  torch={torch.__version__}  warp={wp.__version__}")
    print(f"worlds={d.nworld} dt={args.dt} implicit={args.implicit} repeats={args.repeats} "
          f"attempts_max={schedule.attempts.max().item()} accepted_rows={len(schedule.steps)} "
          f"grad_norm={grad.norm().item():.7g}")
    print(f"MiB  peak_torch_allocated={peak / 2**20:.2f} peak_torch_reserved={reserved / 2**20:.2f} "
          f"device_delta={footprint / 2**20:.2f}")
    print(f"median ms  native={native:.3f} forward={forward:.3f} backward={backward:.3f} "
          f"total={total:.3f} world_intervals/s={1000 * d.nworld / total:.0f}")


if __name__ == "__main__":
    main()
