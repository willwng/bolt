import argparse

import numpy as np
import warp as wp

import bolt
from bolt.benchmark.benchmark import benchmark, print_trace

arg_parser = argparse.ArgumentParser()
arg_parser.add_argument("--model", type=str, required=True)
arg_parser.add_argument("--muscle-functions", type=str)
arg_parser.add_argument("--nworld", type=int, default=1)
arg_parser.add_argument("--nstep", type=int, default=1000)
arg_parser.add_argument("--batch-size", type=int, default=1, help="Launches per sync. Values above 1 disable tracing")
arg_parser.add_argument("--warmup", type=int, default=0, help="Untimed simulation intervals before benchmarking")
arg_parser.add_argument("--accuracy", type=float, default=0.1)
arg_parser.add_argument("--fused", action="store_true")
arg_parser.add_argument("--recompile", action="store_true")
arg_parser.add_argument("--debug", action="store_true")
arg_parser.add_argument("--benchmark", action="store_true")
arg_parser.add_argument("--tree", action="store_true")
arg_parser.add_argument("--renderer", type=str, default="opengl", choices=["opengl", "tiled", "newton"])
arg_parser.add_argument("--draw-wrap", action="store_true")
args = arg_parser.parse_args()


def main():
    if args.recompile:
        wp.clear_kernel_cache()
    if args.debug:
        wp.config.mode = "debug"
    use_cuda_graphs = wp.get_device().is_cuda

    # Load the OpenSim model and muscle function paths
    load_result = bolt.load_model(
        model_path=args.model,
        n_worlds=args.nworld,
        integrator=bolt.IntegratorType.EULER_ADAPTIVE,
        requires_visuals=not args.benchmark,
        muscle_fn_path=args.muscle_functions,  # may be None
        render_kinematic_tree=args.tree,
        fused=args.fused,
    )
    m, d = load_result.model, load_result.data
    m.opt.use_inf_norm = False
    m.opt.accuracy = args.accuracy

    # Set initial joint positions here
    def qpos_id(name):
        return load_result.qpos_id_lookup[name]

    qpos = wp.to_torch(d.qpos)
    if load_result.root_free:
        qpos[:, qpos_id("pelvis_ty")] = 1.05

    # Reset sim
    d.world_reset.fill_(True)
    bolt.reset(m, d)

    dt = 1.0 / 100.0
    if not args.benchmark:  # Live render
        viewer = bolt.create_renderer(
            load_result=load_result,
            renderer_type=bolt.RendererType[args.renderer.upper()],
            draw_visuals=True,
            draw_colliders=False,
            draw_muscles=True,
            draw_body_mass=False,
            draw_beams=True,
            draw_sites=False,
            draw_wrap_geometries=args.draw_wrap,
        )
        if viewer.viewer_type in (bolt.RendererType.TILED, bolt.RendererType.NEWTON):
            viewer.setup_tiled_renderer(list(range(args.nworld)))

        # Step graph capture
        if use_cuda_graphs:
            with wp.ScopedCapture() as capture:
                bolt.step(m, d)
            graph = capture.graph

        # Simulation loop
        i = 0
        while i < args.nstep and viewer.is_running():
            if viewer.should_step():
                bolt.increment_next_time(m, d, dt)
                if use_cuda_graphs:
                    wp.capture_launch(graph)
                else:
                    bolt.step(m, d)
                i += 1

            viewer.render(m, d)
        viewer.close()

    else:
        def benchmark_fn(m: bolt.Model, d: bolt.Data, dt: float):
            bolt.increment_next_time(m, d, dt)
            bolt.step(m, d)

        for _ in range(args.warmup):
            benchmark_fn(m, d, dt)
            bolt.check_integration(d)
        n_worlds = args.nworld
        n_steps = args.nstep
        res = benchmark(fn=benchmark_fn,
                        m=m, d=d, dt=dt, nstep=n_steps,
                        event_trace=args.batch_size == 1, measure_alloc=args.batch_size == 1,
                        batch_size=args.batch_size)
        jit_time, run_time, trace, nacon, nsuccess = res
        steps = n_worlds * n_steps

        attempts = np.percentile(d.steps_attempted.numpy(), [50, 95, 99, 100])
        print(f"""
        Summary for {n_worlds} parallel rollouts

        Total JIT time: {jit_time:.2f} s
        Total simulation time: {run_time:.2f} s
        Total steps per second: {steps / run_time:,.0f}
        Total realtime factor: {steps * dt / run_time:,.2f} x
        Total time per step: {1e9 * run_time / steps:.2f} ns
        Last interval attempts per world (p50, p95, p99, max): {attempts}
        Total converged worlds: {nsuccess} / {d.nworld}""")
        if trace:
            print_trace(trace, 0, steps)


if __name__ == "__main__":
    main()
