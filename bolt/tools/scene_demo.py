"""
A scene in every world (bolt.load_scene): copies of a model ("agent") side by side along z, with random muscle
excitations, and a ball dropped in front of them. Renders them, or times the step with --benchmark.

    python -m bolt.tools.scene_demo --model data/models/hamner_model.osim --nagent 2 --gap 0.4
    python -m bolt.tools.scene_demo --model data/models/hamner_model.osim --nworld 4096 --no-ball --benchmark
"""
import argparse

import numpy as np
import warp as wp

import bolt
from bolt.benchmark.benchmark import benchmark, print_trace

arg_parser = argparse.ArgumentParser()
arg_parser.add_argument("--model", type=str, required=True)
arg_parser.add_argument("--muscle-functions", type=str)
arg_parser.add_argument("--nagent", type=int, default=2)
arg_parser.add_argument("--nworld", type=int, default=1)
arg_parser.add_argument("--nstep", type=int, default=1000)
arg_parser.add_argument("--gap", type=float, default=1.0, help="distance (m) between neighboring agents' pelvises")
arg_parser.add_argument("--pelvis-height", type=float, default=1.05)
arg_parser.add_argument("--no-collide", action="store_true", help="agents pass through each other and the ball")
arg_parser.add_argument("--no-ball", action="store_true")
arg_parser.add_argument("--ball-model", type=str, default="data/models/ball.osim")
arg_parser.add_argument("--ball-position", type=float, nargs=3, default=(0.5, 1.0, 0.0), help="x y z (m)")
arg_parser.add_argument("--accuracy", type=float, default=0.1)
arg_parser.add_argument("--renderer", type=str, default="newton", choices=["opengl", "tiled", "newton"])
arg_parser.add_argument("--benchmark", action="store_true")
args = arg_parser.parse_args()


def main():
    use_cuda_graphs = wp.get_device().is_cuda
    objects = [bolt.SceneObject("agent", args.model, args.muscle_functions, count=args.nagent,
                                collide_with_others=not args.no_collide)]
    if not args.no_ball:
        objects.append(bolt.SceneObject("ball", args.ball_model, collide_with_others=not args.no_collide))
    load_result = bolt.load_scene(
        bolt.Scene(tuple(objects)),
        n_worlds=args.nworld,
        integrator=bolt.IntegratorType.EULER_ADAPTIVE,
        requires_visuals=not args.benchmark,
    )
    m, d = load_result.model, load_result.data
    agents = load_result.groups["agent"]
    m.opt.use_inf_norm = False
    m.opt.accuracy = args.accuracy
    print(f"{list(load_result.objects)}: {m.nbody} bodies, {m.nq} qpos, {m.nmuscle} muscles, {m.ngeom} colliders, "
          f"{m.nxn_geom_pair_filtered.shape[0]} candidate collider pairs")

    # Each agent standing, side by side along z, and the ball in the air
    qpos = d.qpos.numpy().copy()
    for a, agent in enumerate(agents.copies):
        q = qpos[:, agent.qpos]
        q[:, agent.qpos_id_lookup["pelvis_ty"]] = args.pelvis_height
        q[:, agent.qpos_id_lookup["pelvis_tz"]] = (a - 0.5 * (len(agents.copies) - 1)) * args.gap
    if not args.no_ball:
        ball = load_result.objects["ball"]
        q = qpos[:, ball.qpos]
        for coordinate, value in zip(("ball_tx", "ball_ty", "ball_tz"), args.ball_position):
            q[:, ball.qpos_id_lookup[coordinate]] = value
    d.qpos.assign(qpos)
    d.world_reset.fill_(True)
    bolt.reset(m, d)

    rng = np.random.default_rng(0)

    def new_excitations():
        d.m_excitations.assign(rng.uniform(0.0, 0.3, size=(d.nworld, m.nmuscle)).astype(np.float32))

    dt = 1.0 / 100.0
    if args.benchmark:
        def benchmark_fn(m: bolt.Model, d: bolt.Data, dt: float):
            bolt.increment_next_time(m, d, dt)
            bolt.step(m, d)

        new_excitations()
        jit_time, run_time, trace, nacon, nsuccess = benchmark(fn=benchmark_fn, m=m, d=d, dt=dt, nstep=args.nstep,
                                                               event_trace=True, measure_alloc=True)
        steps = d.nworld * args.nstep
        print(f"""
        Summary for {d.nworld} worlds of {len(agents.copies)} agents

        Total JIT time: {jit_time:.2f} s
        Total simulation time: {run_time:.2f} s
        World steps per second: {steps / run_time:,.0f}
        Agent steps per second: {len(agents.copies) * steps / run_time:,.0f}
        Mean attempts per step: {bolt.steps_attempted(d).float().mean().item():.2f} (last step)
        Total converged worlds: {nsuccess} / {d.nworld}""")
        print_trace(trace, 0, steps)
        return

    viewer = bolt.create_renderer(
        load_result=load_result,
        renderer_type=bolt.RendererType[args.renderer.upper()],
        draw_visuals=True,
        draw_colliders=False,
        draw_muscles=True,
        draw_body_mass=False,
        draw_beams=True,
        draw_sites=False,
    )
    if viewer.viewer_type in (bolt.RendererType.TILED, bolt.RendererType.NEWTON):
        viewer.setup_tiled_renderer(list(range(args.nworld)))
    if use_cuda_graphs:
        with wp.ScopedCapture() as capture:
            bolt.step(m, d)

    i = 0
    while i < args.nstep and viewer.is_running():
        if viewer.should_step():
            if i % 10 == 0:
                new_excitations()
            bolt.increment_next_time(m, d, dt)
            if use_cuda_graphs:
                wp.capture_launch(capture.graph)
            else:
                bolt.step(m, d)
            i += 1
        viewer.render(m, d)
    viewer.close()


if __name__ == "__main__":
    main()
