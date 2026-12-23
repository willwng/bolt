"""Compare captured Warp and native CUDA kinematics pullbacks on the same inputs."""
import argparse
from dataclasses import replace
from statistics import median

import torch
import warp as wp

import bolt
from bolt._src.kinematics.adjoint import allocate_kinematics_scratch, kinematics_vjp
from bolt._src.torch_util import torch_scope


def capture(m, d, seeds, contact):
    scratch = allocate_kinematics_scratch(m, d, velocity_only=contact)
    for _ in range(3):
        result = kinematics_vjp(scratch, seeds)
    with wp.ScopedCapture() as graph:
        kinematics_vjp(scratch, seeds)
    return graph.graph, [wp.to_torch(result[name]).clone() for name in ("qpos", "qvel")], scratch


def measure(graph, iterations):
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    for _ in range(iterations):
        wp.capture_launch(graph)
    end.record()
    end.synchronize()
    return 1000 * start.elapsed_time(end) / iterations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worlds", type=int, default=1024)
    parser.add_argument("--iterations", type=int, default=100)
    args = parser.parse_args()
    if not wp.is_cuda_available() or min(args.worlds, args.iterations) <= 0:
        parser.error("Requires CUDA and positive worlds and iterations")
    lr = bolt.load_model("data/models/example_model.osim", args.worlds, bolt.IntegratorType.EULER_ADAPTIVE,
                         False, "data/models/example_model_fn.xml", fused=False)
    m, d = lr.model, lr.data
    torch.cuda.synchronize()
    torch.manual_seed(42)
    # Capture requires a non-default stream shared by Warp and Torch.
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream), torch_scope(stream.device):
        wp.to_torch(d.qvel).normal_(std=.2)
        bolt.forward(m, d)
        adj = bolt.allocate_adjoint(m, d, kinematics=False)
        wp.to_torch(adj.qacc).normal_()
        bolt.backward(m, d, adj)
        full = {name: getattr(adj, name) for name in ("mob_H", "mob_phi", "body_Mk_G", "body_gyro_force",
                                                    "mob_coriolis_acc", "cst_fn_output", "qvel")}
        motion = {"mob_X_GB": wp.empty_like(d.mob_X_GB), "body_V_GB": wp.empty_like(d.body_V_GB)}
        for seed in motion.values():
            wp.to_torch(seed).normal_()
        fused = replace(m, opt=replace(m.opt, fused=True))
        for label, seeds in (("dynamics", full), ("contact", motion)):
            # Keep both workspaces alive until all graph replays complete.
            runs = [capture(model, d, seeds, seeds is motion) for model in (m, fused)]
            for ref, got in zip(runs[0][1], runs[1][1]):
                torch.testing.assert_close(got, ref, atol=5e-5 * max(1., ref.abs().max().item()), rtol=5e-5)
            samples = [[measure(graph, args.iterations) for graph, _, _ in runs] for _ in range(9)]
            warp, cuda = map(median, zip(*samples))
            print(f"{label} worlds={d.nworld} Warp={warp:.2f} us CUDA={cuda:.2f} us speedup={warp / cuda:.2f}x")


if __name__ == "__main__":
    main()
