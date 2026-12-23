"""Backpropagate a short feedback policy through compliant fibers and foot contact.

Run with python -m examples.train_compliant_contact from the repository root.
Add --adaptive to differentiate through accepted adaptive Euler steps.
Use --adaptive --fused for CUDA graph recording and replay.
"""
import argparse

import torch

import bolt
import bolt.differentiable as dbolt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adaptive", action="store_true")
    parser.add_argument("--fused", action="store_true")
    args = parser.parse_args()
    adaptive = args.adaptive
    if args.fused and not adaptive:
        parser.error("--fused requires --adaptive")
    method = bolt.IntegratorType.EULER_ADAPTIVE if adaptive else bolt.IntegratorType.EULER_FIXED
    lr = bolt.load_model("data/models/example_model.osim", 8, method,
                         False, "data/models/example_model_fn.xml", fused=args.fused)
    m, d = lr.model, lr.data
    bolt.joint_positions(d)[:, lr.qpos_id_lookup["pelvis_ty"]] = 1.033
    d.m_act.fill_(.12)
    d.world_reset.fill_(True)
    bolt.reset(m, d)
    sim = dbolt.Simulator(m, d.nworld)
    initial = sim.state(d)
    hip = lr.dof_id_lookup["hip_flexion_r"]
    target = torch.linspace(-.15, .15, d.nworld, device=initial.q.device)
    policy = torch.nn.Linear(2, m.nmuscle, device=target.device)
    torch.nn.init.zeros_(policy.weight)
    torch.nn.init.constant_(policy.bias, -1.)
    optimizer = torch.optim.Adam(policy.parameters(), lr=.1)
    for i in range(10):
        state = initial
        integrator_state = None  # Start a fresh adaptive clock and step-size history for this rollout.
        for _ in range(2):
            observation = torch.stack((state.v[:, hip], target * 10), dim=1)
            excitation = policy(observation).sigmoid()
            if adaptive:
                state, schedule = sim.adaptive_step(state, excitation, .0005, integrator_state=integrator_state)
                integrator_state = schedule.integrator_state
            else:
                for _ in range(5):
                    state = sim.step(state, excitation, .0001)
        loss = (state.v[:, hip] - target).square().mean()
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        print(f"Iteration {i + 1:2d}    mean squared hip speed error {loss.item():.6f}")


if __name__ == "__main__":
    main()
