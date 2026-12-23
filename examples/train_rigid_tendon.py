"""Train a linear policy to control elbow speed through 136 muscle excitations.

Run from the Bolt repository root with python -m examples.train_rigid_tendon.
This short, contact-free rollout checks gradients through muscle dynamics.
"""
import torch

import bolt
import bolt.differentiable as dbolt


def main():
    lr = bolt.load_model("data/models/example_model.osim", 8, bolt.IntegratorType.EULER_FIXED,
                         False, "data/models/example_model_fn.xml")
    m, d = lr.model, lr.data
    sim = dbolt.RigidTendonDynamics(m, d.nworld)
    q0 = bolt.joint_positions(d).clone()
    q0[:, lr.qpos_id_lookup["pelvis_ty"]] = 2.0
    v0 = bolt.joint_velocities(d).clone()
    a0 = q0.new_full((d.nworld, m.nmuscle), .1)
    joint = lr.dof_id_lookup["elbow_flex_r"]
    target = torch.linspace(-.15, .15, d.nworld, device=q0.device)
    policy = torch.nn.Linear(2, m.nmuscle, device=q0.device)
    torch.nn.init.zeros_(policy.weight)
    torch.nn.init.constant_(policy.bias, -2.)
    opt = torch.optim.Adam(policy.parameters(), lr=.15)

    for i in range(12):
        q, v, a = q0, v0, a0
        obs = torch.stack((v[:, joint], target * 10), dim=1)
        excitation = policy(obs).sigmoid()
        # One 2 ms control interval. Activation changes before it affects force.
        for _ in range(8):
            q, v, a = sim.step(q, v, a, excitation, .00025)
        loss = (v[:, joint] - target).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        print(f"Iteration {i + 1:2d}    mean squared speed error {loss.item():.6f}")


if __name__ == "__main__":
    main()
