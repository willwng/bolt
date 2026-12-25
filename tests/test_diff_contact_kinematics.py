"""Arbitrary pose and spatial velocity cotangents on a branched multibody model."""

import opensim_oracle
import torch
import warp as wp
from models import FN_PATH_MODEL, model_path

from bolt._src.contact.diff_kinematics import ContactKinematics
from bolt._src.pipeline import forward


def test_contact_kinematics(load_case):
    case = load_case(model_path(FN_PATH_MODEL))
    m, d = case.m, case.d
    case.set_states(*opensim_oracle.random_states(case.osim_model, d.nworld, seed=7, max_rotation=1.1))
    forward.realize_position(m, d)
    forward.realize_velocity(m, d)
    fk = ContactKinematics(m, d.nworld)
    q, v = [wp.to_torch(x).clone().requires_grad_() for x in (d.qpos, d.qvel)]
    outputs = fk(q, v)
    for x, expected in zip(outputs, (d.mob_X_GB, d.body_V_GB)):
        torch.testing.assert_close(x, wp.to_torch(expected))
    rng = torch.Generator(device=q.device).manual_seed(18)

    def random(x):
        return torch.rand(x.shape, device=q.device, generator=rng) - .5

    dq, dv = random(q), random(v)
    # Reuse workspace for other states before backward to verify replay.
    with torch.no_grad():
        h = .002
        plus, minus = fk(q + h * dq, v + h * dv), fk(q - h * dq, v - h * dv)
    seeds = [random(x) for x in outputs]
    for indices in [(0,), (1,), (0, 1)]:
        loss = sum((outputs[i] * seeds[i]).sum() for i in indices)
        gq, gv = torch.autograd.grad(loss, (q, v), retain_graph=True)
        pred = (gq * dq).sum(1) + (gv * dv).sum(1)
        fd = sum(((plus[i] - minus[i]) * seeds[i]).sum((1, 2)) for i in indices) / (2 * h)
        torch.testing.assert_close(pred, fd, atol=.003, rtol=.002)
        if indices == (0,):
            assert torch.count_nonzero(gv) == 0
