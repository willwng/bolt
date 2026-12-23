"""Directional checks of Warp's kinematics pullback, including nonlinear CustomJoints."""

import numpy as np
import opensim_oracle
import pytest
from models import MODEL_NAMES, model_path

import bolt
from bolt._src.kinematics.adjoint import backward_kinematics
from bolt._src.pipeline import forward


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_custom_joint_vjp(load_case, name):
    case = load_case(model_path(name))
    m, d = case.m, case.d
    case.set_states(*opensim_oracle.random_states(case.osim_model, d.nworld, seed=5, max_rotation=1.1))
    q, v = d.qpos.numpy().copy(), d.qvel.numpy().copy()
    # Keep high-order patella polynomial evaluations near neutral. At large
    # inputs fp32 cancellation in f'' overwhelms the finite difference.
    if m.npolyfn:
        adr = m.poly_fn_qpos_adr.numpy()
        q[:, adr] = np.clip(q[:, adr], -.45, .45)
    rng = np.random.default_rng(72)
    adj = bolt.allocate_adjoint(m, d)
    fields = ("mob_phi", "mob_H", "body_gyro_force", "mob_coriolis_acc", "cst_fn_output")
    seeds = {}
    for field in fields:
        x = getattr(adj, field)
        seeds[field] = rng.normal(size=x.numpy().shape).astype(np.float32)
        x.assign(seeds[field])

    def evaluate(qpos, qvel):
        d.qpos.assign(qpos)
        d.qvel.assign(qvel)
        forward.realize_position(m, d)
        forward.realize_velocity(m, d)
        return sum((getattr(d, k).numpy().astype(np.float64) * seed).reshape(d.nworld, -1).sum(axis=1)
                   for k, seed in seeds.items())

    evaluate(q, v)
    backward_kinematics(m, d, adj, adj.scratch.kinematics)
    for state, grad in ((q, adj.qpos), (v, adj.qvel)):
        direction = rng.uniform(-1, 1, state.shape).astype(np.float32)
        pred = (grad.numpy() * direction).sum(axis=1)
        dq, dv = (direction, 0) if state is q else (0, direction)
        h = 0.001
        fd = (evaluate(q + h * dq, v + h * dv) - evaluate(q - h * dq, v - h * dv)) / (2 * h)
        np.testing.assert_allclose(pred, fd, atol=.012, rtol=.002)
    evaluate(q, v)
