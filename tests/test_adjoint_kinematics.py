"""Directional checks of Warp's kinematics pullback, including nonlinear CustomJoints."""

import numpy as np
import opensim_oracle
import pytest
import warp as wp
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


@pytest.mark.skipif(not wp.is_cuda_available(), reason="CUDA required for fused pullbacks")
@pytest.mark.parametrize("name", [*MODEL_NAMES, "extra_joints"])
def test_fused_kinematics_vjp(load_case, name, tmp_path):
    from dataclasses import replace

    from bolt._src.kinematics.adjoint import allocate_kinematics_scratch, kinematics_vjp

    if name == "extra_joints":
        from models import extra_bodies_model, joint_types_model
        from test_fused import _make_beam

        # More than a warp of bodies plus universal, gimbal, beam, ball and ellipsoid joints.
        case = load_case(extra_bodies_model(str(tmp_path), joint_types_model(str(tmp_path))))
        _make_beam(case.load_result)
    else:
        case = load_case(model_path(name))
    m, d = case.m, case.d
    case.set_states(*opensim_oracle.random_states(case.osim_model, d.nworld, seed=38, max_rotation=1.1))
    forward.realize_position(m, d)
    forward.realize_velocity(m, d)
    rng = np.random.default_rng(881)
    fused = replace(m, opt=replace(m.opt, fused=True))
    ref = bolt.allocate_adjoint(m, d)
    got = bolt.allocate_adjoint(fused, d)
    assert set(got.scratch.kinematics.buffers) == {"qpos", "qvel"}
    mask = np.arange(d.nworld) % 5 == 2
    d.integration_done.assign(mask)
    try:
        inertia = ref.body_Mk_G.numpy().copy()
        for key in ("p", "G"):
            inertia[key] = rng.normal(size=inertia[key].shape)
        ref.body_Mk_G.assign(inertia)
        got.body_Mk_G.assign(inertia)
        for field in ("mob_phi", "mob_H", "body_gyro_force", "mob_coriolis_acc", "cst_fn_output", "qvel"):
            x = getattr(ref, field)
            seed = rng.normal(size=x.numpy().shape).astype(np.float32)
            seed[mask] = 0
            x.assign(seed)
            getattr(got, field).assign(seed)
        direct_speed = got.qvel.numpy().copy()
        for model, adj in ((m, ref), (fused, got)):
            backward_kinematics(model, d, adj, adj.scratch.kinematics)
        for field in ("qpos", "qvel"):
            actual, expected = getattr(got, field).numpy(), getattr(ref, field).numpy()
            np.testing.assert_allclose(actual, expected, atol=1e-4, rtol=1e-4)
            assert not actual[mask].any()

        work = [allocate_kinematics_scratch(model, d, velocity_only=True) for model in (m, fused)]
        motion = {"mob_X_GB": wp.empty_like(d.mob_X_GB), "body_V_GB": wp.empty_like(d.body_V_GB)}
        for x in motion.values():
            x.assign(rng.normal(size=x.numpy().shape).astype(np.float32))
        for seeds in (motion, {"mob_X_GB": motion["mob_X_GB"]}, {"body_V_GB": motion["body_V_GB"]}):
            reference, actual = [kinematics_vjp(s, seeds) for s in work]
            for field in ("qpos", "qvel"):
                np.testing.assert_allclose(actual[field].numpy(), reference[field].numpy(), atol=1e-4, rtol=1e-4)
        # The shared adaptive stage adds contact motion seeds to the ABA
        # seeds in one sweep. Compare with two independent Warp traversals.
        contact = kinematics_vjp(work[0], motion)
        got.qvel.assign(direct_speed)
        backward_kinematics(fused, d, got, got.scratch.kinematics, motion=tuple(motion.values()))
        for field in ("qpos", "qvel"):
            expected = getattr(ref, field).numpy() + contact[field].numpy()
            np.testing.assert_allclose(getattr(got, field).numpy(), expected, atol=1e-4, rtol=1e-4)
        assert not got.scratch.kinematics.stages
        assert not work[1].stages
    finally:
        d.integration_done.zero_()
