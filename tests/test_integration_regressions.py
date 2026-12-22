"""Analytic checks independent of the other Bolt integrators."""
import dataclasses
from pathlib import Path

import numpy as np
import pytest
import warp as wp

import bolt

I = bolt.IntegratorType
BALL_PATH = Path(__file__).with_name("free_body.osim")


def ball(integrator, n=1, height=2.0):
    lr = bolt.load_model(str(BALL_PATH), n, integrator, requires_visuals=False)
    d = lr.data
    q = d.qpos.numpy().copy()
    q[:, lr.qpos_id_lookup["ball_ty"]] = height
    d.qpos.assign(q)
    d.world_reset.fill_(True)
    bolt.reset(lr.model, d)
    return lr


@pytest.mark.parametrize("integrator", [I.RK4_FIXED, I.RK_MERSON_ADAPTIVE])
def test_constant_spin(integrator):
    errors = []
    for n in (1, 2, 4):
        lr = ball(integrator)
        m, d = lr.model, lr.data
        assert bolt.get_qpos_num(m, 1).item() == 7
        d.qvel.assign(np.array([[100, 0, 0, 0, 0, 0]], np.float32))
        bolt.rollout(m, d, 0.01 / n, n)
        bolt.check_integration(d)
        q = d.qpos.numpy()[0, :4].astype(float)
        np.testing.assert_allclose(np.linalg.norm(q), 1.0, atol=2e-7)
        errors.append(abs(1 - 2 * np.arctan2(q[0], q[3])))
        if n == 1 and integrator == I.RK_MERSON_ADAPTIVE:
            assert d.error.numpy()[0] > 0
    assert errors[0] < 1e-3
    assert errors[0] > 8 * errors[1] and errors[1] > 8 * errors[2], errors


def test_constant_speed_long_clock():
    lr = ball(I.EULER_ADAPTIVE, 4)
    d = lr.data
    d.qvel.assign(np.tile(np.array([0, 0, 0, 1, 0, 0], np.float32), (4, 1)))
    start = np.array([0, 1, 16, 128], dtype=np.float64)
    d.time.assign(start)
    d.step_size.assign(np.array([1e-6, 1e-7, 1e-6, 1e-5], np.float32))
    bolt.rollout(lr.model, d, 0.001, 1)
    bolt.check_integration(d)
    np.testing.assert_allclose(d.time.numpy() - start, 0.001, atol=1e-12)
    np.testing.assert_allclose(d.qpos.numpy()[:, 4], 0.001, rtol=1e-6)


@pytest.mark.parametrize("use_inf_norm", [False, True])
def test_failure_at_floor_is_per_world(use_inf_norm):
    lr = ball(I.EULER_ADAPTIVE, 4)
    m, d = lr.model, lr.data
    bolt.set_gravity(m, wp.vec3())
    m.opt.use_inf_norm = use_inf_norm
    m.opt.min_step_size = 0.01
    m.opt.accuracy = 1e-5
    v = np.zeros((4, 6), dtype=np.float32)
    v[0, 0] = 1000
    v[1, 0] = np.nan
    v[2, 0] = np.inf
    d.qvel.assign(v)
    q = d.qpos.numpy().copy()
    bolt.rollout(m, d, 0.01, 2)
    np.testing.assert_array_equal(d.integration_failed.numpy(), [True, True, True, False])
    np.testing.assert_array_equal(d.qpos.numpy()[:3], q[:3])
    np.testing.assert_allclose(d.time.numpy(), [0, 0, 0, 0.02])
    with pytest.raises(RuntimeError, match="3 world"):
        bolt.check_integration(d)
    d.qvel.zero_()
    d.world_reset.assign(np.array([True, False, True, False]))
    bolt.reset(m, d)
    np.testing.assert_array_equal(d.integration_failed.numpy(), [False, True, False, False])


@pytest.mark.parametrize("integrator", [I.EULER_ADAPTIVE, I.RK_MERSON_ADAPTIVE])
def test_invalid_or_stalled_target(integrator):
    lr = ball(integrator, 4)
    m, d = lr.model, lr.data
    d.time.assign(np.array([0, 0, 1e16, 0], np.float64))
    d.next_time.assign(np.array([np.nan, -1, 1e16 + 2, 0.001], np.float64))
    q = d.qpos.numpy().copy()
    bolt.step(m, d)
    np.testing.assert_array_equal(d.integration_failed.numpy(), [True, True, True, False])
    np.testing.assert_array_equal(d.qpos.numpy()[:3], q[:3])
    np.testing.assert_array_equal(d.time.numpy(), [0, 0, 1e16, 0.001])


def test_fixed_damping_uses_new_interval():
    lr = ball(I.EULER_FIXED)
    m, d = lr.model, lr.data
    m.dof_damping.fill_(43)
    m.opt.implicit_damping = True
    d.qvel.assign(np.array([[0, 0, 0, 1, 0, 0]], np.float32))
    d.world_reset.fill_(True)
    bolt.reset(m, d)
    velocity = 1.0
    for dt in [0.001, 0.002, 0.0005]:
        bolt.increment_next_time(m, d, dt)
        bolt.step(m, d)
        velocity /= 1 + 100 * dt
        np.testing.assert_allclose(d.qvel.numpy()[0, 3], velocity, rtol=2e-6)


def test_repacked_colliders_are_realized_and_have_capacity():
    lr = ball(I.EULER_FIXED, 8, height=0.109)
    m, d = lr.model, lr.data
    original = bolt.grf(d).cpu().numpy().copy()
    assert original[0, 1] > 0
    sphere = lr.colliders[1]
    lr.colliders.extend(dataclasses.replace(sphere, name=f"copy{i}") for i in range(64))
    bolt.update_colliders(lr)
    assert d.naconmax >= 520
    assert d.ncollision.numpy()[0] == d.nacon.numpy()[0] == 520
    np.testing.assert_allclose(bolt.grf(d).cpu().numpy(), 65 * original, rtol=2e-6)
    bolt.increment_next_time(m, d, 1e-5)
    bolt.step(m, d)
    np.testing.assert_allclose(d.qvel.numpy()[:, 4], (65 * original[:, 1] / 0.43 - 9.80665) * 1e-5, rtol=3e-6)


@pytest.mark.parametrize("integrator", [I.RK4_FIXED, I.RK_MERSON_ADAPTIVE])
def test_free_symmetric_top(tmp_path, integrator):
    """Torque-free precession has an exact solution even with a changing spin axis."""
    import xml.etree.ElementTree as ET

    from scipy.spatial.transform import Rotation

    tree = ET.parse(str(BALL_PATH))
    tree.find(".//Body/inertia").text = "0.003 0.003 0.0045 0 0 0"
    path = tmp_path / "top.osim"
    tree.write(path)
    lr = bolt.load_model(str(path), 1, integrator, requires_visuals=False)
    d = lr.data
    q = d.qpos.numpy().copy()
    q[:, lr.qpos_id_lookup["ball_ty"]] = 2.0
    d.qpos.assign(q)
    d.qvel.assign(np.array([[60, 0, 80, 0, 0, 0]], np.float32))
    duration = 0.01
    bolt.rollout(lr.model, d, duration / 8, 8)
    bolt.check_integration(d)

    # Precess about the constant world angular momentum, then spin about body z.
    precession = Rotation.from_rotvec(np.array([60, 0, 1.5 * 80]) * duration)
    spin = Rotation.from_rotvec(np.array([0, 0, (1 - 1.5) * 80]) * duration)
    actual = Rotation.from_quat(d.qpos.numpy()[0, :4])
    assert (actual.inv() * precession * spin).magnitude() < 1e-5
    np.testing.assert_allclose(d.qvel.numpy()[0, :3], precession.apply([60, 0, 80]), atol=1e-3)
