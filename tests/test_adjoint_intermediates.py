"""Check the analytical ABA pullback independently of kinematics and applied force models."""

import numpy as np
import opensim as osim
import opensim_oracle
import pytest
import warp as wp
from models import model_path

import bolt
from bolt._src.pipeline import forward


@pytest.fixture(scope="module")
def coupled(tmp_path_factory):
    # A nonlinear row adds a direct velocity derivative through the acceleration constraint.
    spline = osim.SimmSpline()
    for x, y in [(-2.2, 0.3), (-1.4, -0.2), (-0.6, 0.1), (0.0, 0.25), (0.4, 0.4)]:
        spline.addPoint(x, y)
    rows = [("ankle_angle_r", "subtalar_angle_r", osim.LinearFunction(0.6, 0.1), 0.5),
            ("knee_angle_l", "mtp_angle_l", spline, 1.0)]
    path = opensim_oracle.coupled_model(model_path("example_model2"), str(tmp_path_factory.mktemp("adjoint")),
                                        rows, skeleton_only=True)
    lr = bolt.load_model(model_path=path, n_worlds=4, integrator=bolt.IntegratorType.EULER_FIXED,
                         requires_visuals=False)
    m, d = lr.model, lr.data
    # These tests perturb intermediate arrays between individual Warp stages.
    if m.opt.fused:
        bolt.set_fused(m, d, False)
    m.opt.implicit_damping = True
    m.opt.implicit_friction_damping = True
    d.actual_step_size.fill_(0.001)
    rng = np.random.default_rng(42)
    d.qvel.assign(rng.normal(size=d.qvel.shape).astype(np.float32))
    seed = wp.array(rng.normal(size=d.qacc.shape).astype(np.float32), device=d.qacc.device)
    bolt.forward(m, d)
    return m, d, seed


def test_coupled_intermediate_derivatives(coupled):
    m, d, seed = coupled
    adj = bolt.allocate_adjoint(m, d, kinematics=False)
    bolt.backward(m, d, adj, seed=seed)
    rng = np.random.default_rng(43)
    for field in ("ufrc_total", "body_F", "body_gyro_force", "mob_coriolis_acc", "mob_H", "mob_phi",
                  "cst_fn_output", "qvel", "body_C_contact"):
        buf = getattr(d, field)
        x = buf.numpy().copy()
        direction = rng.normal(size=x.shape).astype(np.float32)
        if field == "body_C_contact":
            direction = (direction + direction.swapaxes(-1, -2)) * 0.5

        def evaluate(offset, buf=buf, x=x, direction=direction):
            buf.assign(x + offset * direction)
            forward.realize_articulated_body_inertia(m, d)
            forward.compute_accelerations(m, d)
            return d.qacc.numpy().astype(np.float64)

        # Acceleration is affine in forces and locally quadratic in the constraint speeds.
        # Smaller perturbations are needed for the inertia and geometric terms.
        h = {"mob_H": 0.001, "mob_phi": 0.001, "cst_fn_output": 0.005, "body_C_contact": 0.004}.get(field, 0.05)
        try:
            fd = np.sum(seed.numpy() * (evaluate(h) - evaluate(-h)), axis=1) / (2 * h)
            vjp = (direction * getattr(adj, field).numpy()).reshape(d.nworld, -1).sum(axis=1, dtype=np.float64)
            # Use a vector relative error since individual directional products can nearly cancel.
            scale = np.linalg.norm(vjp)
            assert scale > 0, field
            assert np.linalg.norm(vjp - fd) < 0.01 * scale, (field, vjp, fd)
        finally:
            evaluate(0.0)


def test_reuse_and_mask(coupled):
    m, d, seed = coupled
    adj = bolt.allocate_adjoint(m, d, kinematics=False)
    primal = [d.body_eps, d.body_zPlus, d.body_A_GB, d.qacc, d.coupler_rhs, d.coupler_GY]
    before = [buf.numpy().copy() for buf in primal]
    bolt.backward(m, d, adj, seed=seed)
    mask = np.array([False, True, True, False])
    fields = (adj.ufrc_total, adj.body_F, adj.mob_H, adj.mob_phi, adj.qvel, adj.cst_fn_output)
    reference = [buf.numpy().copy() for buf in fields]
    d.integration_done.assign(mask)
    try:
        bolt.backward(m, d, adj, seed=seed)
        for buf, ref in zip(fields, reference):
            ref[mask] = 0
            np.testing.assert_array_equal(buf.numpy(), ref)
        for buf, ref in zip(primal, before):
            np.testing.assert_array_equal(buf.numpy(), ref)
    finally:
        d.integration_done.zero_()
