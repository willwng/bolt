"""Rigid and compliant forces against the production contraction kernel and central differences."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
import warp as wp

from bolt._src.muscle import contraction
from bolt._src.muscle.diff_contraction import CompliantTendonForce, RigidTendonForce
from bolt.types import (
    ContractionType,
    FiberVelocityInfo,
    MuscleDynamicsInfo,
    MuscleLengthInfo,
    MuscleMetadata,
)


def _model(mixed=False):
    rows = []
    for phi in (0.0, 0.15, 0.48):
        mm = MuscleMetadata()
        mm.ignore_tendon_compliance = not mixed or phi == 0.15
        mm.max_isometric_force = 850.0
        mm.optimal_fiber_length = 0.1
        mm.optimal_pennation_angle = phi
        mm.tendon_slack_length = 0.2
        mm.min_norm_fiber_length = max(0.2, np.sin(phi) / np.sqrt(0.99))
        mm.max_norm_fiber_length = 1.8
        mm.active_force_width_scale = 1.2
        mm.strain_at_one_norm_force = 0.6
        mm.v_max = 10.0
        mm.fiber_damping = 0.1
        rows.append(mm)
    return SimpleNamespace(nmuscle=len(rows), muscle_metadata=wp.array(rows, dtype=MuscleMetadata),
                           opt=SimpleNamespace(contraction_type=ContractionType.DGF))


def _reference(m, length, speed, activation, state=None):
    shape = tuple(length.shape)
    d = SimpleNamespace(nworld=shape[0], integration_done=wp.zeros(shape[0], dtype=bool),
                        m_act=wp.from_torch(activation), m_state=wp.zeros(shape), rng_state=wp.zeros(1, dtype=wp.uint32),
                        muscle_length=wp.from_torch(length), muscle_velocity=wp.from_torch(speed),
                        muscle_length_info=wp.empty(shape, dtype=MuscleLengthInfo),
                        muscle_velocity_info=wp.empty(shape, dtype=FiberVelocityInfo),
                        muscle_dynamics_info=wp.empty(shape, dtype=MuscleDynamicsInfo))
    if state is not None:
        d.m_state = wp.from_torch(state)
    contraction.contraction_dynamics_fused(m, d)
    tension = d.muscle_dynamics_info.numpy()["tendon_force"].copy()
    if state is None:
        return tension
    md = m.muscle_metadata.numpy()
    rate = d.muscle_velocity_info.numpy()["fiber_velocity"] / md["optimal_fiber_length"]
    rate[:, md["ignore_tendon_compliance"] != 0] = 0.0
    return tension, rate


def test_rigid_force():
    m = _model()
    op = RigidTendonForce(m)

    def batch(values):
        return torch.tensor(values, dtype=torch.float32, device=op.device)[:, None].repeat(1, m.nmuscle)

    # Slack, shortening, lengthening, upper clamp and compression.
    inputs = [batch([0.17, 0.268, 0.299, 0.318, 0.42, 0.287]),
              batch([-0.3, -0.1, 0.0, 0.4, 0.2, -2.0]),
              batch([0.4, 0.25, 0.5, 0.7, 0.7, 0.02])]
    reference = _reference(m, *inputs)
    force = op(*(x.requires_grad_() for x in inputs))
    np.testing.assert_allclose(force.detach().cpu().numpy(), reference, rtol=2e-6, atol=1e-5)
    assert torch.all(force[-1] == 0)

    # The force law is diagonal in (world, muscle), so three pairs of probes check every partial.
    seed = torch.linspace(-1.0, 1.0, force.numel(), device=op.device).reshape_as(force)
    grads = torch.autograd.grad(force, inputs, seed)
    with torch.no_grad():
        for i, h in enumerate((1e-4, 1e-3, 1e-3)):
            plus, minus = inputs.copy(), inputs.copy()
            plus[i], minus[i] = inputs[i] + h, inputs[i] - h
            fd = (op(*plus) - op(*minus)) * seed / (2 * h)
            torch.testing.assert_close(grads[i], fd, rtol=0.004, atol=0.15)
        assert torch.all(grads[0][[0, 4]] == 0)
        assert torch.all(grads[1][0] == 0)
        assert all(torch.all(g[-1] == 0) for g in grads)


def test_rigid_force_rejects_unsupported_models():
    m = _model()
    m.opt.contraction_type = ContractionType.MILLARD
    with pytest.raises(NotImplementedError, match="DGF"):
        RigidTendonForce(m)
    m.opt.contraction_type = ContractionType.DGF
    m.muscle_metadata.zero_()
    with pytest.raises(ValueError, match="rigid"):
        RigidTendonForce(m)


def test_compliant_mixed_force_and_rate():
    m = _model(mixed=True)
    op = CompliantTendonForce(m)

    def batch(values):
        return torch.tensor(values, dtype=torch.float32, device=op.device)[:, None].repeat(1, m.nmuscle)

    # Each elastic muscle starts at a known tendon strain, including both tendon force clamps.
    state = batch([0.84, 1.0, 1.08, 1.14, 0.92])
    width = torch.sin(torch.tensor([0.0, 0.15, 0.48], device=op.device))
    length = 0.1 * torch.sqrt(state.square() - width.square()) + 0.2 * batch([0.95, 1.02, 1.03, 1.05, 1.13])
    inputs = [length, batch([0.0, -0.25, 0.2, -0.05, 0.12]), batch([0.22, 0.43, 0.54, 0.8, 0.66]), state]
    refs = _reference(m, *inputs)
    outputs = op(*(x.requires_grad_() for x in inputs))
    for out, ref in zip(outputs, refs):
        np.testing.assert_allclose(out.detach().cpu().numpy(), ref, rtol=2e-6, atol=1e-5)
    assert torch.all(outputs[1][:, 1] == 0)
    assert torch.all(outputs[0][0, [0, 2]] == 0)

    for k, out in enumerate(outputs):
        grads = torch.autograd.grad(out.sum(), inputs, retain_graph=k == 0)
        with torch.no_grad():
            for i, h in enumerate((1e-5, 1e-3, 1e-3, 1e-4)):
                plus, minus = inputs.copy(), inputs.copy()
                plus[i], minus[i] = inputs[i] + h, inputs[i] - h
                fd = (op(*plus)[k] - op(*minus)[k]) / (2 * h)
                torch.testing.assert_close(grads[i], fd, rtol=0.01, atol=0.15)
            assert torch.all(grads[1][:, [0, 2]] == 0)
            assert torch.all(grads[3][:, 1] == 0)


def test_pinned_fiber_and_damping_guard():
    m = _model(mixed=True)
    op = CompliantTendonForce(m)
    state = torch.tensor(m.muscle_metadata.numpy()["min_norm_fiber_length"].copy(), device=op.device)[None, :]
    length = torch.full_like(state, 0.1, requires_grad=True)
    activation = torch.full_like(state, 0.6, requires_grad=True)
    _, rate = op(length, torch.zeros_like(length), activation, state)
    assert torch.all(rate == 0)
    assert all(torch.all(g == 0) for g in torch.autograd.grad(rate.sum(), (length, activation)))
    md = m.muscle_metadata.numpy().copy()
    md["fiber_damping"][0] = 0.0
    m.muscle_metadata.assign(md)
    with pytest.raises(ValueError, match="positive minimum activation"):
        CompliantTendonForce(m)


def test_undamped_inverse():
    m = _model(mixed=True)
    md = m.muscle_metadata.numpy().copy()
    md["fiber_damping"][0] = 0.0
    md["min_activation"][0] = .01
    m.muscle_metadata.assign(md)
    op = CompliantTendonForce(m)
    args = [torch.full((2, m.nmuscle), x, device=op.device) for x in (.304, .1, .5, 1.)]
    refs = _reference(m, *args)
    args[2].requires_grad_()
    tension, rate = op(*args)
    for out, ref in zip((tension, rate), refs):
        np.testing.assert_allclose(out.detach().cpu().numpy(), ref, rtol=1e-5, atol=1e-5)
    grad, = torch.autograd.grad(rate[:, 0].sum(), args[2])
    with torch.no_grad():
        def probe(h):
            return op(args[0], args[1], args[2] + h, args[3])[1][:, 0]
        torch.testing.assert_close(grad[:, 0], (probe(.001) - probe(-.001)) / .002, rtol=.002, atol=.001)

    # The inverse velocity is finite even though its square overflows float32.
    with torch.no_grad():
        args[0][:, 0] = .3093
        args[2][:, 0] = .05
    tension, rate = op(*args)
    assert torch.isfinite(rate[:, 0]).all() and (rate[:, 0] > 1.e20).all()
    grad, = torch.autograd.grad(rate[:, 0].sum(), args[2], retain_graph=True)
    assert torch.isfinite(grad).all() and (grad[:, 0] < 0).all()
    grad, = torch.autograd.grad(tension[:, 0].sum(), args[2])
    assert (grad == 0).all()


def test_pinned_fiber_richardson_gate():
    from bolt._src.muscle.diff_fiber import FiberCoefficients

    m = _model(mixed=True)
    op = CompliantTendonForce(m)
    length, speed, a, adot, fiber = [
        torch.full((1, m.nmuscle), x, device=op.device) for x in (.304, .1, .5, 0., 1.)]
    length[0, 0], fiber[0, 0] = .22001, .2
    tension, rate = op(length, speed, a, fiber)
    assert tension[0, 0] > 0 and rate[0, 0] == 0
    jac, drift, kink = FiberCoefficients.apply(m.muscle_metadata, length, speed, a, adot, fiber, rate)
    assert jac[0, 0] == drift[0, 0] == 0
    assert kink[0, 0] == 0  # Forward only marks tendon force clamps.


def test_stiff_fiber_update_gradient():
    from bolt._src.muscle.diff_fiber import FiberCoefficients

    m = _model(mixed=True)
    op = CompliantTendonForce(m)
    inputs = [torch.full((2, m.nmuscle), value, device=op.device, requires_grad=True)
              for value in (.304, .1, .5, 2., 1.)]
    h = .002

    def update(length, speed, a, adot, fiber):
        _, rate = op(length, speed, a, fiber)
        jac, drift, _ = FiberCoefficients.apply(m.muscle_metadata, length, speed, a, adot, fiber, rate)
        assert (-h * jac > .5).any()
        return (rate + h * drift) / (1 - h * jac)

    grads = torch.autograd.grad(update(*inputs).sum(), inputs)
    with torch.no_grad():
        for i, eps in enumerate((1e-5, .01, .001, .1, .0001)):
            plus, minus = inputs.copy(), inputs.copy()
            plus[i], minus[i] = inputs[i] + eps, inputs[i] - eps
            fd = (update(*plus) - update(*minus)) / (2 * eps)
            torch.testing.assert_close(grads[i], fd, rtol=.015, atol=.002)
