"""Check differentiable polynomial muscle paths against Warp and finite differences."""

import pytest
import torch
import warp as wp
from models import FN_PATH_FILE, FN_PATH_MODEL, model_path

from bolt._src.muscle.diff_paths import PolynomialPaths
from bolt._src.muscle.function_path import muscle_fn_path


def test_polynomial_paths(load_case):
    case = load_case(model_path(FN_PATH_MODEL), FN_PATH_FILE)
    m, d = case.m, case.d
    paths = PolynomialPaths(m)
    gen = torch.Generator(device=paths.device).manual_seed(71)
    q, qdot = (torch.rand((d.nworld, m.nq), device=paths.device, generator=gen) - .5 for _ in range(2))
    q[0].zero_()
    d.qpos.assign(wp.from_torch(q))
    d.qdot.assign(wp.from_torch(qdot))
    muscle_fn_path(m, d)
    reference = (d.muscle_length, d.muscle_velocity, d.muscle_moment_arm)
    for y, expected in zip(paths.evaluate(q, qdot), reference):
        torch.testing.assert_close(y, wp.to_torch(expected), atol=1e-6, rtol=2e-5)

    q = q.double().requires_grad_()
    qdot = qdot.double().requires_grad_()
    length, velocity, arms = paths.evaluate(q, qdot)
    grad, = torch.autograd.grad(length.sum(), (q,), retain_graph=True)
    torch.testing.assert_close(grad, -arms.sum(dim=1))
    for i, output in enumerate((velocity, arms), start=1):
        seed = torch.randn(output.shape, device=q.device, dtype=q.dtype, generator=gen)
        dq, dv = (torch.randn(q.shape, device=q.device, dtype=q.dtype, generator=gen) for _ in range(2))
        grad_q, grad_v = torch.autograd.grad((output * seed).sum(), (q, qdot),
                                             retain_graph=True, allow_unused=True)
        pred = (grad_q * dq).sum(1)
        if grad_v is not None:
            pred += (grad_v * dv).sum(1)
        with torch.no_grad():
            h = 1e-5
            delta = paths.evaluate(q + h * dq, qdot + h * dv)[i] - paths.evaluate(q - h * dq, qdot - h * dv)[i]
            fd = (delta * seed).reshape(d.nworld, -1).sum(1) / (2 * h)
            torch.testing.assert_close(pred, fd, atol=1e-7, rtol=1e-6)


def test_reject_geometry_paths(load_case):
    case = load_case(model_path(FN_PATH_MODEL))
    with pytest.raises(ValueError, match="function-based paths"):
        PolynomialPaths(case.m)
