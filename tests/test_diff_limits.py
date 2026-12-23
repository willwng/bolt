"""Joint stop forces and their state derivatives at fixed contact regimes."""

from types import SimpleNamespace

import pytest
import torch
import warp as wp

from bolt._src.dynamics import limit_force
from bolt._src.dynamics.diff_limits import limit_torques
from bolt.types import CoordinateLimitForce, SwingTwistLimit


def _model(linear):
    stop = CoordinateLimitForce()
    stop.qpos_adr, stop.dof_adr = 4, 3
    stop.qpos_range = wp.vec2(-.4, .6)
    stop.stiffness = wp.vec2(12., 25.)
    stop.damping, stop.transition = .5, .2
    ball = SwingTwistLimit()
    ball.qpos_adr, ball.dof_adr = 0, 0
    ball.twist_range = wp.vec2(-.2, .3)
    ball.swing1_range, ball.swing2_range = wp.vec2(.3, .45), wp.vec2(.4, .35)
    ball.stiffness, ball.damping = 10., .3
    return SimpleNamespace(opt=SimpleNamespace(use_linear_stop=linear), nlimitforce=2, nswingtwist=1,
                           coordinate_limit_force=wp.array([stop, stop], dtype=CoordinateLimitForce),
                           swing_twist_limit=wp.array([ball], dtype=SwingTwistLimit))


@pytest.mark.parametrize("linear", [False, True])
def test_limit_vjp(linear):
    m = _model(linear)
    n = 8
    done = wp.zeros(n, dtype=bool)
    device = wp.device_to_torch(done.device)
    q = torch.tensor([[.35, .25, -.24, .85, -.47], [-.21, .4, .35, -.72, .72],
                      [0., -.3, 0., .9, -.8], [0., 0., 0., 1., .9],
                      [.1, .02, .03, .95, .1], [.4, -.2, .3, .75, -.7],
                      [.2, -.3, -.4, .8, .9], [.2, .3, .5, .6, 1.]], device=device)
    q[:, :4] = torch.nn.functional.normalize(q[:, :4], dim=1)
    v = torch.linspace(-.8, .7, n * 4, device=device).reshape(n, 4)
    v[5, 3], v[6, 3] = 3., -3.
    wp.to_torch(done)[-1] = True
    d = SimpleNamespace(qpos=wp.from_torch(q), qvel=wp.from_torch(v), nworld=n,
                        integration_done=done, ufrc_limit=wp.zeros((n, 4), dtype=float))
    limit_force.coordinate_limit_force(m, d)
    limit_force.swing_twist_limit_force(m, d)
    out = limit_torques(m, done, q.requires_grad_(), v.requires_grad_())
    torch.testing.assert_close(out, wp.to_torch(d.ufrc_limit))
    assert out[0, 3] > 0 and out[1, 3] < 0
    if linear:
        assert not out[5:7, 3].any()
    weights = torch.linspace(-1., 2., out.numel(), device=device).reshape_as(out)
    dq, dv = torch.autograd.grad(out, (q, v), weights)
    assert dq.isfinite().all() and dv.isfinite().all()
    for x in (out, dq, dv):
        assert not x[-1].any()
        assert not x[4].any()
    with torch.no_grad():
        for arg, grad in ((q, dq), (v, dv)):
            for i in range(arg.shape[1]):
                h = .0005
                delta = torch.zeros_like(arg)
                delta[:, i] = h

                def probe(sign, arg=arg, delta=delta):
                    torque = limit_torques(m, done, q + sign * delta if arg is q else q,
                                           v + sign * delta if arg is v else v)
                    return (torque * weights).sum(1)
                fd = (probe(1) - probe(-1)) / (2 * h)
                torch.testing.assert_close(grad[:, i], fd, atol=.012, rtol=.003)
