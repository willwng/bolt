import math

import warp as wp

from bolt.types import Data
from bolt.types import IntegratorType
from bolt.types import Model

from ..cuda import pipeline as fused
from ..integrate import euler_adaptive
from ..integrate import euler_fixed
from ..integrate import rk_adaptive
from ..integrate import rk_fixed
from ..warp_util import event_scope
from ..warp_util import launch
from . import forward

wp.set_module_options({"enable_backward": False})


@wp.kernel
def _increment_next_time(
        # Data in:
        time_in: wp.array(dtype=wp.float64),
        # In:
        dt: wp.float64,
        # Data out:
        next_time_out: wp.array(dtype=wp.float64),
):
    worldid = wp.tid()
    next_time_out[worldid] = time_in[worldid] + dt
    return


@event_scope
def step(m: Model, d: Data, realize_state: bool = False):
    """
    Steps from d.time to d.next_time.

    The previous step leaves the state realized, so by default only input-dependent quantities
    (excitations, applied forces) are recomputed. Pass realize_state=True if qpos, qvel or other
    state was modified directly since the last step without going through bolt.reset.
    Adaptive steps record failures in d.integration_failed. Call check_integration(d)
    outside graph capture to raise on failures before attempting the next interval.
    """
    if m.opt.fused:
        fused.get(m, d).step(m, d)
        return

    if realize_state:
        forward.fwd(m, d)
    else:
        forward.realize_inputs(m, d)

    _integrate(m, d, continuing=False)


def _integrate(m: Model, d: Data, continuing: bool):
    if wp.static(m.opt.integrator) == IntegratorType.EULER_FIXED:
        euler_fixed.integrate(m, d)
    elif wp.static(m.opt.integrator) == IntegratorType.RK4_FIXED:
        rk_fixed.integrate(m, d)
    elif wp.static(m.opt.integrator) == IntegratorType.EULER_ADAPTIVE:
        euler_adaptive.integrate(m, d, continuing=continuing)
    elif wp.static(m.opt.integrator) == IntegratorType.RK_MERSON_ADAPTIVE:
        rk_adaptive.integrate(m, d, continuing=continuing)
    else:
        raise RuntimeError("Unknown integrator type")


def increment_next_time(m: Model, d: Data, dt: float):
    """Update d.next_time to d.time + dt."""
    if not math.isfinite(dt) or dt < 0:
        raise ValueError("dt must be finite and nonnegative")
    launch(
        _increment_next_time,
        dim=d.nworld,
        inputs=[d.time, dt],
        outputs=[d.next_time],
    )


def rollout(m: Model, d: Data, dt: float, nstep: int):
    """Advance nstep equal intervals with constant inputs, realizing outputs at the end.

    The initial state is realized from scratch. Adaptive failures stop just the
    affected worlds. Inspect d.integration_failed after completion or graph replay.
    """
    if not math.isfinite(dt) or dt <= 0.0 or nstep < 1:
        raise ValueError("rollout requires positive dt and nstep")
    pipeline = fused.get(m, d) if m.opt.fused else None
    if pipeline is None:
        forward.fwd(m, d)
    for i in range(nstep):
        increment_next_time(m, d, dt)
        if pipeline is not None:
            pipeline.step(m, d, continuing=i > 0, observe=i == nstep - 1)
        else:
            _integrate(m, d, continuing=i > 0)


def check_integration(d: Data):
    """Synchronize after step/rollout and raise if any adaptive world failed."""
    failed = d.integration_failed.numpy().nonzero()[0]
    if failed.size:
        raise RuntimeError(f"Adaptive integration failed in {failed.size} world(s), first indices {failed[:8].tolist()}")
