import warp as wp

from bolt.types import Data
from bolt.types import Model

from ..pipeline import forward
from ..warp_util import event_scope
from . import adaptive_common
from . import common

wp.set_module_options({"enable_backward": False})


@event_scope
def rungekutta4(m: Model, d: Data):
    """Classical RK4 with the coordinate derivatives evaluated at each trial state."""
    adaptive_common.save_state(m, d, 0)
    total = d.integrator_dot_scratch[0]
    for name in adaptive_common.derivative_fields(m):
        getattr(total, name).zero_()
    for scale, weight in ((0.5, 1.0 / 6.0), (0.5, 1.0 / 3.0), (1.0, 1.0 / 3.0)):
        adaptive_common.add_derivatives(m, d, d, total, weight)
        adaptive_common.restore_state(m, d, 0, only_on_reject=False)
        common.advance(m, d, d.qacc, d.qdot, scale, scale, symplectic=False)
        forward.fwd(m, d)
    adaptive_common.add_derivatives(m, d, d, total, 1.0 / 6.0)
    adaptive_common.restore_state(m, d, 0, only_on_reject=False)
    for name in adaptive_common.derivative_fields(m):
        wp.copy(getattr(d, name), getattr(total, name))
    common.advance(m, d, d.qacc, d.qdot, 1.0, 1.0, symplectic=False)


@event_scope
def integrate(m: Model, d: Data):
    """Steps from d.time to d.next_time using RK4 """
    common.update_step_size(m, d)
    # Use the same attempted interval in the damped inertia at every RK stage.
    if m.opt.implicit_damping or m.opt.implicit_friction_damping:
        forward.implicit_accelerations(m, d, 1.0)
    rungekutta4(m, d)
    wp.copy(d.time, d.next_time)
    forward.fwd(m, d, project=True)  # realize for next step
    if m.nstlcontact:
        common.advance_contacts(m, d, 1.0)
        forward.fwd(m, d)
