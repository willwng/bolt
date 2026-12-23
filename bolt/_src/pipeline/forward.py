import warp as wp

from bolt.types import Data
from bolt.types import Model

from ..contact import collision_driver
from ..contact import hunt_crossley
from ..contact import stateful_contacts
from ..cuda import pipeline as fused
from ..dynamics import acceleration
from ..dynamics import actuators
from ..dynamics import constraints
from ..dynamics import forces
from ..dynamics import inertia
from ..dynamics import limit_force
from ..integrate import adaptive_common
from ..kinematics import custom_joints
from ..kinematics import position
from ..kinematics import reset_qpos
from ..kinematics import velocity
from ..muscle import activation
from ..muscle import contraction
from ..muscle import function_path
from ..muscle import point_path
from ..muscle import wrap_path
from ..warp_util import event_scope

wp.set_module_options({"enable_backward": False})


@event_scope
def reset_forces(m: Model, d: Data):
    forces.reset_forces(m, d)


@event_scope
def reset_integrator(m: Model, d: Data):
    adaptive_common.reset_step_size_control(m, d)


def _skeleton_position(m: Model, d: Data, project: bool):
    # evaluate the functions for custom joints
    custom_joints.evaluate_cst_functions(m, d)
    # project onto the constraints, then re-evaluate the functions of the projected coordinates
    if project and m.ncoupler:
        constraints.project(m, d)
        custom_joints.evaluate_cst_functions(m, d)
    custom_joints.prepare_cst_joint(m, d)

    # mobilizer transforms
    position.calc_mobilizer_X_FM(m, d)
    # body world positions
    position.calc_body_transforms(m, d)
    # across-joint velocity Jacobian
    position.joint_velocity_jacobian(m, d)
    # COM and inertia matrices
    position.joint_independent_kinematics(m, d)


def _skeleton_velocity(m: Model, d: Data):
    # compute qdot = N(q) * u
    velocity.calc_q_dot(m, d)
    # body velocities
    velocity.compute_body_velocities(m, d)
    # derivative of the velocity Jacobian
    velocity.joint_velocity_jacobian_dot(m, d)
    # body accelerations from parent to child body
    velocity.compute_parent_to_child_accelerations(m, d)
    # gyroscopic moment, coriolis acceleration
    velocity.joint_independent_kinematics_vel(m, d)


def skeleton_dynamics(m: Model, d: Data):
    """Acceleration with prescribed totals in ufrc_total and body_F, without collision or force assembly."""
    if m.opt.fused:
        stages = fused.get(m, d)
        stages.kinematics(m, d)
        stages.dynamics(m, d)
    else:
        _skeleton_position(m, d, False)
        _skeleton_velocity(m, d)
        realize_articulated_body_inertia(m, d)
        compute_accelerations(m, d)


@event_scope
def realize_position(m: Model, d: Data, run_reset: bool = False, project: bool = False):
    """ Position-dependent computations. project (implied by run_reset) puts the state back on the constraints """
    # If we requested a reset, let's make sure we're within the joint limits
    if run_reset:
        reset_qpos.fix_qpos_limits(m, d)
        reset_qpos.fix_quaternions(m, d)

    _skeleton_position(m, d, run_reset or project)
    # world positions for colliders, visuals, sites
    position.attachment_kinematics(m, d)
    # COM of body trees
    position.com_pos(m, d)
    # detect contacts
    collision_driver.collision(m, d)

    # finally, reset any contact state if requested
    if run_reset:
        stateful_contacts.reset_contact_state(m, d)
    return


@event_scope
def realize_velocity(m: Model, d: Data):
    """Velocity-dependent computations."""
    _skeleton_velocity(m, d)
    # world velocities for sites
    velocity.attachment_kinematics_vel(m, d)
    return


@event_scope
def realize_articulated_body_inertia(m: Model, d: Data, implicit_step_scale: float = 1.0):
    inertia.initialize_articulated_body_inertia(m, d, implicit_step_scale)
    inertia.accumulate_articulated_body_inertia(m, d, implicit_step_scale)
    inertia.articulated_body_velocity(m, d)
    return


@event_scope
def compute_accelerations(m: Model, d: Data):
    acceleration.calc_udot(m, d)
    if m.ncoupler:
        constraints.constrain_accelerations(m, d)
    return


@event_scope
def realize_muscles(m: Model, d: Data, run_reset: bool):
    """ Muscle-related computations. """
    # Compute muscle path, restarting the wrapping solver of reset worlds from the contact hints
    if run_reset:
        wrap_path.reset_wrap_geodesics(m, d)
    function_path.muscle_fn_path(m, d)
    point_path.muscle_point_path(m, d)
    wrap_path.muscle_wrap_path(m, d)

    # Activation dynamics, starting from a valid activation if reset
    if run_reset:
        activation.clamp_activation_on_reset(m, d)
    activation.activation_dynamics(m, d)

    # Contraction dynamics, equilibrate if reset
    if run_reset:
        contraction.equilibrate(m, d)
    contraction.contraction_dynamics(m, d)
    return


@event_scope
def realize_actuators(m: Model, d: Data, run_reset: bool):
    """ Actuator-related computations. """
    if run_reset:
        actuators.reset_to_default_activation(m, d)

    actuators.activation_dynamics(m, d)
    return


@event_scope
def realize_forces(m: Model, d: Data):
    if m.opt.explicit_gravity:
        forces.apply_gravity(m, d)
    # spring, damping
    forces.spring(m, d)
    forces.damping(m, d)
    # contacts
    hunt_crossley.contact_forces_hc(m, d)
    stateful_contacts.contact_forces(m, d)
    # limits
    limit_force.coordinate_limit_force(m, d)
    limit_force.swing_twist_limit_force(m, d)
    # muscles
    function_path.apply_muscle_force_fn(m, d)
    point_path.apply_muscle_force_pt(m, d)
    wrap_path.apply_muscle_force_wrap(m, d)
    # actuators
    actuators.actuator_force(m, d)

    # convert any qfrc into ufrc
    forces.qfrc_to_ufrc(m, d, d.qfrc_muscle, d.ufrc_muscle)

    # accumulate
    forces.accumulate_forces(m, d)
    return


@event_scope
def fwd(m: Model, d: Data, implicit_step_scale: float = 1.0, project: bool = False):
    """ Forward dynamics. No integration. project puts the state back on the constraints first (after a step) """
    if m.opt.fused:
        fused.get(m, d).fwd(m, d, implicit_step_scale=implicit_step_scale, project=project)
        return
    reset_forces(m, d)
    realize_position(m, d, run_reset=False, project=project)
    realize_velocity(m, d)
    realize_muscles(m, d, run_reset=False)
    realize_actuators(m, d, run_reset=False)
    realize_forces(m, d)  # before the inertias, which take damping
    realize_articulated_body_inertia(m, d, implicit_step_scale)
    compute_accelerations(m, d)
    return


@event_scope
def implicit_accelerations(m: Model, d: Data, implicit_step_scale: float):
    """
    Recomputes the accelerations for a step of implicit_step_scale * the actual step size
    """
    if m.opt.fused:
        fused.get(m, d).dynamics(m, d, implicit_step_scale=implicit_step_scale)
        return
    realize_articulated_body_inertia(m, d, implicit_step_scale)
    compute_accelerations(m, d)
    return


@event_scope
def realize_inputs(m: Model, d: Data):
    """
    Re-realizes only what depends on user inputs (excitations, applied forces), assuming the state
    (qpos, qvel, muscle/actuator/contact state) is unchanged since the last fwd.
    """
    activation.activation_dynamics(m, d)
    if m.nactuator:
        actuators.activation_dynamics(m, d)
        d.ufrc_actuator.zero_()
        actuators.actuator_force(m, d)
    forces.accumulate_forces(m, d)
    compute_accelerations(m, d)
    return


@event_scope
def reset(m: Model, d: Data):
    """
    Called after resetting any of the worlds.
    Enforces joint limits, equilibrates muscles, and computes forward dynamics
    """
    reset_forces(m, d)
    realize_position(m, d, run_reset=True)
    realize_velocity(m, d)
    realize_muscles(m, d, run_reset=True)
    realize_actuators(m, d, run_reset=True)
    realize_forces(m, d)
    realize_articulated_body_inertia(m, d)
    compute_accelerations(m, d)
    reset_integrator(m, d)
    d.world_reset.zero_()
