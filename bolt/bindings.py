from typing import Optional

import numpy as np
import torch
import warp as wp

import bolt
from bolt.loader import model_loader
from bolt.loader.converters import muscle_helper, geom_helper
from bolt.loader.converters.converted_objects import UserGeomData, GeomData
from bolt.loader.model_load_result import ModelLoadResult
from bolt.loader.scene import Scene
from bolt.render.renderer import Renderer, RendererType
from bolt.types import Model, Data, IntegratorType, ActivationType, ContractionType, MuscleMetadata, StepEstimator

__all__ = [
    "load_model",
    "load_scene",
    "convert_user_collider",
    "update_colliders",
    "reinitialize_model",
    "create_renderer",
    "damping",
    "armature",
    "stiffness",
    "body_mass",
    "get_num_qpos",
    "get_num_dofs",
    "get_num_bodies",
    "get_num_visuals",
    "get_num_colliders",
    "get_num_muscles",
    "get_num_actuators",
    "get_num_limits",
    "get_qpos_adr",
    "get_dof_adr",
    "get_qpos_num",
    "get_dof_num",
    "qpos_spring_rest",
    "get_site_marker_slice",
    "muscle_metadata",
    "muscle_metadata_np",
    "muscle_max_isometric_forces",
    "gravity",
    "set_gravity",
    "geom_transforms",
    "geom_bodyid",
    "set_implicit_damping",
    "set_fused",
    "set_implicit_friction_damping",
    "set_linearly_implicit_fibers",
    "set_richardson_extrapolation",
    "set_activation_type",
    "set_contraction_type",
    "set_use_linear_stop",
    "steps_attempted",
    "set_integrator_accuracy",
    "set_integrator_min_step_size",
    "set_integrator_use_inf_norm",
    "set_step_estimator",
    "is_adaptive",
    "set_reset",
    "time",
    "body_transforms",
    "body_com_positions",
    "body_subtree_com_positions",
    "body_velocities",
    "body_accelerations",
    "body_user_forces",
    "joint_positions",
    "joint_velocities",
    "joint_accelerations",
    "body_force",
    "body_force_gravity",
    "body_force_contact",
    "body_force_muscle",
    "ufrc_spring",
    "ufrc_damper",
    "ufrc_muscle",
    "ufrc_muscle_passive",
    "ufrc_actuator",
    "ufrc_limit",
    "muscle_activations",
    "muscle_activations_dot",
    "muscle_excitations",
    "muscle_actuations",
    "muscle_path_lengths",
    "muscle_path_velocities",
    "muscle_norm_fiber_lengths",
    "muscle_norm_fiber_velocities",
    "muscle_moment_arms",
    "muscle_passive_length_multiplier",
    "muscle_active_length_multiplier",
    "muscle_active_velocity_multiplier",
    "muscle_length_info_np",
    "muscle_velocity_info_np",
    "qfrc_muscle_passive_breakdown",
    "qfrc_muscle_active_breakdown",
    "site_positions",
    "muscle_site_adr",
    "muscle_site_num",
    "actuator_activations",
    "actuator_activations_dot",
    "actuator_excitations",
    "actuator_metadata_np",
    "get_visual_transforms",
    "get_beam_visual_positions",
    "get_collider_types",
    "get_collider_sizes",
    "collider_stiffness",
    "collider_dissipation",
    "collider_priority",
    "collider_friction",
    "collider_transition_velocity",
    "get_collider_transforms",
    "collider_forces",
    "collider_self_forces",
    "body_self_collisions",
    "grf",
    "object_grf",
    "joint_moments",
]


def load_model(
        model_path: str,
        n_worlds: int,
        integrator: IntegratorType,
        requires_visuals: bool,
        muscle_fn_path: Optional[str] = None,
        render_kinematic_tree: bool = False,
        fused: bool = False,
) -> ModelLoadResult:
    """ fused: run fwd and step with the model's generated CUDA kernels (see set_fused) """
    load_result = model_loader.load_model(
        model_path=model_path,
        n_worlds=n_worlds,
        integrator=integrator,
        requires_visuals=requires_visuals,
        muscle_fn_path=muscle_fn_path,
        render_kinematic_tree=render_kinematic_tree,
    )
    return _initialized(load_result, fused)


def load_scene(
        scene: Scene,
        n_worlds: int,
        integrator: IntegratorType,
        requires_visuals: bool,
        render_kinematic_tree: bool = False,
        fused: bool = False,
) -> ModelLoadResult:
    """
    Loads a scene: several objects (OpenSim models) sharing every world's ground. Their names are prefixed with
    "<object>/" (e.g. "agent1/pelvis_tx"), and load_result.objects and load_result.groups give each object's and each
    scene object's contiguous ids (see bolt.Scene, ObjectLayout, GroupLayout).
    fused: run fwd and step with the model's generated CUDA kernels (see set_fused)
    """
    load_result = model_loader.load_scene(
        scene=scene,
        n_worlds=n_worlds,
        integrator=integrator,
        requires_visuals=requires_visuals,
        render_kinematic_tree=render_kinematic_tree,
    )
    return _initialized(load_result, fused)


def _initialized(load_result: ModelLoadResult, fused: bool) -> ModelLoadResult:
    m, d = load_result.model, load_result.data
    reinitialize_model(m, d)
    if fused:
        set_fused(m, d, True)
    return load_result


def convert_user_collider(user_geom: UserGeomData) -> GeomData:
    return geom_helper.convert_user_contact_geometry(user_geom)


def update_colliders(load_result: ModelLoadResult):
    """ Update the colliders in the model (e.g., if any were added or parameters have changed). """
    model_loader.update_colliders(
        load_result=load_result,
    )
    m, d = load_result.model, load_result.data
    if m.opt.fused:  # the fused force kernel bakes in the geom pairs
        from bolt._src.cuda import pipeline
        pipeline.rebuild(m, d)
    # The fast step path assumes the current configuration is fully realized.
    from bolt._src.pipeline import forward
    forward.fwd(m, d)
    return


def reinitialize_model(m: Model, d: Data, ):
    """
    Re-initialize the model (i.e., if any parameters have changed). With m.opt.fused, also rebuilds the fused kernels
    and checks the model is still supported (a ValueError lists what isn't): call it after changing the model and
    before capturing a graph
    """
    for muscle in m.muscle_data:
        muscle_helper.adjust_norm_fiber_length_range(muscle, m.opt.contraction_type)

    # Update the warp array
    mm = wp.array(m.muscle_data, dtype=MuscleMetadata)
    m.muscle_metadata = mm

    # Same with actuator metadata
    am = wp.array(m.actuator_data, dtype=bolt.ActuatorMetadata)
    m.actuator_metadata = am

    d.world_reset.fill_(True)
    bolt.reset(m, d)

    if m.opt.fused:  # Need to rebuild the kernels
        from bolt._src.cuda import pipeline
        pipeline.rebuild(m, d)


def create_renderer(
        load_result: ModelLoadResult,
        renderer_type: RendererType,
        draw_colliders: bool,
        draw_visuals: bool,
        draw_muscles: bool,
        draw_body_mass: bool,
        draw_beams: bool,
        draw_sites: bool,
        draw_wrap_geometries: bool = False,
):
    """ draw_wrap_geometries: draw the muscle wrapping obstacles (of Scholz2015GeometryPaths) """
    if renderer_type == RendererType.NEWTON:
        # Imported lazily so Newton stays an optional dependency
        from bolt.render.newton_renderer import NewtonRenderer
        viewer = NewtonRenderer(
            m=load_result.model,
            draw_colliders=draw_colliders,
            draw_visuals=draw_visuals,
            draw_muscles=draw_muscles,
            draw_body_mass=draw_body_mass,
            draw_beams=draw_beams,
            draw_sites=draw_sites,
            draw_wrap_geometries=draw_wrap_geometries,
        )
        viewer.load_meshes(load_result.mesh_load_results)
        return viewer

    viewer = Renderer(
        m=load_result.model,
        renderer_type=renderer_type,
        draw_colliders=draw_colliders,
        draw_visuals=draw_visuals,
        draw_muscles=draw_muscles,
        draw_body_mass=draw_body_mass,
        draw_beams=draw_beams,
        draw_sites=draw_sites,
        draw_wrap_geometries=draw_wrap_geometries,
    )
    viewer.load_meshes(load_result.mesh_load_results)
    return viewer


# --- Model Fields ---
def damping(m: Model) -> torch.Tensor:
    return wp.to_torch(m.dof_damping)


def armature(m: Model) -> torch.Tensor:
    return wp.to_torch(m.dof_armature)


def stiffness(m: Model) -> torch.Tensor:
    return wp.to_torch(m.dof_stiffness)


def body_mass(m: Model) -> torch.Tensor:
    return wp.to_torch(m.body_mass)


def get_num_qpos(m: Model) -> int:
    return m.nq


def get_num_dofs(m: Model) -> int:
    return m.nv


def get_num_bodies(m: Model) -> int:
    return m.nbody


def get_num_visuals(m: Model) -> int:
    return m.nvis


def get_num_colliders(m: Model) -> int:
    return m.ngeom


def get_num_muscles(m: Model) -> int:
    return m.nmuscle


def get_num_actuators(m: Model) -> int:
    return m.nactuator


def get_num_limits(m: Model) -> int:
    return m.nlimitforce + (3 * m.nswingtwist)


def get_qpos_adr(m: Model, body_id: int) -> torch.Tensor:
    mob_qpos_adr = wp.to_torch(m.mob_qposadr)
    return mob_qpos_adr[body_id]


def get_dof_adr(m: Model, body_id: int) -> torch.Tensor:
    jnt_dof_adr = wp.to_torch(m.mob_dofadr)
    return jnt_dof_adr[body_id]


def get_qpos_num(m: Model, body_id: int) -> torch.Tensor:
    mob_qpos_num = wp.to_torch(m.mob_qposnum)
    return mob_qpos_num[body_id]


def get_dof_num(m: Model, body_id: int) -> torch.Tensor:
    jnt_dof_num = wp.to_torch(m.mob_dofnum)
    return jnt_dof_num[body_id]


def qpos_spring_rest(m: Model) -> torch.Tensor:
    return wp.to_torch(m.qpos_spring_rest)


def get_site_marker_slice(m: Model) -> slice:
    return slice(m.site_adr_marker, m.site_adr_marker + m.nsite_marker)


def muscle_metadata(m: Model) -> list[MuscleMetadata]:
    return m.muscle_data


def muscle_metadata_np(m: Model) -> np.ndarray:
    return m.muscle_metadata.numpy()


def muscle_max_isometric_forces(m: Model) -> torch.Tensor:
    muscle_isometric_forces = []
    for mm in m.muscle_data:
        muscle_isometric_forces.append(mm.max_isometric_force)
    muscle_isometric_forces = torch.tensor(muscle_isometric_forces, device=torch.device(wp.get_device().alias))
    return muscle_isometric_forces


def gravity(m: Model) -> wp.vec3:
    return m.opt.gravity


def set_gravity(m: Model, new_gravity: wp.vec3):
    m.opt.gravity = wp.vec3(new_gravity)


def geom_transforms(m: Model) -> torch.Tensor:
    return wp.to_torch(m.geom_X_loc)


def geom_bodyid(m: Model) -> torch.Tensor:
    return wp.to_torch(m.geom_bodyid)


def set_implicit_damping(m: Model, enabled: bool):
    m.opt.implicit_damping = enabled


def set_implicit_friction_damping(m: Model, enabled: bool):
    m.opt.implicit_friction_damping = enabled


def set_linearly_implicit_fibers(m: Model, enabled: bool):
    """ The linearly implicit update of the stiff compliant fibers in adaptive Euler (DGF contraction curves only) """
    m.opt.linearly_implicit_fibers = enabled


def set_richardson_extrapolation(m: Model, enabled: bool):
    """ Local Richardson extrapolation in adaptive Euler (use with implicit friction damping) """
    m.opt.richardson_extrapolation = enabled


def set_fused(m: Model, d: Data, enabled: bool):
    """
    Runs fwd and step with the model's generated warp-per-world CUDA kernels (CUDA, EULER_ADAPTIVE). Raises a ValueError
    listing what the fused kernels don't support in the model; builds them (or loads them from the cache) otherwise
    """
    if enabled:
        from bolt._src.cuda import pipeline
        pipeline.rebuild(m, d)
    m.opt.fused = enabled


def set_activation_type(m: Model, activation_type: ActivationType):
    m.opt.activation_type = activation_type


def set_contraction_type(m: Model, contraction_type: ContractionType):
    m.opt.contraction_type = contraction_type


def set_use_linear_stop(m: Model, use_linear_stop: bool):
    m.opt.use_linear_stop = use_linear_stop


def steps_attempted(d: Data) -> torch.Tensor:
    return wp.to_torch(d.steps_attempted)


def set_integrator_accuracy(m: Model, accuracy: float):
    m.opt.accuracy = accuracy


def set_integrator_min_step_size(m: Model, min_step_size: float):
    m.opt.min_step_size = min_step_size


def set_integrator_use_inf_norm(m: Model, use_inf_norm: bool):
    m.opt.use_inf_norm = use_inf_norm


def set_step_estimator(m: Model, step_estimator: StepEstimator):
    m.opt.step_estimator = step_estimator


def is_adaptive(integrator_type: IntegratorType) -> bool:
    return integrator_type in [
        IntegratorType.EULER_ADAPTIVE,
        IntegratorType.RK_MERSON_ADAPTIVE,
    ]


# --- Data Fields ---
def set_reset(d: Data, reset_worlds: torch.Tensor):
    d_reset_torch = wp.to_torch(d.world_reset)
    d_reset_torch[:] = reset_worlds.ravel()


def time(d: Data) -> torch.tensor:
    return wp.to_torch(d.time)


def body_transforms(d: Data) -> torch.Tensor:
    return wp.to_torch(d.mob_X_GB)


def body_com_positions(d: Data) -> torch.Tensor:
    return wp.to_torch(d.body_COM_G)


def body_subtree_com_positions(d: Data) -> torch.Tensor:
    return wp.to_torch(d.subtree_com)


def body_velocities(d: Data) -> torch.Tensor:
    return wp.to_torch(d.body_V_GB)


def body_accelerations(d: Data) -> torch.Tensor:
    return wp.to_torch(d.body_A_GB)


def body_user_forces(d: Data) -> torch.Tensor:
    return wp.to_torch(d.body_F_applied)


def joint_positions(d: Data) -> torch.Tensor:
    return wp.to_torch(d.qpos)


def joint_velocities(d: Data) -> torch.Tensor:
    return wp.to_torch(d.qvel)


def joint_accelerations(d: Data) -> torch.Tensor:
    return wp.to_torch(d.qacc)


def body_force(d: Data) -> torch.Tensor:
    return wp.to_torch(d.body_F)


def body_force_gravity(d: Data) -> torch.Tensor:
    return wp.to_torch(d.body_F_gravity)


def body_force_contact(d: Data) -> torch.Tensor:
    return wp.to_torch(d.body_F_contact)


def body_force_muscle(d: Data) -> torch.Tensor:
    return wp.to_torch(d.body_F_muscle)


def ufrc_spring(d: Data) -> torch.Tensor:
    return wp.to_torch(d.ufrc_spring)


def ufrc_damper(d: Data) -> torch.Tensor:
    return wp.to_torch(d.ufrc_damper)


def ufrc_muscle(d: Data) -> torch.Tensor:
    return wp.to_torch(d.ufrc_muscle)


def ufrc_muscle_passive(d: Data) -> torch.Tensor:
    return wp.to_torch(d.ufrc_muscle_passive)


def ufrc_actuator(d: Data) -> torch.Tensor:
    return wp.to_torch(d.ufrc_actuator)


def ufrc_limit(d: Data) -> torch.Tensor:
    return wp.to_torch(d.ufrc_limit)


# -- Muscles ---
def muscle_activations(d: Data) -> torch.Tensor:
    return wp.to_torch(d.m_act)


def muscle_activations_dot(d: Data) -> torch.Tensor:
    return wp.to_torch(d.m_act_dot)


def muscle_excitations(d: Data) -> torch.Tensor:
    return wp.to_torch(d.m_excitations)


def muscle_actuations(d: Data) -> torch.Tensor:
    return wp.to_torch(d.muscle_actuation)


def muscle_path_lengths(d: Data) -> torch.Tensor:
    return wp.to_torch(d.muscle_length)


def muscle_path_velocities(d: Data) -> torch.Tensor:
    return wp.to_torch(d.muscle_velocity)


def muscle_norm_fiber_lengths(d: Data) -> torch.Tensor:
    return wp.to_torch(d.muscle_norm_fiber_length)


def muscle_norm_fiber_velocities(d: Data) -> torch.Tensor:
    return wp.to_torch(d.muscle_norm_fiber_velocity)


def muscle_moment_arms(d: Data) -> torch.Tensor:
    return wp.to_torch(d.muscle_moment_arm)


def muscle_passive_length_multiplier(d: Data) -> torch.Tensor:
    return wp.to_torch(d.muscle_passive_length_multiplier)


def muscle_active_length_multiplier(d: Data) -> torch.Tensor:
    return wp.to_torch(d.muscle_active_length_multiplier)


def muscle_active_velocity_multiplier(d: Data) -> torch.Tensor:
    return wp.to_torch(d.muscle_active_velocity_multiplier)


def muscle_length_info_np(d: Data) -> np.ndarray:
    return d.muscle_length_info.numpy()


def muscle_velocity_info_np(d: Data) -> np.ndarray:
    return d.muscle_velocity_info.numpy()


def qfrc_muscle_passive_breakdown(d: Data) -> torch.Tensor:
    return wp.to_torch(d.qfrc_muscle_passive_breakdown)


def qfrc_muscle_active_breakdown(d: Data) -> torch.Tensor:
    return wp.to_torch(d.qfrc_muscle_active_breakdown)


def site_positions(d: Data) -> torch.Tensor:
    return wp.to_torch(d.site_pos_G)


def muscle_site_adr(m: Model) -> torch.Tensor:
    return wp.to_torch(m.muscle_pts_adr)


def muscle_site_num(m: Model) -> torch.Tensor:
    return wp.to_torch(m.muscle_pts_num)


# --- Actuators ---
def actuator_activations(d: Data) -> torch.Tensor:
    return wp.to_torch(d.a_act)


def actuator_activations_dot(d: Data) -> torch.Tensor:
    return wp.to_torch(d.a_act_dot)


def actuator_excitations(d: Data) -> torch.Tensor:
    return wp.to_torch(d.a_excitations)


def actuator_metadata_np(m: Model) -> np.ndarray:
    return m.actuator_metadata.numpy()


# --- Visuals ---
def get_visual_transforms(d: Data) -> torch.Tensor:
    return wp.to_torch(d.vis_X)


def get_beam_visual_positions(d: Data) -> torch.Tensor:
    return wp.to_torch(d.vis_beam_pos)


# --- Colliders ---
def get_collider_types(m: Model) -> torch.Tensor:
    return wp.to_torch(m.geom_type)


def get_collider_sizes(m: Model) -> torch.Tensor:
    return wp.to_torch(m.geom_size)


def collider_stiffness(m: Model) -> torch.Tensor:
    return wp.to_torch(m.geom_stiffness)


def collider_dissipation(m: Model) -> torch.Tensor:
    return wp.to_torch(m.geom_dissipation)


def collider_priority(m: Model) -> torch.Tensor:
    return wp.to_torch(m.geom_priority)


def collider_friction(m: Model) -> torch.Tensor:
    return wp.to_torch(m.geom_friction)


def collider_transition_velocity(m: Model) -> torch.Tensor:
    return wp.to_torch(m.geom_transition_velocity)


def get_collider_transforms(d: Data) -> torch.Tensor:
    return wp.to_torch(d.geom_X)


# --- Forces for output/debugging
def collider_forces(d: Data) -> torch.Tensor:
    return wp.to_torch(d.geom_cforce)


def collider_self_forces(d: Data) -> torch.Tensor:
    return wp.to_torch(d.geom_self_cforce)


def body_self_collisions(d: Data) -> torch.Tensor:
    return wp.to_torch(d.body_self_cforce)


def grf(d: Data) -> torch.Tensor:
    """ Ground reaction force (nworld, 3) of a single model (see object_grf for a scene) """
    if d.object_grf.shape[1] != 1:
        raise ValueError(f"The ground reaction force is per object in a scene of {d.object_grf.shape[1]}, use object_grf")
    return wp.to_torch(d.object_grf)[:, 0]


def object_grf(d: Data) -> torch.Tensor:
    """ Ground reaction force on each object (nworld, nobject, 3) """
    return wp.to_torch(d.object_grf)


def joint_moments(d: Data) -> torch.Tensor:
    return wp.to_torch(d.joint_moments)
