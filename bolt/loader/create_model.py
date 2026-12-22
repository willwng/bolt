""" Create the Model struct. Each pack_* function sets one group of Model fields """
import warp as wp

from bolt.consts import WRAP_GEODESIC_ACCURACY
from bolt.consts import WRAP_MAX_ITERATIONS
from bolt.consts import WRAP_SMOOTHNESS_TOL
from bolt.loader.array_util import assert_all_fields_set
from bolt.loader.array_util import make_zero
from bolt.loader.array_util import new_unset_class
from bolt.loader.array_util import to_warp_array
from bolt.loader.converters import actuator_helper
from bolt.loader.converters import coordinate_force_helper
from bolt.loader.converters import function_based_path_helper
from bolt.loader.converters import function_helper
from bolt.loader.converters import geom_helper
from bolt.loader.converters import joint_helper
from bolt.loader.converters import muscle_helper
from bolt.loader.converters import spatial_transform_helper
from bolt.loader.converters import stateful_contact_helper
from bolt.loader.converters import swing_twist_helper
from bolt.loader.converters.converted_objects import ConstantFunctionData
from bolt.loader.converters.converted_objects import GeomData
from bolt.loader.converters.converted_objects import LinearFunctionData
from bolt.loader.converters.converted_objects import MuscleData
from bolt.loader.converters.converted_objects import PolynomialFunctionData
from bolt.loader.converters.converted_objects import SimmSplineData
from bolt.loader.converters.converted_objects import SiteData
from bolt.loader.converters.python_util import apply_map_to_list
from bolt.loader.converters.python_util import create_nested_list
from bolt.loader.converters.python_util import exclusive_scan
from bolt.loader.converters.python_util import gather
from bolt.loader.model_topology import ModelTopology
from bolt.loader.model_parser import ParsedModel
from bolt.types import ActivationType
from bolt.types import ActuatorMetadata
from bolt.types import ContractionType
from bolt.types import CoordinateLimitForce
from bolt.types import IntegratorType
from bolt.types import MobilizerType
from bolt.types import Model
from bolt.types import MuscleMetadata
from bolt.types import Option
from bolt.types import PolyInts
from bolt.types import StatefulContact
from bolt.types import StepEstimator
from bolt.types import SwingTwistLimit
from bolt.types import TileBlockDim


def create_model(
        parsed: ParsedModel,
        topology: ModelTopology,
        integrator: IntegratorType,
        requires_visuals: bool,
        object_collides: tuple[bool, ...] = (True,),
) -> Model:
    """
    object_collides: for each object of the scene (one for a single model), whether its colliders touch other objects'
    """
    m = new_unset_class(Model)
    m.nobject = max(1, len(parsed.objects))
    if len(object_collides) != m.nobject:
        raise ValueError(f"Expected a collide flag for each of the {m.nobject} objects, got {len(object_collides)}")
    m.object_collides = tuple(object_collides)
    pack_bodies(m, topology)
    pack_joints(m, topology)
    pack_custom_joints(m, parsed, topology)
    pack_coordinate_forces(m, parsed, topology)
    pack_couplers(m, parsed, topology)
    pack_geoms(m, parsed.geoms, topology.body_ordering, topology.body_parent_id, topology.body_object_id)
    pack_sites_and_contacts(m, parsed, topology)
    pack_visuals(m, parsed, topology)
    pack_muscles(m, parsed, topology)
    pack_actuators(m, parsed, topology)

    # need muscle activation & fiber state and actuator activation state
    m.nz = 2 * m.nmuscle + m.nactuator
    m.opt = make_options(parsed, integrator, requires_visuals, nv=m.nv, nz=m.nz,
                         nbeam_visuals=5 if requires_visuals else 0)
    m.block_dim = TileBlockDim()

    assert_all_fields_set(m)
    return m


def pack_bodies(m: Model, topology: ModelTopology):
    bodies = topology.bodies
    m.nbody = len(bodies)
    m.body_mass = to_warp_array([body.mass for body in bodies], dtype=float)
    m.body_mass_center = to_warp_array([body.mass_center for body in bodies], dtype=wp.vec3)
    m.body_unit_inertia_OB_B = to_warp_array([body.unit_inertia_OB_B for body in bodies], dtype=wp.mat33)
    m.body_parentid = to_warp_array(topology.body_parent_id, dtype=int)
    m.body_objectid = to_warp_array(topology.body_object_id, dtype=int)
    m.body_tree = tuple([to_warp_array(level, dtype=int) for level in topology.body_tree])
    m.body_children = to_warp_array(topology.body_children, dtype=int)
    m.body_children_num = to_warp_array(topology.body_children_num, dtype=int)
    m.body_children_adr = to_warp_array(topology.body_children_adr, dtype=int)
    return


def pack_joints(m: Model, topology: ModelTopology):
    joints = topology.joints
    m.nq = sum([joint.num_coordinates for joint in joints])
    m.nv = sum([joint.num_speeds for joint in joints])

    m.mob_type = to_warp_array([joint.mob_type for joint in joints], dtype=int)
    m.mob_qposadr = to_warp_array(topology.mob_qpos_adr, dtype=int)
    m.mob_dofadr = to_warp_array(topology.mob_dof_adr, dtype=int)
    m.mob_qposnum = to_warp_array([joint.num_coordinates for joint in joints], dtype=int)
    m.mob_dofnum = to_warp_array([joint.num_speeds for joint in joints], dtype=int)
    m.mob_X_PF = to_warp_array([joint.transform_PF for joint in joints], dtype=wp.transform)
    m.mob_X_MB = to_warp_array([joint.transform_MB for joint in joints], dtype=wp.transform)
    m.mob_extra_info = to_warp_array([joint.extra_info for joint in joints], dtype=wp.vec3)

    # Index of mobilizer -> index of custom joint (-1 if not custom)
    mob_to_cst_idx, cst_to_mob_idx = joint_helper.compute_mobilizer_index_of_type(joints, MobilizerType.CUSTOM)
    m.njnts_cst = joint_helper.compute_num_joints_of_type(joints, MobilizerType.CUSTOM)
    m.mob_to_cst_id = to_warp_array(mob_to_cst_idx, dtype=int)
    m.cst_to_mob_id = to_warp_array(cst_to_mob_idx, dtype=int)

    # Index of mobilizer -> index of beam joint
    mob_to_beam_idx, beam_to_mob_idx = joint_helper.compute_mobilizer_index_of_type(joints, MobilizerType.BEAM)
    m.nbeams = joint_helper.compute_num_joints_of_type(joints, MobilizerType.BEAM)
    m.beam_to_mob_id = to_warp_array(beam_to_mob_idx, dtype=int)
    return


def pack_custom_joints(m: Model, parsed: ParsedModel, topology: ModelTopology):
    """ Custom joint spatial transforms and the functions of their transform axes """
    ordered_spatial_transforms = spatial_transform_helper.order_spatial_transforms(
        parsed.spatial_transforms, topology.joint_ordering)
    # Spatial transforms: flatten all the axes
    ordered_transform_axes = spatial_transform_helper.get_flattened_transform_axes(ordered_spatial_transforms)
    # Get all relative coordinate indices for each transform axis
    txfm_dofs = [axis.coordinate for axis in ordered_transform_axes]
    txfm_qpos_relative_idx = apply_map_to_list(txfm_dofs, topology.relative_dof_ordering)
    txfm_qpos_global_idx = apply_map_to_list(txfm_dofs, topology.qpos_ordering)

    # We need to reshape the transform data to be (num_custom_joints, 6)
    txfm_axes = [axis.axis for axis in ordered_transform_axes]
    cst_txfm_axes = create_nested_list(txfm_axes, num_per_sublist=6)
    cst_txfm_dof = create_nested_list(txfm_qpos_relative_idx, num_per_sublist=6)
    # If these lists are empty, we should fill them with dummy data so that the shape is correct
    if not cst_txfm_axes:
        cst_txfm_axes = [[wp.vec3()] * 6]
    if not cst_txfm_dof:
        cst_txfm_dof = [[0] * 6]
    m.cst_txfm_axes = to_warp_array(cst_txfm_axes, dtype=wp.vec3)
    m.cst_txfm_dof = to_warp_array(cst_txfm_dof, dtype=int)

    # Collect all functions: the spatial transform axes, followed by the location functions of moving path points,
    # then the coordinate coupler functions
    functions = [axis.function for axis in ordered_transform_axes]
    fn_qpos_global_idx = list(txfm_qpos_global_idx)
    for site in moving_sites(parsed):
        functions.extend(site.moving_fns)
        fn_qpos_global_idx.extend(site_coordinate_qposadr(site, site.moving_coords, topology))
    for coupler in parsed.couplers:
        functions.append(coupler.function)
        fn_qpos_global_idx.append(topology.qpos_ordering[coupler.independent_coordinate])
    linear_fns, linear_fns_idx = function_helper.get_functions_of_type(functions, cls=LinearFunctionData)
    const_fns, const_fns_idx = function_helper.get_functions_of_type(functions, cls=ConstantFunctionData)
    poly_fns, poly_fns_idx = function_helper.get_functions_of_type(functions, cls=PolynomialFunctionData)
    spline_fns, spline_fns_idx = function_helper.get_functions_of_type(functions, cls=SimmSplineData)
    m.nlinearfn = len(linear_fns)
    m.nconstfn = len(const_fns)
    m.npolyfn = len(poly_fns)
    m.nsplinefn = len(spline_fns)
    m.nfunctions = m.nlinearfn + m.nconstfn + m.npolyfn + m.nsplinefn

    # Function parameters
    poly_coeffs_num, poly_coeffs_adr = function_helper.get_poly_coeffs_num_adr(poly_fns)
    spline_xys_num, spline_xys_adr = function_helper.get_spline_xys_num_adr(spline_fns)
    m.linear_fn_mb = to_warp_array(function_helper.get_linear_fn_mb(linear_fns), dtype=wp.vec2)
    m.const_fn_c = to_warp_array([fn.value for fn in const_fns], dtype=float)
    m.poly_fn_coeff = to_warp_array(function_helper.get_flattened_poly_coeffs(poly_fns), dtype=float)
    m.poly_fn_coeff_adr = to_warp_array(poly_coeffs_adr, dtype=int)
    m.poly_fn_coeff_num = to_warp_array(poly_coeffs_num, dtype=int)
    m.spline_fn_xy_y2s = to_warp_array(function_helper.get_spline_xy_y2s(spline_fns), dtype=wp.vec3)
    m.spline_fn_xys_adr = to_warp_array(spline_xys_adr, dtype=int)
    m.spline_fn_xys_num = to_warp_array(spline_xys_num, dtype=int)

    # Index of each function in the list of all functions
    m.linear_fn_adr = to_warp_array(linear_fns_idx, dtype=int)
    m.const_fn_adr = to_warp_array(const_fns_idx, dtype=int)
    m.poly_fn_adr = to_warp_array(poly_fns_idx, dtype=int)
    m.spline_fn_adr = to_warp_array(spline_fns_idx, dtype=int)

    # Use gather to find the global coordinate indices used for each function
    m.linear_fn_qpos_adr = to_warp_array(gather(fn_qpos_global_idx, linear_fns_idx), dtype=int)
    m.poly_fn_qpos_adr = to_warp_array(gather(fn_qpos_global_idx, poly_fns_idx), dtype=int)
    m.spline_fn_qpos_adr = to_warp_array(gather(fn_qpos_global_idx, spline_fns_idx), dtype=int)
    return


def pack_coordinate_forces(m: Model, parsed: ParsedModel, topology: ModelTopology):
    """ Joint damping, springs, and limits """
    dof_stiffness, dof_damping = coordinate_force_helper.get_dof_stiffness_damping(
        parsed.spring_gen_forces, topology.dof_ordering)
    m.dof_damping = to_warp_array(dof_damping, dtype=float)
    m.dof_armature = make_zero(len(dof_damping), dtype=float)  # user-modified later
    m.dof_stiffness = to_warp_array(dof_stiffness, dtype=float)
    m.qpos_spring_rest = to_warp_array(coordinate_force_helper.get_qpos_spring_rest(topology.qpos_ordering),
                                       dtype=float)

    coordinate_limit_forces = coordinate_force_helper.create_coordinate_limit_force(
        parsed.limit_forces, topology.qpos_ordering, topology.dof_ordering)
    m.nlimitforce = len(parsed.limit_forces)
    m.coordinate_limit_force = wp.array(coordinate_limit_forces, dtype=CoordinateLimitForce)

    swing_twist_limits = swing_twist_helper.create_swing_twist_data(
        parsed.swing_twists, topology.joint_ordering, topology.mob_qpos_adr, topology.mob_dof_adr)
    m.nswingtwist = len(parsed.swing_twists)
    m.swing_twist_limit = wp.array(swing_twist_limits, dtype=SwingTwistLimit)
    return


def pack_couplers(m: Model, parsed: ParsedModel, topology: ModelTopology):
    """ Coordinate coupler constraints. Their functions were appended last in pack_custom_joints """
    couplers = parsed.couplers
    # Couplers need qdot = u, and projection sets each dependent coordinate directly from its independent one
    coord_mob_type = {coord: joint.mob_type for joint in topology.joints for coord in joint.coordinates}
    dependent = [coupler.dependent_coordinate for coupler in couplers]
    independent = {coupler.independent_coordinate for coupler in couplers}
    for coupler in couplers:
        for coord in (coupler.independent_coordinate, coupler.dependent_coordinate):
            if coord_mob_type[coord] not in (MobilizerType.PIN, MobilizerType.SLIDER, MobilizerType.CUSTOM):
                raise ValueError(f"Coupler {coupler.name}: coordinate {coord} must be on a pin, slider or "
                                 f"(non-root) custom joint")
        if dependent.count(coupler.dependent_coordinate) > 1 or coupler.dependent_coordinate in independent:
            raise ValueError(f"Coupler {coupler.name}: dependent coordinate {coupler.dependent_coordinate} "
                             f"is also constrained by another coupler")

    m.ncoupler = len(couplers)
    m.coupler_fnadr = to_warp_array(list(range(m.nfunctions - m.ncoupler, m.nfunctions)), dtype=int)
    m.coupler_scale = to_warp_array([coupler.scale for coupler in couplers], dtype=float)
    m.coupler_indep_qposadr = to_warp_array(
        apply_map_to_list([coupler.independent_coordinate for coupler in couplers], topology.qpos_ordering), dtype=int)
    m.coupler_indep_dofadr = to_warp_array(
        apply_map_to_list([coupler.independent_coordinate for coupler in couplers], topology.dof_ordering), dtype=int)
    m.coupler_dep_qposadr = to_warp_array(apply_map_to_list(dependent, topology.qpos_ordering), dtype=int)
    m.coupler_dep_dofadr = to_warp_array(apply_map_to_list(dependent, topology.dof_ordering), dtype=int)
    return


def pack_geoms(m: Model, geoms: list[GeomData], body_ordering: dict[str, int],
               body_parent_id: list[int], body_object_id: list[int]):
    """
    Collider (geom) fields, including broadphase pair registration. Also used to update colliders later.
    Needs the bodies packed (pack_bodies) and m.object_collides
    """
    geom_type = [geom.geom_type for geom in geoms]
    geom_body_id = apply_map_to_list([geom.body_name for geom in geoms], body_ordering)
    m.ngeom = len(geoms)
    m.geom_type = to_warp_array(geom_type, dtype=int)
    m.geom_bodyid = to_warp_array(geom_body_id, dtype=int)
    m.geom_X_loc = to_warp_array([geom.transform for geom in geoms], dtype=wp.transform)
    m.geom_size = to_warp_array([geom.size for geom in geoms], dtype=wp.vec3)
    m.geom_friction = to_warp_array([geom.friction for geom in geoms], dtype=wp.vec3)
    m.geom_stiffness = to_warp_array([geom.stiffness for geom in geoms], dtype=float)
    m.geom_dissipation = to_warp_array([geom.dissipation for geom in geoms], dtype=float)
    m.geom_transition_velocity = to_warp_array([geom.transition_velocity for geom in geoms], dtype=float)
    m.geom_priority = to_warp_array([geom.priority for geom in geoms], dtype=int)
    m.geom_aabb = to_warp_array([geom.aabb for geom in geoms], dtype=wp.vec3)
    m.geom_rbound = to_warp_array([geom.rbound for geom in geoms], dtype=float)

    # Broadphase registration
    geom_type_pair_count, nxn_geom_pair_filtered, nxn_pairid_filtered = (
        geom_helper.prepare_contacts(geom_type, geom_body_id, body_parent_id, m.ngeom,
                                     [body_object_id[b] for b in geom_body_id], m.object_collides))
    m.geom_pair_type_count = tuple(geom_type_pair_count)
    m.nxn_geom_pair_filtered = wp.array(nxn_geom_pair_filtered, dtype=wp.vec2i)
    m.nxn_pairid_filtered = wp.array(nxn_pairid_filtered, dtype=wp.vec2i)
    return


def pack_sites_and_contacts(m: Model, parsed: ParsedModel, topology: ModelTopology):
    """ Sites (muscle points, contact stations, markers, other stations) and the stateful contacts using them """
    sites = parsed.sites
    m.nsite = len(sites)
    m.nsite_muscle = len(parsed.sites_muscle)
    m.nsite_contact = len(parsed.sites_contact)
    m.nsite_marker = len(parsed.sites_marker)
    m.nsite_rem = len(parsed.sites_rem)
    m.site_adr_muscle = parsed.site_adr_muscle
    m.site_adr_contact = parsed.site_adr_contact
    m.site_adr_marker = parsed.site_adr_marker
    m.site_adr_rem = parsed.site_adr_rem
    m.site_bodyid = to_warp_array(
        apply_map_to_list([site.body_name for site in sites], topology.body_ordering), dtype=int)
    m.site_offset = to_warp_array([site.offset for site in sites], dtype=wp.vec3)
    m.site_cond_qposadr = to_warp_array(
        [site_coordinate_qposadr(site, (site.cond_coord,), topology)[0] for site in sites], dtype=int)
    m.site_cond_range = to_warp_array([site.cond_range for site in sites], dtype=wp.vec2)

    # Moving path points: their location functions were appended after the spatial transform functions,
    # followed only by the coupler functions
    fn_adr = m.nfunctions - len(parsed.couplers) - 3 * len(moving_sites(parsed))
    site_moving_fnadr = []
    for site in sites:
        if site.moving_fns is None:
            site_moving_fnadr.append(wp.vec3i(-1, -1, -1))
        else:
            site_moving_fnadr.append(wp.vec3i(fn_adr, fn_adr + 1, fn_adr + 2))
            fn_adr += 3
    m.site_moving_fnadr = to_warp_array(site_moving_fnadr, dtype=wp.vec3i)
    m.site_moving_qposadr = to_warp_array(
        [wp.vec3i(*site_coordinate_qposadr(site, site.moving_coords or (None,) * 3, topology)) for site in sites],
        dtype=wp.vec3i)
    m.site_moving_X_BF = to_warp_array([site.moving_X_BF for site in sites], dtype=wp.transform)

    for contact in parsed.stl_contacts:
        if topology.body_ordering[contact.station.body_name] == 0:
            raise ValueError(f"Stateful contact '{contact.name}' cannot act on the shared ground")
    stateful_contact_data = stateful_contact_helper.create_stateful_contact_data(
        stateful_contact_data=parsed.stl_contacts,
        site_start_stl=parsed.site_adr_contact,
        body_ordering=topology.body_ordering
    )
    m.nstlcontact = len(parsed.stl_contacts)
    m.stl_contact = wp.array(stateful_contact_data, dtype=StatefulContact)
    return


def moving_sites(parsed: ParsedModel) -> list[SiteData]:
    return [site for site in parsed.sites if site.moving_fns is not None]


def site_coordinate_qposadr(site: SiteData, coords: tuple[str | None, ...], topology: ModelTopology) -> list[int]:
    """ qpos addresses of the coordinates a conditional/moving site depends on, -1 for None """
    # A free joint's qpos holds a quaternion rather than its coordinates, so they can't drive a site
    free_coords = {coord for joint in topology.joints if joint.mob_type == MobilizerType.FREE
                   for coord in joint.coordinates}
    qposadr = []
    for coord in coords:
        if coord in free_coords:
            raise ValueError(f"Path point {site.name} depends on free-joint coordinate {coord}")
        qposadr.append(-1 if coord is None else topology.qpos_ordering[coord])
    return qposadr


def pack_visuals(m: Model, parsed: ParsedModel, topology: ModelTopology):
    visuals = parsed.visuals
    m.nvis = len(visuals)
    m.vis_bodyid = to_warp_array(
        apply_map_to_list([vis.body_name for vis in visuals], topology.body_ordering), dtype=int)
    m.vis_X_loc = to_warp_array([vis.transform for vis in visuals], dtype=wp.transform)


def pack_muscles(m: Model, parsed: ParsedModel, topology: ModelTopology):
    """ Muscle metadata, point paths, and function-based paths """
    muscles, function_paths = parsed.muscles, parsed.function_paths
    muscle_data = muscle_helper.create_muscle_metadata(muscles)
    m.nmuscle = len(muscles)
    m.muscle_data = muscle_data
    m.muscle_metadata = wp.array(muscle_data, dtype=MuscleMetadata)

    # Point paths
    muscle_pts_num = muscle_helper.get_muscle_pts_num(muscles)
    # shift by number of sites before muscles
    muscle_pts_adr = [adr + parsed.site_adr_muscle for adr in exclusive_scan(muscle_pts_num)]
    m.muscle_pts_num = to_warp_array(muscle_pts_num, dtype=int)
    m.muscle_pts_adr = to_warp_array(muscle_pts_adr, dtype=int)

    # Determine the path type for each muscle
    point_paths_group, function_paths_groups, function_paths_dim_order = (
        function_based_path_helper.path_type_to_muscle(function_paths))
    # Point paths with wrapping obstacles are solved separately (function-based paths take precedence)
    wrap_paths_group = [i for i in point_paths_group if muscles[i].obstacles]
    point_paths_group = [i for i in point_paths_group if not muscles[i].obstacles]
    m.muscle_pt_group = to_warp_array(point_paths_group, dtype=int)
    m.muscle_pt_group_tuple = tuple(point_paths_group)
    m.muscle_wrap_group = to_warp_array(wrap_paths_group, dtype=int)
    m.muscle_wrap_group_tuple = tuple(wrap_paths_group)
    pack_wrap_obstacles(m, [muscle if i in wrap_paths_group else None for i, muscle in enumerate(muscles)],
                        topology)
    m.muscle_fn_groups = tuple([to_warp_array(group, dtype=int) for group in function_paths_groups])
    m.muscle_fn_group_dim_order = function_paths_dim_order

    # Function-based paths
    fn_path_term_start, fn_path_term_count = function_based_path_helper.compute_fn_path_term_start_and_count(
        function_paths)
    m.fn_path_term_coeffs = to_warp_array(
        function_based_path_helper.get_fn_path_term_coeffs(function_paths), dtype=float)
    m.fn_path_term_start = to_warp_array(fn_path_term_start, dtype=int)
    m.fn_path_qpos_adr = to_warp_array(
        function_based_path_helper.get_fn_term_adr(function_paths, topology.qpos_ordering), dtype=PolyInts)
    m.fn_path_dimension = to_warp_array([path.dimension for path in function_paths], dtype=int)
    m.fn_path_order = to_warp_array([path.order for path in function_paths], dtype=int)
    return


def pack_wrap_obstacles(m: Model, muscles: list[MuscleData | None], topology: ModelTopology):
    """ Wrapping obstacles of each muscle's Scholz2015GeometryPath (None for muscles that don't wrap) """
    muscle_wrap_num = [len(muscle.obstacles) if muscle else 0 for muscle in muscles]
    obstacles = [obstacle for muscle in muscles if muscle for obstacle in muscle.obstacles]
    for muscle in muscles:
        if muscle and any(site.cond_coord or site.moving_fns for site in muscle.path_points):
            raise ValueError(f"Muscle {muscle.name} wraps, but has conditional or moving path points")
    m.nwrap = len(obstacles)
    m.muscle_wrap_num = to_warp_array(muscle_wrap_num, dtype=int)
    m.muscle_wrap_adr = to_warp_array(exclusive_scan(muscle_wrap_num), dtype=int)
    segments = [(i, obstacle.segment) for i, muscle in enumerate(muscles) if muscle for obstacle in muscle.obstacles]
    m.wrap_max_per_segment = max(segments.count(segment) for segment in segments) if segments else 0
    m.wrap_type = wp.array([obstacle.wrap_type for obstacle in obstacles], dtype=int)
    m.wrap_bodyid = wp.array(apply_map_to_list([obstacle.body_name for obstacle in obstacles],
                                               topology.body_ordering), dtype=int)
    m.wrap_X_BS = wp.array([obstacle.transform for obstacle in obstacles], dtype=wp.transform)
    m.wrap_size = wp.array([obstacle.size for obstacle in obstacles], dtype=wp.vec3)
    m.wrap_segment = wp.array([obstacle.segment for obstacle in obstacles], dtype=int)
    m.wrap_hint_on_surface_S = wp.array([obstacle.hint_on_surface for obstacle in obstacles], dtype=wp.vec3)
    return


def pack_actuators(m: Model, parsed: ParsedModel, topology: ModelTopology):
    actuator_data = actuator_helper.create_actuator_metadata(parsed.activation_actuators, topology.dof_ordering)
    m.nactuator = len(parsed.activation_actuators)
    m.actuator_data = actuator_data
    m.actuator_metadata = wp.array(actuator_data, dtype=ActuatorMetadata)
    return


def make_options(
        parsed: ParsedModel,
        integrator: IntegratorType,
        requires_visuals: bool,
        nv: int,
        nz: int,
        nbeam_visuals: int
) -> Option:
    return Option(
        gravity=parsed.gravity,
        explicit_gravity=True,
        implicit_damping=False,
        implicit_friction_damping=False,
        linearly_implicit_fibers=True,
        richardson_extrapolation=False,
        visuals=requires_visuals,
        nbeam_visuals=nbeam_visuals,

        activation_type=ActivationType.MILLARD,
        contraction_type=ContractionType.DGF,
        integrator=integrator,

        use_linear_stop=False,
        fused=False,

        # OpenSim uses 1e-5 rad and a 1e-10 geodesic accuracy, which float32 can't resolve
        wrap_smoothness_tol=WRAP_SMOOTHNESS_TOL,
        wrap_max_iterations=WRAP_MAX_ITERATIONS,
        wrap_geodesic_accuracy=WRAP_GEODESIC_ACCURACY,

        safety=0.9,
        min_shrink=0.1,
        max_grow=5.0,
        hysteresis_low=0.9,
        hysteresis_high=1.2,
        step_estimator=StepEstimator.PI_CONTROL,
        pi_alpha=0.7,
        pi_beta=0.4,
        min_step_size=1e-7,
        max_step_size=wp.inf,
        accuracy=0.01,
        use_inf_norm=False,
        qvel_weights=wp.full(nv, 1.0, dtype=float),
        z_weights=wp.full(nz, 1.0, dtype=float),
    )
