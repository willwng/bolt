import enum
from dataclasses import dataclass

import warp as wp

from bolt import consts

__all__ = [
    "TileBlockDim",
    "MobilizerType",
    "GeomType",
    "vec5",
    "vec6",
    "mat34",
    "mat36",
    "mat43",
    "PolyVec",
    "PolyInts",
    "PolyEval",
    "PolyPowCache",
    "WrapType",
    "WrapStatus",
    "WrapGeodesic",
    "SpatialInertia",
    "ArticulatedInertia",
    "CoordinateLimitForce",
    "SwingTwistLimit",
    "StatefulContact",
    "array",
    "ActivationType",
    "ContractionType",
    "IntegratorType",
    "StepEstimator",
    "Option",
    "ResidualResult",
    "MuscleMetadata",
    "ActuatorMetadata",
    "MuscleLengthInfo",
    "FiberVelocityInfo",
    "MuscleDynamicsInfo",
    "MeshLoadResult",
    "Model",
    "Contact",
    "IntegratorStateScratch",
    "IntegratorDotScratch",
    "Data",
    "Adjoint",
    "AdjointScratch",
]


@dataclass
class TileBlockDim:
    """Block dimension 'block_dim' settings for wp.launch_tiled. """

    # Variable-step integration
    adjust_scales: int = 16
    error_step: int = 16
    restore_state: int = 16

    # function-based muscle paths
    muscle_path: int = 32


class MobilizerType(enum.IntEnum):
    """Type of mobilizer

    Attributes:
      WORLD: dummy joint for ground                                   (0,)
      WELD: no dofs                                                   (0,)
      FREE:  global position and orientation (quat)                   (7,)
      PIN: rotation angle (rad) around joint z-axis                   (1,)
      SLIDER: sliding distance along body-fixed axis                  (1,)
      UNIVERSAL: two rotation angles (rad) around joint x- and y-axes (2,)
      GIMBAL: three euler angles (XYZ order)                          (3,)
      BEAM: Cantilever Free Beam bending model                        (3,)
      ELLIPSOID: Ellipsoid joint                                      (3,)
      BALL:  orientation (quat) relative to parent                    (4,)
      CUSTOM: custom joint with up to 6 dofs                          (<=6,)
    """

    WORLD = 0
    WELD = 1
    FREE = 2
    PIN = 3
    SLIDER = 4
    UNIVERSAL = 5
    GIMBAL = 6
    BEAM = 7
    ELLIPSOID = 8
    BALL = 9
    CUSTOM = 10


class GeomType(enum.IntEnum):
    """Type of geometry.

    Attributes:
      PLANE: plane
      HFIELD: heightfield
      SPHERE: sphere
      CAPSULE: capsule
      ELLIPSOID: ellipsoid
      CYLINDER: cylinder
      BOX: box
      MESH: mesh
    """

    PLANE = 0
    HFIELD = 1
    SPHERE = 2
    CAPSULE = 3
    ELLIPSOID = 4
    CYLINDER = 5
    BOX = 6
    MESH = 7


class vec5(wp.types.vector(length=5, dtype=float)):
    pass


class vec6(wp.types.vector(length=6, dtype=float)):
    pass


class mat34(wp.types.matrix(shape=(3, 4), dtype=float)):
    pass


class mat36(wp.types.matrix(shape=(3, 6), dtype=float)):
    pass


class mat43(wp.types.matrix(shape=(4, 3), dtype=float)):
    pass


# Used for function-based fitting for muscle paths
class PolyVec(wp.types.vector(length=consts.MAX_POLY_NUM_DOFS, dtype=float)):
    pass


class PolyInts(wp.types.vector(length=consts.MAX_POLY_NUM_DOFS, dtype=int)):
    pass


class PolyEval(wp.types.vector(length=consts.MAX_POLY_NUM_DOFS + 1, dtype=float)):
    pass


class PolyPowCache(wp.types.matrix(shape=(consts.MAX_POLY_NUM_DOFS, consts.MAX_POLY_ORDER + 1), dtype=float)):
    pass


class WrapType(enum.IntEnum):
    """Type of wrapping obstacle surface (Scholz2015GeometryPath)

    Attributes:
      SPHERE: sphere, size = (radius, -, -)
      CYLINDER: infinite cylinder along the surface z-axis, size = (radius, -, -)
      ELLIPSOID: ellipsoid, size = radii
      TORUS: torus around the surface z-axis, size = (torus radius, tube radius, -)
    """

    SPHERE = 0
    CYLINDER = 1
    ELLIPSOID = 2
    TORUS = 3


class WrapStatus(enum.IntEnum):
    """Wrapping status of an obstacle in a muscle path (see Simbody's CableSpan)

    Attributes:
      UNINITIALIZED: not yet initialized from the contact hint (zero-initialized, or the world was reset)
      INITIAL_GUESS: initialize the geodesic from the contact hint
      IN_CONTACT: the path wraps over the obstacle
      LIFTED: the path misses the obstacle, and tracks the point on the line nearest the surface
    """

    UNINITIALIZED = 0
    INITIAL_GUESS = 1
    IN_CONTACT = 2
    LIFTED = 3


@wp.struct
class WrapGeodesic:
    """
    The geodesic over an obstacle, in the obstacle's surface frame S, and the warm start for the next evaluation.
    P is the initial contact point and Q the final contact point. The Frenet frames are (tangent, normal, binormal).
    """
    status: int  # WrapStatus
    p_P: wp.vec3
    t_P: wp.vec3
    n_P: wp.vec3
    p_Q: wp.vec3
    t_Q: wp.vec3
    n_Q: wp.vec3
    length: float
    curvatures_P: wp.vec2  # curvatures in the (tangent, binormal) directions
    curvatures_Q: wp.vec2
    torsion_P: float
    torsion_Q: float
    jacobi_Q: wp.vec2  # (translational, rotational) Jacobi scalars at Q
    jacobi_dot_Q: wp.vec2
    tracking_point: wp.vec3  # if lifted: the point on the straight line nearest the surface
    step_size: float  # initial step size for the next geodesic integration (implicit surfaces only)
    turning: float  # total turning of the tangent along the geodesic (integral of |normal curvature|)


@wp.struct
class SpatialInertia:
    m: float  # mass
    p: wp.vec3  # mass center
    G: wp.mat33  # unit inertia measured in the body frame (not about COM frame)


@wp.struct
class ArticulatedInertia:
    M: wp.mat33  # mass
    J: wp.mat33  # inertia
    F: wp.mat33  # mass moment


@wp.struct
class CoordinateLimitForce:
    qpos_range: wp.vec2
    qpos_adr: int
    dof_adr: int
    stiffness: wp.vec2
    damping: float
    transition: float


@wp.struct
class SwingTwistLimit:
    qpos_adr: int
    dof_adr: int

    twist_range: wp.vec2
    swing1_range: wp.vec2
    swing2_range: wp.vec2
    stiffness: float
    damping: float


@wp.struct
class StatefulContact:
    contact_plane_transform: wp.transform
    shape_parameters: wp.vec3
    normal_viscosity: float
    max_normal_force: float
    friction_elasticity: float
    friction_viscosity: float
    settle_velocity: float
    initial_mu_static: float
    initial_mu_kinetic: float
    margin: float
    use_exp_force: bool

    siteid: int
    bodyid: int
    station_B: wp.vec3


def array(*args) -> wp.array:
    """A wrapper around wp.array that adds extra metadata to ease type introspection.

    Format is array(dim_1, dim_2, ..., dtype).  dim may be a constant int, or reference a size from
    Model or Data (e.g. "nq" or "nworld").  dim may also be "*", which means any nonzero size.
    """
    shape, dtype = args[:-1], args[-1]

    arr = wp.array(ndim=len(shape), dtype=dtype)
    arr.shape = shape

    return arr


class ActivationType(enum.IntEnum):
    """ Muscle activation dynamics
    Attributes:
        DGF: DeGroote-Fregly muscle activation dynamics
        MILLARD: Millard muscle activation dynamics
    """
    DGF = 1
    MILLARD = 2


class ContractionType(enum.IntEnum):
    """ Muscle contraction dynamics
    Attributes:
        DGF: DeGroote-Fregly muscle contraction dynamics
        MILLARD: Millard muscle contraction dynamics (splines)
        DGF_MILLARD_PASSIVE: DeGroote-Fregly contraction dynamics with Millard passive curve
        MUJOCO: MuJoCo muscle model (fixed pennation angle and rigid tendon)
    """
    DGF = 1
    MILLARD = 2
    DGF_MILLARD_PASSIVE = 3
    MUJOCO = 4


class IntegratorType(enum.IntEnum):
    """ Integrator type.
    Attributes:
        EULER_FIXED: Fixed-step Euler (semi-implicit)
        RK4_FIXED: Fixed-step 4th-order Runge-Kutta
        EULER_ADAPTIVE: Adaptive-step Euler
        RK_MERSON_ADAPTIVE: Adaptive-step 4th-order Runge-Kutta-Merson
    """
    EULER_FIXED = 1
    RK4_FIXED = 2
    EULER_ADAPTIVE = 3
    RK_MERSON_ADAPTIVE = 4


class StepEstimator(enum.IntEnum):
    """ Step size estimator for variable-step integration.
    Attributes:
        INTEGRAL_CONTROL: integral controller, h * (tol/err)^(1/order)
        PI_CONTROL: PI controller, which also uses the error of the previous accepted step
    """
    INTEGRAL_CONTROL = 1
    PI_CONTROL = 2


@dataclass
class Option:
    """

    Attributes:
      gravity: gravitational acceleration vector, in ground
      explicit_gravity: flag to compute gravity as an explicit force (or as fictitious acceleration)
      implicit_damping: flag to add h*damping to mass matrix for implicit damping
      implicit_friction_damping: flag to add h*(linearized Hunt-Crossley friction damping) to the articulated inertias
      linearly_implicit_fibers: (adaptive Euler, DGF curves) flag to update the stiff compliant fibers' states (h*|J| >
        0.5) linearly implicitly, s += h*(sdot + h*sdot_t)/(1 - h*J), with J = d sdot/ds and sdot_t = d sdot/dt at
        fixed s in closed form from the muscle info; the other fibers take the explicit update
      richardson_extrapolation: (adaptive Euler; default off) flag to propagate 2*y_half - y_full on accepted
        attempts (local extrapolation: second order at no extra cost; the error estimate is unchanged). Use with
        implicit_friction_damping: with explicit friction it halves the stable step. Fibers at a kink of sdot (slack
        tendon, tendon-force clamp) and actuator activations are not extrapolated; the fiber gate uses the full step
      visuals: whether to handle visual geometry
      nbeam_visuals: number of beam visuals (for rendering beams joints)

      activation_type: muscle activation dynamics type (ActivationType)
      contraction_type: muscle contraction dynamics type (ContractionType)
      integrator: integrator type (IntegratorType)

      use_linear_stop: (debugging) use LinearStop instead of CoordinateLimitForce
      fused: (CUDA, EULER_ADAPTIVE) run fwd and step with the model's generated warp-per-world CUDA kernels
        (bolt/_src/cuda) instead of the per-stage Warp kernels. Set it with load_model(fused=True), which checks the
        model is supported (bolt/_src/cuda/pipeline.py: check_supported) and builds the kernels

      wrap_smoothness_tol: (wrapping) max misalignment (rad) between straight and curved path segments. A path
        that folds back on itself (a straight segment running backward along a curved one) is therefore never smooth
      wrap_max_iterations: (wrapping) max solver iterations per path segment and evaluation
      wrap_geodesic_accuracy: (wrapping) accuracy of the geodesic integrator over implicit surfaces

      safety: (variable-step integration) safety factor
      min_shrink: (variable-step integration) minimum step shrink factor
      max_grow: (variable-step integration) maximum step grow factor
      min_step_size: (variable-step integration) minimum step size
      max_step_size: (variable-step integration) maximum step size
      hysteresis_low: (variable-step integration) error hysteresis lower bound
      hysteresis_high: (variable-step integration) error hysteresis upper bound
      step_estimator: (variable-step integration) step size estimator (StepEstimator)
      pi_alpha: (variable-step integration) PI controller gain on the current error, divided by the error order
      pi_beta: (variable-step integration) PI controller gain on the previous accepted error, divided by the error order
      accuracy: (variable-step integration) target accuracy
      use_inf_norm: (variable-step integration) whether to use infinity norm for error calculation
      qvel_weights: (variable-step integration) weights for qvel error calculation
      z_weights: (variable-step integration) weights for additional state error calculation
    """

    gravity: wp.vec3
    explicit_gravity: bool
    implicit_damping: bool
    implicit_friction_damping: bool
    linearly_implicit_fibers: bool
    richardson_extrapolation: bool
    visuals: bool
    nbeam_visuals: int

    activation_type: ActivationType
    contraction_type: ContractionType
    integrator: IntegratorType

    use_linear_stop: bool
    fused: bool

    # Muscle wrapping (Scholz2015GeometryPath) options
    wrap_smoothness_tol: float
    wrap_max_iterations: int
    wrap_geodesic_accuracy: float

    # Variable-step integration options
    safety: float
    min_shrink: float
    max_grow: float
    min_step_size: float
    max_step_size: float
    hysteresis_low: float
    hysteresis_high: float
    step_estimator: StepEstimator
    pi_alpha: float
    pi_beta: float
    accuracy: float
    use_inf_norm: bool
    qvel_weights: array("nv", float)
    z_weights: array("nz", float)


@wp.struct
class ResidualResult:
    """
    Residual result from solving for muscle equilibrium.
    """
    norm_tendon_force: float
    residual: float

    pennation_angle: float
    fiber_length: float
    norm_fiber_length: float
    tendon_length: float
    norm_tendon_length: float
    norm_tendon_velocity: float
    active_fiber_force: float
    fiber_velocity: float
    fiber_force_along_tendon: float


@wp.struct
class MuscleMetadata:
    """Muscle metadata. """
    ignore_tendon_compliance: bool

    max_isometric_force: float
    optimal_fiber_length: float
    tendon_slack_length: float
    optimal_pennation_angle: float
    fiber_damping: float
    v_max: float

    min_norm_fiber_length: float
    max_norm_fiber_length: float

    # Active force-length curve
    active_force_width_scale: float

    # Passive force-length curve
    strain_at_zero_force: float
    strain_at_one_norm_force: float
    stiffness_at_low_force: float
    stiffness_at_one_norm_force: float
    curviness: float

    # Activation dynamics
    activation_time_const: float
    deactivation_time_const: float
    activation_dynamics_smoothing: float
    min_activation: float
    max_activation: float


@wp.struct
class ActuatorMetadata:
    """Actuator metadata. """
    optimal_force: float
    activation_time_constant: float
    coordinate: int
    default_activation: float

    min_activation: float
    max_activation: float


@wp.struct
class MuscleLengthInfo:
    """ Dynamic length info for muscle length calculation """
    fiber_length: float
    fiber_length_along_tendon: float
    norm_fiber_length: float
    tendon_length: float
    norm_tendon_length: float
    tendon_strain: float
    pennation_angle: float
    cos_pennation_angle: float
    sin_pennation_angle: float

    fiber_passive_force_length_multiplier: float
    fiber_active_force_length_multiplier: float
    tendon_force_multiplier: float
    fiber_state_clamped: bool


@wp.struct
class FiberVelocityInfo:
    """ Dynamic velocity info for muscle velocity calculation """
    fiber_velocity: float
    fiber_velocity_along_tendon: float
    norm_fiber_velocity: float
    pennation_angular_velocity: float
    tendon_velocity: float
    norm_tendon_velocity: float
    fiber_force_velocity_multiplier: float
    fiber_damping_force_multiplier: float


@wp.struct
class MuscleDynamicsInfo:
    """ Dynamic info for muscle force calculation """
    fiber_force: float
    fiber_force_along_tendon: float
    norm_fiber_force: float
    active_fiber_force: float
    passive_fiber_force: float
    tendon_force: float
    norm_tendon_force: float


@dataclass
class MeshLoadResult:
    """ Result of loading a mesh from file """
    file: str
    scale: tuple[float, float, float]


@dataclass
class Model:
    """Model definition and parameters.

    Attributes:
      nbody: number of bodies
      nq: number of generalized coordinates
      nv: number of generalized speeds
      nmuscle: number of muscles
      nactuator: number of "ideal" actuators
      nz: number of additional state variables
      njnts_cst: number of custom joints
      nbeams: number of beam joints
      ngeom: number of collision geometry
      nstlcontact: number of stateful contact forces
      nvis: number of visual geometry
      nsite: number of sites
      nlimitforce: number of (CoordinateLimitForce) limits
      nswingtwist: number of swing-twist limits
      nwrap: number of muscle wrapping obstacles (summed over muscles)
      ncoupler: number of coordinate coupler constraints
      nobject: number of objects (models) sharing the world: a scene's (bolt.load_scene), or 1. Each object's bodies,
        qpos, dofs, muscles, actuators, geoms and sites (within each site group) are contiguous, object after object
      object_collides: for each object, whether its geoms collide with other objects' geoms

      nfunctions: number of custom functions
      nlinearfn: number of linear functions
      nconstfn: number of constant functions
      npolyfn: number of polynomial functions
      nsplinefn: number of spline functions

      nsite_muscle: number of sites for muscles
      nsite_contact: number of sites for contacts
      nsite_marker: number of sites for markers
      nsite_rem: number of remaining sites
      site_adr_muscle: starting index of sites for muscles
      site_adr_contact: starting index of sites for contacts
      site_adr_marker: starting index of sites for markers
      site_adr_rem: starting index of remaining sites

      opt: physics options
      muscle_metadata: muscle metadata                         (nmuscle,)
      muscle_data: same as above, but intended for future modification

      actuator_metadata: actuator metadata                     (nactuator,)
      actuator_data: same as above, but intended for future modification

      body_mass: mass                                          (nbody,)
      body_unit_inertia_OB_B: inertia about B body frame       (nbody, mat33)
      body_mass_center: local transform of center of mass      (nbody, transform)

      body_parentid: id of body's parent                       (nbody,)
      body_objectid: object of each body (-1 for ground)       (nbody,)
      body_tree: list of body ids by tree level
      body_children: list of body ids of each body's children
      body_children_adr: start adr in 'body_children'          (nbody,)
      body_children_num: number of children for each body      (nbody,)

      mob_type: type of joint's mobilizer (MobilizerType)      (nbody,)
      mob_qposadr: start adr in qpos for joint's data          (nbody,)
      mob_dofnum: number of dofs for each joint                (nbody,)
      mob_dofadr: start adr in qvel for joint's data           (nbody,)
      mob_X_PF: parent -> parent joint frame                   (nbody, transform)
      mob_X_MB: mobilizer -> child                             (nbody, transform)
      mob_extra_info: extra info for each mobilizer            (nbody, vec3)

     * custom functions *
      linear_fn_mb: slope, intercept                           (nlinearfn, vec2)
      const_fn_c: constant value                               (nconstfn,)
      poly_fn_coeff: polynomial coefficients                   (total number of coefficients)
      poly_fn_coeff_adr: starting adr in coeffs                (npolyfn,)
      poly_fn_coeff_num: num coefficients for each poly fn     (npolyfn,)
      spline_fn_xy_y2s: (x, y, y'') for spline fn              (total number of (x, y) pairs)
      spline_fn_xys_adr: starting adr in xys                   (nsplinefn,)
      spline_fn_xys_num: num (x, y) pairs for each spline fn   (nsplinefn,)
      linear_fn_adr: "global" fn address for each linear fn    (nlinearfn,)
      const_fn_adr: "global" fn address for each const fn      (nconstfn,)
      poly_fn_adr: "global" fn address for each polynomial fn  (npolyfn,)
      spline_fn_adr: "global" fn address for each spline fn    (nsplinefn,)
      linear_fn_qpos_adr: qpos address for linear fn input     (nlinearfn,)
      poly_fn_qpos_adr: qpos address for polynomial fn input   (npolyfn,)
      spline_fn_qpos_adr: qpos address for spline fn input     (nsplinefn,)

     * custom joints *
      mob_to_cst_id: map mobilizer idx -> custom joint idx     (nbody,)
      cst_to_mob_id: map custom joint idx -> mobilizer idx     (njnts_cst,)
      cst_txfm_axes: custom transform axes (3 rot, 3 trans)    (njnts_cst, 6, vec3)
      cst_txfm_dof: dof idx offset (FROM JOINT) for each txfm  (njnts_cst, 6)

     * beam joints *
      beam_to_mob_id: map beam idx -> mobilizer idx             (nbeams,)

     * stiffness/damping *
      dof_damping: damping coefficient                         (nv)
      dof_armature: armature added to joint-space inertia diag (nv,)
      dof_stiffness: stiffness coefficient                     (nv)
      qpos_spring_rest: rest position for dof spring           (nq,)

     * limits *
      coordinate_limit_force: coordinate limit forces          (nlimitforce, CoordinateLimitForce)
      swing_twist_limit: swing-twist limits for quaternions    (nswingtwist, SwingTwistLimit)

     * coordinate coupler constraints: q_dep = scale * f(q_indep) *
      coupler_fnadr: "global" fn address of f                  (ncoupler,)
      coupler_scale: scale factor                              (ncoupler,)
      coupler_indep_qposadr: qpos address of q_indep           (ncoupler,)
      coupler_indep_dofadr: dof address of q_indep             (ncoupler,)
      coupler_dep_qposadr: qpos address of q_dep               (ncoupler,)
      coupler_dep_dofadr: dof address of q_dep                 (ncoupler,)

     * collision geometry *
      geom_type: geometric type (GeomType)                     (ngeom,)
      geom_bodyid: id of geom's body                           (ngeom,)
      geom_X_loc: local transform of geom rel. to body         (ngeom, transform)
      geom_size: geom-specific size parameters                 (ngeom, 3)
      geom_friction: friction for (slide, spin, roll)          (ngeom, 3)
      geom_stiffness: contact stiffness (Hunt-Crossley)        (ngeom,)
      geom_dissipation: contact dissipation (Hunt-Crossley)    (ngeom,)
      geom_transition_velocity: friction transition velocity   (ngeom,)
      geom_priority: collision priority (Hunt-Crossley)        (ngeom,)
      geom_aabb: geom frame bounding box (center, half-exts)   (ngeom, 2, 3)
      geom_rbound: bounding sphere radius                      (ngeom,)

      stl_contact: stateful contact force parameters           (nstlcontact, StatefulContact)

     * colliders *
      geom_pair_type_count: count of max number of each potential collision
      nxn_geom_pair_filtered: valid collision pair geom ids    (<=ngeom*(ngeom-1)/2,)
      nxn_pairid_filtered: active subset of nxn_pairid         (<=ngeom*(ngeom-1)/2, 2)

     * visuals *
      vis_bodyid: id of visual geometry's body                 (nvis,)
      vis_X_loc: local transform of visual rel. to body        (nvis, transform)

     * sites *
      site_bodyid: id of site's body                           (nsite,)
      site_offset: local position offset rel. to body          (nsite, 3)
      site_cond_qposadr: qpos address gating a conditional     (nsite,)
                         path point, -1 if always active
      site_cond_range: qpos range where the point is active    (nsite, 2)
      site_moving_fnadr: location functions (x, y, z) of a     (nsite, 3)
                         moving path point, -1 if static
      site_moving_qposadr: qpos address of each location fn    (nsite, 3)
      site_moving_X_BF: moving point frame rel. to body        (nsite, transform)

     * muscles *
      muscle_pts_adr: address of first point in muscle's path  (nmuscle,)
      muscle_pts_num: number of points in muscle's path        (nmuscle,)

     * muscle paths *
      muscle_pt_group: muscle ids for point paths
      muscle_pt_group_tuple: muscle ids for point paths (tuple for post processing)
      muscle_wrap_group: muscle ids for wrapping (Scholz2015) paths
      muscle_wrap_group_tuple: muscle ids for wrapping paths (tuple for post processing)
      muscle_fn_groups: muscle ids for function paths, grouped by same (dim, order)
      muscle_fn_group_dim_order: (dimension, order) of each muscle_fn_groups group

     * muscle function-based paths *
      fn_path_qpos_adr: qpos adr for each muscle fn path term  (nmuscle, PolyInt)
      fn_path_dimension: number of dependent variables         (nmuscle,)
      fn_path_order: order of polynomial function              (nmuscle,)
      fn_path_term_start: starting adr of each muscle's terms  (nmuscle,)
      fn_path_term_coeffs: coefficients of all fn path terms   (total number of terms,)

     * muscle wrapping obstacles (Scholz2015GeometryPath) *
      muscle_wrap_adr: address of first obstacle in muscle     (nmuscle,)
      muscle_wrap_num: number of obstacles in muscle's path    (nmuscle,)
      wrap_max_per_segment: max obstacles between two consecutive path points of any muscle
      wrap_type: type of obstacle surface (WrapType)           (nwrap,)
      wrap_bodyid: id of obstacle's body                       (nwrap,)
      wrap_X_BS: surface frame rel. to body                    (nwrap, transform)
      wrap_size: surface-specific size parameters              (nwrap, 3)
      wrap_segment: index of the path point before obstacle,   (nwrap,)
                    relative to the muscle's first path point
      wrap_hint_on_surface_S: contact point hint in the        (nwrap, 3)
                              surface frame, projected to the
                              nearest point of the surface
                              (NaN if none)
    """

    nbody: int
    nq: int
    nv: int
    nmuscle: int
    nactuator: int
    nz: int
    njnts_cst: int
    nbeams: int
    ngeom: int
    nstlcontact: int
    nvis: int
    nsite: int
    nlimitforce: int
    nswingtwist: int
    nwrap: int
    ncoupler: int
    nobject: int
    object_collides: tuple[bool, ...]

    nfunctions: int
    nlinearfn: int
    nconstfn: int
    npolyfn: int
    nsplinefn: int

    nsite_muscle: int
    nsite_contact: int
    nsite_marker: int
    nsite_rem: int
    site_adr_muscle: int
    site_adr_contact: int
    site_adr_marker: int
    site_adr_rem: int

    opt: Option
    muscle_metadata: array("nmuscle", MuscleMetadata)
    muscle_data: list[MuscleMetadata]

    actuator_metadata: array("nactuator", ActuatorMetadata)
    actuator_data: list[ActuatorMetadata]

    body_mass: array("nbody", float)
    body_unit_inertia_OB_B: array("nbody", wp.mat33)
    body_mass_center: array("nbody", wp.vec3)

    body_parentid: array("nbody", int)
    body_objectid: array("nbody", int)
    body_tree: tuple[wp.array(dtype=int), ...]
    body_children: array("*", int)
    body_children_adr: array("nbody", int)
    body_children_num: array("nbody", int)

    mob_type: array("nbody", int)
    mob_qposadr: array("nbody", int)
    mob_dofadr: array("nbody", int)
    mob_qposnum: array("nbody", int)
    mob_dofnum: array("nbody", int)
    mob_X_PF: array("nbody", wp.transform)
    mob_X_MB: array("nbody", wp.transform)
    mob_extra_info: array("nbody", wp.vec3)

    mob_to_cst_id: array("nbody", int)
    cst_to_mob_id: array("njnts_cst", int)
    cst_txfm_axes: array("njnts_cst", 6, wp.vec3)
    cst_txfm_dof: array("njnts_cst", 6, int)

    beam_to_mob_id: array("nbeams", int)

    linear_fn_mb: array("nlinearfn", wp.vec2)
    const_fn_c: array("nconstfn", float)
    poly_fn_coeff: array("*", float)
    poly_fn_coeff_adr: array("npolyfn", int)
    poly_fn_coeff_num: array("npolyfn", int)
    spline_fn_xy_y2s: array("*", wp.vec3)
    spline_fn_xys_adr: array("nsplinefn", int)
    spline_fn_xys_num: array("nsplinefn", int)

    linear_fn_adr: array("nlinearfn", int)
    const_fn_adr: array("nconstfn", int)
    poly_fn_adr: array("npolyfn", int)
    spline_fn_adr: array("nsplinefn", int)

    linear_fn_qpos_adr: array("nlinearfn", int)
    poly_fn_qpos_adr: array("npolyfn", int)
    spline_fn_qpos_adr: array("nsplinefn", int)

    dof_damping: array("nv", float)
    dof_armature: array("nv", float)
    dof_stiffness: array("nv", float)
    qpos_spring_rest: array("nq", float)

    coordinate_limit_force: array("nlimitforce", CoordinateLimitForce)
    swing_twist_limit: array("nswingtwist", SwingTwistLimit)

    coupler_fnadr: array("ncoupler", int)
    coupler_scale: array("ncoupler", float)
    coupler_indep_qposadr: array("ncoupler", int)
    coupler_indep_dofadr: array("ncoupler", int)
    coupler_dep_qposadr: array("ncoupler", int)
    coupler_dep_dofadr: array("ncoupler", int)

    # Collision geometry
    geom_type: array("ngeom", int)
    geom_bodyid: array("ngeom", int)
    geom_X_loc: array("ngeom", wp.transform)
    geom_size: array("ngeom", wp.vec3)
    geom_friction: array("ngeom", wp.vec3)
    geom_stiffness: array("ngeom", float)
    geom_dissipation: array("ngeom", float)
    geom_transition_velocity: array("ngeom", float)
    geom_priority: array("ngeom", int)
    geom_aabb: array("ngeom", 2, wp.vec3)
    geom_rbound: array("ngeom", float)

    stl_contact: array("nstlcontact", StatefulContact)

    geom_pair_type_count: tuple[int, ...]
    nxn_geom_pair_filtered: array("<=ngeom*(ngeom-1)/2", wp.vec2i)
    nxn_pairid_filtered: array("<=ngeom*(ngeom-1)/2", wp.vec2i)

    # Visual geometry
    vis_bodyid: array("nvis", int)
    vis_X_loc: array("nvis", wp.transform)

    # Attachment sites (muscle path)
    site_bodyid: array("nsite", int)
    site_offset: array("nsite", wp.vec3)
    site_cond_qposadr: array("nsite", int)
    site_cond_range: array("nsite", wp.vec2)
    site_moving_fnadr: array("nsite", wp.vec3i)
    site_moving_qposadr: array("nsite", wp.vec3i)
    site_moving_X_BF: array("nsite", wp.transform)

    # Muscles
    muscle_pts_adr: array("nmuscle", int)
    muscle_pts_num: array("nmuscle", int)

    # Muscle paths
    muscle_pt_group: array("*", int)
    muscle_pt_group_tuple: tuple[int, ...]
    muscle_wrap_group: array("*", int)
    muscle_wrap_group_tuple: tuple[int, ...]
    muscle_fn_groups: tuple[wp.array(dtype=int), ...]
    muscle_fn_group_dim_order: tuple[tuple[int, int], ...]

    # Polynomial/function paths
    fn_path_qpos_adr: array("nmuscle", PolyInts)
    fn_path_dimension: array("nmuscle", int)
    fn_path_order: array("nmuscle", int)
    fn_path_term_start: array("nmuscle", int)
    fn_path_term_coeffs: array("*", float)

    # Muscle wrapping obstacles
    muscle_wrap_adr: array("nmuscle", int)
    muscle_wrap_num: array("nmuscle", int)
    wrap_max_per_segment: int
    wrap_type: array("nwrap", int)
    wrap_bodyid: array("nwrap", int)
    wrap_X_BS: array("nwrap", wp.transform)
    wrap_size: array("nwrap", wp.vec3)
    wrap_segment: array("nwrap", int)
    wrap_hint_on_surface_S: array("nwrap", wp.vec3)

    block_dim: TileBlockDim


@dataclass
class Contact:
    """Contact data.

    Attributes:
      dist: distance between nearest points; neg: penetration          (naconmax,)
      pos: position of contact point: midpoint between geoms           (naconmax, 3)
      frame: normal is in [0-2], points from geom[0] to geom[1]        (naconmax, 3, 3)
      friction: tangent1, 2, spin, roll1, 2                            (naconmax, 5)
      dim: contact space dimensionality: 1, 3, 4 or 6                  (naconmax,)
      curvature: effective radius of curvature                         (naconmax,)
      stiffness: contact stiffness                                     (naconmax,)
      dissipation: contact dissipation                                 (naconmax,)
      transition_velocity: contact transition velocity                 (naconmax,)
      geom: geom ids                                                   (naconmax, 2)
      worldid: world id                                                (naconmax,)
    """

    dist: array("naconmax", float)
    pos: array("naconmax", wp.vec3)
    frame: array("naconmax", wp.mat33)
    friction: array("naconmax", vec5)
    dim: array("naconmax", int)
    curvature: array("naconmax", float)
    stiffness: array("naconmax", float)
    dissipation: array("naconmax", float)
    transition_velocity: array("naconmax", float)
    geom: array("naconmax", wp.vec2i)
    worldid: array("naconmax", int)


@dataclass
class IntegratorStateScratch:
    time: array("nworld", wp.float64)
    qpos: array("nworld", "nq", float)
    qvel: array("nworld", "nv", float)
    m_state: array("nworld", "nmuscle", float)
    m_act: array("nworld", "nmuscle", float)
    a_act: array("nworld", "nactuator", float)
    stl_contact_state: array("nworld", "nstlcontact", wp.vec3)
    wrap_geodesic: array("nworld", "nwrap", WrapGeodesic)  # warm start of the wrapping solver


@dataclass
class IntegratorDotScratch:
    qdot: array("nworld", "nq", float)
    qacc: array("nworld", "nv", float)
    m_state_dot: array("nworld", "nmuscle", float)
    m_act_dot: array("nworld", "nmuscle", float)
    a_act_dot: array("nworld", "nactuator", float)
    stl_contact_state_dot: array("nworld", "nstlcontact", wp.vec3)


@dataclass
class Data:
    """Dynamic state that updates each step.

    Attributes:
      nworld: number of parallel worlds being simulated
      naconmax: maximum number of contacts total
      rng_state: random number generator state (if needed)

      world_reset: whether the world needs to be reset            (nworld,)
      next_time: final target time for integrator (tMax)          (nworld,)

      * Current state *
      time: simulation time                                       (nworld,)
      qpos: generalized position                                  (nworld, nq)
      qvel: generalized speeds                                    (nworld, nv)
      m_state: muscle state variable                              (nworld, nmuscles)
      m_act: muscle activation                                    (nworld, nmuscles)
      a_act: actuator activation                                  (nworld, nactuator)
      stl_contact_state: state variable for stateful contact      (nworld, nstlcontact, 3)

     * current controls *
      m_excitations: muscle excitations                           (nworld, nmuscles)
      a_excitations: actuator excitations                         (nworld, nactuator)

     * State derivatives *
      qdot: derived from qvel, i.e. qdot = N(q) @ qvel            (nworld, nq)
      qacc: acceleration                                          (nworld, nv)
      m_state_dot: time-derivative of muscle state variable       (nworld, nmuscles)
      m_act_dot: time-derivative of muscle activation             (nworld, nmuscle)
      a_act_dot: time-derivative of actuator activation           (nworld, nactuator)
      stl_contact_state_dot: derivative info of contact state     (nworld, nstlcontact, 3)

     * simulator forces
        body_F_ are Cartesian forces applied to bodies.
        ufrc_ are generalized forces (in generalized speed space)
        qfrc_ are generalized forces (in generalized position space, need to be converted)
     *
      body_F_gravity: gravity Cartesian force/torque on body      (nworld, nbody, 6)
      body_F_contact: contact Cartesian force/torque on body      (nworld, nbody, 6)
      body_F_muscle: muscle Cartesian force/torque on body        (nworld, nbody, 6)
      body_F: net Cartesian force/torque on body                  (nworld, nbody, 6)
      body_C_contact: Hunt-Crossley friction damping body matrix  (nworld, nbody, 6, 6)
      qfrc_muscle: muscle generalized force in qpos space         (nworld, nq)
      ufrc_spring: passive spring force                           (nworld, nv)
      ufrc_damper: passive damper force                           (nworld, nv)
      ufrc_muscle: muscle generalized force                       (nworld, nv)
      ufrc_actuator: actuator generalized force                   (nworld, nv)
      ufrc_limit: dof limit generalized force                     (nworld, nv)
      ufrc_total: net generalized force                           (nworld, nv)

     * debugging/analytics only forces
      qfrc_muscle_passive: only passive component of muscle force (nworld, nq)
      qfrc_muscle_passive_breakdown: breakdown above per muscle   (nworld, nq, nmuscle)
      qfrc_muscle_active_breakdown: breakdown of active forces    (nworld, nq, nmuscle)
      ufrc_muscle_passive: only passive component of muscle force (nworld, nv)

     * user-facing forces *
      ufrc_applied: user-facing applied generalized force         (nworld, nv)
      body_F_applied: applied Cartesian force/torque              (nworld, nbody, 6)

     * post-dynamics analytics *
      object_grf: ground reaction force on each object                   (nworld, nobject, 3)
      geom_cforce: contact force on geoms                         (nworld, ngeom)
      geom_self_cforce: normal force on geoms, excl. ground ctc   (nworld, ngeom)
        (contacts within an object and between objects)
      body_self_cforce: normal force on bodies, excl. ground      (nworld, nbody)
      joint_moments: net moment                                   (nworld, nv)

      contact: contact data

     * custom joints/functions *
      cst_fn_output: f, f', f'' output of custom joint functions (nworld, nfunction, vec3)

     * mobilizers *
      mob_X_GB: Cartesian position of body frame                  (nworld, nbody, 3)
      mob_X_FM: Mobilizer transformation                          (nworld, nbody, transform)
      mob_X_PB: Transform from parent to body frame               (nworld, nbody, transform)
      mob_scratch: scratch space for mobilizer calculations       (nworld, nbody, vec3)
      mob_phi: parent-to-child shift (Bo-Po) in the ground frame  (nworld, nbody, 3)
      mob_H_FM: cross joint jacobian of each dof (rot:lin)        (nworld, nv, 6)
      mob_H: cross joint jacobian of each dof (in ground)         (nworld, nv, 6)
      mob_HDot_FM: time-derivative of cross joint jacobian        (nworld, nv, 6)
      mob_HDot: time-derivative of cross joint jacobian in ground (nworld, nv, 6)
      mob_DI: DI = inverse(~H @ P @ H)                            (nworld, nv, 6) # ndof x ndof, won't use all 6
      mob_G: G = PH * DI                                          (nworld, nv, 6)
      mob_coriolis_acc: Coriolis/centrifugal acceleration         (nworld, nbody, 6)

      body_COM_G: Position of body com relative to ground         (nworld, nbody, 3)
      body_Mk_G: Spatial inertia in ground frame                  (nworld, nbody, SpatialInertia)
      body_P: Articulated inertia mass matrix in ground frame     (nworld, nbody, ArticulatedInertia)
      body_PPlus: Articulated inertia (including children)        (nworld, nbody, ArticulatedInertia)
      body_V_FM: spatial velocity of mobilizer                    (nworld, nbody, 6)
      body_V_PB_G: spatial velocity of parent to body in ground   (nworld, nbody, 6)
      body_V_GB: spatial velocity of body in ground frame         (nworld, nbody, 6)
      body_VD_PB_G: spatial acc of parent to body in ground       (nworld, nbody, 6)
      body_A_GB: spatial acceleration of body in ground frame     (nworld, nbody, 6)
      body_gyro_force: gyroscopic force on body                   (nworld, nbody, 6)
      body_total_coriolis_acc: total coriolis acc                 (nworld, nbody, 6)
      body_total_centrifugal_force: total centrifugal force       (nworld, nbody, 6)
      body_articulated_centrifugal_force:                         (nworld, nbody, 6)
      body_zPlus: z = Pa + b - F, zPlus includes children         (nworld, nbody, 6)
      body_zTmp: similar to zPlus, used for J^T calculations      (nworld, nbody, 6)
      body_eps: f - ~H * z                                        (nworld, nbody, 6)

     * coordinate coupler constraints *
      coupler_ufrc: generalized force G^T e_k for one constraint  (nworld, nv)
      coupler_Y: M^-1 G^T, one column per constraint              (ncoupler, nworld, nv)
      coupler_A: body accelerations from M^-1 G^T                 (ncoupler, nworld, nbody, 6)
      coupler_GY: G M^-1 G^T, factored in place                   (nworld, ncoupler, ncoupler)
      coupler_rhs: acceleration error, then multipliers           (nworld, ncoupler)
      coupler_zero_body: zero bias terms for the solves           (nworld, nbody, 6)

      geom_X: Cartesian geom transform                            (nworld, ngeom, transform)
      vis_X: Cartesian visual transform                           (nworld, nvis, transform)
      vis_beam_pos: position of beam visuals                      (nworld, nbeams, nbeam_visuals, 3)

      subtree_com: center of mass of each body's subtree          (nworld, nbody, 3)
      subtree_mass: mass of each body's subtree                   (nworld, nbody)

     * Attached body sites *
      site_rel_pos_B: site position relative to body              (nworld, nsite, 3)
      site_pos_G: site position measured in ground                (nworld, nsite, 3)
      site_vel_G: site velocity measured in ground                (nworld, nsite, 3)
      site_pos_B: site position in its body's frame               (nworld, nsite, 3)
      site_moving_jac_G: row i is d(site_pos_G)/dq for the        (nworld, nsite, 3, 3)
                         coordinate of location function i (moving path points)

     * contacts *
      collision_pair: pair of geoms in contact                    (nacon, 2)
      collision_pairid: pair of geom ids in contact               (nacon, 2)
      collision_worldid: world id of contact                      (nacon,)
      ncollision: number of detected collisions across all worlds (1,)
      nacon: numbet of collisions per world                       (nworld,)
      contact: contact data

     * muscle paths
      muscle_length: muscle lengths                               (nworld, nmuscle)
      muscle_velocity: muscle velocities                          (nworld, nmuscle)
      muscle_wrap_smoothness: (wrapping) max misalignment (rad)   (nworld, nmuscle)
                        between the straight and curved segments of
                        each wrapping path at its last solve, folds
                        included: converged if <= wrap_smoothness_tol
      wrap_geodesic: geodesic over each obstacle, also the        (nworld, nwrap)
                     warm start for the next path evaluation

     * function-based muscle paths
      muscle_moment_arm: moment arm of muscle r = -dL/dq          (nworld, nmuscle, nq)

     * muscle dynamics
      muscle_length_info: info for muscle length calculation      (nworld, nmuscle)
      muscle_velocity_info: info for muscle velocity calculation  (nworld, nmuscle)
      muscle_dynamics_info: info for muscle force calculation     (nworld, nmuscle)
      muscle_norm_fiber_length: norm fiber lengths (obs only)     (nworld, nmuscle)
      muscle_norm_fiber_velocity: norm fiber velocities (obs only)(nworld, nmuscle)
      muscle_actuation: muscle actuation forces                   (nworld, nmuscle)
     * analytics only
      muscle_passive_length_multiplier: passive length mult       (nworld, nmuscle)
      muscle_active_length_multiplier: active length mult         (nworld, nmuscle)
      muscle_active_velocity_multiplier: active velocity mult     (nworld, nmuscle)
      muscle_actuation_passive: passive component of actuation    (nworld, nmuscle)
      muscle_actuation_active: active component of actuation      (nworld, nmuscle)


    warp only fields:
      nworld: number of worlds
      naconmax: maximum number of contacts (shared across all worlds)
      nacon: number of detected contacts (across all worlds)
    """
    nworld: int
    naconmax: int
    rng_state: array(1, wp.uint32)

    world_reset: array("nworld", bool)
    next_time: array("nworld", wp.float64)

    time: array("nworld", wp.float64)
    qpos: array("nworld", "nq", float)
    qvel: array("nworld", "nv", float)
    m_state: array("nworld", "nmuscle", float)
    m_act: array("nworld", "nmuscle", float)
    a_act: array("nworld", "nactuator", float)
    stl_contact_state: array("nworld", "nstlcontact", wp.vec3)

    m_excitations: array("nworld", "nmuscle", float)
    a_excitations: array("nworld", "nactuator", float)

    qdot: array("nworld", "nq", float)
    qacc: array("nworld", "nv", float)
    m_state_dot: array("nworld", "nmuscle", float)
    m_act_dot: array("nworld", "nmuscle", float)
    a_act_dot: array("nworld", "nactuator", float)
    stl_contact_state_dot: array("nworld", "nstlcontact", wp.vec3)

    body_F_gravity: array("nworld", "nbody", wp.spatial_vector)
    body_F_contact: array("nworld", "nbody", wp.spatial_vector)
    body_F_muscle: array("nworld", "nbody", wp.spatial_vector)
    body_F: array("nworld", "nbody", wp.spatial_vector)
    body_C_contact: array("nworld", "nbody", wp.spatial_matrix)

    qfrc_muscle: array("nworld", "nq", float)

    ufrc_spring: array("nworld", "nv", float)
    ufrc_damper: array("nworld", "nv", float)
    ufrc_muscle: array("nworld", "nv", float)
    ufrc_actuator: array("nworld", "nv", float)
    ufrc_limit: array("nworld", "nv", float)
    ufrc_total: array("nworld", "nv", float)

    qfrc_muscle_passive: array("nworld", "nq", float)
    qfrc_muscle_passive_breakdown: array("nworld", "nq", "nmuscle", float)
    qfrc_muscle_active_breakdown: array("nworld", "nq", "nmuscle", float)
    ufrc_muscle_passive: array("nworld", "nv", float)

    ufrc_applied: array("nworld", "nv", float)
    body_F_applied: array("nworld", "nbody", wp.spatial_vector)

    object_grf: array("nworld", "nobject", wp.vec3)

    @property
    def grf(self) -> wp.array:
        """Preserve the original one-vector-per-world view for single models."""
        return self.object_grf.flatten() if self.object_grf.shape[1] == 1 else self.object_grf

    geom_cforce: array("nworld", "ngeom", float)
    geom_self_cforce: array("nworld", "ngeom", float)
    body_self_cforce: array("nworld", "nbody", float)
    joint_moments: array("nworld", "nv", float)

    cst_fn_output: array("nworld", "nfunctions", wp.vec3)

    mob_X_GB: array("nworld", "nbody", wp.transform)
    mob_X_FM: array("nworld", "nbody", wp.transform)
    mob_X_PB: array("nworld", "nbody", wp.transform)
    mob_scratch: array("nworld", "nbody", "*", wp.vec3)  # used for storing precomputed values
    mob_phi: array("nworld", "nbody", wp.vec3)
    mob_H_FM: array("nworld", "nv", wp.spatial_vector)
    mob_H: array("nworld", "nv", wp.spatial_vector)
    mob_HDot_FM: array("nworld", "nv", wp.spatial_vector)
    mob_HDot: array("nworld", "nv", wp.spatial_vector)
    mob_DI: array("nworld", "nv", wp.spatial_vector)  # ndof x ndof, so we won't use all 6 of spatial vector
    mob_G: array("nworld", "nv", wp.spatial_vector)
    mob_coriolis_acc: array("nworld", "nbody", wp.spatial_vector)

    body_COM_G: array("nworld", "nbody", wp.vec3)
    body_Mk_G: array("nworld", "nbody", SpatialInertia)
    body_P: array("nworld", "nbody", ArticulatedInertia)
    body_PPlus: array("nworld", "nbody", ArticulatedInertia)
    body_V_FM: array("nworld", "nbody", wp.spatial_vector)
    body_V_PB_G: array("nworld", "nbody", wp.spatial_vector)
    body_V_GB: array("nworld", "nbody", wp.spatial_vector)
    body_VD_PB_G: array("nworld", "nbody", wp.spatial_vector)
    body_A_GB: array("nworld", "nbody", wp.spatial_vector)
    body_gyro_force: array("nworld", "nbody", wp.spatial_vector)
    body_total_coriolis_acc: array("nworld", "nbody", wp.spatial_vector)
    body_total_centrifugal_force: array("nworld", "nbody", wp.spatial_vector)
    body_articulated_centrifugal_force: array("nworld", "nbody", wp.spatial_vector)
    body_zPlus: array("nworld", "nbody", wp.spatial_vector)
    body_zTmp: array("nworld", "nbody", wp.spatial_vector)
    body_eps: array("nworld", "nbody", wp.spatial_vector)

    coupler_ufrc: array("nworld", "nv", float)
    coupler_Y: array("ncoupler", "nworld", "nv", float)
    coupler_A: array("ncoupler", "nworld", "nbody", wp.spatial_vector)
    coupler_GY: array("nworld", "ncoupler", "ncoupler", float)
    coupler_rhs: array("nworld", "ncoupler", float)
    coupler_zero_body: array("nworld", "nbody", wp.spatial_vector)

    subtree_com: array("nworld", "nbody", wp.vec3)
    subtree_mass: array("nworld", "nbody", float)

    geom_X: array("nworld", "ngeom", wp.transform)
    vis_X: array("nworld", "nvis", wp.transform)
    vis_beam_pos: array("nworld", "nbeams", "nbeam_visuals", wp.vec3)

    collision_pair: array("naconmax", wp.vec2i)
    collision_pairid: array("naconmax", wp.vec2i)
    collision_worldid: array("naconmax", int)
    ncollision: array(1, int)
    nacon: array("nworld", int)
    contact: Contact

    muscle_length: array("nworld", "nmuscle", float)
    muscle_velocity: array("nworld", "nmuscle", float)
    muscle_wrap_smoothness: array("nworld", "nmuscle", float)
    wrap_geodesic: array("nworld", "nwrap", WrapGeodesic)

    site_rel_pos_B: array("nworld", "nsite", wp.vec3)
    site_pos_G: array("nworld", "nsite", wp.vec3)
    site_vel_G: array("nworld", "nsite", wp.vec3)
    site_pos_B: array("nworld", "nsite", wp.vec3)
    site_moving_jac_G: array("nworld", "nsite", wp.mat33)

    muscle_moment_arm: array("nworld", "nmuscle", "nq", float)

    muscle_length_info: array("nworld", "nmuscle", MuscleLengthInfo)
    muscle_velocity_info: array("nworld", "nmuscle", FiberVelocityInfo)
    muscle_dynamics_info: array("nworld", "nmuscle", MuscleDynamicsInfo)
    muscle_norm_fiber_length: array("nworld", "nmuscle", float)
    muscle_norm_fiber_velocity: array("nworld", "nmuscle", float)
    muscle_actuation: array("nworld", "nmuscle", float)

    muscle_passive_length_multiplier: array("nworld", "nmuscle", float)
    muscle_active_length_multiplier: array("nworld", "nmuscle", float)
    muscle_active_velocity_multiplier: array("nworld", "nmuscle", float)
    muscle_actuation_passive: array("nworld", "nmuscle", float)
    muscle_actuation_active: array("nworld", "nmuscle", float)

    # Adaptive integrator fields
    time1: array("nworld", wp.float64)
    step_size: array("nworld", float)
    actual_step_size: array("nworld", float)
    artificially_limited: array("nworld", bool)
    step_accepted: array("nworld", bool)
    integration_failed: array("nworld", bool)  # last adaptive step stopped before reaching its target
    integration_done: array("nworld", bool)
    nintegrating: array(1, int)
    # error estimate for adaptive stepping
    qvel_scales: array("nworld", "nv", float)
    z_scales: array("nworld", "nz", float)
    qpos_diff: array("nworld", "nq", float)
    ninv_dq_tmp: array("nworld", "nv", float)
    qpos_diff_scaled: array("nworld", "nq", float)
    qvel_diff: array("nworld", "nv", float)
    z_diff: array("nworld", "nz", float)
    qpos_err: array("nworld", float)
    qvel_err: array("nworld", float)
    z_err: array("nworld", float)
    error: array("nworld", float)
    prev_error: array("nworld", float)  # error of the last accepted step (0 if none), for the PI controller
    steps_attempted: array("nworld", int)
    m_state_kink: array("nworld", "nmuscle", bool)  # fiber at a kink of sdot at y_0 (Richardson extrapolation)

    # Stored state for adaptive time-stepper
    integrator_scratch: list[IntegratorStateScratch]
    integrator_dot_scratch: list[IntegratorDotScratch]  # for higher order integrators


@dataclass
class KinematicsScratch:
    """Kinematics gradient outputs and optional Warp stage buffers bound to the original arrays."""

    model: Model
    data: Data
    primals: dict[str, wp.array]
    buffers: dict[str, wp.array]
    stages: list[dict]
    velocity_only: bool = False


@dataclass
class AdjointScratch:
    """Temporary storage for the transpose solve and cached local reverse launches."""

    kinematics: KinematicsScratch | None
    zero_body: array("nworld", "nbody", wp.spatial_vector)
    zero_u: array("nworld", "nv", float)
    coupler_GY: array("nworld", "ncoupler", "ncoupler", float)
    # Inward wrench buffers also serve as body_eps and body_zPlus in solve_udot.
    W: array("nworld", "nbody", wp.spatial_vector)
    T: array("nworld", "nbody", wp.spatial_vector)


@dataclass
class Adjoint:
    """Per-world derivatives of one acceleration evaluation, bound to its Model and Data.

    qacc holds the incoming loss gradient. backward overwrites the other arrays.
    body_I is the full 6x6 inertia derivative before packing. Armature and damping
    gradients retain the world axis so callers can choose the reduction.
    """

    model: Model
    data: Data
    scratch: AdjointScratch
    qacc: array("nworld", "nv", float)
    qpos: array("nworld", "nq", float)
    qvel: array("nworld", "nv", float)
    ufrc_total: array("nworld", "nv", float)
    body_F: array("nworld", "nbody", wp.spatial_vector)
    mob_H: array("nworld", "nv", wp.spatial_vector)
    mob_phi: array("nworld", "nbody", wp.vec3)
    mob_coriolis_acc: array("nworld", "nbody", wp.spatial_vector)
    body_gyro_force: array("nworld", "nbody", wp.spatial_vector)
    body_I: array("nworld", "nbody", wp.spatial_matrix)
    body_Mk_G: array("nworld", "nbody", SpatialInertia)
    body_C_contact: array("nworld", "nbody", wp.spatial_matrix)
    dof_armature: array("nworld", "nv", float)
    dof_damping: array("nworld", "nv", float)
    cst_fn_output: array("nworld", "nfunctions", wp.vec3)
    eta: array("nworld", "ncoupler", float)
