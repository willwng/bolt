"""
The fused kernels' arguments: each struct's fields as (owner, attribute), in the order of its C declaration, where
owner is "m" (the Model), "d" (the Data), "opt" (the Model's options) or "p" (the FusedPipeline's own arrays). The
kernels take the structs by value.
"""

from __future__ import annotations

import ctypes

# bolt::KinArgs (include/skeleton.cuh)
KIN = [
    ("d", "integration_done"), ("d", "qpos"), ("d", "qvel"),
    ("m", "linear_fn_adr"), ("m", "linear_fn_qpos_adr"), ("m", "linear_fn_mb"),
    ("m", "const_fn_adr"), ("m", "const_fn_c"),
    ("m", "poly_fn_adr"), ("m", "poly_fn_qpos_adr"), ("m", "poly_fn_coeff"), ("m", "poly_fn_coeff_adr"),
    ("m", "poly_fn_coeff_num"),
    ("m", "spline_fn_adr"), ("m", "spline_fn_qpos_adr"), ("m", "spline_fn_xy_y2s"), ("m", "spline_fn_xys_adr"),
    ("m", "spline_fn_xys_num"),
    ("m", "cst_txfm_axes"), ("m", "cst_txfm_dof"),
    ("m", "mob_X_PF"), ("m", "mob_X_MB"), ("m", "mob_extra_info"), ("m", "body_mass"), ("m", "body_mass_center"),
    ("m", "body_unit_inertia_OB_B"),
    ("d", "cst_fn_output"), ("d", "mob_scratch"), ("d", "mob_X_FM"), ("d", "mob_X_PB"), ("d", "mob_X_GB"),
    ("d", "mob_H_FM"), ("d", "mob_H"), ("d", "mob_phi"), ("d", "body_COM_G"), ("d", "body_Mk_G"),
    ("d", "subtree_com"), ("d", "subtree_mass"),
    ("d", "qdot"), ("d", "body_V_FM"), ("d", "body_V_PB_G"), ("d", "body_V_GB"), ("d", "mob_HDot_FM"),
    ("d", "mob_HDot"), ("d", "body_VD_PB_G"), ("d", "body_gyro_force"), ("d", "mob_coriolis_acc"),
    ("d", "body_total_coriolis_acc"), ("d", "body_total_centrifugal_force"),
    ("m", "coupler_scale"),
]

# bolt::MusArgs (include/muscle_kernel.cuh)
MUS = [
    ("d", "nintegrating"),
    ("d", "integration_done"), ("d", "qpos"), ("d", "qdot"), ("d", "m_excitations"), ("d", "m_act"), ("d", "m_state"),
    ("d", "rng_state"),
    ("m", "muscle_metadata"),
    ("d", "muscle_length"), ("d", "muscle_velocity"), ("d", "muscle_moment_arm"),
    ("d", "muscle_length_info"), ("d", "muscle_velocity_info"), ("d", "muscle_dynamics_info"),
    ("d", "m_act_dot"), ("d", "m_state_dot"), ("d", "muscle_actuation"),
    ("d", "muscle_passive_length_multiplier"), ("d", "muscle_active_length_multiplier"),
    ("d", "muscle_active_velocity_multiplier"), ("d", "muscle_actuation_active"), ("d", "muscle_actuation_passive"),
    ("d", "muscle_norm_fiber_length"), ("d", "muscle_norm_fiber_velocity"), ("d", "qfrc_muscle"),
    ("d", "mob_X_GB"), ("d", "body_V_GB"), ("d", "mob_H"), ("d", "cst_fn_output"),
    ("m", "site_offset"), ("m", "site_moving_X_BF"), ("m", "site_cond_range"), ("m", "coupler_scale"),
    ("d", "body_F_muscle"),
    ("p", "fiber_step"),
]

# bolt::FrcArgs (include/force_kernel.cuh)
FRC = [
    ("d", "integration_done"), ("d", "qpos"), ("d", "qvel"), ("d", "a_act"), ("d", "mob_X_GB"), ("d", "body_V_GB"),
    ("d", "qfrc_muscle"), ("d", "body_F_muscle"), ("d", "body_F_applied"), ("d", "ufrc_applied"),
    ("d", "stl_contact_state"),
    ("m", "geom_X_loc"), ("m", "geom_size"), ("m", "geom_friction"), ("m", "geom_stiffness"),
    ("m", "geom_dissipation"), ("m", "geom_transition_velocity"), ("m", "geom_priority"),
    ("m", "body_mass"), ("m", "body_mass_center"), ("m", "qpos_spring_rest"), ("m", "dof_stiffness"),
    ("m", "dof_damping"), ("m", "coordinate_limit_force"), ("m", "actuator_metadata"), ("m", "stl_contact"),
    ("m", "site_offset"),
    ("d", "body_F_gravity"), ("d", "body_F_contact"), ("d", "body_F"), ("d", "ufrc_spring"), ("d", "ufrc_damper"),
    ("d", "ufrc_limit"), ("d", "ufrc_actuator"), ("d", "ufrc_muscle"), ("d", "ufrc_total"),
    ("d", "stl_contact_state_dot"), ("d", "body_C_contact"),
]

# bolt::DynArgs (include/skeleton.cuh)
DYN = [
    ("d", "integration_done"), ("d", "ufrc_total"), ("d", "body_F"), ("d", "body_Mk_G"), ("d", "mob_phi"),
    ("d", "mob_H"), ("d", "mob_coriolis_acc"), ("d", "body_gyro_force"), ("d", "actual_step_size"),
    ("d", "body_C_contact"),
    ("m", "dof_armature"), ("m", "dof_damping"),
    ("d", "mob_G"), ("d", "mob_DI"), ("d", "body_articulated_centrifugal_force"), ("d", "qacc"), ("d", "body_A_GB"),
    ("d", "qvel"), ("d", "cst_fn_output"), ("m", "coupler_scale"), ("d", "coupler_rhs"),
]

# bolt::IntArgs (include/integrator.cuh)
INT = [
    ("d", "time"), ("d", "qpos"), ("d", "qvel"), ("d", "m_state"), ("d", "m_act"), ("d", "a_act"), ("d", "qacc"),
    ("d", "m_state_dot"), ("d", "m_act_dot"), ("d", "a_act_dot"), ("d", "a_excitations"), ("d", "qfrc_muscle"),
    ("d", "stl_contact_state"), ("d", "stl_contact_state_dot"),
    ("d", "next_time"), ("d", "step_size"), ("d", "prev_error"), ("d", "step_accepted"), ("d", "steps_attempted"),
    ("d", "actual_step_size"), ("d", "error"), ("d", "integration_done"), ("d", "integration_failed"),
    ("m", "muscle_metadata"), ("m", "actuator_metadata"), ("opt", "qvel_weights"), ("opt", "z_weights"),
    ("m", "stl_contact"),
    ("p", "fiber_step"),
]

_STRUCTS: dict = {}


def pack(fields: list[tuple[str, str]], m, d, p=None) -> ctypes.Structure:
    """ The struct of the arrays' device pointers (0 for an empty array). p: the FusedPipeline ("p" fields) """
    if id(fields) not in _STRUCTS:
        _STRUCTS[id(fields)] = type("Args", (ctypes.Structure,),
                                    {"_fields_": [(name, ctypes.c_void_p) for _, name in fields]})
    owners = {"m": m, "d": d, "opt": m.opt, "p": p}

    def ptr(owner: str, name: str) -> int:
        a = getattr(owners[owner], name)
        if not a.is_contiguous:
            raise ValueError(f"{name} must be contiguous")
        return a.ptr or 0

    return _STRUCTS[id(fields)](*[ptr(o, n) for o, n in fields])


class IntOptions(ctypes.Structure):
    """ bolt::IntOptions (include/integrator.cuh): the step size controller's and error norm's m.opt """
    _fields_ = [(n, ctypes.c_float) for n in ("accuracy", "safety", "min_shrink", "max_grow", "min_step_size",
                                              "max_step_size", "hysteresis_low", "hysteresis_high", "pi_alpha",
                                              "pi_beta")] + \
               [("pi_controller", ctypes.c_int), ("use_inf_norm", ctypes.c_int)]

    @classmethod
    def from_model(cls, m) -> "IntOptions":
        from bolt.types import StepEstimator
        o = m.opt
        return cls(o.accuracy, o.safety, o.min_shrink, o.max_grow, o.min_step_size, o.max_step_size,
                   o.hysteresis_low, o.hysteresis_high, o.pi_alpha, o.pi_beta,
                   int(o.step_estimator == StepEstimator.PI_CONTROL), int(o.use_inf_norm))
