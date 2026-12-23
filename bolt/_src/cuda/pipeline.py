""" The fused step pipeline of a model """

from __future__ import annotations

import hashlib

import warp as wp

from bolt.types import IntegratorType

from ..contact import collision_driver
from ..contact import hunt_crossley
from ..contact import stateful_contacts
from ..dynamics import acceleration
from ..dynamics import actuators
from ..integrate import adaptive_common, common
from ..kinematics import position
from ..kinematics import velocity
from . import args
from . import build
from . import cached
from . import driver
from . import force_spec
from . import invalidate
from . import muscle_spec
from . import skeleton_spec
from .driver import ARG_FLOAT
from .driver import ARG_INT
from .driver import ARG_PTR
from .driver import ARG_STRUCT

# The integrator kernels: one warp per world, 4 per block (step_done: a thread per world)
_INT_BLOCK = 128

# bolt::forces_kernel's flags (include/force_kernel.cuh)
FRC_EXPLICIT_GRAVITY, FRC_LINEAR_STOP = 1, 2

_ENTRY_POINTS = """
#define BOLT_STAGE(ns) extern "C" __global__ void __launch_bounds__(32 * ns::WPB)
BOLT_STAGE(model) bolt_kin(const __grid_constant__ bolt::KinArgs a, int n) { bolt::kin_kernel<true>(a, n); }
BOLT_STAGE(model) bolt_kin_dyn(const __grid_constant__ bolt::KinArgs a, int n) { bolt::kin_kernel<false>(a, n); }
#define BOLT_DYN extern "C" __global__ void __launch_bounds__(32 * model::DYN_WARPS)
BOLT_DYN bolt_dyn(const __grid_constant__ bolt::DynArgs a, int n, float implicit_step_scale) {
    bolt::dyn_kernel<false>(a, n, implicit_step_scale);
}
BOLT_DYN bolt_dyn_obs(const __grid_constant__ bolt::DynArgs a, int n, float implicit_step_scale) {
    bolt::dyn_kernel<true>(a, n, implicit_step_scale);
}
#include "aba_adjoint.cuh"
#include "diff_integrator.cuh"
BOLT_DYN bolt_dyn_adjoint(const __grid_constant__ bolt::DynArgs a, int n, const float* seed, float* lambda,
                          wp::spatial_vector* B, float* eta, wp::spatial_vector* W, wp::spatial_vector* T,
                          float implicit_step_scale) {
    bolt::dyn_adjoint_kernel(a, n, seed, lambda, B, eta, W, T, implicit_step_scale);
}
BOLT_DYN bolt_dyn_stage_adjoint(const __grid_constant__ bolt::DynArgs a, int n, const float* seed, float* lambda,
                                wp::spatial_vector* B, wp::spatial_vector* H, wp::spatial_vector* gyro,
                                wp::spatial_vector* coriolis, wp::vec3* phi, bolt::SpatialInertia* Mk,
                                bolt::mat66* contact) {
    bolt::dyn_adjoint_kernel<true>(a, n, seed, lambda, B, nullptr, nullptr, nullptr, 1.f,
                                   {H, gyro, coriolis, phi, Mk, contact});
}
extern "C" __global__ void bolt_muscle_params(const __grid_constant__ bolt::MusArgs a) {
    const int m = blockIdx.x * blockDim.x + threadIdx.x;
    if (m < mmodel::NM)
        bolt::store_muscle_params(bolt::muscle_params_table, mmodel::NM, m, bolt::muscle_params(a.muscle_metadata[m]));
}
BOLT_STAGE(mmodel) bolt_muscles(const __grid_constant__ bolt::MusArgs a, int n) {
    bolt::muscles_kernel<true, true>(a, n);
}
BOLT_STAGE(mmodel) bolt_muscles_dyn(const __grid_constant__ bolt::MusArgs a, int n) {
    bolt::muscles_kernel<true, false>(a, n);
}
BOLT_STAGE(mmodel) bolt_muscles_obs(const __grid_constant__ bolt::MusArgs a, int n) {
    bolt::muscles_kernel<false, true>(a, n);
}
BOLT_STAGE(fmodel) bolt_forces(const __grid_constant__ bolt::FrcArgs a, int n, float gx, float gy, float gz,
                               int flags) {
    bolt::forces_kernel<true>(a, n, wp::vec3(gx, gy, gz), flags);
}
BOLT_STAGE(fmodel) bolt_forces_dyn(const __grid_constant__ bolt::FrcArgs a, int n, float gx, float gy, float gz,
                                   int flags) {
    bolt::forces_kernel<false>(a, n, wp::vec3(gx, gy, gz), flags);
}
#define BOLT_ATTEMPT_PRE(name, parts)                                                                              \\
    extern "C" __global__ void __launch_bounds__(128) name(const __grid_constant__ bolt::IntArgs a,                \\
                                                           bolt::AttemptScratch* s, int n) {                       \\
        const int w = blockIdx.x * 4 + threadIdx.x / 32;                                                           \\
        if (w < n) bolt::attempt_pre<parts>(a, w, threadIdx.x % 32, s[w]);                                         \\
    }
BOLT_ATTEMPT_PRE(bolt_attempt_pre, bolt::PRE_ALL)
BOLT_ATTEMPT_PRE(bolt_attempt_target, bolt::PRE_TARGET)
BOLT_ATTEMPT_PRE(bolt_attempt_full, bolt::PRE_FULL)
BOLT_ATTEMPT_PRE(bolt_attempt_half, bolt::PRE_HALF)
extern "C" __global__ void __launch_bounds__(128) bolt_attempt_post(const __grid_constant__ bolt::IntArgs a,
                                                                    const __grid_constant__ bolt::IntOptions o,
                                                                    bolt::AttemptScratch* s, int* nintegrating,
                                                                    int n) {
    const int w = blockIdx.x * 4 + threadIdx.x / 32;
    if (w < n) bolt::attempt_post(a, o, w, threadIdx.x % 32, s[w], nintegrating);
}
extern "C" __global__ void bolt_step_done(const __grid_constant__ bolt::IntArgs a, bolt::AttemptScratch* s, int n) {
    const int w = blockIdx.x * blockDim.x + threadIdx.x;
    if (w < n) bolt::step_done(a, w, s[w]);
}
extern "C" __global__ void bolt_attempt_scratch_size(int* out) { out[0] = sizeof(bolt::AttemptScratch); }
"""
# The kinematics projecting onto the coordinate couplers first (models with couplers only)
_PROJECT_ENTRY_POINTS = """
BOLT_STAGE(model) bolt_kin_proj(const __grid_constant__ bolt::KinArgs a, int n) { bolt::kin_kernel<true, true>(a, n); }
BOLT_STAGE(model) bolt_kin_dyn_proj(const __grid_constant__ bolt::KinArgs a, int n) {
    bolt::kin_kernel<false, true>(a, n);
}
"""


def integrator_options(m) -> tuple:
    """Integrator and muscle options baked into the generated CUDA code."""
    return (common.linearly_implicit_fibers(m), m.opt.activation_type, m.opt.contraction_type)


def _integrator_source(options: tuple) -> str:
    fibers = options[0]
    return "\n".join(["namespace imodel {  // the adaptive Euler options (pipeline.integrator_options)",
                      f"constexpr bool LINEARLY_IMPLICIT_FIBERS = {'true' if fibers else 'false'};",
                      "}  // namespace imodel"])


def stage_problems(m, d) -> list[str]:
    """ What keeps the stage kernels from being generated for the model (empty: they can be) """
    out = skeleton_spec.check_supported(m, d) + muscle_spec.check_supported(m, d) + force_spec.check_supported(m, d)
    return sorted(set(out))


def check_supported(m, d) -> list[str]:
    """ The features of the model m.opt.fused doesn't support (empty: supported) """
    out = stage_problems(m, d)
    if m.opt.integrator != IntegratorType.EULER_ADAPTIVE:
        out.append(f"integrator {IntegratorType(m.opt.integrator).name} (only EULER_ADAPTIVE)")
    if m.opt.richardson_extrapolation:
        out.append("Richardson extrapolation")
    return sorted(set(out))


class FusedPipeline:
    """ The compiled stage and integrator kernels of one model on one device """

    def __init__(self, m, d):
        problems = stage_problems(m, d)
        if problems:
            raise ValueError("the fused kernels can't be generated for this model: " + "; ".join(problems))
        self.skeleton = skeleton_spec.spec_from_model(m, d)
        self.muscle = muscle_spec.spec_from_model(m, d)
        self.force = force_spec.spec_from_model(m, d)
        couplers = self.skeleton.ncoupler > 0
        self.integrator_options = integrator_options(m)
        source = "\n".join([_integrator_source(self.integrator_options), skeleton_spec.generate_source(self.skeleton),
                            muscle_spec.generate_source(self.muscle),
                            force_spec.generate_source(self.force), "#include \"integrator.cuh\"", _ENTRY_POINTS] +
                           ([_PROJECT_ENTRY_POINTS] if couplers else []))
        key = hashlib.sha256(source.encode()).hexdigest()[:16]
        self.device = d.qpos.device
        module = driver.Module(build.compile_cubin(source, self.device, f"pipeline_{key}"), self.device)
        stage = (ARG_STRUCT, ARG_INT)
        # By (observations, project). Without couplers there is nothing to project onto, so project=True takes the
        # kernels that don't (the projecting ones are only generated for models with couplers)
        kin = {(True, False): "bolt_kin", (False, False): "bolt_kin_dyn", (True, True): "bolt_kin_proj",
               (False, True): "bolt_kin_dyn_proj"}
        self._kin = {(obs, proj): module.kernel(kin[obs, proj and couplers], stage) for obs, proj in kin}
        dyn = stage + (ARG_FLOAT,)
        self._dyn = {False: module.kernel("bolt_dyn", dyn), True: module.kernel("bolt_dyn_obs", dyn)}
        self._dyn_adjoint = module.kernel("bolt_dyn_adjoint", stage + (ARG_PTR,) * 6 + (ARG_FLOAT,))
        self._dyn_stage_adjoint = module.kernel("bolt_dyn_stage_adjoint", stage + (ARG_PTR,) * 9)
        # What the attempts read of the fiber states' derivatives beyond their values (bolt::FiberStep, 3 words per
        # muscle), from the muscle kernel's dynamics pass: only for the options that need it
        fibers = self.integrator_options[0]
        self.fiber_step = wp.zeros((d.nworld, m.nmuscle, 3) if fibers else 0, dtype=wp.float32, device=self.device)
        self._muscles = {(True, True): module.kernel("bolt_muscles", stage),
                         (True, False): module.kernel("bolt_muscles_dyn", stage),
                         (False, True): module.kernel("bolt_muscles_obs", stage)}
        # The muscles' parameters as the muscle kernels read them (bolt::MuscleParams), in the module's memory
        module.kernel("bolt_muscle_params", (ARG_STRUCT,)).launch((m.nmuscle + 127) // 128, 128,
                                                                    [args.pack(args.MUS, m, d, self)])
        frc = (ARG_STRUCT, ARG_INT) + (ARG_FLOAT,) * 3 + (ARG_INT,)
        self._forces = {True: module.kernel("bolt_forces", frc), False: module.kernel("bolt_forces_dyn", frc)}
        # The accelerations depend on the step with implicit damping (baked into the dynamics): attempt_pre is split
        # around the dynamics of the full step and of the first half step
        self.implicit = self.skeleton.implicit_damping or self.skeleton.implicit_friction_damping
        pre = (ARG_STRUCT, ARG_PTR, ARG_INT)
        self._pre = module.kernel("bolt_attempt_pre", pre)
        self._pre_parts = [module.kernel(f"bolt_attempt_{p}", pre) for p in ("target", "full", "half")]
        self._post = module.kernel("bolt_attempt_post", (ARG_STRUCT, ARG_STRUCT, ARG_PTR, ARG_PTR, ARG_INT))
        self._step_done = module.kernel("bolt_step_done", (ARG_STRUCT, ARG_PTR, ARG_INT))
        self.module = module
        # The attempts' per-world scratch (bolt::AttemptScratch), sized by the kernel's own sizeof
        size = wp.zeros(1, dtype=wp.int32, device=self.device)
        module.kernel("bolt_attempt_scratch_size", (ARG_PTR,)).launch(1, 1, [size])
        self._attempt_scratch = wp.zeros(d.nworld * int(size.numpy()[0]), dtype=wp.uint8, device=self.device)
        # observe()'s Warp contact kernels write their body forces and state derivatives here: the force kernel's are
        # the ones the dynamics and the integrator used
        self._contact_scratch = wp.zeros_like(d.body_F_contact)
        self._stl_contact_state_dot_scratch = wp.zeros_like(d.stl_contact_state_dot)
        # A captured graph holds the module and raw pointers to these allocations.
        # Keep them together across cache eviction without retaining the pipeline.
        module.scratch = (self._attempt_scratch, self._contact_scratch,
                          self._stl_contact_state_dot_scratch, self.fiber_step)

    # --- stages ---

    @staticmethod
    def _launch(kernel, worlds_per_block: int, d, *extra, worlds_per_warp: int = 1):
        n = worlds_per_block * worlds_per_warp
        kernel.launch((d.nworld + n - 1) // n, 32 * worlds_per_block, list(extra))

    def kinematics(self, m, d, observations: bool = True, project: bool = False):
        """
        realize_position's and realize_velocity's skeleton kernels (not the sites, geoms or collision).
        observations=False: only the outputs the later stages read (see bolt::kin_kernel). project: first puts qpos and
        qvel back on the coordinate couplers (realize_position's project)
        """
        self._launch(self._kin[observations, project], self.skeleton.worlds_per_block, d, args.pack(args.KIN, m, d),
                     d.nworld)

    def muscles(self, m, d, dynamics: bool = True, observations: bool = True):
        """
        dynamics: the outputs the dynamics read, and the muscles' generalized and body forces (qfrc_muscle, and with
        point paths body_F_muscle). observations: the outputs only the user API and post-processing read (moment arms,
        the point paths' as compute_muscle_moments writes them; infos, force parts)
        """
        warps = self.muscle.worlds_per_block
        worlds = 1 if dynamics and not observations and self.muscle.split_limit else warps
        self._muscles[(dynamics, observations)].launch((d.nworld + worlds - 1) // worlds, 32 * warps,
                                                       [args.pack(args.MUS, m, d, self), d.nworld])

    def forces(self, m, d, observations: bool = True):
        """
        realize_forces after the muscles, with the collision pipeline's contacts. observations=False: only the totals
        and state derivatives the dynamics and the integrator read, not the force parts (body_F_gravity,
        body_F_contact, ufrc_spring, ufrc_damper, ufrc_limit, ufrc_actuator, ufrc_muscle)
        """
        g = m.opt.gravity
        flags = (FRC_EXPLICIT_GRAVITY if m.opt.explicit_gravity else 0) | \
                (FRC_LINEAR_STOP if m.opt.use_linear_stop else 0)
        self._launch(self._forces[observations], self.force.worlds_per_block, d, args.pack(args.FRC, m, d), d.nworld,
                     float(g[0]), float(g[1]), float(g[2]), flags)

    def dynamics(self, m, d, observe: bool = True, implicit_step_scale: float = 1.0):
        """
        realize_articulated_body_inertia then compute_accelerations (calc_udot), with implicit damping for a step of
        implicit_step_scale * d.actual_step_size. observe=False: qacc only, not the intermediates the integrator doesn't
        read (mob_G, mob_DI, body_articulated_centrifugal_force, body_A_GB, coupler_rhs)
        """
        acceleration.world_acceleration(m, d)
        self._accelerations(m, d, observe, implicit_step_scale)

    def _accelerations(self, m, d, observe: bool, implicit_step_scale: float):
        """ dynamics() without the ground's acceleration (set by an earlier dynamics()) """
        self._launch(self._dyn[observe], self.skeleton.dyn_warps, d, args.pack(args.DYN, m, d), d.nworld,
                     float(implicit_step_scale), worlds_per_warp=self.skeleton.dyn_worlds_per_warp)

    def adjoint_solve(self, m, d, seed, adj, implicit_step_scale: float = 1.0):
        """Bias-free solve and paired wrench traversal after dynamics(observe=True), with the same step scale."""
        self._launch(self._dyn_adjoint, self.skeleton.dyn_warps, d, args.pack(args.DYN, m, d), d.nworld, seed,
                     adj.ufrc_total, adj.body_F, adj.eta, adj.scratch.W, adj.scratch.T, float(implicit_step_scale),
                     worlds_per_warp=self.skeleton.dyn_worlds_per_warp)

    def stage_adjoint(self, m, d, seed, adj):
        """Torch stages evaluate every world. Adaptive replay applies its identity mask outside the solve."""
        if m.ncoupler:
            raise NotImplementedError("Torch stage gradients require independent coordinates")
        # No direct coupler contributions to the kinematics seeds.
        adj.qvel.zero_()
        if adj.cst_fn_output.size:
            adj.cst_fn_output.zero_()
        self._launch(self._dyn_stage_adjoint, self.skeleton.dyn_warps, d, args.pack(args.DYN, m, d), d.nworld,
                     seed, adj.ufrc_total, adj.body_F, adj.mob_H, adj.body_gyro_force, adj.mob_coriolis_acc,
                     adj.mob_phi, adj.body_Mk_G, adj.body_C_contact, worlds_per_warp=self.skeleton.dyn_worlds_per_warp)

    # --- the pipeline ---

    def fwd(self, m, d, observe: bool = True, implicit_step_scale: float = 1.0, project: bool = False):
        """ forward.fwd. observe=False (the substeps): only what the dynamics read; see observe() """
        actuators.activation_dynamics(m, d)
        self._fwd_stages(m, d, observe, implicit_step_scale, project=project)
        if observe:
            self._observe_world(m, d)

    def _fwd_stages(self, m, d, observe: bool = False, implicit_step_scale: float = 1.0,
                    observe_dynamics: bool | None = None, project: bool = False):
        """
        fwd's stage kernels, without the actuators' activation dynamics (the attempt kernels do them). observe=False
        (the substeps): each stage writes only what the later stages and the integrator read. observe_dynamics: the
        dynamics' observations (default: observe). project: onto the coordinate couplers first
        """
        self.kinematics(m, d, observations=observe, project=project)
        self.muscles(m, d, dynamics=True, observations=observe)
        self.forces(m, d, observations=observe)
        self.dynamics(m, d, observe if observe_dynamics is None else observe_dynamics, implicit_step_scale)

    def observe(self, m, d):
        """ Writes what fwd(observe=False) skipped, for the current (realized) state """
        self.kinematics(m, d)
        self.muscles(m, d, dynamics=False, observations=True)
        self.forces(m, d)  # (the force parts)
        if not self.implicit:  # (with implicit damping, the attempts' last dynamics wrote them: see _attempt)
            self.dynamics(m, d)
        self._observe_world(m, d)

    def _observe_world(self, m, d):
        """ The sites and geoms, the contact list and the contact force observations """
        position.attachment_kinematics(m, d)
        velocity.attachment_kinematics_vel(m, d)
        collision_driver.collision(m, d)
        d.object_grf.zero_()
        d.geom_cforce.zero_()
        d.geom_self_cforce.zero_()
        d.body_self_cforce.zero_()
        hunt_crossley.contact_forces_hc(m, d, body_F_contact_out=self._contact_scratch, damping_matrices=False)
        stateful_contacts.contact_forces(m, d, body_F_contact_out=self._contact_scratch,
                                         stl_contact_state_dot_out=self._stl_contact_state_dot_scratch)

    def step(self, m, d, *, continuing=False, observe=True):
        """Reuse the preceding projected endpoint only inside an unchanged-input rollout."""
        adaptive_common.begin_step(d, continuing)
        if not continuing:
            self.fwd(m, d, observe=False)
        wp.capture_while(d.nintegrating, while_body=self._attempt, m=m, d=d)
        self._step_done.launch((d.nworld + _INT_BLOCK - 1) // _INT_BLOCK, _INT_BLOCK,
                               [args.pack(args.INT, m, d, self), self._attempt_scratch, d.nworld])
        d.integration_done.zero_()
        if observe:
            self.observe(m, d)

    def _attempt(self, m, d):
        """ euler_adaptive.attempt_adaptive_step: one attempt of every world still integrating """
        int_args, n = args.pack(args.INT, m, d, self), d.nworld
        int_grid = (n + _INT_BLOCK // 32 - 1) // (_INT_BLOCK // 32)
        def pre(kernel):
            kernel.launch(int_grid, _INT_BLOCK, [int_args, self._attempt_scratch, n])

        if self.implicit:  # the accelerations of the full step, then of the half step (implicit_accelerations)
            target, full, half = self._pre_parts
            pre(target)
            self._accelerations(m, d, False, 1.0)
            pre(full)
            self._accelerations(m, d, False, 0.5)
            pre(half)
        else:
            pre(self._pre)
        self._fwd_stages(m, d, implicit_step_scale=0.5)  # the mid-point
        self._post.launch(int_grid, _INT_BLOCK,
                          [int_args, args.IntOptions.from_model(m), self._attempt_scratch, d.nintegrating, n])
        # The derivatives for the next attempt (or step), after projecting the state onto the coordinate couplers. With
        # implicit damping, also the dynamics' observations, which depend on the world's last step: observe() can't
        # recompute them (the worlds done early have no step size)
        self._fwd_stages(m, d, observe_dynamics=self.implicit, project=True)


def build_stages(m, d) -> FusedPipeline:
    """ The fused kernels of (m, d), built on first use, for any model stage_problems accepts (tests, profiling) """
    o = m.opt  # (the options the kernels bake in)
    return cached(m, d, "pipeline", (o.implicit_damping, o.implicit_friction_damping, *integrator_options(m)),
                  lambda: FusedPipeline(m, d))


def rebuild(m, d) -> FusedPipeline:
    """
    Rebuilds the fused pipeline of (m, d) from the model as it is now (the generated kernels bake in its tree, geom
    pairs, muscle paths and options), raising if m.opt.fused doesn't support it any more. Call after changing the model
    """
    invalidate(d)
    return get(m, d)


def get(m, d) -> FusedPipeline:
    """ The fused pipeline of (m, d), built on first use; raises if m.opt.fused doesn't support the model """
    def checked() -> FusedPipeline:
        problems = check_supported(m, d)
        if problems:
            raise ValueError("m.opt.fused doesn't support this model: " + "; ".join(problems))
        return build_stages(m, d)

    o = m.opt
    return cached(m, d, "checked", (o.integrator, o.implicit_damping, o.implicit_friction_damping,
                                    o.richardson_extrapolation, *integrator_options(m)), checked)
