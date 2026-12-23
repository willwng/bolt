# Analytical acceleration gradients for Bolt

This operation computes a vector-Jacobian product (VJP) for one realized dynamics evaluation, with a fixed model, time step and active worlds. Seed only the generalized acceleration output. A loss that directly reads body acceleration needs a separate pullback through the acceleration recurrence before this operation. Integration, applied forces and kinematics have distinct backward operations. The public forward path stays unchanged.

## Reference and scope

[DiffNeuSim Methods, pp. 11–12](https://arxiv.org/pdf/2611.41579#page=11) describes a dense Cholesky factor on the tape and implicit differentiation within fixed regimes. Its [CUDA launcher](https://github.com/neumovelab/diffneusim/blob/main/diffneusim/core/soft/gpu/adj14_mus.cuh) passes the rigid adjoint's torque gradient to the muscle adjoint each substep. Bolt can use the same interface with its existing articulated-body factorization. Bolt's compliant force contacts enter as applied wrenches and optionally damping. Its coordinate couplers require a separate constrained solve.

## Forward residual

Use ground-frame spatial vectors ordered angular then linear. For body i with parent p, write X_i for multiply_phi_transpose(phi_i, ·), so X_i(w,v) = (w,v + w × phi_i). Its transpose is multiply_phi. H_i contains the local mob_H columns. Use a_i for the local slice of qacc, c_i for mob_coriolis_acc, g_i for body_gyro_force, F_i for body_F, and tau for ufrc_total. R is the diagonal armature plus enabled implicit joint damping times the effective step h. I_i is body_Mk_G as a spatial matrix plus enabled contact damping times h with the same block packing as contact_damping_inertia. Use h = actual_step_size times implicit_step_scale.

Reconstruct inverse dynamics at the solved acceleration. A_0 is the forward ground acceleration, including negative gravity when applicable.

    A_i = X_i A_p + H_i a_i + c_i
    W_i = I_i A_i + g_i - F_i + sum_children X_jᵀ W_j
    r_i = H_iᵀ W_i + R_i a_i - tau_i

W is the full subtree wrench. ABA's eliminated zPlus is different. In the unconstrained case r = 0. The derivative of r with respect to a is the symmetric effective mass M. No derivative of an inverse or of the elimination code is needed.

## Reverse evaluation

For seed s = dL/da solve M lambda = s using the same factors, zero ground acceleration, zero body forces, zero centrifugal and Coriolis terms. The outward sweep already gives the second field below.

    B_0 = 0
    B_i = X_i B_p + H_i lambda_i

Differentiate -lambdaᵀ r holding a and lambda fixed. To see both geometry contributions, expand the scalar as

    lambdaᵀ(tau - R a) - sum_i B_iᵀ (I_i A_i + g_i - F_i)

A and B depend on H and X even with a and lambda fixed. Accumulate W and T together from leaves to root.

    T_i = I_iᵀ B_i + sum_children X_jᵀ T_j

The following are additive contributions. Outer products use a column times a row.

    bar_tau_i = lambda_i
    bar_F_i   = B_i
    bar_g_i   = -B_i
    bar_c_i   = -T_i
    bar_I_i   = -B_i A_iᵀ
    bar_Rdiag_i = -lambda_i ⊙ a_i
    bar_H_i   = -W_i lambda_iᵀ - T_i a_iᵀ
    bar_phi_i = B_p.angular × W_i.linear + A_p.angular × T_i.linear

For a weld the H block is empty. Both wrench sums still propagate. Contract bar_I with the actual inertia representation. For a symmetric matrix use the symmetric part under the full matrix inner product. For a stored upper right block F with lower left Fᵀ, sum the upper right gradient and the transposed lower left gradient. Differentiate the rotation and COM shift even for constant mass and body-frame inertia. Pass h times the effective inertia gradient through contact damping packing when enabled. Explicit damping in applied forces has its own derivative.

## Coordinate couplers

Write C for the constraint Jacobian to distinguish it from mob_G. Bolt solves r + Cᵀ mu = 0 and C a = b. Use the final corrected a and A. For independent constraints solve

    y = M⁻¹ s,  Y = M⁻¹ Cᵀ
    eta = (C Y)⁻¹ C y
    lambda = y - Y eta

Correct B by the same linear combination of the coupler body accelerations. Keep the primal multiplier mu from the forward solve or replay it. Reuse the body formulas above and add

    bar_C = -mu lambdaᵀ - eta aᵀ
    bar_b = eta

For a row with dependent coefficient 1, independent coefficient -k f'(q) and b = k f''(q) u², accumulate -k f'' bar_C_ind + k f''' u² bar_b into the independent coordinate and 2 k f'' u bar_b into the independent speed. Implement third derivatives where needed and specify behavior at spline knots. Reverse position and velocity projection separately. Do not silently treat constrained models as free trees.

## From intermediate derivatives to state gradients

1. Feed bar_tau and bar_F into the exact force assembly used by the forward call. Accumulate contributions to body poses, velocities, muscle states, controls and any stateful contacts. Include explicit gravity when it is a force.
2. Reverse gyroscopic forces and the incremental Coriolis calculation in kinematics/velocity.py. For a cross product z = x × y, add y × bar_z to bar_x and bar_z × x to bar_y. Reverse joint Jacobian rates and body velocities in reverse dependency order.
3. Merge those gradients with bar_H, bar_phi and bar_I. Reverse ground-frame transforms, joint motion subspaces, inertia rotation and custom joint functions through kinematics/position.py and mobilizers. Custom joints whose acceleration uses second derivatives can require third derivatives here too.
4. Preserve Bolt's distinction between nq and nv. Differentiate the actual mobilizer integration and normalization. Test rotations with tangent perturbations. Sum direct state paths from integration and observations separately.

## Calling the implementation

### Torque-driven PyTorch rollouts

The following example trains a small feedback policy to reduce angular speed on the free body in the test suite. Run from the repository root. The same call can take a torch policy producing all generalized forces on a tree. Keep the horizon short when starting out.

```python
import torch
import bolt
import bolt.differentiable as dbolt

lr = bolt.load_model("tests/free_body.osim", 32, bolt.IntegratorType.EULER_FIXED, False)
m, d = lr.model, lr.data
sim = dbolt.RigidBodyDynamics(m, d.nworld)
q0 = bolt.joint_positions(d).clone()
q0[:, 5] = 2.0
torch.manual_seed(7)
v0 = torch.randn_like(bolt.joint_velocities(d))
policy = torch.nn.Linear(3, 3, bias=False, device=q0.device)
torch.nn.init.zeros_(policy.weight)
optimizer = torch.optim.Adam(policy.parameters(), lr=0.01)
for _ in range(10):
    q, v = q0, v0
    for _ in range(5):
        torque = policy(v[:, :3])
        tau = torch.cat((torque, torch.zeros_like(torque)), dim=1)
        q, v = sim.step(q, v, tau, 0.002)
    loss = v[:, :3].square().mean()
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    print(loss.item())
```

`sim.acceleration(q, v, tau)` returns a batched tensor of generalized accelerations. The input tensors are FP32 on the model device with shapes (worlds, nq), (worlds, nv) and (worlds, nv). Gravity enters through the ground acceleration. Supply **all other forces** in generalized speed coordinates. Model muscles, actuators, passive forces, joint limits and contacts are omitted. This is useful for torque control or for force laws implemented separately in PyTorch.

`sim.step` uses fixed symplectic Euler, with a velocity update before the position update. Free and ball joints use normalized quaternions. Ellipsoid joints use the body XYZ rate map. Only first derivatives are available. The Torch wrapper excludes implicit joint damping and couplers. It saves step inputs and replays the skeleton during backward. Use one workspace per concurrent stream and keep the model and inputs unchanged through backward. Detach the carry state between training windows when truncating gradients.

### Muscle-driven rollouts

#### Mixed tendons and contacts

Run `python -m examples.train_compliant_contact` from the repository root. The [example](../examples/train_compliant_contact.py) uses the 136-muscle model with its original 100 compliant and 36 rigid tendons. It trains a hip speed controller over two short control intervals with foot contact. The following snippet assumes a loaded model with polynomial paths and a policy returning one logit per muscle.

```python
import bolt.differentiable as dbolt

d.world_reset.fill_(True)
bolt.reset(m, d)
sim = dbolt.Simulator(m, d.nworld)
state = sim.state(d)
for _ in range(2):
    excitation = policy(state.v).sigmoid()
    for _ in range(5):
        state = sim.step(state, excitation, 0.0001)
loss = state.v.square().mean()
loss.backward()
```

Set the desired pose, speeds and muscle activations before reset. Reset equilibrates the fibers and initializes friction anchors. `sim.state(d)` copies that state outside autograd. It returns a `dbolt.State` containing `q`, `v`, `activation`, `fiber` (normalized fiber lengths), `motor` (actuator activations) and `contact` (sliding fraction and two plane-frame anchor coordinates). Pass the returned state into the next substep. Keep excitation in [0, 1]. Choose a fixed dt small enough to resolve the stiffest tendon and contact dynamics. For a contact-free experiment, pass `contacts=False` at construction.

For models without muscles, pass applied generalized forces shaped `(nworld, nv)` as the second argument of `sim.step`. The simulator adds passive joint forces and enabled contacts. Activation and fiber tensors have zero columns.

For a compliant fiber the Warp kernel computes tendon tension from current geometry and solves for normalized fiber velocity v using Bolt's force equilibrium. Let s be normalized fiber length, c the cosine of the pennation angle, a activation, and beta damping. With normalized force curves, the residual is

    G(v) = c (a fal(s) fv(v) + fpe(s) + beta v) - fse
    dv/dx = -(partial G / partial x) / (c (a fal(s) fv'(v) + beta))

The velocity derivative assumes convergence and a nonsingular denominator. Undamped fibers use the explicit inverse and require positive minimum activation and finite inverse velocity. Saturated tendon force and pinned fiber rate use their active branch derivatives. Rigid fibers have zero state and rate. In the explicit update, excitation affects activation first, then compliant fiber length, then tendon force. Use several physics steps per action.

Contacts support plane–sphere, plane–capsule, sphere–sphere, sphere–capsule and capsule–capsule Hunt–Crossley pairs, plus stateful halfspace and exponential contacts. Other filtered pair types raise an error. The force calculation differentiates the selected geometric features, slip law and friction history. At zero slip it uses the continuous friction slope. Contact onset, closest-feature switches and stick–slip boundaries can give unstable finite differences. PyTorch evaluates the model's filtered candidate pairs in batches and checkpoints the contact calculation for backward replay. This can still require substantial memory for many pairs. No native fused contact backward kernel is used.

For torque control, call `force, history = contacts.step(q, v, history, dt)` with `contacts = dbolt.ContactDynamics(m, d.nworld)`, then pass `body_force=force` to `RigidBodyDynamics.step`. For stateful contact start with a clone of `wp.to_torch(d.stl_contact_state)` after reset. Otherwise use `None`. Each body wrench is expressed in ground coordinates and ordered as moment about the body origin followed by force.

Both muscle interfaces use explicit DGF contraction dynamics with Millard or DGF activation and include gravity, armature, joint springs and damping. They include joint limit forces and exclude coordinate couplers and implicit joint damping. The contraction equilibrium itself is solved even with explicit time integration. Gradients through reset and model parameters are outside these interfaces.

#### Rigid approximation

Run `python -m examples.train_rigid_tendon` from the repository root. The [example](../examples/train_rigid_tendon.py) optimizes a policy that maps elbow speed and a target to excitations for all 136 muscles. Each iteration starts from the same posture in eight worlds, with different target speeds. A single action is held for eight 0.25 ms physics steps. This checks differentiation through one control interval. It does not measure RL training throughput.

```python
sim = dbolt.RigidTendonDynamics(m, d.nworld)
excitation = policy(observation).sigmoid()
for _ in range(8):
    q, v, activation = sim.step(q, v, activation, excitation, 0.00025)
loss = (v[:, elbow_dof] - target).square().mean()
loss.backward()
```

Use FP32 tensors shaped like the torque example, plus activation and excitation tensors shaped (worlds, muscles). Initialize activations within each muscle's bounds and keep excitation in [0, 1]. The Euler update computes force from the current activation and clamps the new activation. Consequently an excitation first changes motion on the following substep. A motion-only loss after a single substep has no path to the current excitation.

The constructor creates a private muscle parameter copy with **every tendon rigid**, including the example model's 100 normally compliant tendons. It uses DGF contraction, the model's Millard or DGF activation law, polynomial muscle paths, gravity, joint armature, springs and explicit damping. It includes joint limit forces and excludes ground contact, auxiliary actuators and other external forces. The same restrictions on couplers and implicit damping as the torque interface apply. For custom loads, combine `sim.muscle_torques(q, v, activation)` with your own generalized forces and use `sim.skeleton.step`. Include passive joint loads explicitly in that case.

The path calculation shares monomials and stores only the fitted muscle-coordinate pairs during the rollout. PyTorch differentiates the polynomial lengths and moment arms, including their dependence on posture. The rigid-tendon Warp kernel saves three partial derivatives per muscle for the force response to path length, speed and activation. Derivatives follow the active branch at a clamp or buckling transition. Use first derivatives only. The muscle path and activation operations run in PyTorch even when the skeleton uses fused CUDA.

### Motors and implicit friction damping

`dbolt.Simulator` accepts a control tensor with `sim.control_width` columns. Append motor excitations in Bolt actuator order after the muscle excitations (or generalized forces for a muscle-free model). For a sprinter with 136 muscles and two toe motors, a policy with 138 outputs can drive the complete model.

```python
bolt.set_implicit_friction_damping(m, True)  # Hunt-Crossley models
bolt.reinitialize_model(m, d)
sim = dbolt.Simulator(m, d.nworld)
state = sim.state(d)
action = policy(state.v).tanh()
control = (action + 1) * 0.5
state, schedule = sim.adaptive_step(state, control, 1 / 30)
toe_torques = sim.motor_torques(state.motor)
```

The simulator maps each motor activation to `2 * (activation - 0.5) * optimal_force`, preserving the sign of the motor and summing torques at shared coordinates. A positive time constant gives a first-order activation response. A zero time constant applies the command immediately. Omitting motor columns supplies a neutral command of 0.5. An already active motor can still contribute torque as its activation returns to neutral. Motor activations participate in the adaptive error estimate and are saved for replay.

When `m.opt.implicit_friction_damping` is enabled, Hunt-Crossley contacts contribute a spatial damping matrix to each moving body's effective inertia. The backward pass propagates both the wrench and damping matrix gradients through slip, normal force and contact geometry. Each Euler stage uses its own step size. RK-Merson uses the whole attempted interval at every stage. Stateful friction anchors retain their existing updates.

For a custom force pipeline, request `force, history, damping = contacts.step(q, v, history, dt, return_damping=True)` and pass `body_force=force, contact_damping=damping` to `RigidBodyDynamics.step`. Direct calls to `acceleration` with a damping matrix also need `dt`. Step sizes are held fixed during differentiation.

### Joint limits

`dbolt.Simulator` and `dbolt.RigidTendonDynamics` include the model's joint stops in passive forces. Use `sim.limit_torques(q, v)` to read the same forces separately for a reward. This returns a differentiable tensor of shape `(nworld, nv)`. Adding these forces again to the action would count them twice.

```python
state = sim.step(state, excitation, dt)
limit_penalty = sim.limit_torques(state.q, state.v).abs().sum(dim=1)
```

Warp differentiates the forward force kernels with respect to positions and speeds. The smooth coordinate law includes both stiffness and damping transitions. With `use_linear_stop=True`, derivatives follow the active one-sided branch. At a switching point the derivative can be discontinuous. Swing-twist limits include the quaternion decomposition, elliptical swing boundary and angular damping. Models with swing-twist limits require the non-fused backend. Keep model parameters fixed throughout forward and backward.

`dbolt.RigidBodyDynamics` takes prescribed net forces. The low-level `bolt.backward` also treats net forces as independent inputs. Neither applies the joint stop derivative automatically.

### Adaptive rollouts

Load a model with `bolt.IntegratorType.EULER_ADAPTIVE` or `bolt.IntegratorType.RK_MERSON_ADAPTIVE`. Call `sim.adaptive_step` once per control interval. The action stays constant over the interval. For an executable muscle example run `python -m examples.train_compliant_contact --adaptive`.

```python
sim = dbolt.Simulator(m, d.nworld)
state = sim.state(d)
integrator_state = None
for _ in range(2):
    excitation = policy(state.v).sigmoid()
    state, schedule = sim.adaptive_step(state, excitation, 0.0005, integrator_state=integrator_state)
    integrator_state = schedule.integrator_state
loss = state.v.square().mean()
loss.backward()
```

The policy chooses muscle excitations. The adaptive integrator chooses the numerical step size inside each control interval. `integrator_state` stores each world's time, proposed next step size, previous error and last acceptance decision. Pass `schedule.integrator_state` to the next call so the solver can reuse that estimate. Start each episode with `integrator_state=None`. Omitting it resets the clock and step-size history while preserving the physical state you supply. An integration failure raises `RuntimeError` before returning a partial interval.

The Torch stages use Bolt's Warp error estimator and step-size controller. Each world accepts or rejects independently. `schedule.steps` has one row per batch with at least one accepted step and one column per world. A zero entry keeps that world's state unchanged. `schedule.attempts` includes rejections. For finite differences, call `sim.replay(initial_state, perturbed_control, schedule)` to keep the accepted step sizes fixed.

Backward replays one accepted batch at a time in reverse order. It treats the accepted schedule as constant. Rejected trials, error estimates, integrator state and discrete decisions receive no gradients. Euler differentiates both half steps and, with Richardson extrapolation enabled, the full step. The stiff-fiber update differentiates its Jacobian and time derivative inside the selected branch. RK-Merson differentiates all five stages and updates friction history at the endpoint. The usual simulator restrictions on forces and first derivatives apply.

#### Fused adaptive Euler

Load an eligible CUDA model with `integrator=bolt.IntegratorType.EULER_ADAPTIVE` and `fused=True`, or call `bolt.set_fused(m, d, True)` before constructing the simulator. The calls to `adaptive_step`, `replay`, and `loss.backward()` stay the same. Try `python -m examples.train_compliant_contact --adaptive --fused`.

A CUDA graph runs the trial loop on the device. A warp per world evaluates the fused Euler error norm and controller, records the incoming state and accepted step size, and commits the selected state. All-rejected trials reuse the same storage. Python reads status once per chunk of 32 accepted batches or at interval completion. Forward replay and reverse replay walk the saved chunks on the GPU without reading individual step sizes on the host. The first use captures each graph and warms up its kernels. Keep the model and options fixed for the lifetime of the simulator and use one instance per concurrent stream.

The captured stages use the same Torch and Warp force calculations as the differentiable simulator. This preserves derivatives through the motors, springs, coordinate limits, contact wrenches and implicit friction damping. The native forward-only `bolt.step` has its own force pipeline. Numerical differences near the error tolerance can change the schedule across backends. Compare gradients on a common schedule with `sim.replay`.

The fused path needs CUDA conditional graphs and PyTorch's `CUDAGraph.raw_cuda_graph` interface. The non-fused path, including RK-Merson and Richardson extrapolation, retains Python trial control. On both paths memory for backward grows with the number of accepted batches.

### Low-level Warp interface

Allocate once for a fixed model and data pair. Here the loss is the sum of accelerations across all worlds and coordinates.

```python
import bolt

adj = bolt.allocate_adjoint(m, d)
bolt.forward(m, d)
adj.qacc.fill_(1.0)
bolt.backward(m, d, adj)
# Read adj.qpos, adj.qvel, adj.ufrc_total and adj.body_F here.
```

For a general loss, write its acceleration gradient into `adj.qacc` or pass a contiguous Warp float32 array matching `d.qacc` via `bolt.backward(m, d, adj, seed=seed)`. Each call preserves the seed and overwrites the output gradients. To skip kinematics, use `bolt.allocate_adjoint(m, d, kinematics=False)`. In that mode `adj.qpos` is zero and `adj.qvel` contains only direct constraint contributions.

`Adjoint` holds per-world gradients. Its `AdjointScratch` stores temporary solve buffers and cached reverse launches bound to the original arrays. Keep those bindings fixed and rerun forward after changing state. The workspace holds one evaluation. For multi-step gradients, `dbolt.Simulator` uses PyTorch to retain step inputs and replay the skeleton on demand.

This operation differentiates one fully observed acceleration solve with **net forces held independent**. To obtain total state derivatives of a force-driven model, also propagate adj.ufrc_total, adj.body_F and adj.body_C_contact through the force laws, including any explicitly applied gravity. For implicit damping, supply the same implicit_step_scale used in forward. The acceleration VJP includes coupler corrections. It does not differentiate position projection or integration. Masked worlds have zero gradients.

## Backend implementation

Warp reuses solve_udot with separate scratch and primal coupler columns. Fused CUDA restores the factors written by an observed forward solve, packs the padded DI columns, reuses solve_mass and correct_couplers, and accumulates the paired wrenches by tree level. The forward-only unobserved substeps do not export these factors. Replay a full observed stage before calling backward. Both backends use shared Warp kernels for local gradients, including local reverse-mode kernels for kinematics and explicit polynomial and spline derivatives. Existing fused model eligibility rules still apply.

## Verification

Run `python docs/check_aba_vjp.py` for an independent dense float64 directional check. Run `python -m pytest tests/test_adjoint*.py` for acceleration checks. Run `python -m pytest tests/test_diff*.py` for the paths, contraction, activation and muscle rollouts. The fused parity cases require CUDA and nvcc. Finite differences in FP32 are sensitive to cancellation in high-order custom joint functions. Avoid crossing spline knots when comparing derivatives.
