<h2>
    <img src="assets/logo.svg" width="500">
    <br>GPU-accelerated Musculoskeletal Simulator
</h2>

[Bolt](https://bolt-simulator.github.io) is a GPU-accelerated, high-fidelity musculoskeletal simulator designed for massively parallel (1k+) environments 
and predictive simulation at hundreds-to-thousands times real-time speed.
Inspired by [MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp) and [OpenSim](https://github.com/opensim-org/opensim-core).
<div float="center">
  <img src="assets/screenshot.gif" alt="bolt screenshot"/>
</div>

## Current features:
- **Articulated body motion computations performed in generalized coordinates, including [OpenSim CustomJoint](https://simtk.org/api_docs/opensim/api_docs/classOpenSim_1_1CustomJoint.html) logic**
  - Implements Featherstone's Articulated Body Algortithm for O(n) forward dynamics
- **Compliant/elastic tendon dynamics**
  - Implements [Millard et al.](https://doi.org/10.1115/1.4023390) (spline-based) or [De Groote et al.](https://pubmed.ncbi.nlm.nih.gov/27001399/) (polynomial) characteristic curves
  - Option to assume rigid tendons per each muscle
- **Muscle excitation/activation dynamics**
  - Supports [Millard et al.](https://doi.org/10.1115/1.4023390) and [De Groote et al.](https://pubmed.ncbi.nlm.nih.gov/27001399/) activation dynamics
- **Force-based constraints**
  - Contacts: [Hunt-Crossley](https://simtk.org/api_docs/molmodel/api_docs22/Simbody/html/classSimTK_1_1HuntCrossleyForce.html) and [ExponentialContactForces](https://github.com/opensim-org/opensim-core/blob/main/OpenSim/Simulation/Model/ExponentialContactForce.h)
    - Bolt also features its own `StatefulHalfspaceContact` which uses the Hunt-Crossley normal force model and 
    the fast friction model of ExponentialContactForces
  - Joint limits: [MobilityLinearStop](https://simtk.org/api_docs/simbody/api_docs33/Simbody/html/classSimTK_1_1Force_1_1MobilityLinearStop.html) and [CoordinateLimitForce](https://simtk.org/api_docs/opensim/api_docs/classOpenSim_1_1CoordinateLimitForce.html)
- **Constraint Projection**
    - Bolt also supports some closed-loop kinematic trees; e.g., the [CoordinateCouplerConstraint](https://simtk.org/api_docs/opensim/api_docs/classOpenSim_1_1CoordinateCouplerConstraint.html) found in the Rajagopal model.
- **Geometry-based and polynomial/function-based muscle paths**
  - Supports muscle wrapping with [Scholz Algorithm](https://nmbl.stanford.edu/wp-content/uploads/Scholz2016_Article_AFastMulti-obstacleMuscleWrapp.pdf)
    (sphere, cylinder, ellipsoid and torus obstacles).
  - Supports ConditionalPathPoint and MovingPathPoint
  - Optimized kernels for evaluating function-based paths.
- **Several integrators, including error-controlled adaptive integrators**
  - Symplectic Euler and RK4 
  - Adaptive symplectic Euler and Runge-Kutta-Merson

We also include basic [OpenGL](bolt/render/renderer.py) and [Newton](bolt/render/newton_renderer.py) renderers 
for debugging. The Newton renderer is preferred for performance.

## Limitations/Unsupported Features
- Bolt does not support OpenSim's legacy muscle wrapping (GeometryPath wrap objects). These models can be converted
to use the newer muscle wrapping surfaces, or fit with [function-based muscle paths](https://simtk.org/api_docs/opensim/api_docs/classOpenSim_1_1FunctionBasedPath.html),
whose evaluation Bolt accelerates.

## Installation
To install Bolt, you'll need have a version a Python that supports OpenSim wheels (e.g., Python 3.11).
Setting up a conda environment is recommended.
```bash
conda create -n bolt-env python=3.13
conda activate bolt-env
```

And then install Bolt with its requirements:
```
cd bolt
pip install -e .
```

### Run Tests (optional)
The tests validate Bolt against OpenSim (forward kinematics, forward dynamics, and muscle paths)
over batches of random states, one per Bolt world.
```bash
pip install -e ".[test]"
pytest
```


## Example
The following command will launch a simple renderer with a full-body muscle model.
```bash
python -m bolt.test --model data/models/example_model.osim --nstep 1000 --nworld 1
```
Command line:
- `--model`     - path of OpenSim model to load
- `--muscle-functions` - path of muscle's fitted function-based paths
- `--nstep`    - number of simulation steps to run
- `--nworld`   - number of parallel simulations
- `--tree`      - whether to create a Graphviz of the model's kinematic tree
- `--recompile` - forces recompilation of the warp kernels
- `--debug`     - enables debug mode
- `--benchmark` - (GPU only) tests simulator speed

**Note: The first time running the simulator will take a while to 
compile the warp kernels (especially the function-based muscle paths code).
Subsequent runs will use cached kernels and are much faster to launch.**

## Integration and CUDA rollouts

Use `bolt.step` when updating inputs or reading observations at every interval. For a sequence with
constant controls and applied forces, `bolt.rollout` computes the initial dynamics and advances a fixed
number of intervals. The fused adaptive Euler pipeline reuses endpoint derivatives and computes the
observations only at the end. Both calls can run inside a Warp CUDA graph.

```python
m, d = load_result.model, load_result.data
bolt.rollout(m, d, dt=0.001, nstep=5)
bolt.check_integration(d)
```

Adaptive integration stops a world at its last accepted state if it cannot meet tolerance at the
minimum step, cannot advance the clock, encounters an invalid target, or exhausts 100,000 attempts
in an interval. Other worlds continue. Inspect the device array `d.integration_failed` before the
next step or rollout, or call `bolt.check_integration(d)` outside graph capture to synchronize and
raise on failure. A reset clears the flags for the selected worlds.

The clocks `d.time`, `d.next_time` and `d.time1` use float64. Update any custom Warp kernels or
saved-state buffers that read these fields. Positions, velocities and integration step sizes still
use float32. RK stages evaluate coordinate derivatives at each trial pose. When implicit damping
is enabled, the damped inertia uses the attempted interval, which changes the dynamics and can
affect the measured convergence order.

Use `bolt.update_colliders(load_result)` after editing colliders. It refreshes the current dynamics
and sizes contact buffers for all eligible pairs and their maximum contact counts. Dense scenes
can require more memory. Reacquire views of replaced arrays and recapture CUDA graphs after
model, collider or integrator option changes. Warm up the updated pipeline before capture.

For throughput measurements, add `--warmup 2 --batch-size 10` to `python -m bolt.test --benchmark` with your
model arguments. This advances two untimed intervals and groups graph launches between synchronizations. The default batch size of
one enables per-step timings and contact counts.

## Multiple objects in a world

Use `bolt.load_scene` to simulate interacting models. Each world contains every object in the scene.
Worlds are independent. Copies start in the same pose, so place them before stepping.

```python
import bolt

scene = bolt.Scene((bolt.SceneObject("ball", "data/models/ball.osim", count=2),))
lr = bolt.load_scene(scene, n_worlds=4, integrator=bolt.IntegratorType.EULER_FIXED,
                     requires_visuals=False)
m, d = lr.model, lr.data
q = d.qpos.numpy().copy()
for i, obj in enumerate(lr.groups["ball"].copies):
    q[:, obj.qpos.start + obj.qpos_id_lookup["ball_tx"]] = i * 0.5
    q[:, obj.qpos.start + obj.qpos_id_lookup["ball_ty"]] = 1.0
d.qpos.assign(q)
d.world_reset.fill_(True)
bolt.reset(m, d)
bolt.rollout(m, d, dt=0.001, nstep=10)
forces = bolt.object_grf(d)  # (4 worlds, 2 balls, 3 force components)
```

Global lookups use names such as `ball1/ball_tx`. Each entry in `lr.objects` has slices into the
combined arrays and local IDs relative to those slices. A group such as `lr.groups["ball"]`
spans all its copies. The order of `lr.objects` matches the object axis of `bolt.object_grf(d)`.
The single-model `bolt.grf(d)` API still returns one vector per world.

Models must agree on gravity unless you set `Scene(..., gravity=(0, -9.81, 0))`.
Setting `collide_with_others=False` on either object disables contact between the two.
Ground contact and collisions within each object remain enabled. When editing colliders,
keep each object's colliders together in scene order and make the same layout changes to
every copy in a group. Call `bolt.update_colliders(lr)` and refresh any saved layout references.

For a rendered example, run `python -m bolt.tools.scene_demo --model data/models/hamner_model.osim`.
