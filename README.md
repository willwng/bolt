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

## Experimental gradients

For a single acceleration evaluation, allocate `adj = bolt.allocate_adjoint(m, d)`, run `bolt.forward(m, d)`, seed `adj.qacc`, then call `bolt.backward(m, d, adj)`. This differentiates the skeleton with net forces held independent. Forward-only simulations allocate no adjoint buffers.

Use `import bolt.differentiable as dbolt` for first-order gradients through fixed-step symplectic Euler or [adaptive Euler and RK-Merson](docs/aba_vjp.md#adaptive-rollouts). Use `dbolt.Simulator.adaptive_step` to replay accepted stages during backward with the step sizes held fixed. On eligible CUDA models, `fused=True` enables [device-controlled schedule recording and replay](docs/aba_vjp.md#fused-adaptive-euler) for adaptive Euler.

| Interface | Control input | Tendons and contact |
|---|---|---|
| `dbolt.Simulator` | Muscle excitations or generalized forces, followed by optional motor commands | Preserves per-muscle tendon settings and supports implicit friction damping |
| `dbolt.RigidTendonDynamics` | Muscle excitations | Treats all tendons as rigid on a private copy and omits contact |
| `dbolt.RigidBodyDynamics` | Generalized forces and optional body wrenches | Use `dbolt.ContactDynamics` for contact wrenches and friction history |

The muscle interfaces require fitted polynomial paths and DGF contraction. Both muscle interfaces include [joint limit forces](docs/aba_vjp.md#joint-limits). Use `dbolt.Simulator` for [motors and implicit friction damping](docs/aba_vjp.md#motors-and-implicit-friction-damping). Coordinate couplers and implicit joint damping remain unsupported in differentiable rollouts.

Run `python -m examples.train_compliant_contact` (add `--adaptive` for adaptive Euler) from the repository root for a short feedback policy example with foot contact, or `python -m examples.train_rigid_tendon` for the rigid approximation. See the [rollout examples and limitations](docs/aba_vjp.md#muscle-driven-rollouts) and [acceleration gradient API](docs/aba_vjp.md#low-level-warp-interface).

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
