<h2>
    <img src="assets/logo.svg" width="500">
    <br>GPU-accelerated Musculoskeletal Simulator
</h2>

[Bolt](https://bolt-simulator.github.io) is a GPU-accelerated, high-fidelity musculoskeletal simulator designed for
massively parallel environments and predictive simulation at thousands times real-time speed. Inspired
by [MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp)
and [OpenSim](https://github.com/opensim-org/opensim-core).
<div float="center">
  <img src="assets/screenshot.gif" alt="bolt screenshot"/>
</div>

## Current features

| Feature                                   |                                                                                                                                                                                                                                                                                                                                                                                                                                           |
|:------------------------------------------|:------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| **Multibody dynamics**                    | Implements Featherstone's O(n) Articulated Body Algorithm, including support for OpenSim's [`CustomJoint`](https://simtk.org/api_docs/opensim/api_docs/classOpenSim_1_1CustomJoint.html).                                                                                                                                                                                                                                                 |
| **Musculotendon dynamics**                | Implements elastic tendon dynamics with characteristic force curves based on [Millard et al.](https://doi.org/10.1115/1.4023390) and [De Groote et al.](https://pubmed.ncbi.nlm.nih.gov/27001399/).                                                                                                                                                                                                                                       |
| **Force-based contacts and joint limits** | Supports force-based contacts via the [Hunt–Crossley](https://simtk.org/api_docs/molmodel/api_docs22/Simbody/html/classSimTK_1_1HuntCrossleyForce.html) model and joint limits via [`MobilityLinearStop`](https://simtk.org/api_docs/simbody/api_docs33/Simbody/html/classSimTK_1_1Force_1_1MobilityLinearStop.html) and [`CoordinateLimitForce`](https://simtk.org/api_docs/opensim/api_docs/classOpenSim_1_1CoordinateLimitForce.html). |
| **Kinematic constraints**                 | Supports constraint projection for closed-loop kinematic chains, currently limited to [`CoordinateCouplerConstraint`](https://simtk.org/api_docs/opensim/api_docs/classOpenSim_1_1CoordinateCouplerConstraint.html).                                                                                                                                                                                                                      |
| **Muscle paths**                          | Supports point-based paths and optimized polynomial evaluation of function-based paths. Obstacle wrapping via the [Scholz algorithm](https://nmbl.stanford.edu/wp-content/uploads/Scholz2016_Article_AFastMulti-obstacleMuscleWrapp.pdf) is coming soon.                                                                                                                                                                                  |
| **Numerical integration**                 | Implements error-controlled adaptive integration (adaptive Euler, Runge-Kutta Merson).                                                                                                                                                                                                                                                                                                                                                    |
| **CUDA Compilation**                      | Compiling code to native, optimized CUDA allows for significant speedup compared to Warp implementation                                                                                                                                                                                                                                                                                                                                   |

We also include basic [OpenGL](bolt/render/renderer.py) and [Newton](bolt/render/newton_renderer.py) renderers for
debugging. The Newton renderer is preferred for performance.

## Limitations/Unsupported Features

- Bolt does not support OpenSim's legacy muscle wrapping (GeometryPath wrap objects). These models can be converted to
  use the newer muscle wrapping surfaces, or fit
  with [function-based muscle paths](https://simtk.org/api_docs/opensim/api_docs/classOpenSim_1_1FunctionBasedPath.html),
  whose evaluation Bolt accelerates.

## Installation

To install Bolt, you'll need have a version a Python that supports OpenSim wheels (e.g., Python 3.11). Setting up a
conda environment is recommended.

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

**Note: The first time running the simulator will take a while to compile the kernels (especially the
function-based muscle paths code). Subsequent runs will use cached kernels and are much faster to launch.**
