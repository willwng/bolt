# Copyright 2025 The Newton Developers
# Modified for Bolt by Will Wang
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

import time
from typing import Callable, Tuple
from tqdm import tqdm

import numpy as np
import warp as wp

import bolt
from bolt.types import Data
from bolt.types import Model


def _sum(stack1, stack2):
    ret = {}
    for k in stack1:
        times1, sub_stack1 = stack1[k]
        times2, sub_stack2 = stack2[k]
        times = [t1 + t2 for t1, t2 in zip(times1, times2)]
        ret[k] = (times, _sum(sub_stack1, sub_stack2))
    return ret


def benchmark(
        fn: Callable[[Model, Data, float], None],
        m: Model,
        d: Data,
        dt: float,
        nstep: int,
        event_trace: bool = False,
        measure_alloc: bool = False,
        batch_size: int = 1,
) -> Tuple[float, float, dict, list, int]:
    """Benchmark a function of Model and Data.

    Args:
      fn: Function to benchmark.
      m: The model containing kinematic and dynamic information (device).
      d: The data object containing the current state and output information (device).
      dt: Timestep.
      nstep: Number of timesteps.
      event_trace: If True, time routines decorated with @event_scope.
      measure_alloc: Record contact and candidate counts per step.
      batch_size: Graph launches between synchronizations. Use 1 for per-step diagnostics.

    Returns:
      - Time to JIT fn.
      - Total time to run the benchmark.
      - Trace.
      - Peak of candidate and contact counts for each measured step.
      - Number of finite worlds that completed the requested duration.
    """
    if batch_size < 1 or nstep < 1:
        raise ValueError("nstep and batch_size must be positive")
    if batch_size != 1 and (event_trace or measure_alloc):
        raise ValueError("Per-step traces and allocation counts require batch_size=1")
    trace = {}
    nacon = []
    start_time = d.time.numpy().copy()

    with bolt.EventTracer(enabled=event_trace) as tracer:
        # capture the whole function as a CUDA graph
        jit_beg = time.perf_counter()
        with wp.ScopedCapture() as capture:
            fn(m, d, dt)
        jit_end = time.perf_counter()
        jit_duration = jit_end - jit_beg

        graph = capture.graph

        run_duration = 0.0
        for i in tqdm(range(0, nstep, batch_size)):
            with wp.ScopedStream(wp.get_stream()):
                wp.synchronize()

                run_beg = time.perf_counter()
                for _ in range(min(batch_size, nstep - i)):
                    wp.capture_launch(graph)
                wp.synchronize()
                run_end = time.perf_counter()

            run_duration += run_end - run_beg
            if trace:
                trace = _sum(trace, tracer.trace())
            else:
                trace = tracer.trace()
            if measure_alloc:
                nacon.append(
                    np.max([d.nacon.numpy()[0], d.ncollision.numpy()[0]]))

        complete = np.isclose(d.time.numpy() - start_time, nstep * dt, rtol=1e-9, atol=1e-12)
        complete &= ~d.integration_failed.numpy()
        for field in ("qpos", "qvel", "m_act", "m_state", "a_act"):
            value = getattr(d, field)
            if value.size:
                complete &= np.isfinite(value.numpy()).all(axis=1)
        nsuccess = int(complete.sum())

    return jit_duration, run_duration, trace, nacon, nsuccess


def print_trace(trace, indent, steps):
    if indent == 0:
        print("\nEvent trace:\n")
    for k, v in trace.items():
        times, sub_trace = v
        if len(times) == 1:
            print("  " * indent + f"{k}: {1e6 * times[0] / steps:.2f}")
        else:
            print("  " * indent + f"{k}: [ ", end="")
            for i in range(len(times)):
                print(f"{1e6 * times[i] / steps:.2f}", end="")
                print(", " if i < len(times) - 1 else " ", end="")
            print("]")
        print_trace(sub_trace, indent + 1, steps)
