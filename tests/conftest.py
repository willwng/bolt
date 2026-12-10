"""
Pytest configuration and shared fixtures.

Tests compare Bolt against OpenSim over batches of random states, with one state per Bolt world
"""

from __future__ import annotations

import numpy as np
import opensim as osim
import pytest
import warp as wp

import bolt
import opensim_oracle

wp.config.log_level = wp.LOG_WARNING
osim.Logger.setLevelString("error")


def pytest_addoption(parser):
    parser.addoption("--fused", action="store_true",
                     help="run the models m.opt.fused supports with the generated CUDA kernels (load_model(fused=True))")


def pytest_configure(config):
    if not config.getoption("--fused"):
        return
    from bolt import bindings
    from bolt._src.cuda import pipeline

    load_model = bindings.load_model

    def load_fused(*args, **kwargs):
        lr = load_model(*args, **kwargs)
        if not pipeline.check_supported(lr.model, lr.data):
            bindings.set_fused(lr.model, lr.data, True)
        return lr

    bindings.load_model = load_fused
    bolt.load_model = load_fused


N_STATES = 16


class Case:
    """ A Bolt model loaded with N_STATES worlds, plus its OpenSim counterpart """

    def __init__(self, path: str, muscle_fn_path: str | None = None):
        self.path = path
        self.load_result = bolt.load_model(
            model_path=path,
            n_worlds=N_STATES,
            integrator=bolt.IntegratorType.EULER_FIXED,
            requires_visuals=False,
            muscle_fn_path=muscle_fn_path,
        )
        self.m, self.d = self.load_result.model, self.load_result.data
        self.osim_model = osim.Model(path)
        self.osim_state = self.osim_model.initSystem()
        # For kinematics only
        self.osim_skeleton, self.osim_skeleton_state = opensim_oracle.without_forces(path)

    def set_states(self, q: np.ndarray, u: np.ndarray):
        """ Sets each Bolt world i to the OpenSim state (q[i], u[i]) """
        qpos, qvel = zip(*[
            opensim_oracle.bolt_state(self.osim_skeleton, self.osim_skeleton_state, self.load_result, qi, ui)
            for qi, ui in zip(q, u)
        ])
        self.d.qpos.assign(np.array(qpos, dtype=np.float32))
        self.d.qvel.assign(np.array(qvel, dtype=np.float32))


_CACHE: dict[tuple, Case] = {}


@pytest.fixture(scope="session")
def load_case():
    """ Loads (and caches) a Case, since model loading dominates test time """

    def _load(path: str, muscle_fn_path: str | None = None) -> Case:
        key = (path, muscle_fn_path)
        if key not in _CACHE:
            _CACHE[key] = Case(path, muscle_fn_path)
        return _CACHE[key]

    return _load
