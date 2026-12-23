"""Allocate reverse-mode arrays separately from forward simulation data."""

import warp as wp

from bolt._src.kinematics.adjoint import allocate_kinematics_scratch
from bolt.types import Adjoint, AdjointScratch, Data, Model

from .allocate_data import data_sizes
from .array_util import allocate_from_annotations


def allocate_adjoint(m: Model, d: Data, *, kinematics: bool = True) -> Adjoint:
    """Allocate a reusable adjoint on Data's device. Disable kinematics for solve-only derivatives."""
    sizes = data_sizes(m, d.nworld, d.naconmax)
    with wp.ScopedDevice(d.qacc.device):
        scratch = allocate_from_annotations(AdjointScratch, sizes, kinematics=None)
        adj = allocate_from_annotations(Adjoint, sizes, model=m, data=d, scratch=scratch)
        if kinematics:
            scratch.kinematics = allocate_kinematics_scratch(m, d, adj=adj)
        return adj
