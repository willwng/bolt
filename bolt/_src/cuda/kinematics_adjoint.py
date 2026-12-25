"""Warp-per-world native pullbacks of the skeleton and contact kinematics."""

import ctypes

import warp as wp

from . import args, build, cached, driver, skeleton_spec

# KinBars in kinematics_adjoint.cuh. Unused seed pointers are null.
_DYNAMICS = ("mob_H", "body_gyro_force", "mob_coriolis_acc", "body_Mk_G", "mob_phi", "cst_fn_output")
_MOTION = ("mob_X_GB", "body_V_GB")
_SEEDS = _DYNAMICS + _MOTION
_KinArgs = ctypes.c_void_p * len(args.KIN)
_KinBars = ctypes.c_void_p * (len(_SEEDS) + 2)


def _compile(m, d, contact):
    spec = skeleton_spec.spec_from_model(m, d)
    source = skeleton_spec.generate_source(spec) + '#include "kinematics_adjoint.cuh"\n'
    device = d.qpos.device
    module = driver.Module(build.compile_cubin(source, device, "kin_adjoint_" + spec.key()), device)
    name = "bolt_contact_kin_adjoint" if contact else "bolt_kin_adjoint"
    return module.kernel(name, (driver.ARG_STRUCT, driver.ARG_STRUCT, driver.ARG_INT)), spec.worlds_per_block


def prepare(scratch):
    # Compile outside graph capture. Reuse the skeleton tables without
    # compiling muscle or collision kernels for a contact-only workspace.
    m, d, contact = scratch.model, scratch.data, scratch.velocity_only
    return cached(m, d, "kin_adjoint", (contact,), lambda: _compile(m, d, contact))


def supports(scratch, seeds):
    """Other combinations of named seeds still use the generic Warp stages."""
    if scratch.velocity_only:
        return seeds.keys() <= set(_MOTION)
    return seeds.keys() - set(_MOTION) == {*_DYNAMICS, "qvel"}


def launch(scratch, seeds):
    m, d = scratch.model, scratch.data
    kernel, warps = prepare(scratch)
    if scratch.velocity_only:
        # Contact-only workspaces omit acceleration, subtree and observation arrays.
        owners = {"m": vars(m), "d": vars(d)}
        inputs = _KinArgs(*(owners[o][name].ptr if name in owners[o] else None for o, name in args.KIN))
    else:
        inputs = args.pack(args.KIN, m, d)
    q, u = scratch.buffers["qpos"], scratch.buffers["qvel"]
    if not scratch.velocity_only and u is not seeds["qvel"]:
        wp.copy(u, seeds["qvel"])
    bars = _KinBars(*(seeds[name].ptr if name in seeds else None for name in _SEEDS), q.ptr, u.ptr)
    kernel.launch((d.nworld + warps - 1) // warps, 32 * warps, [inputs, bars, d.nworld])
