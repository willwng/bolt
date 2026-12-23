"""Native pullback of the fixed Hunt-Crossley pair list."""

import ctypes

from . import build, driver

_Inputs = ctypes.c_void_p * 14


def prepare(model, npair):
    source = (f"namespace bolt::hc {{ constexpr int NB={model.nbody}, NP={npair}; }}\n"
              '#include "contact_adjoint.cuh"\n')
    device = model.geom_type.device
    # Match the arithmetic of diff_hunt_crossley._pairs at feature switches.
    cubin = build.compile_cubin(source, device, "contact_adjoint", extra_flags=("--fmad=false",))
    module = driver.Module(cubin, device)
    return tuple(module.kernel(name, (driver.ARG_STRUCT, driver.ARG_INT))
                 for name in ("bolt_hc_adjoint", "bolt_hc_damping_adjoint"))


def launch(kernels, params, poses, velocities, implicit, dx, dv, df, dc):
    df, dc = df.contiguous(), dc.contiguous()
    inputs = _Inputs(*(x.ptr for x in params), poses.data_ptr(), velocities.data_ptr(), df.data_ptr(),
                     dc.data_ptr(), dx.data_ptr(), dv.data_ptr())
    total = len(poses) * params[0].size
    kernels[int(implicit)].launch((total + 127) // 128, 128, [inputs, total])
