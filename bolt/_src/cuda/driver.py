"""
A thin ctypes binding to the CUDA driver API: loads cubins and launches their kernels on Warp's stream, in Warp's
context, so the launches are captured into Warp's graphs (and capture_while bodies) like any Warp launch
"""

from __future__ import annotations

import ctypes
import threading
import weakref

import warp as wp

_lib = None
_lock = threading.Lock()

CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES = 8


def _cuda():
    global _lib
    with _lock:
        if _lib is None:
            lib = ctypes.CDLL("libcuda.so.1")
            lib.cuModuleUnload.argtypes = [ctypes.c_void_p]
            lib.cuModuleLoadData.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
            lib.cuModuleGetFunction.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p]
            lib.cuFuncSetAttribute.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
            lib.cuLaunchKernel.argtypes = [
                ctypes.c_void_p,  # function
                ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,  # grid
                ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,  # block
                ctypes.c_uint,  # dynamic shared memory bytes
                ctypes.c_void_p,  # stream
                ctypes.POINTER(ctypes.c_void_p),  # kernel params
                ctypes.c_void_p,  # extra
            ]
            lib.cuCtxPushCurrent_v2.argtypes = [ctypes.c_void_p]
            lib.cuCtxPopCurrent_v2.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
            lib.cuGetErrorString.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)]
            _lib = lib
    return _lib


def _check(res: int, what: str):
    if res != 0:
        msg = ctypes.c_char_p()
        _cuda().cuGetErrorString(res, ctypes.byref(msg))
        raise RuntimeError(f"{what} failed: CUDA error {res} ({msg.value.decode() if msg.value else '?'})")


class _Context:
    """ Makes the device's Warp context current for the driver calls inside it """

    def __init__(self, device: wp.Device):
        self.ctx = device.context

    def __enter__(self):
        _check(_cuda().cuCtxPushCurrent_v2(ctypes.c_void_p(self.ctx)), "cuCtxPushCurrent")

    def __exit__(self, *exc):
        popped = ctypes.c_void_p()
        _check(_cuda().cuCtxPopCurrent_v2(ctypes.byref(popped)), "cuCtxPopCurrent")


# Kernel argument kinds and their ctypes. ARG_STRUCT: a ctypes object passed by value (e.g. a struct of pointers)
ARG_PTR, ARG_INT, ARG_FLOAT, ARG_STRUCT = "ptr", "int", "float", "struct"
_CTYPES = {ARG_PTR: ctypes.c_void_p, ARG_INT: ctypes.c_int, ARG_FLOAT: ctypes.c_float}


class Kernel:
    """ A kernel of a loaded module, with its argument kinds """

    def __init__(self, module: "Module", name: str, arg_kinds: tuple[str, ...], dynamic_smem: int = 0):
        self.module, self.name, self.arg_kinds = module, name, arg_kinds
        self.dynamic_smem = dynamic_smem
        fn = ctypes.c_void_p()
        with _Context(module.device):
            _check(_cuda().cuModuleGetFunction(ctypes.byref(fn), module.handle, name.encode()),
                   f"cuModuleGetFunction({name})")
            if dynamic_smem > 48 * 1024:
                _check(_cuda().cuFuncSetAttribute(fn, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, dynamic_smem),
                       "cuFuncSetAttribute")
        self.fn = fn

    def launch(self, grid: int, block: int, args: list, stream: wp.Stream | None = None):
        """ Launches on the given stream (default: the device's current Warp stream) """
        if len(args) != len(self.arg_kinds):
            raise ValueError(f"{self.name}: expected {len(self.arg_kinds)} arguments, got {len(args)}")
        if grid == 0:
            return
        values = []
        for kind, a in zip(self.arg_kinds, args):
            if kind == ARG_STRUCT:
                values.append(a)
                continue
            if kind == ARG_PTR:
                a = a.ptr if isinstance(a, wp.array) else a
            values.append(_CTYPES[kind](a))
        params = (ctypes.c_void_p * len(values))(*[ctypes.cast(ctypes.pointer(v), ctypes.c_void_p) for v in values])
        stream = stream or wp.get_stream(self.module.device)
        # Follow Warp's capture lifetime. A graph can outlive the pipeline cache entry.
        if stream.is_capturing:
            from warp._src.context import runtime
            capture_id = runtime.core.wp_cuda_stream_get_capture_id(stream.cuda_stream)
            graph = runtime.captures.get(capture_id)
            if graph is not None:
                graph._retain_module_exec(self.module)
            else:
                # An external capture has no Python owner to attach to. Keep this
                # module alive until context teardown rather than invalidate it.
                self.module._release.detach()
        with _Context(self.module.device):
            _check(_cuda().cuLaunchKernel(self.fn, grid, 1, 1, block, 1, 1, self.dynamic_smem,
                                          ctypes.c_void_p(stream.cuda_stream), params, None),
                   f"cuLaunchKernel({self.name})")


def _unload(device, handle):
    with _Context(device):
        _check(_cuda().cuModuleUnload(handle), "cuModuleUnload")


class Module:
    """ A cubin loaded into a device's Warp context """

    def __init__(self, cubin: bytes, device: wp.Device):
        self.device = device
        self._image = ctypes.create_string_buffer(cubin, len(cubin))
        handle = ctypes.c_void_p()
        with _Context(device):
            _check(_cuda().cuModuleLoadData(ctypes.byref(handle), self._image), "cuModuleLoadData")
        self.handle = handle
        self._release = weakref.finalize(self, _unload, device, handle)
        self._release.atexit = False  # the driver tears down the entire context at exit

    def kernel(self, name: str, arg_kinds: tuple[str, ...], dynamic_smem: int = 0) -> Kernel:
        return Kernel(self, name, arg_kinds, dynamic_smem)
