"""
Compiles generated CUDA sources to cubins with nvcc, cached by the hash of the source, flags and architecture
"""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import warp as wp

INCLUDE_DIR = Path(__file__).parent / "include"
# Warp's native headers (wp::vec3, wp::quat, wp::transform, ...), so the kernels use the very math the Warp kernels use
WARP_INCLUDE_DIR = Path(wp.__file__).parent / "native"
FLAGS = ("-O3", "-std=c++17", "--extra-device-vectorization", "-DNDEBUG",
         "-DWP_ENABLE_CUDA=1", "-DWP_NO_BFLOAT16", "-DWP_ENABLE_MATHDX=0", "--diag-suppress=177,550")


def cache_dir() -> Path:
    base = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    return Path(base) / "bolt" / "cuda"


def find_nvcc() -> str:
    cuda_home = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")
    if cuda_home and (Path(cuda_home) / "bin" / "nvcc").exists():
        return str(Path(cuda_home) / "bin" / "nvcc")
    nvcc = shutil.which("nvcc")
    if nvcc:
        return nvcc
    if Path("/usr/local/cuda/bin/nvcc").exists():
        return "/usr/local/cuda/bin/nvcc"
    raise RuntimeError("nvcc not found: set CUDA_HOME or put nvcc on PATH")


def _include_hash() -> str:
    h = hashlib.sha256()
    for p in sorted(INCLUDE_DIR.glob("*.cuh")):
        h.update(p.name.encode())
        h.update(p.read_bytes())
    return h.hexdigest()


def compile_cubin(source: str, device: wp.Device, name: str = "bolt", extra_flags: tuple[str, ...] = ()) -> bytes:
    """ The cubin of source for device's architecture, from the cache or freshly compiled """
    arch = f"sm_{device.arch}"
    flags = FLAGS + tuple(extra_flags)
    key = hashlib.sha256("\0".join([source, arch, *flags, _include_hash(), wp.__version__]).encode()).hexdigest()[:20]
    out = cache_dir() / f"{name}_{key}.cubin"
    if out.exists():
        return out.read_bytes()

    out.parent.mkdir(parents=True, exist_ok=True)
    # The source stays next to the cubin, so profilers and debuggers (-lineinfo builds) find it
    src = out.with_suffix(".cu")
    src.write_text(source)
    with tempfile.TemporaryDirectory() as tmp:
        cubin = Path(tmp) / f"{name}.cubin"
        cmd = [find_nvcc(), "-cubin", f"-arch={arch}", *flags, f"-I{INCLUDE_DIR}", f"-I{WARP_INCLUDE_DIR}",
               "-o", str(cubin), str(src)]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"nvcc failed (source kept at {src}):\n{res.stderr}")
        # Atomic publish, so concurrent processes never read a partial cubin
        tmp_out = out.with_suffix(f".{os.getpid()}.tmp")
        shutil.copyfile(cubin, tmp_out)
        os.replace(tmp_out, out)
    return out.read_bytes()
