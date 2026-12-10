"""
Generated warp-per-world CUDA kernels (opt-in: m.opt.fused; see pipeline.py), compiled per model
with nvcc and launched through the CUDA driver API on Warp's stream
"""


def cached(m, d, kind: str, options: tuple, build):
    """
    The compiled kernels of kind for (m, d), built with build() on first use and kept on d itself: keying a module-level
    cache by id(m) / id(d) would hand a new model the kernels of a garbage-collected one that had the same ids
    """
    cache = d.__dict__.setdefault("_bolt_fused_kernels", {})
    key = (kind, options)
    entry = cache.get(key)
    if entry is None or entry[0] is not m:
        if d.qpos.device.is_cuda and d.qpos.device.is_capturing:
            raise RuntimeError("the fused kernels are built on first use: turn m.opt.fused on with "
                               "load_model(fused=True) or bolt.set_fused, which build them, before capturing a graph")
        entry = (m, build())
        cache[key] = entry
    return entry[1]
