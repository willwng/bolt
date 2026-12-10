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
            raise RuntimeError(f"the fused kernels ({kind}, {options}) aren't built for the model as it is now, and "
                               "they can't be built while capturing a graph: after changing the model or its options, "
                               "call bolt.reinitialize_model(m, d) (or bolt.set_fused(m, d, True)) before capturing, "
                               "which rebuilds them and checks the model is still supported")
        entry = (m, build())
        cache[key] = entry
    return entry[1]


def invalidate(d):
    """ Drops the fused kernels built for d: the next use builds them from the model as it is then """
    d.__dict__.pop("_bolt_fused_kernels", None)
