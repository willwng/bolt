"""Keep Warp and Torch launches on the same stream, including nested captures."""

import torch
import warp as wp


def torch_scope(device):
    if device.type == "cpu":
        return wp.ScopedDevice("cpu")
    stream = torch.cuda.current_stream(device)
    current = wp.get_stream(wp.device_from_torch(device))
    # Wrapping the same stream twice can deregister it when the inner scope exits.
    if current.cuda_stream == stream.cuda_stream:
        return wp.ScopedDevice(current.device)
    return wp.ScopedStream(wp.stream_from_torch(stream))
