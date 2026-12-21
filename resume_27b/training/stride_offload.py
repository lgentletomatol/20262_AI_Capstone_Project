"""Saved-tensor CPU offload preserving values, shape, and original strides."""


def pack_tensor(tensor, pin_memory=True):
    import torch
    if tensor.layout != torch.strided:
        raise ValueError('Only strided tensors are supported by exact-layout offload')
    shape, strides = tuple(tensor.shape), tuple(tensor.stride())
    unique_shape = tuple(1 if s == 0 and n > 0 else n for n, s in zip(shape, strides))
    if tensor.numel():
        span = 1
        for stride, size in sorted((s, n) for n, s in zip(unique_shape, strides) if n > 1):
            if stride < span:
                raise ValueError('Overlapping non-broadcast tensor layout is unsupported')
            span += (size - 1) * stride
    source = tensor[tuple(slice(0, 1) if s == 0 and n > 0 else slice(None)
                          for n, s in zip(shape, strides))]
    pinned = pin_memory and tensor.device.type == 'cuda'
    payload = torch.empty_strided(unique_shape, strides, dtype=tensor.dtype,
                                  device='cpu', pin_memory=pinned)
    # Complete D2H before returning so the payload has no pending host writes.
    with torch.no_grad():
        payload.copy_(source, non_blocking=False)
    return tensor.device, shape, strides, payload


def unpack_tensor(record):
    import torch
    device, shape, strides, payload = record
    restored = torch.empty_strided(tuple(payload.shape), strides,
                                    device=device, dtype=payload.dtype)
    restored.copy_(payload, non_blocking=payload.is_pinned())
    return restored.as_strided(shape, strides)


def saved_tensors_on_cpu(pin_memory=True):
    import torch
    return torch.autograd.graph.saved_tensors_hooks(
        lambda tensor: pack_tensor(tensor, pin_memory), unpack_tensor)
