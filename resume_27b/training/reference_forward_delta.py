"""Reference recurrence values with a recomputed FLA mathematical backward.

Preserves reference BF16 forward values, avoiding accumulation of rounding
differences through the full network. The backward computes the same recurrence
derivative via FLA; it must pass the real-model numerical gate before training.
"""
import functools
import inspect


def make_kernel(accelerated):
    import torch
    reference = inspect.unwrap(accelerated)

    class ReferenceForward(torch.autograd.Function):
        @staticmethod
        def forward(ctx, query, key, value, g, beta, normalize, chunk_size):
            ctx.save_for_backward(query, key, value, g, beta)
            ctx.normalize = normalize
            ctx.chunk_size = chunk_size
            output, _ = reference(query, key, value, g, beta,
                                  use_qk_l2norm_in_kernel=normalize, chunk_size=chunk_size)
            return output

        @staticmethod
        def backward(ctx, upstream):
            with torch.enable_grad():
                inputs = [x.detach().requires_grad_(True) for x in ctx.saved_tensors]
                output, _ = accelerated(*inputs, use_qk_l2norm_in_kernel=ctx.normalize,
                                        chunk_size=ctx.chunk_size)
                gradients = torch.autograd.grad(output, inputs, upstream, create_graph=False)
            return tuple(g if required else None for g, required in zip(gradients, ctx.needs_input_grad[:5])) + (None, None)

    @functools.wraps(reference)
    def kernel(query, key, value, g, beta, chunk_size=64,
               initial_state=None, output_final_state=False,
               use_qk_l2norm_in_kernel=False, **kwargs):
        if initial_state is not None or output_final_state or kwargs.get('cu_seqlens') is not None:
            raise ValueError('Training kernel supports only stateless, unpacked full-context inputs')
        output = ReferenceForward.apply(query, key, value, g, beta,
                                        use_qk_l2norm_in_kernel, chunk_size)
        return output, None

    kernel._stepforge_reference_precision = True
    kernel._stepforge_reference_forward_backward = True
    return kernel
