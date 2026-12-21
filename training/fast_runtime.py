"""Explicitly initialize and verify the optional FLA training implementation."""
import inspect
from importlib import metadata
import hashlib
from pathlib import Path
import functools
import os


def training_signature():
    root = Path(__file__).resolve().parents[1]
    from transformers.models.qwen3_5 import modeling_qwen3_5
    paths = [Path(__file__), root / 'training/load_model.py',
             root / 'training/reference_forward_delta.py',
             root / 'training/stride_offload.py',
             root / 'training/train.py', root / 'training/long_context.py',
             Path(modeling_qwen3_5.__file__)]
    return {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}


def initialize():
    os.environ['TRITON_F32_DEFAULT'] = 'ieee'
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    import torch
    # Full-model repeated backward exposed variation even in the reference
    # implementation. Qualify and train under the same reproducible settings;
    # unsupported nondeterministic operations must raise instead of slipping in.
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    # fla-core's namespace does not eagerly import ops. Transformers resolves
    # attributes when its model module is first imported, so import ops first.
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule
    from fla.ops.gated_delta_rule import chunk_fwd
    import triton.language as tl
    # The native fused triangular solve explicitly requests TF32, independently
    # of Triton's default. Keep its FP32 reference arithmetic for this run.
    chunk_fwd.SOLVE_TRIL_DOT_PRECISION = tl.constexpr('ieee')
    from transformers.models.qwen3_5 import modeling_qwen3_5
    function = modeling_qwen3_5.torch_chunk_gated_delta_rule
    if not getattr(function, '_stepforge_reference_precision', False):
        if inspect.getclosurevars(function).nonlocals.get('implementation') is not chunk_gated_delta_rule:
            raise RuntimeError('Qwen is not dispatching GatedDeltaNet to FLA; refusing silent slow fallback')
        reference = inspect.unwrap(function)

        @functools.wraps(reference)
        def corrected(query, key, value, g, beta, chunk_size=64,
                      initial_state=None, output_final_state=False,
                      use_qk_l2norm_in_kernel=False, **kwargs):
            dtype = query.dtype
            # The reference normalizes in the incoming dtype, then performs
            # recurrence in FP32. Native FLA normalizes/rounds differently;
            # that small local difference accumulated through the 48 layers.
            if use_qk_l2norm_in_kernel:
                query = modeling_qwen3_5.l2norm(query, dim=-1, eps=1e-6)
                key = modeling_qwen3_5.l2norm(key, dim=-1, eps=1e-6)
            if kwargs.get('cu_seqlens') is not None:
                raise ValueError('Packed variable-length sequences have not been qualified')
            output, state = chunk_gated_delta_rule(
                query.float(), key.float(), value.float(), g.float(), beta.float(),
                chunk_size=chunk_size, initial_state=initial_state,
                output_final_state=output_final_state, use_qk_l2norm_in_kernel=False)
            return output.to(dtype), state

        corrected._stepforge_reference_precision = True
        modeling_qwen3_5.torch_chunk_gated_delta_rule = corrected
    current = modeling_qwen3_5.torch_chunk_gated_delta_rule
    if not getattr(current, '_stepforge_reference_forward_backward', False):
        from training.reference_forward_delta import make_kernel
        modeling_qwen3_5.torch_chunk_gated_delta_rule = make_kernel(current)
    return {**{name: metadata.version(name) for name in
            ('torch', 'triton', 'transformers', 'tokenizers', 'peft', 'bitsandbytes', 'fla-core')},
            'delta_implementation': 'reference_forward_fla_backward_fp32_ieee_v1',
            'deterministic_algorithms': torch.are_deterministic_algorithms_enabled(),
            'cublas_workspace_config': os.environ['CUBLAS_WORKSPACE_CONFIG']}
