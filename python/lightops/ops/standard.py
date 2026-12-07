from __future__ import annotations

import torch

from lightops.dispatch.router import dispatch
from lightops.dispatch.verify import is_shadow_verify_enabled
from lightops.ops.isa import OpISASpec, register_isa

_HEAD_DTYPES = {torch.bfloat16: "bf16", torch.float16: "fp16", torch.float32: "fp32"}

register_isa(
    OpISASpec(
        name="embedding",
        domain="standard",
        supported_dtypes=("bf16", "fp16", "fp32"),
        shape_infer=lambda input_shape, weight_shape: ((*input_shape, weight_shape[-1]),),
    )
)

register_isa(
    OpISASpec(
        name="bf16_gemm",
        domain="gemm",
        supported_dtypes=("bf16", "fp16", "fp32"),
        shape_infer=lambda x_shape, w_shape: ((*x_shape[:-1], w_shape[0]),),
    )
)

register_isa(
    OpISASpec(
        name="bf16_head_gemm_nt",
        domain="gemm",
        supported_dtypes=("bf16", "fp16", "fp32"),
        shape_infer=lambda x_shape, w_shape: ((*x_shape[:2], w_shape[1]),),
    )
)

register_isa(
    OpISASpec(
        name="residual_add",
        domain="standard",
        supported_dtypes=("bf16", "fp16", "fp32"),
        shape_infer=lambda a_shape, b_shape: (a_shape,),
    )
)

register_isa(
    OpISASpec(
        name="gqa_attention",
        domain="attention",
        supported_dtypes=("bf16", "fp16", "fp32"),
    )
)


def embedding(
    input_ids: torch.Tensor,
    weight: torch.Tensor,
    *,
    phase: str = "decode",
    backend: str | None = None,
) -> torch.Tensor:
    """Token embedding lookup (part of LightOps Target ISA)."""
    return dispatch("embedding", input_ids, weight, phase=phase, backend=backend)


def bf16_gemm(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    out: torch.Tensor | None = None,
    phase: str = "decode",
    backend: str | None = None,
) -> torch.Tensor:
    """Dense BF16/FP16 linear projection (e.g., KDA projections, kv_b_proj, lm_head)."""
    return dispatch("bf16_gemm", x, weight, bias=bias, out=out, phase=phase, backend=backend)


def bf16_head_gemm_nt(
    x: torch.Tensor,
    w: torch.Tensor,
    out: torch.Tensor | None = None,
    *,
    phase: str = "decode",
    backend: str | None = None,
) -> torch.Tensor:
    """Per-head X[T,H,K] @ W[H,N,K].T -> Y[T,H,N], with FP32 accumulation."""
    if x.ndim != 3 or w.ndim != 3 or x.shape[1:] != (w.shape[0], w.shape[2]):
        raise ValueError(f"expected x[T,H,K] and w[H,N,K], got {x.shape} and {w.shape}")
    if x.device != w.device:
        raise ValueError("x and w must be on the same device")
    if x.dtype not in _HEAD_DTYPES or w.dtype not in _HEAD_DTYPES:
        raise TypeError("x and w must be bfloat16, float16 or float32")
    if out is not None:
        if out.shape != (x.shape[0], x.shape[1], w.shape[1]):
            raise ValueError("out must have shape [T,H,N]")
        if out.device != x.device or out.dtype != x.dtype:
            raise ValueError("out must have the same device and dtype as x")

    # During shadow verification, the two backends must write different buffers.
    verify_out = out is not None and is_shadow_verify_enabled()
    result = dispatch(
        "bf16_head_gemm_nt",
        x,
        w,
        out=None if verify_out else out,
        phase=phase,
        dtype=_HEAD_DTYPES[x.dtype],
        num_tokens=x.shape[0],
        backend=backend,
    )
    return out.copy_(result) if verify_out else result


def residual_add(
    x: torch.Tensor,
    y: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
    phase: str = "decode",
    backend: str | None = None,
) -> torch.Tensor:
    """Elementwise residual addition (x + y), optionally writing into `out`."""
    return dispatch(
        "residual_add",
        x,
        y,
        out=out,
        phase=phase,
        dtype=_HEAD_DTYPES.get(x.dtype, "bf16"),
        num_tokens=x.shape[0] if x.ndim >= 1 else 1,
        backend=backend,
    )


def gqa_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    positions: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    *,
    sm_scale: float | None = None,
    interleaved_rope: bool = False,
    out: torch.Tensor | None = None,
    phase: str = "decode",
    backend: str | None = None,
) -> torch.Tensor:
    """Standard RoPE + Paged KV Write + Causal GQA Attention (reference & future native kernels)."""
    return dispatch(
        "gqa_attention",
        q,
        k,
        v,
        cos,
        sin,
        positions,
        k_cache,
        v_cache,
        slot_mapping,
        block_table,
        seq_lens,
        sm_scale=sm_scale,
        interleaved_rope=interleaved_rope,
        out=out,
        phase=phase,
        dtype=_HEAD_DTYPES.get(q.dtype, "bf16"),
        num_tokens=q.shape[0],
        backend=backend,
    )
