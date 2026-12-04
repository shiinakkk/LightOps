from __future__ import annotations

import torch

from lightops.dispatch.router import dispatch
from lightops.ops.isa import OpISASpec, register_isa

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
