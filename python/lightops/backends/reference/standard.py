from __future__ import annotations

import torch
import torch.nn.functional as F

from lightops.dispatch.registry import register_kernel


@register_kernel(
    op="embedding",
    backend="reference",
    arches=("any",),
    dtypes=("any",),
    phases=("prefill", "decode", "verify"),
    priority=10,
    graph_safe=True,
    source="LightOps standard PyTorch embedding ISA op",
)
def embedding_ref(input_ids: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return F.embedding(input_ids, weight)


@register_kernel(
    op="bf16_gemm",
    backend="reference",
    arches=("any",),
    dtypes=("any",),
    phases=("prefill", "decode", "verify"),
    priority=10,
    graph_safe=True,
    source="LightOps cuBLASLt / PyTorch linear ISA op",
)
def bf16_gemm_ref(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    y = F.linear(x, weight, bias)
    if out is not None:
        out.copy_(y)
        return out
    return y
