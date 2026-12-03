from __future__ import annotations

import torch

from lightops.dispatch.registry import register_kernel


@register_kernel(
    op="fp8_block_gemm",
    backend="reference",
    arches=("any",),
    dtypes=("any",),
    phases=("prefill", "decode", "verify"),
    priority=1,
    graph_safe=True,
    source="LightOps pure PyTorch FP32 block-scaled FP8 GEMM reference",
)
def fp8_block_gemm_ref(
    a: torch.Tensor,
    a_scale: torch.Tensor,
    b: torch.Tensor,
    b_scale: torch.Tensor,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Golden reference for FP8 E4M3 1x128 / 128x128 block-scaled GEMM (C = A @ B^T).

    Args:
        a:       [M, K]       float8_e4m3fn
        a_scale: [M, K//128]  float32
        b:       [N, K]       float8_e4m3fn
        b_scale: [N//128, K//128] float32
    Returns:
        out:     [M, N]       bfloat16
    """
    m, k = a.shape
    n = b.shape[0]
    a_deq = (a.float().view(m, k // 128, 128) * a_scale.float().unsqueeze(-1)).view(m, k)
    b_deq = (
        b.float().view(n // 128, 128, k // 128, 128)
        * b_scale.float().unsqueeze(1).unsqueeze(-1)
    ).view(n, k)
    y = (a_deq @ b_deq.t()).to(torch.bfloat16)
    if out is not None:
        out.copy_(y)
        return out
    return y
