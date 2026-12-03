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


@register_kernel(
    op="fp8_grouped_gemm_contiguous",
    backend="reference",
    arches=("any",),
    dtypes=("any",),
    phases=("prefill", "decode", "verify"),
    priority=1,
    graph_safe=True,
    source="LightOps pure PyTorch FP32 grouped contiguous FP8 GEMM reference",
)
def fp8_grouped_gemm_contiguous_ref(
    a: torch.Tensor,
    a_scale: torch.Tensor,
    b: torch.Tensor,
    b_scale: torch.Tensor,
    m_indices: torch.Tensor,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Golden reference for MoE prefill contiguous grouped FP8 GEMM."""
    m_total, k = a.shape
    g, n, _ = b.shape
    res = torch.zeros((m_total, n), dtype=torch.bfloat16, device=a.device)
    for m_start in range(0, m_total, 128):
        grp = int(m_indices[m_start].item())
        if grp < 0 or grp >= g:
            continue
        m_end = min(m_start + 128, m_total)
        res[m_start:m_end] = fp8_block_gemm_ref(
            a[m_start:m_end], a_scale[m_start:m_end], b[grp], b_scale[grp]
        )
    if out is not None:
        out.copy_(res)
        return out
    return res


@register_kernel(
    op="fp8_grouped_gemm_masked",
    backend="reference",
    arches=("any",),
    dtypes=("any",),
    phases=("decode", "verify", "prefill"),
    priority=1,
    graph_safe=True,
    source="LightOps pure PyTorch FP32 grouped masked FP8 GEMM reference",
)
def fp8_grouped_gemm_masked_ref(
    a: torch.Tensor,
    a_scale: torch.Tensor,
    b: torch.Tensor,
    b_scale: torch.Tensor,
    masked_m: torch.Tensor,
    expected_m: int = 8,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Golden reference for MoE decode masked grouped FP8 GEMM."""
    g, m_max, _ = a.shape
    n = b.shape[1]
    res = torch.zeros((g, m_max, n), dtype=torch.bfloat16, device=a.device)
    for grp in range(g):
        valid = int(masked_m[grp].item())
        if valid <= 0:
            continue
        res[grp, :valid] = fp8_block_gemm_ref(
            a[grp, :valid], a_scale[grp, :valid], b[grp], b_scale[grp]
        )
    if out is not None:
        out.copy_(res)
        return out
    return res
