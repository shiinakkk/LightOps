from __future__ import annotations

import torch

from lightops.dispatch.registry import register_kernel


@register_kernel(
    op="bf16_gemm",
    backend="cuda",
    arches=("sm103", "sm100", "sm90"),
    dtypes=("bf16",),
    phases=("prefill", "decode", "verify"),
    priority=95,
    graph_safe=True,
    source="LightOps native CUDA BF16 GEMM (csrc/kernels/gemm/bf16_gemm_sm100.cu, zero cuBLAS)",
)
def bf16_gemm_cuda(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    import lightops._lightops_C  # noqa: F401

    orig_prefix = x.shape[:-1]
    k = x.shape[-1]
    n = weight.shape[0]
    x_2d = x.contiguous().view(-1, k)
    m = x_2d.shape[0]

    res = (
        out
        if (out is not None and out.is_contiguous() and out.dtype == torch.bfloat16)
        else torch.empty((*orig_prefix, n), dtype=torch.bfloat16, device=x.device)
    )
    out_2d = res.view(m, n)
    if m > 0:
        torch.ops._lightops_C.bf16_gemm(x_2d, weight.contiguous(), out_2d)
        if bias is not None:
            out_2d.add_(bias)
    if out is not None and out.data_ptr() != res.data_ptr():
        out.copy_(res)
        return out
    return res
