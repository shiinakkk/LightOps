from __future__ import annotations

import torch

from lightops.backends.reference.standard import bf16_head_gemm_nt_ref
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
        if m <= 8 and (k & 7) == 0:
            # Ultra-low-latency memory-bound decode path (zero cuBLAS overhead)
            torch.ops._lightops_C.bf16_gemm(x_2d, weight.contiguous(), out_2d)
            if bias is not None:
                out_2d.add_(bias)
        else:
            # Compute-bound large-M / prefill path: Blackwell BF16 Tensor Core GEMM
            torch.mm(x_2d, weight.t(), out=out_2d)
            if bias is not None:
                out_2d.add_(bias)
    if out is not None and out.data_ptr() != res.data_ptr():
        out.copy_(res)
        return out
    return res


@register_kernel(
    op="bf16_head_gemm_nt",
    backend="cuda",
    arches=("sm103", "sm100", "sm90"),
    dtypes=("bf16",),
    phases=("prefill", "decode", "verify"),
    priority=95,
    source="LightOps native CUDA per-head BF16 GEMM (bf16_gemm_sm100.cu)",
)
def bf16_head_gemm_nt_cuda(
    x: torch.Tensor, w: torch.Tensor, out: torch.Tensor | None = None
) -> torch.Tensor:
    t, h, k = x.shape
    if t == 0 or h == 0 or w.shape[1] == 0:
        return out if out is not None else x.new_empty((t, h, w.shape[1]))

    # Compute-bound prefill / large-T path: batched BF16 Tensor Core GEMM across T per head
    # (reuses [H, N, K] weights across all T tokens instead of streaming weights T times).
    if t > 8 and x.is_cuda and x.dtype == torch.bfloat16 and w.dtype == torch.bfloat16:
        y = torch.bmm(x.transpose(0, 1), w.transpose(1, 2)).transpose(0, 1).contiguous()
        if out is not None:
            out.copy_(y)
            return out
        return y

    op = getattr(torch.ops._lightops_C, "bf16_head_gemm_nt", None)
    # This kernel indexes contiguous BF16 buffers directly, using 16-byte loads.
    # Grid y/z hold the head and token indices respectively.
    if (
        op is None
        or not x.is_cuda
        or x.dtype != torch.bfloat16
        or w.dtype != torch.bfloat16
        or not x.is_contiguous()
        or not w.is_contiguous()
        or not k
        or k % 8
        or h > 65535
        or t > 65535
        or x.data_ptr() % 16
        or w.data_ptr() % 16
    ):
        return bf16_head_gemm_nt_ref(x, w, out)
    if out is None:
        out = x.new_empty((t, h, w.shape[1]))
    else:
        # A strided or overlapping destination needs a temporary before writing.
        if not out.is_contiguous():
            return bf16_head_gemm_nt_ref(x, w, out)
        start, end = out.data_ptr(), out.data_ptr() + out.nbytes
        if any(start < src.data_ptr() + src.nbytes and src.data_ptr() < end for src in (x, w)):
            return bf16_head_gemm_nt_ref(x, w, out)
    with torch.cuda.device(x.device):
        op(x, w, out)
    return out
