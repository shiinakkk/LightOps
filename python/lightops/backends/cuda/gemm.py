from __future__ import annotations

import torch

from lightops.dispatch.registry import register_kernel


@register_kernel(
    op="fp8_block_gemm",
    backend="cuda",
    arches=("sm103", "sm100", "sm90"),
    dtypes=("fp8_e4m3",),
    phases=("prefill", "decode", "verify"),
    priority=95,
    graph_safe=True,
    source="LightOps native Blackwell tcgen05 + decode CUDA FP8 block GEMM",
)
def fp8_block_gemm_cuda(
    a: torch.Tensor,
    a_scale: torch.Tensor,
    b: torch.Tensor,
    b_scale: torch.Tensor,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    import lightops._lightops_C  # noqa: F401

    m, k = a.shape
    n = b.shape[0]
    if out is None:
        out = torch.empty((m, n), dtype=torch.bfloat16, device=a.device)
    if m == 0:
        return out

    # Ultra-low-latency decode path (exact FP32 scales, beats DeepGEMM at M=1)
    if m <= 2 and a_scale.dtype == torch.float32 and b_scale.dtype == torch.float32:
        torch.ops._lightops_C.fp8_block_gemm_decode(a, a_scale, b, b_scale, out)
        return out

    # Blackwell tcgen05 hardware block-scaled 1D1D path (accepts pre-packed int32 UE8M0 or packs on the fly)
    k_sf = (k // 128 + 3) // 4
    m_pad = ((m + 127) // 128) * 128
    if a_scale.dtype == torch.int32:
        sfa_packed = a_scale
    else:
        sfa_packed = torch.empty((k_sf, m_pad), dtype=torch.int32, device=a.device)
        torch.ops._lightops_C.pack_sf_ue8m0(a_scale, sfa_packed, False)

    if b_scale.dtype == torch.int32:
        sfb_packed = b_scale
    else:
        sfb_packed = torch.empty((k_sf, n), dtype=torch.int32, device=b.device)
        torch.ops._lightops_C.pack_sf_ue8m0(b_scale, sfb_packed, True)

    torch.ops._lightops_C.fp8_block_gemm_sm100(a, sfa_packed, b, sfb_packed, out)
    return out
