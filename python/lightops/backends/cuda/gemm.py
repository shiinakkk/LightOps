from __future__ import annotations

import math

import torch

from lightops.dispatch.registry import register_kernel


@register_kernel(
    op="pack_sf_ue8m0",
    backend="cuda",
    arches=("sm100", "sm103"),
    dtypes=("fp32",),
    phases=("prefill", "decode", "verify"),
    graph_safe=True,
    source="LightOps native UE8M0 scale packing for Blackwell GEMMs",
)
def pack_sf_ue8m0_cuda(
    scale: torch.Tensor,
    is_b_128x128: bool = True,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    import lightops._lightops_C  # noqa: F401

    if scale.ndim not in (2, 3) or scale.dtype != torch.float32:
        raise ValueError("scale must be an FP32 [rows, K_blocks] or [groups, rows, K_blocks] tensor")
    rows = math.prod(scale.shape[:-1])
    k_words = (scale.shape[-1] + 3) // 4
    width = rows * 128 if is_b_128x128 else (rows + 127) // 128 * 128
    if out is None:
        out = torch.empty((k_words, width), dtype=torch.int32, device=scale.device)
    elif (
        out.dtype != torch.int32
        or out.device != scale.device
        or not out.is_contiguous()
        or out.ndim != 2
        or out.shape[0] != k_words
        or (out.shape[1] != width if is_b_128x128 else out.shape[1] < rows)
    ):
        raise ValueError("out must be contiguous int32 on the scale device with the packed shape")
    if out.numel():
        src = scale.contiguous()
        if out.data_ptr() < src.data_ptr() + src.nbytes and src.data_ptr() < out.data_ptr() + out.nbytes:
            raise ValueError("the packed output must not overlap the source scales")
        with torch.cuda.device(src.device):
            torch.ops._lightops_C.pack_sf_ue8m0(src, out, is_b_128x128)
    return out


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

    # Ultra-low-latency decode & MTP-verify path (exact FP32 scales, M_TILE=1/4/8, zero Triton JIT)
    if m <= 8 and a_scale.dtype == torch.float32 and b_scale.dtype == torch.float32:
        torch.ops._lightops_C.fp8_block_gemm_decode(a, a_scale, b, b_scale, out)
        return out

    # Exact FP32 block-scaled prefill path: Blackwell tcgen05 UE8M0 hardware scaling rounds
    # arbitrary FP32 checkpoint scales to powers of 2, so route FP32 scales to exact Triton
    # block-scaled FP8 TensorCore GEMM unless pre-packed int32 UE8M0 scales are provided.
    if a_scale.dtype == torch.float32 and b_scale.dtype == torch.float32:
        from lightops.backends.triton.gemm import _HAS_TRITON, fp8_block_gemm_triton

        if _HAS_TRITON:
            return fp8_block_gemm_triton(a, a_scale, b, b_scale, out=out)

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


@register_kernel(
    op="fp8_grouped_gemm_contiguous",
    backend="cuda",
    arches=("sm103", "sm100"),
    dtypes=("fp8_e4m3",),
    phases=("prefill", "decode", "verify"),
    priority=95,
    graph_safe=True,
    source="LightOps native Blackwell tcgen05 GroupedContiguous FP8 GEMM",
)
def fp8_grouped_gemm_contiguous_cuda(
    a: torch.Tensor,
    a_scale: torch.Tensor,
    b: torch.Tensor,
    b_scale: torch.Tensor,
    m_indices: torch.Tensor,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    import lightops._lightops_C  # noqa: F401

    m_total, k = a.shape
    g, n, _ = b.shape
    if out is None:
        out = torch.empty((m_total, n), dtype=torch.bfloat16, device=a.device)
    if m_total == 0:
        return out

    # Exact FP32 block-scaled GroupedContiguous FP8 path (avoids UE8M0 power-of-2 truncation
    # on arbitrary FP32 checkpoint scales when pre-packed int32 UE8M0 scales are not supplied).
    if a_scale.dtype == torch.float32 and b_scale.dtype == torch.float32:
        from lightops.backends.triton.gemm import _HAS_TRITON, fp8_grouped_gemm_contiguous_triton

        if _HAS_TRITON:
            return fp8_grouped_gemm_contiguous_triton(a, a_scale, b, b_scale, m_indices, out=out)

    k_sf = (k // 128 + 3) // 4
    if a_scale.dtype == torch.int32:
        sfa_packed = a_scale
    else:
        sfa_packed = torch.empty((k_sf, m_total), dtype=torch.int32, device=a.device)
        torch.ops._lightops_C.pack_sf_ue8m0(a_scale, sfa_packed, False)

    if b_scale.dtype == torch.int32:
        sfb_packed = b_scale
    else:
        sfb_packed = torch.empty((k_sf, g * n), dtype=torch.int32, device=b.device)
        torch.ops._lightops_C.pack_sf_ue8m0(b_scale, sfb_packed, True)

    torch.ops._lightops_C.fp8_grouped_gemm_contiguous_sm100(
        a, sfa_packed, b, sfb_packed, m_indices, out
    )
    return out


@register_kernel(
    op="fp8_grouped_gemm_masked",
    backend="cuda",
    arches=("sm103", "sm100"),
    dtypes=("fp8_e4m3",),
    phases=("decode", "verify", "prefill"),
    priority=95,
    graph_safe=True,
    source="LightOps native Blackwell tcgen05 GroupedMasked FP8 GEMM (CUDA Graph safe)",
)
def fp8_grouped_gemm_masked_cuda(
    a: torch.Tensor,
    a_scale: torch.Tensor,
    b: torch.Tensor,
    b_scale: torch.Tensor,
    masked_m: torch.Tensor,
    expected_m: int = 8,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    import lightops._lightops_C  # noqa: F401

    g, m_max, k = a.shape
    n = b.shape[1]
    if out is None:
        out = torch.empty((g, m_max, n), dtype=torch.bfloat16, device=a.device)
    if g == 0 or m_max == 0:
        return out

    if expected_m <= 2 and a_scale.dtype == torch.float32 and b_scale.dtype == torch.float32:
        torch.ops._lightops_C.fp8_grouped_gemm_masked_sm100(
            a, a_scale.contiguous(), b, b_scale.contiguous(), masked_m, out, int(expected_m)
        )
        return out

    k_sf = (k // 128 + 3) // 4
    if a_scale.dtype == torch.int32:
        sfa_packed = a_scale
    else:
        sfa_packed = torch.empty((k_sf, g * m_max), dtype=torch.int32, device=a.device)
        torch.ops._lightops_C.pack_sf_ue8m0(a_scale, sfa_packed, False)

    if b_scale.dtype == torch.int32:
        sfb_packed = b_scale
    else:
        sfb_packed = torch.empty((k_sf, g * n), dtype=torch.int32, device=b.device)
        torch.ops._lightops_C.pack_sf_ue8m0(b_scale, sfb_packed, True)

    torch.ops._lightops_C.fp8_grouped_gemm_masked_sm100(
        a, sfa_packed, b, sfb_packed, masked_m, out, int(expected_m)
    )
    return out
