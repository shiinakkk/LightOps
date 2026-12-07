"""FP8 128x128 Block-Scaled Dense & Grouped GEMM interfaces (DeepGEMM SM100/SM103 lineage)."""

from __future__ import annotations

import torch

from lightops.dispatch.router import dispatch
from lightops.ops.isa import OpISASpec, register_isa, register_phase_variants

register_isa(OpISASpec(name="pack_sf_ue8m0", domain="gemm", supported_dtypes=("fp32",)))
register_isa(
    OpISASpec(
        name="fp8_block_gemm",
        domain="gemm",
        supported_dtypes=("fp8_e4m3",),
        shape_infer=lambda x_shape, w_shape: ((*x_shape[:-1], w_shape[0]),),
    )
)
register_isa(
    OpISASpec(
        name="fp8_grouped_gemm_contiguous",
        domain="gemm",
        supported_dtypes=("fp8_e4m3",),
        phases=("prefill",),
    )
)
register_isa(
    OpISASpec(
        name="fp8_grouped_gemm_masked",
        domain="gemm",
        supported_dtypes=("fp8_e4m3",),
        phases=("decode", "verify"),
    )
)
register_phase_variants(
    "fp8_grouped_gemm",
    {
        "prefill": "fp8_grouped_gemm_contiguous",
        "decode": "fp8_grouped_gemm_masked",
        "verify": "fp8_grouped_gemm_masked",
    },
)


def pack_sf_ue8m0(
    scale: torch.Tensor,
    *,
    is_b_128x128: bool = True,
    out: torch.Tensor | None = None,
    phase: str = "decode",
    backend: str | None = None,
) -> torch.Tensor:
    """Pack FP32 block scales for native Blackwell FP8 GEMM (CUDA only).

    Weight scales [..., N/128, K_blocks] expand each row to 128 columns.
    Activation scales [..., M, K_blocks] use one column per token and pad to
    a multiple of 128 by default. Each int32 stores four successive K-block
    exponents; missing blocks/rows use the exponent for 1.0.
    """
    if not scale.is_cuda:
        raise RuntimeError("pack_sf_ue8m0 is a CUDA-only weight/activation packing operation")
    return dispatch(
        "pack_sf_ue8m0",
        scale,
        is_b_128x128=is_b_128x128,
        out=out,
        phase=phase,
        dtype="fp32",
        backend=backend,
    )


def fp8_block_gemm(
    a: torch.Tensor,
    a_scale: torch.Tensor,
    b: torch.Tensor,
    b_scale: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
    phase: str = "decode",
    backend: str | None = None,
) -> torch.Tensor:
    """FP8 E4M3 1x128 / 128x128 block-scaled GEMM (C = A @ B^T)."""
    return dispatch(
        "fp8_block_gemm",
        a,
        a_scale,
        b,
        b_scale,
        out=out,
        phase=phase,
        dtype="fp8_e4m3",
        num_tokens=a.shape[0],
        backend=backend,
    )


def fp8_grouped_gemm_contiguous(
    a: torch.Tensor,
    a_scale: torch.Tensor,
    b: torch.Tensor,
    b_scale: torch.Tensor,
    m_indices: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
    phase: str = "prefill",
    backend: str | None = None,
) -> torch.Tensor:
    """MoE Prefill Contiguous Grouped FP8 E4M3 Block-Scaled GEMM."""
    return dispatch(
        "fp8_grouped_gemm_contiguous",
        a,
        a_scale,
        b,
        b_scale,
        m_indices,
        out=out,
        phase=phase,
        dtype="fp8_e4m3",
        num_tokens=a.shape[0],
        backend=backend,
    )


def fp8_grouped_gemm_masked(
    a: torch.Tensor,
    a_scale: torch.Tensor,
    b: torch.Tensor,
    b_scale: torch.Tensor,
    masked_m: torch.Tensor,
    *,
    expected_m: int = 8,
    out: torch.Tensor | None = None,
    phase: str = "decode",
    backend: str | None = None,
) -> torch.Tensor:
    """MoE Decode Masked Grouped FP8 E4M3 Block-Scaled GEMM (CUDA Graph safe)."""
    return dispatch(
        "fp8_grouped_gemm_masked",
        a,
        a_scale,
        b,
        b_scale,
        masked_m,
        expected_m=expected_m,
        out=out,
        phase=phase,
        dtype="fp8_e4m3",
        num_tokens=a.shape[0] * a.shape[1],
        backend=backend,
    )
