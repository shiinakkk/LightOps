"""FP8 128x128 Block-Scaled Dense & Grouped GEMM interfaces (DeepGEMM SM100/SM103 lineage)."""

from __future__ import annotations

import torch

from lightops.dispatch.router import dispatch
from lightops.ops.isa import OpISASpec, register_isa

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
