"""HiCache tiered paged KV / state DMA transfer operator."""

from __future__ import annotations

import torch

from lightops.dispatch.router import dispatch
from lightops.ops.isa import OpISASpec, register_isa

register_isa(
    OpISASpec(
        name="hicache_dma_transfer",
        domain="memory",
        supported_dtypes=("fp8_e4m3", "bf16", "uint8", "fp32"),
    )
)

_DTYPE_TAG = {
    torch.float8_e4m3fn: "fp8_e4m3",
    torch.bfloat16: "bf16",
    torch.uint8: "uint8",
    torch.float32: "fp32",
}


def hicache_dma_transfer(
    src_pool: torch.Tensor,
    dst_pool: torch.Tensor,
    src_page_ids: torch.Tensor,
    dst_page_ids: torch.Tensor,
    *,
    non_blocking: bool = True,
    phase: str = "decode",
    backend: str | None = None,
) -> torch.Tensor:
    """Coalesced page-level DMA transfer across GPU VRAM and pinned Host RAM pools."""
    return dispatch(
        "hicache_dma_transfer",
        src_pool,
        dst_pool,
        src_page_ids,
        dst_page_ids,
        non_blocking=non_blocking,
        phase=phase,
        dtype=_DTYPE_TAG.get(src_pool.dtype, "any"),
        num_tokens=src_page_ids.numel(),
        backend=backend,
    )
