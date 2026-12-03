from __future__ import annotations

import torch

from lightops.dispatch.registry import register_kernel


@register_kernel(
    op="hicache_dma_transfer",
    backend="cuda",
    arches=("sm103", "sm100", "sm90"),
    dtypes=("fp8_e4m3", "bf16", "uint8", "fp32", "any"),
    phases=("prefill", "decode", "verify"),
    priority=95,
    graph_safe=False,
    source="LightOps native CUDA HiCache coalesced DMA transfer (csrc/kernels/memory/hicache_dma.cu)",
)
def hicache_dma_transfer_cuda(
    src_pool: torch.Tensor,
    dst_pool: torch.Tensor,
    src_page_ids: torch.Tensor,
    dst_page_ids: torch.Tensor,
    *,
    non_blocking: bool = True,
) -> torch.Tensor:
    del non_blocking
    import lightops._lightops_C  # noqa: F401

    if src_page_ids.numel() == 0:
        return dst_pool
    torch.ops._lightops_C.hicache_dma_transfer(
        src_pool.contiguous(),
        dst_pool,
        src_page_ids.contiguous(),
        dst_page_ids.contiguous(),
    )
    return dst_pool
