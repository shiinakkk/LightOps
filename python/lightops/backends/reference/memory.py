from __future__ import annotations

import torch

from lightops.dispatch.registry import register_kernel


@register_kernel(
    op="hicache_dma_transfer",
    backend="reference",
    arches=("any",),
    dtypes=("any",),
    phases=("prefill", "decode", "verify"),
    priority=1,
    graph_safe=False,
    source="LightOps pure PyTorch HiCache paged pool transfer reference",
)
def hicache_dma_transfer_ref(
    src_pool: torch.Tensor,
    dst_pool: torch.Tensor,
    src_page_ids: torch.Tensor,
    dst_page_ids: torch.Tensor,
    *,
    non_blocking: bool = True,
) -> torch.Tensor:
    n = int(src_page_ids.numel())
    if n == 0:
        return dst_pool
    s_idx = src_page_ids.to(device=src_pool.device, dtype=torch.long)
    d_idx = dst_page_ids.to(device=dst_pool.device, dtype=torch.long)
    gathered = src_pool.index_select(0, s_idx).to(device=dst_pool.device, non_blocking=non_blocking)
    dst_pool.index_copy_(0, d_idx, gathered)
    return dst_pool
