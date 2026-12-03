from __future__ import annotations

import math

import torch

from lightops.dispatch.registry import register_kernel


@register_kernel(
    op="dsa_indexer_topk",
    backend="cuda",
    arches=("sm103", "sm100", "sm90"),
    dtypes=("bf16",),
    phases=("prefill", "decode", "verify"),
    priority=95,
    graph_safe=True,
    source="LightOps native CUDA DSA Indexer MQA logits + Top-K (csrc/kernels/dsa/dsa_ops.cu)",
)
def dsa_indexer_topk_cuda(
    q_idx: torch.Tensor,
    k_cache: torch.Tensor,
    weights: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    *,
    topk: int = 2048,
    max_seq_len: int | None = None,
    workspace: object | None = None,
    out_slots: torch.Tensor | None = None,
) -> torch.Tensor:
    import lightops._lightops_C  # noqa: F401

    b_sz = q_idx.shape[0]
    page_size = k_cache.shape[1]
    if max_seq_len is None:
        max_seq_len = block_table.shape[1] * page_size
    max_seq_len = max(max_seq_len, topk)

    if workspace is not None and hasattr(workspace, "slice"):
        scores = workspace.slice((b_sz, max_seq_len), torch.float32)
    else:
        scores = torch.empty((b_sz, max_seq_len), dtype=torch.float32, device=q_idx.device)

    torch.ops._lightops_C.dsa_indexer_mqa_logits(
        q_idx, k_cache, weights, block_table, seq_lens, scores
    )

    if out_slots is None:
        out_slots = torch.empty((b_sz, topk), dtype=torch.int32, device=q_idx.device)
    torch.ops._lightops_C.dsa_radix_topk_to_slots(
        scores, block_table, seq_lens, out_slots, int(page_size)
    )
    return out_slots


@register_kernel(
    op="dsa_sparse_mla_decode",
    backend="cuda",
    arches=("sm103", "sm100", "sm90"),
    dtypes=("bf16",),
    phases=("decode", "verify"),
    priority=95,
    graph_safe=True,
    source="LightOps native CUDA Split-K FlashDecoding Sparse MLA (csrc/kernels/dsa/dsa_ops.cu)",
)
def dsa_sparse_mla_decode_cuda(
    q_absorbed: torch.Tensor,
    kv_cache: torch.Tensor,
    topk_indices: torch.Tensor,
    *,
    sm_scale: float | None = None,
    workspace: object | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    import lightops._lightops_C  # noqa: F401

    b_sz, h, d = q_absorbed.shape
    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(256.0)
    num_splits = 16

    if workspace is not None and hasattr(workspace, "slice"):
        o_partial = workspace.slice((b_sz, h, num_splits, d), torch.float32)
        lse_partial = workspace.slice((b_sz, h, num_splits), torch.float32)
    else:
        o_partial = torch.empty((b_sz, h, num_splits, d), dtype=torch.float32, device=q_absorbed.device)
        lse_partial = torch.empty((b_sz, h, num_splits), dtype=torch.float32, device=q_absorbed.device)

    if out is None:
        out = torch.empty_like(q_absorbed)

    kv_flat = kv_cache.reshape(-1, d)
    torch.ops._lightops_C.dsa_sparse_mla_decode(
        q_absorbed, kv_flat, topk_indices, o_partial, lse_partial, out, float(sm_scale)
    )
    return out


@register_kernel(
    op="dsa_sparse_mla_prefill",
    backend="cuda",
    arches=("sm103", "sm100", "sm90"),
    dtypes=("bf16",),
    phases=("prefill",),
    priority=99,
    graph_safe=True,
    source="LightOps native Blackwell Warp-Specialized TMA Bulk + Tensor Core Sparse MLA Prefill (csrc/kernels/dsa/dsa_sparse_mla_prefill_sm100.cu)",
)
def dsa_sparse_mla_prefill_cuda(
    q_absorbed: torch.Tensor,
    kv_cache: torch.Tensor,
    topk_indices: torch.Tensor,
    *,
    sm_scale: float | None = None,
    workspace: object | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    import lightops._lightops_C  # noqa: F401

    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(256.0)
    if out is None:
        out = torch.empty_like(q_absorbed)
    if q_absorbed.shape[1] == 16 and q_absorbed.shape[2] == 512 and q_absorbed.dtype == torch.bfloat16:
        kv_flat = kv_cache.reshape(-1, 512)
        torch.ops._lightops_C.dsa_sparse_mla_prefill_sm100(
            q_absorbed, kv_flat, topk_indices, out, float(sm_scale)
        )
        return out
    return dsa_sparse_mla_decode_cuda(
        q_absorbed, kv_cache, topk_indices, sm_scale=sm_scale, workspace=workspace, out=out
    )
