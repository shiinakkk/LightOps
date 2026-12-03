from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from lightops.dispatch.registry import register_kernel


@register_kernel(
    op="dsa_indexer_topk",
    backend="reference",
    arches=("any",),
    dtypes=("any",),
    phases=("prefill", "decode", "verify"),
    priority=1,
    graph_safe=True,
    source="LightOps pure PyTorch DSA Indexer MQA ReLU-weighted Top-K reference",
)
def dsa_indexer_topk_ref(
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
    """Golden reference for DSA Indexer MQA ReLU-weighted logits + Top-K physical slot selection."""
    b_sz = q_idx.shape[0]
    page_size = k_cache.shape[1]
    if max_seq_len is None:
        max_seq_len = int(seq_lens.max().item()) if b_sz > 0 else 0
    k_flat = k_cache.reshape(-1, k_cache.shape[-1]).float()
    res = torch.full((b_sz, topk), -1, dtype=torch.int32, device=q_idx.device)

    for b in range(b_sz):
        slen = int(seq_lens[b].item())
        if slen <= 0:
            continue
        t_pos = torch.arange(slen, device=q_idx.device)
        pages = block_table[b, t_pos // page_size].long()
        slots = pages * page_size + (t_pos % page_size)
        k_seq = k_flat[slots]  # [slen, D_idx]
        # [H_idx, D_idx] @ [D_idx, slen] -> [H_idx, slen]
        dots = F.relu(q_idx[b].float() @ k_seq.t())
        scores = (weights[b].float().unsqueeze(-1) * dots).sum(dim=0)  # [slen]
        k_eff = min(topk, slen)
        top_t = torch.topk(scores, k=k_eff, dim=0).indices
        res[b, :k_eff] = slots[top_t].to(torch.int32)

    if out_slots is not None:
        out_slots.copy_(res)
        return out_slots
    return res


@register_kernel(
    op="dsa_sparse_mla_decode",
    backend="reference",
    arches=("any",),
    dtypes=("any",),
    phases=("decode", "verify"),
    priority=1,
    graph_safe=True,
    source="LightOps pure PyTorch DSA Sparse MLA decode golden reference",
)
def dsa_sparse_mla_decode_ref(
    q_absorbed: torch.Tensor,
    kv_cache: torch.Tensor,
    topk_indices: torch.Tensor,
    *,
    sm_scale: float | None = None,
    workspace: object | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Golden reference for absorbed Sparse MLA decode (mla_nope=True, D_latent=512)."""
    b_sz, h, d = q_absorbed.shape
    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(256.0)
    kv_flat = kv_cache.reshape(-1, d).float()
    res = torch.zeros((b_sz, h, d), dtype=q_absorbed.dtype, device=q_absorbed.device)

    for b in range(b_sz):
        idx = topk_indices[b]
        valid = idx >= 0
        if not valid.any():
            continue
        slots = idx[valid].long()
        k_sel = kv_flat[slots]  # [K_valid, D]
        scores = (q_absorbed[b].float() @ k_sel.t()) * sm_scale  # [H, K_valid]
        attn = torch.softmax(scores, dim=-1)
        o_b = attn @ k_sel  # [H, D]
        res[b].copy_(o_b.to(q_absorbed.dtype))

    if out is not None:
        out.copy_(res)
        return out
    return res


@register_kernel(
    op="dsa_sparse_mla_prefill",
    backend="reference",
    arches=("any",),
    dtypes=("any",),
    phases=("prefill",),
    priority=1,
    graph_safe=False,
    source="LightOps pure PyTorch DSA Sparse MLA prefill golden reference",
)
def dsa_sparse_mla_prefill_ref(
    q_absorbed: torch.Tensor,
    kv_cache: torch.Tensor,
    topk_indices: torch.Tensor,
    *,
    sm_scale: float | None = None,
    workspace: object | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Golden reference for Sparse MLA prefill (same math as decode over T query tokens)."""
    return dsa_sparse_mla_decode_ref(
        q_absorbed, kv_cache, topk_indices, sm_scale=sm_scale, out=out
    )
