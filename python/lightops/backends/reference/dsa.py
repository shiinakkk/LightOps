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


def _apply_rope_ref(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, interleaved: bool
) -> torch.Tensor:
    """Apply rotary embedding to [..., D] using cos/sin [..., rope_half]."""
    rope_half = cos.shape[-1]
    rope_dim = rope_half * 2
    x_f = x.float()
    x_rot = x_f[..., :rope_dim]
    cos_e = cos.float().unsqueeze(-2) if x.ndim == 3 else cos.float()
    sin_e = sin.float().unsqueeze(-2) if x.ndim == 3 else sin.float()
    if interleaved:
        x_even = x_rot[..., 0::2]
        x_odd = x_rot[..., 1::2]
        y_even = x_even * cos_e - x_odd * sin_e
        y_odd = x_odd * cos_e + x_even * sin_e
        y_rot = torch.stack([y_even, y_odd], dim=-1).flatten(-2)
    else:
        x1 = x_rot[..., :rope_half]
        x2 = x_rot[..., rope_half:]
        y_rot = torch.cat([x1 * cos_e - x2 * sin_e, x2 * cos_e + x1 * sin_e], dim=-1)
    if rope_dim < x.shape[-1]:
        return torch.cat([y_rot, x_f[..., rope_dim:]], dim=-1).to(x.dtype)
    return y_rot.to(x.dtype)


@register_kernel(
    op="indexer_rope_write_paged_kv",
    backend="reference",
    arches=("any",),
    dtypes=("any",),
    phases=("prefill", "decode", "verify"),
    priority=1,
    graph_safe=False,
    source="LightOps pure PyTorch Indexer RoPE + paged KV write reference",
)
def indexer_rope_write_paged_kv_ref(
    q_idx: torch.Tensor,
    k_idx: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    positions: torch.Tensor,
    k_idx_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    *,
    kv_latent: torch.Tensor | None = None,
    kv_cache: torch.Tensor | None = None,
    interleaved: bool = True,
    out_q: torch.Tensor | None = None,
) -> torch.Tensor:
    """Golden reference for fused Indexer RoPE + paged k_idx/MLA KV cache write."""
    pos = positions.clamp(min=0).long()
    cos_t = cos[pos]
    sin_t = sin[pos]

    q_rot = _apply_rope_ref(q_idx, cos_t, sin_t, interleaved)
    k_rot = _apply_rope_ref(k_idx, cos_t, sin_t, interleaved)

    slots = slot_mapping.long()
    valid = slots >= 0
    if valid.any():
        k_flat = k_idx_cache.reshape(-1, k_idx_cache.shape[-1])
        k_flat[slots[valid]] = k_rot[valid].to(k_idx_cache.dtype)
        if kv_latent is not None and kv_cache is not None:
            kv_flat = kv_cache.reshape(-1, kv_cache.shape[-1])
            kv_flat[slots[valid]] = kv_latent[valid].to(kv_cache.dtype)

    if out_q is not None:
        out_q.copy_(q_rot)
        return out_q
    return q_rot
