from __future__ import annotations

import torch
import torch.nn.functional as F

from lightops.dispatch.registry import register_kernel


@register_kernel(
    op="embedding",
    backend="reference",
    arches=("any",),
    dtypes=("any",),
    phases=("prefill", "decode", "verify"),
    priority=10,
    graph_safe=True,
    source="LightOps standard PyTorch embedding ISA op",
)
def embedding_ref(input_ids: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return F.embedding(input_ids, weight)


@register_kernel(
    op="bf16_gemm",
    backend="reference",
    arches=("any",),
    dtypes=("any",),
    phases=("prefill", "decode", "verify"),
    priority=10,
    graph_safe=True,
    source="LightOps cuBLASLt / PyTorch linear ISA op",
)
def bf16_gemm_ref(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    y = F.linear(x, weight, bias)
    if out is not None:
        out.copy_(y)
        return out
    return y


@register_kernel(
    op="bf16_head_gemm_nt",
    backend="reference",
    arches=("any",),
    dtypes=("bf16", "fp16", "fp32"),
    phases=("prefill", "decode", "verify"),
    priority=10,
    source="Per-head projection with FP32 accumulation",
)
def bf16_head_gemm_nt_ref(
    x: torch.Tensor, w: torch.Tensor, out: torch.Tensor | None = None
) -> torch.Tensor:
    heads = torch.einsum("thk,hnk->thn", x.float(), w.float())
    if out is not None:
        return out.copy_(heads)
    return heads.to(x.dtype).contiguous()


@register_kernel(
    op="residual_add",
    backend="reference",
    arches=("any",),
    dtypes=("any",),
    phases=("prefill", "decode", "verify"),
    priority=10,
    graph_safe=True,
    source="LightOps pure PyTorch residual add reference",
)
def residual_add_ref(
    x: torch.Tensor,
    y: torch.Tensor,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    res = (x.float() + y.float()).to(x.dtype)
    if out is not None:
        out.copy_(res)
        return out
    return res


@register_kernel(
    op="gqa_attention",
    backend="reference",
    arches=("any",),
    dtypes=("any",),
    phases=("prefill", "decode", "verify"),
    priority=1,
    graph_safe=False,
    source="LightOps pure PyTorch RoPE + Paged KV + Causal GQA reference",
)
def gqa_attention_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    positions: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    *,
    sm_scale: float | None = None,
    interleaved_rope: bool = False,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    import math
    from lightops.backends.reference.dsa import _apply_rope_ref

    t_len, num_q_heads, head_dim = q.shape
    num_kv_heads = k.shape[1]
    assert num_q_heads % num_kv_heads == 0
    g_ratio = num_q_heads // num_kv_heads
    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(float(head_dim))

    pos = positions.clamp(min=0).long()
    cos_t = cos[pos]
    sin_t = sin[pos]
    q_rot = _apply_rope_ref(q, cos_t, sin_t, interleaved_rope)
    k_rot = _apply_rope_ref(k, cos_t, sin_t, interleaved_rope)

    # Write K/V into paged caches [num_pages, page_size, H_kv, D]
    page_size = k_cache.shape[1]
    k_flat = k_cache.reshape(-1, num_kv_heads, head_dim)
    v_flat = v_cache.reshape(-1, num_kv_heads, head_dim)
    slots = slot_mapping.long()
    valid = slots >= 0
    if valid.any():
        k_flat[slots[valid]] = k_rot[valid].to(k_cache.dtype)
        v_flat[slots[valid]] = v[valid].to(v_cache.dtype)

    res = torch.zeros_like(q)
    for ti in range(t_len):
        if block_table.shape[0] == 1:
            bt = block_table[0]
            slen = int(positions[ti].item()) + 1
        else:
            bt = block_table[ti]
            slen = int(seq_lens[ti].item())
        if slen <= 0:
            continue
        t_pos = torch.arange(slen, device=q.device)
        pages = bt[t_pos // page_size].long()
        kv_slots = pages * page_size + (t_pos % page_size)
        k_seq = k_flat[kv_slots].float()  # [slen, H_kv, D]
        v_seq = v_flat[kv_slots].float()  # [slen, H_kv, D]
        if g_ratio > 1:
            k_seq = k_seq.repeat_interleave(g_ratio, dim=1)
            v_seq = v_seq.repeat_interleave(g_ratio, dim=1)
        # q_rot[ti]: [H_q, D], k_seq: [slen, H_q, D]
        scores = torch.einsum("hd,shd->hs", q_rot[ti].float(), k_seq) * sm_scale
        attn = torch.softmax(scores, dim=-1)
        o_ti = torch.einsum("hs,shd->hd", attn, v_seq)
        res[ti].copy_(o_ti.to(q.dtype))

    if out is not None:
        out.copy_(res)
        return out
    return res
