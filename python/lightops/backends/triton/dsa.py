"""Native Triton 16-Head Shared-KV Tensor Core Split-K FlashMLA for DSA (Blackwell sm_103a).

Key SOTA optimization over per-head scalar decode:
- Processes all H=16 heads together in one CTA -> loads each sparse KV latent [512] ONCE
  for all 16 heads (16x KV memory bandwidth reduction!).
- Uses Blackwell Tensor Core `tl.dot` for both QK^T ([16, 512] @ [512, BKV]) and PV ([16, BKV] @ [BKV, 512]).
- Split-K across sparse `topk=2048` saturates all 148 B300 SMs even at B=1.
- Uses pre-allocated `lightops.Workspace` + native CUDA LSE merge -> 100% CUDA Graph safe.
"""

from __future__ import annotations

import math

import torch

from lightops.dispatch.registry import register_kernel

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:
    _HAS_TRITON = False


if _HAS_TRITON:

    @triton.jit
    def lightops_dsa_sparse_mla_decode_kernel(
        q_ptr,           # [B, H, 512] bf16
        kv_ptr,          # [num_slots, 512] bf16
        topk_ptr,        # [B, topk] int32 (-1 = masked)
        o_part_ptr,      # [B, H, NUM_SPLITS, 512] fp32
        lse_part_ptr,    # [B, H, NUM_SPLITS] fp32
        arrive_ptr,      # [>= B] int32 (self-resetting arrival counter, zero-init)
        out_ptr,         # [B, H, 512] bf16
        B,
        topk,
        sm_scale,
        H: tl.constexpr,
        D: tl.constexpr,
        BKV: tl.constexpr,
        NUM_SPLITS: tl.constexpr,
    ):
        pid_s = tl.program_id(0)  # 0..NUM_SPLITS-1
        pid_b = tl.program_id(1)  # 0..B-1

        offs_h = tl.arange(0, H)
        offs_d = tl.arange(0, D)

        # Load Q[b, 0..15, 0..511] once into registers (shared across all KV blocks in this split!)
        q = tl.load(q_ptr + (pid_b * H + offs_h[:, None]) * D + offs_d[None, :])  # [16, 512] bf16

        per_split = tl.cdiv(topk, NUM_SPLITS)
        start_j = pid_s * per_split
        end_j = tl.minimum(start_j + per_split, topk)

        m_i = tl.full((H,), -1e38, dtype=tl.float32)
        l_i = tl.zeros((H,), dtype=tl.float32)
        acc = tl.zeros((H, D), dtype=tl.float32)

        offs_kv = tl.arange(0, BKV)
        for j0 in range(start_j, end_j, BKV):
            j_idx = j0 + offs_kv
            j_in = j_idx < end_j
            slots = tl.load(topk_ptr + pid_b * topk + j_idx, mask=j_in, other=-1)
            if tl.max(slots, axis=0) >= 0:
                valid = j_in & (slots >= 0)
                safe_slots = tl.where(valid, slots, 0)

                k_tile = tl.load(
                    kv_ptr + safe_slots[:, None].to(tl.int64) * D + offs_d[None, :],
                    mask=valid[:, None],
                    other=0.0,
                )  # [BKV, 512] bf16

                scores = tl.dot(q, tl.trans(k_tile), out_dtype=tl.float32) * sm_scale
                scores = tl.where(valid[None, :], scores, -1e38)

                m_ij = tl.max(scores, axis=1)
                m_new = tl.maximum(m_i, m_ij)
                alpha = tl.where(l_i > 0.0, tl.exp(m_i - m_new), 0.0)
                p = tl.where(valid[None, :], tl.exp(scores - m_new[:, None]), 0.0)

                l_i = l_i * alpha + tl.sum(p, axis=1)
                acc = acc * alpha[:, None]
                acc += tl.dot(p.to(tl.bfloat16), k_tile, out_dtype=tl.float32)
                m_i = m_new

        bh = pid_b * H + offs_h
        if tl.max(l_i, axis=0) > 0.0:
            has_valid = l_i > 0.0
            inv_l = tl.where(has_valid, 1.0 / tl.where(has_valid, l_i, 1.0), 0.0)
            o_norm = acc * inv_l[:, None]
            lse = tl.where(has_valid, m_i + tl.log(tl.where(has_valid, l_i, 1.0)), -1e38)
            tl.store(
                o_part_ptr + (bh[:, None] * NUM_SPLITS + pid_s) * D + offs_d[None, :],
                o_norm,
                cache_modifier=".cg",
            )
            tl.store(
                lse_part_ptr + bh * NUM_SPLITS + pid_s,
                lse,
                cache_modifier=".cg",
            )
        else:
            tl.store(
                lse_part_ptr + bh * NUM_SPLITS + pid_s,
                tl.full((H,), -1e38, dtype=tl.float32),
                cache_modifier=".cg",
            )

        # Single-kernel atomic-arrival reduction: last split CTA reduces all 16 heads simultaneously
        # across valid splits (skipping empty splits where lse <= -1e30) & self-resets!
        # Use cache_modifier=".cg" (L2 coherent, bypass non-coherent L1) for cross-CTA workspace reuse.
        prev = tl.atomic_add(arrive_ptr + pid_b, 1, sem="acq_rel", scope="gpu")
        if prev == NUM_SPLITS - 1:
            tl.store(arrive_ptr + pid_b, 0, cache_modifier=".cg")
            offs_s = tl.arange(0, NUM_SPLITS)
            lse_mat = tl.load(
                lse_part_ptr + bh[:, None] * NUM_SPLITS + offs_s[None, :],
                cache_modifier=".cg",
            )  # [H, NUM_SPLITS]
            max_lse = tl.max(lse_mat, axis=1)  # [H]
            w_mat = tl.where(lse_mat > -1e30, tl.exp(lse_mat - max_lse[:, None]), 0.0)
            sum_w = tl.sum(w_mat, axis=1)
            inv_sum_w = tl.where(sum_w > 0.0, 1.0 / tl.where(sum_w > 0.0, sum_w, 1.0), 0.0)

            out_acc = tl.zeros((H, D), dtype=tl.float32)
            for s_i in range(0, NUM_SPLITS):
                lse_s = tl.load(
                    lse_part_ptr + bh * NUM_SPLITS + s_i,
                    cache_modifier=".cg",
                )  # [H]
                if tl.max(lse_s, axis=0) > -1e30:
                    w_s = tl.where(lse_s > -1e30, tl.exp(lse_s - max_lse), 0.0) * inv_sum_w
                    o_s = tl.load(
                        o_part_ptr + (bh[:, None] * NUM_SPLITS + s_i) * D + offs_d[None, :],
                        cache_modifier=".cg",
                    )
                    out_acc += o_s * w_s[:, None]
            tl.store(out_ptr + bh[:, None] * D + offs_d[None, :], out_acc.to(tl.bfloat16))


_DSA_ARRIVE_CNT_CACHE: dict[torch.device, torch.Tensor] = {}


def _get_dsa_arrive_cnt(device: torch.device, min_size: int) -> torch.Tensor:
    buf = _DSA_ARRIVE_CNT_CACHE.get(device)
    if buf is None or buf.numel() < min_size:
        buf = torch.zeros(max(256, min_size), dtype=torch.int32, device=device)
        _DSA_ARRIVE_CNT_CACHE[device] = buf
    return buf


@register_kernel(
    op="dsa_sparse_mla_decode",
    backend="triton",
    arches=("sm103", "sm100", "sm90"),
    dtypes=("bf16",),
    phases=("decode", "verify"),
    priority=98,
    graph_safe=True,
    source="LightOps native Triton 16-head Shared-KV Tensor Core Split-K FlashMLA",
)
def dsa_sparse_mla_decode_triton(
    q_absorbed: torch.Tensor,
    kv_cache: torch.Tensor,
    topk_indices: torch.Tensor,
    *,
    sm_scale: float | None = None,
    workspace: object | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    if not _HAS_TRITON:
        raise RuntimeError("Triton is not installed")

    b_sz, h, d = q_absorbed.shape
    topk = topk_indices.shape[1]
    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(256.0)
    if out is None:
        out = torch.empty_like(q_absorbed)
    if b_sz == 0:
        return out

    # Adaptive power-of-2 Split-K to saturate B300 SMs across B=1..48 (single-kernel atomic-arrival reduce!)
    if b_sz <= 2:
        num_splits = 8
        bkv = 64
    elif b_sz <= 8:
        num_splits = 8
        bkv = 64
    else:
        num_splits = 4
        bkv = 64

    if workspace is not None and hasattr(workspace, "slice"):
        o_partial = workspace.slice((b_sz, h, num_splits, d), torch.float32)
        lse_partial = workspace.slice((b_sz, h, num_splits), torch.float32)
    else:
        o_partial = torch.empty((b_sz, h, num_splits, d), dtype=torch.float32, device=q_absorbed.device)
        lse_partial = torch.empty((b_sz, h, num_splits), dtype=torch.float32, device=q_absorbed.device)

    arrive_cnt = _get_dsa_arrive_cnt(q_absorbed.device, b_sz)
    kv_flat = kv_cache.reshape(-1, d)
    lightops_dsa_sparse_mla_decode_kernel[(num_splits, b_sz)](
        q_absorbed,
        kv_flat,
        topk_indices,
        o_partial,
        lse_partial,
        arrive_cnt,
        out,
        b_sz,
        topk,
        float(sm_scale),
        H=h,
        D=d,
        BKV=bkv,
        NUM_SPLITS=num_splits,
        num_warps=4,
        num_stages=2,
    )
    return out


if _HAS_TRITON:

    @triton.jit
    def _dsa_sparse_mla_prefill_d4_kernel(
        q_ptr,           # [T, H, 512] bf16
        kv_ptr,          # [num_slots, 512] bf16
        topk_ptr,        # [T, topk] int32 (-1 = masked)
        out_ptr,         # [T, H, 512] bf16
        topk,
        sm_scale_log2,
        H: tl.constexpr,
        BKV: tl.constexpr,
    ):
        """1-stage zero-SplitK 4x128-split Tensor Core Sparse MLA Prefill.

        Splits D=512 into 4x128 contiguous chunks with pre-scaled Q and exp2 online
        softmax to maximize SM occupancy and L2 gather throughput on Blackwell B300.
        """
        pid_t = tl.program_id(0)
        offs_h = tl.arange(0, H)
        offs_d = tl.max_contiguous(tl.multiple_of(tl.arange(0, 128), 128), 128)
        D: tl.constexpr = 512

        q_base = q_ptr + (pid_t * H + offs_h[:, None]) * D
        q0 = (tl.load(q_base + offs_d[None, :]).to(tl.float32) * sm_scale_log2).to(tl.bfloat16)
        q1 = (tl.load(q_base + 128 + offs_d[None, :]).to(tl.float32) * sm_scale_log2).to(tl.bfloat16)
        q2 = (tl.load(q_base + 256 + offs_d[None, :]).to(tl.float32) * sm_scale_log2).to(tl.bfloat16)
        q3 = (tl.load(q_base + 384 + offs_d[None, :]).to(tl.float32) * sm_scale_log2).to(tl.bfloat16)

        m_i = tl.full((H,), -1e38, dtype=tl.float32)
        l_i = tl.zeros((H,), dtype=tl.float32)
        a0 = tl.zeros((H, 128), dtype=tl.float32)
        a1 = tl.zeros((H, 128), dtype=tl.float32)
        a2 = tl.zeros((H, 128), dtype=tl.float32)
        a3 = tl.zeros((H, 128), dtype=tl.float32)

        offs_kv = tl.arange(0, BKV)
        for j0 in range(0, topk, BKV):
            j_idx = j0 + offs_kv
            j_in = j_idx < topk
            slots = tl.load(topk_ptr + pid_t * topk + j_idx, mask=j_in, other=-1)
            valid = j_in & (slots >= 0)
            safe_slots = tl.where(valid, slots, 0)
            base = safe_slots[:, None].to(tl.int64) * D

            k0 = tl.load(kv_ptr + base + offs_d[None, :])
            k1 = tl.load(kv_ptr + base + 128 + offs_d[None, :])
            k2 = tl.load(kv_ptr + base + 256 + offs_d[None, :])
            k3 = tl.load(kv_ptr + base + 384 + offs_d[None, :])

            scores = tl.dot(q0, tl.trans(k0), out_dtype=tl.float32)
            scores = tl.dot(q1, tl.trans(k1), scores)
            scores = tl.dot(q2, tl.trans(k2), scores)
            scores = tl.dot(q3, tl.trans(k3), scores)
            scores = tl.where(valid[None, :], scores, -1e38)

            m_ij = tl.max(scores, axis=1)
            m_new = tl.maximum(m_i, m_ij)
            alpha = tl.where(l_i > 0.0, tl.math.exp2(m_i - m_new), 0.0)
            p = tl.where(valid[None, :], tl.math.exp2(scores - m_new[:, None]), 0.0)
            p_bf16 = p.to(tl.bfloat16)

            l_i = l_i * alpha + tl.sum(p, axis=1)
            a0 = tl.dot(p_bf16, k0, a0 * alpha[:, None])
            a1 = tl.dot(p_bf16, k1, a1 * alpha[:, None])
            a2 = tl.dot(p_bf16, k2, a2 * alpha[:, None])
            a3 = tl.dot(p_bf16, k3, a3 * alpha[:, None])
            m_i = m_new

        has_valid = l_i > 0.0
        inv_l = tl.where(has_valid, 1.0 / tl.where(has_valid, l_i, 1.0), 0.0)
        o_base = out_ptr + (pid_t * H + offs_h[:, None]) * D
        tl.store(o_base + offs_d[None, :], (a0 * inv_l[:, None]).to(tl.bfloat16))
        tl.store(o_base + 128 + offs_d[None, :], (a1 * inv_l[:, None]).to(tl.bfloat16))
        tl.store(o_base + 256 + offs_d[None, :], (a2 * inv_l[:, None]).to(tl.bfloat16))
        tl.store(o_base + 384 + offs_d[None, :], (a3 * inv_l[:, None]).to(tl.bfloat16))


@register_kernel(
    op="dsa_sparse_mla_prefill",
    backend="triton",
    arches=("sm103", "sm100", "sm90"),
    dtypes=("bf16",),
    phases=("prefill",),
    priority=99,
    graph_safe=True,
    source="LightOps native Triton 1-stage 4x128-split Shared-KV Tensor Core Sparse MLA Prefill",
)
def dsa_sparse_mla_prefill_triton(
    q_absorbed: torch.Tensor,
    kv_cache: torch.Tensor,
    topk_indices: torch.Tensor,
    *,
    sm_scale: float | None = None,
    workspace: object | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    if not _HAS_TRITON:
        raise RuntimeError("Triton is not installed")
    t_sz, h, d = q_absorbed.shape
    if d != 512 or t_sz < 64:
        return dsa_sparse_mla_decode_triton(
            q_absorbed, kv_cache, topk_indices, sm_scale=sm_scale, workspace=workspace, out=out
        )
    topk = topk_indices.shape[1]
    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(256.0)
    if out is None:
        out = torch.empty_like(q_absorbed)

    kv_flat = kv_cache.reshape(-1, 512)
    bkv = 128 if t_sz <= 256 else 64
    _dsa_sparse_mla_prefill_d4_kernel[(t_sz,)](
        q_absorbed,
        kv_flat,
        topk_indices,
        out,
        topk,
        float(sm_scale) * 1.4426950408889634,
        H=h,
        BKV=bkv,
        num_warps=4,
        num_stages=2,
    )
    return out


if _HAS_TRITON:

    @triton.jit
    def lightops_dsa_indexer_mqa_logits_kernel(
        q_ptr,           # [B, H, D] bf16
        k_cache_ptr,     # [num_pages, PAGE_SIZE, D] bf16
        w_ptr,           # [B, H] fp32/bf16
        block_table_ptr, # [B, max_pages] int32
        seq_lens_ptr,    # [B] int32
        out_scores_ptr,  # [B, max_seq_len] fp32
        max_pages,
        max_seq_len,
        H: tl.constexpr,
        H_PAD: tl.constexpr,
        D: tl.constexpr,
        PAGE_SIZE: tl.constexpr,
        PAGES_PER_CTA: tl.constexpr,
    ):
        pid_pg = tl.program_id(0)
        pid_b = tl.program_id(1)

        seq_len = tl.load(seq_lens_ptr + pid_b)
        first_tok = pid_pg * PAGES_PER_CTA * PAGE_SIZE
        offs_p = tl.arange(0, PAGE_SIZE)

        # Fast path: entire CTA block is past seq_len -> just pad -inf where < max_seq_len
        if first_tok >= seq_len:
            neg_inf = tl.full([PAGE_SIZE], -float("inf"), dtype=tl.float32)
            for p_off in tl.static_range(PAGES_PER_CTA):
                t_idx = (pid_pg * PAGES_PER_CTA + p_off) * PAGE_SIZE + offs_p
                tl.store(
                    out_scores_ptr + pid_b * max_seq_len + t_idx,
                    neg_inf,
                    mask=t_idx < max_seq_len,
                )
            return

        offs_h = tl.arange(0, H_PAD)
        offs_d = tl.arange(0, D)
        h_mask = offs_h < H

        # Load Q [H_PAD, D] bf16 and weights [H_PAD] fp32 ONCE per CTA
        q_base = q_ptr + pid_b * H * D
        q = tl.load(
            q_base + offs_h[:, None] * D + offs_d[None, :],
            mask=h_mask[:, None],
            other=0.0,
        ).to(tl.bfloat16)
        w = tl.load(w_ptr + pid_b * H + offs_h, mask=h_mask, other=0.0).to(tl.float32)

        bt_base = block_table_ptr + pid_b * max_pages
        out_base = out_scores_ptr + pid_b * max_seq_len
        neg_inf = tl.full([PAGE_SIZE], -float("inf"), dtype=tl.float32)

        for p_off in tl.static_range(PAGES_PER_CTA):
            page_idx = pid_pg * PAGES_PER_CTA + p_off
            tok_start = page_idx * PAGE_SIZE
            t_idx = tok_start + offs_p
            if tok_start < seq_len and page_idx < max_pages:
                phys_page = tl.load(bt_base + page_idx).to(tl.int64)
                k_base = k_cache_ptr + phys_page * PAGE_SIZE * D
                # Contiguous [PAGE_SIZE, D] load -> zero gather!
                k = tl.load(k_base + offs_p[:, None] * D + offs_d[None, :]).to(tl.bfloat16)
                # Blackwell BF16 Tensor Core MMA: [H_PAD, D] @ [D, PAGE_SIZE] -> [H_PAD, PAGE_SIZE] fp32
                dots = tl.dot(q, tl.trans(k), out_dtype=tl.float32)
                # ReLU + head-weighted sum across H
                s = tl.sum(tl.maximum(dots, 0.0) * w[:, None], axis=0)
                s = tl.where(t_idx < seq_len, s, -float("inf"))
                tl.store(out_base + t_idx, s, mask=t_idx < max_seq_len)
            elif tok_start < max_seq_len:
                tl.store(out_base + t_idx, neg_inf, mask=t_idx < max_seq_len)

    @triton.jit
    def _dsa_indexer_mqa_logits_bq4_kernel(
        q_ptr,           # [B, H, D] bf16
        k_cache_ptr,     # [num_pages, PAGE_SIZE, D] bf16
        w_ptr,           # [B, H] fp32/bf16
        block_table_ptr, # [B, max_pages] int32
        seq_lens_ptr,    # [B] int32
        out_scores_ptr,  # [B, max_seq_len] fp32
        B,
        topk,
        max_pages,
        max_seq_len,
        H: tl.constexpr,
        D: tl.constexpr,
        PAGE_SIZE: tl.constexpr,
        PAGES_PER_CTA: tl.constexpr,
    ):
        """Prefill 4-token shared-K Blackwell Tensor Core MQA logits kernel.

        - Shares each K page load across 4 Q tokens (4x lower K bandwidth) with zero 3D reshape.
        - Skips rows with seq_len <= topk (radix_topk selects all tokens directly without reading scores).
        - Skips causal upper triangle (first_tok >= max_sl) since radix_topk only reads [0, seq_len).
        """
        pid_bg = tl.program_id(0)
        pid_pg = tl.program_id(1)
        b0 = pid_bg * 4
        b1 = b0 + 1
        b2 = b0 + 2
        b3 = b0 + 3

        sl0 = tl.load(seq_lens_ptr + b0) if b0 < B else 0
        sl1 = tl.load(seq_lens_ptr + b1) if b1 < B else 0
        sl2 = tl.load(seq_lens_ptr + b2) if b2 < B else 0
        sl3 = tl.load(seq_lens_ptr + b3) if b3 < B else 0
        max_sl = tl.maximum(tl.maximum(sl0, sl1), tl.maximum(sl2, sl3))

        if max_sl <= topk:
            return
        p_start = pid_pg * PAGES_PER_CTA
        if p_start * PAGE_SIZE >= max_sl:
            return
        p_end = tl.minimum(tl.minimum(p_start + PAGES_PER_CTA, max_pages), tl.cdiv(max_sl, PAGE_SIZE))

        b1s = tl.minimum(b1, B - 1)
        b2s = tl.minimum(b2, B - 1)
        b3s = tl.minimum(b3, B - 1)

        bt0 = tl.load(block_table_ptr + b0 * max_pages)
        same_bt = (
            (tl.load(block_table_ptr + b1s * max_pages) == bt0)
            & (tl.load(block_table_ptr + b2s * max_pages) == bt0)
            & (tl.load(block_table_ptr + b3s * max_pages) == bt0)
        )

        offs_h = tl.arange(0, H)
        offs_d = tl.arange(0, D)
        offs_p = tl.arange(0, PAGE_SIZE)

        if same_bt:
            q0 = tl.load(q_ptr + (b0 * H + offs_h[:, None]) * D + offs_d[None, :]).to(tl.bfloat16)
            w0 = tl.load(w_ptr + b0 * H + offs_h).to(tl.float32)
            q1 = tl.load(q_ptr + (b1s * H + offs_h[:, None]) * D + offs_d[None, :]).to(tl.bfloat16)
            w1 = tl.load(w_ptr + b1s * H + offs_h).to(tl.float32)
            q2 = tl.load(q_ptr + (b2s * H + offs_h[:, None]) * D + offs_d[None, :]).to(tl.bfloat16)
            w2 = tl.load(w_ptr + b2s * H + offs_h).to(tl.float32)
            q3 = tl.load(q_ptr + (b3s * H + offs_h[:, None]) * D + offs_d[None, :]).to(tl.bfloat16)
            w3 = tl.load(w_ptr + b3s * H + offs_h).to(tl.float32)

            bt_base = block_table_ptr + b0 * max_pages
            o0 = out_scores_ptr + b0.to(tl.int64) * max_seq_len
            o1 = out_scores_ptr + b1.to(tl.int64) * max_seq_len
            o2 = out_scores_ptr + b2.to(tl.int64) * max_seq_len
            o3 = out_scores_ptr + b3.to(tl.int64) * max_seq_len
            do0 = sl0 > topk
            do1 = (b1 < B) & (sl1 > topk)
            do2 = (b2 < B) & (sl2 > topk)
            do3 = (b3 < B) & (sl3 > topk)

            for page_idx in range(p_start, p_end):
                phys_page = tl.load(bt_base + page_idx).to(tl.int64)
                k_t = tl.trans(
                    tl.load(
                        k_cache_ptr + phys_page * (PAGE_SIZE * D) + offs_p[:, None] * D + offs_d[None, :]
                    ).to(tl.bfloat16)
                )
                t_idx = page_idx * PAGE_SIZE + offs_p

                s0 = tl.sum(tl.maximum(tl.dot(q0, k_t, out_dtype=tl.float32), 0.0) * w0[:, None], axis=0)
                s1 = tl.sum(tl.maximum(tl.dot(q1, k_t, out_dtype=tl.float32), 0.0) * w1[:, None], axis=0)
                s2 = tl.sum(tl.maximum(tl.dot(q2, k_t, out_dtype=tl.float32), 0.0) * w2[:, None], axis=0)
                s3 = tl.sum(tl.maximum(tl.dot(q3, k_t, out_dtype=tl.float32), 0.0) * w3[:, None], axis=0)

                tl.store(o0 + t_idx, s0, mask=do0 & (t_idx < sl0))
                tl.store(o1 + t_idx, s1, mask=do1 & (t_idx < sl1))
                tl.store(o2 + t_idx, s2, mask=do2 & (t_idx < sl2))
                tl.store(o3 + t_idx, s3, mask=do3 & (t_idx < sl3))
        else:
            for bi in range(4):
                b = b0 + bi
                if b < B:
                    sl = tl.load(seq_lens_ptr + b)
                    if sl > topk and p_start * PAGE_SIZE < sl:
                        q_b = tl.load(q_ptr + (b * H + offs_h[:, None]) * D + offs_d[None, :]).to(tl.bfloat16)
                        w_b = tl.load(w_ptr + b * H + offs_h).to(tl.float32)
                        bt_b = block_table_ptr + b * max_pages
                        out_b = out_scores_ptr + b.to(tl.int64) * max_seq_len
                        p_end_b = tl.minimum(p_end, tl.cdiv(sl, PAGE_SIZE))
                        for page_idx in range(p_start, p_end_b):
                            phys_page = tl.load(bt_b + page_idx).to(tl.int64)
                            k_t = tl.trans(
                                tl.load(
                                    k_cache_ptr + phys_page * (PAGE_SIZE * D) + offs_p[:, None] * D + offs_d[None, :]
                                ).to(tl.bfloat16)
                            )
                            t_idx = page_idx * PAGE_SIZE + offs_p
                            s_b = tl.sum(tl.maximum(tl.dot(q_b, k_t, out_dtype=tl.float32), 0.0) * w_b[:, None], axis=0)
                            tl.store(out_b + t_idx, s_b, mask=t_idx < sl)


@register_kernel(
    op="dsa_indexer_topk",
    backend="triton",
    arches=("sm103", "sm100", "sm90"),
    dtypes=("bf16",),
    phases=("prefill", "decode", "verify"),
    priority=98,
    graph_safe=True,
    source="LightOps native Triton Tensor Core Indexer MQA Logits + CUDA float4 Radix-TopK",
)
def dsa_indexer_topk_triton(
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

    b_sz, h_idx, d_idx = q_idx.shape
    page_size = k_cache.shape[1]
    max_pages = block_table.shape[1]
    if max_seq_len is None:
        max_seq_len = max_pages * page_size
    max_seq_len = max(max_seq_len, topk)

    if workspace is not None and hasattr(workspace, "slice"):
        scores = workspace.slice((b_sz, max_seq_len), torch.float32)
    else:
        scores = torch.empty((b_sz, max_seq_len), dtype=torch.float32, device=q_idx.device)

    is_pow2_d = (d_idx & (d_idx - 1)) == 0 and d_idx >= 16
    is_pow2_p = (page_size & (page_size - 1)) == 0 and page_size >= 16

    if _HAS_TRITON and is_pow2_d and is_pow2_p and q_idx.dtype == torch.bfloat16 and k_cache.dtype == torch.bfloat16:
        h_pad = max(16, triton.next_power_of_2(h_idx))
        if b_sz >= 64 and max_seq_len > topk and h_idx == h_pad:
            pages_per_cta = 32 if max_pages >= 64 else 8
            grid_pg = triton.cdiv(max_pages, pages_per_cta)
            _dsa_indexer_mqa_logits_bq4_kernel[(triton.cdiv(b_sz, 4), grid_pg)](
                q_idx,
                k_cache,
                weights,
                block_table,
                seq_lens,
                scores,
                b_sz,
                topk,
                max_pages,
                max_seq_len,
                H=h_idx,
                D=d_idx,
                PAGE_SIZE=page_size,
                PAGES_PER_CTA=pages_per_cta,
                num_warps=4,
                num_stages=3,
            )
        else:
            pages_per_cta = 4 if (b_sz * max_pages >= 256) else 1
            grid_pg = triton.cdiv(max_pages, pages_per_cta)
            lightops_dsa_indexer_mqa_logits_kernel[(grid_pg, b_sz)](
                q_idx,
                k_cache,
                weights,
                block_table,
                seq_lens,
                scores,
                max_pages,
                max_seq_len,
                H=h_idx,
                H_PAD=h_pad,
                D=d_idx,
                PAGE_SIZE=page_size,
                PAGES_PER_CTA=pages_per_cta,
                num_warps=4,
                num_stages=2,
            )
    else:
        torch.ops._lightops_C.dsa_indexer_mqa_logits(
            q_idx, k_cache, weights, block_table, seq_lens, scores
        )

    if out_slots is None:
        out_slots = torch.empty((b_sz, topk), dtype=torch.int32, device=q_idx.device)

    if max_seq_len <= topk:
        t_pos = torch.arange(topk, dtype=torch.int32, device=q_idx.device).unsqueeze(0)
        valid = t_pos < seq_lens.to(torch.int32).unsqueeze(1)
        page_idx = (t_pos // page_size).clamp(max=block_table.shape[1] - 1).long()
        pages = torch.gather(block_table, 1, page_idx.expand(b_sz, -1))
        slots = pages * page_size + (t_pos % page_size)
        out_slots.copy_(torch.where(valid, slots.to(torch.int32), -1))
    else:
        torch.ops._lightops_C.dsa_radix_topk_to_slots(
            scores, block_table, seq_lens, out_slots, page_size
        )
    return out_slots


if _HAS_TRITON:

    @triton.jit
    def _indexer_rope_write_kv_kernel(
        q_ptr,
        k_ptr,
        cos_ptr,
        sin_ptr,
        pos_ptr,
        k_cache_ptr,
        slot_ptr,
        out_q_ptr,
        kv_lat_ptr,
        kv_cache_ptr,
        H_idx,
        D_idx: tl.constexpr,
        D_idx_pad: tl.constexpr,
        ROPE_HALF: tl.constexpr,
        ROPE_HALF_PAD: tl.constexpr,
        D_LAT: tl.constexpr,
        INTERLEAVED: tl.constexpr,
        HAS_LATENT: tl.constexpr,
        BLOCK_LAT: tl.constexpr,
    ):
        t = tl.program_id(0)
        pos = tl.maximum(0, tl.load(pos_ptr + t))
        slot = tl.load(slot_ptr + t)

        offs_r = tl.arange(0, ROPE_HALF_PAD)
        mask_r = offs_r < ROPE_HALF
        c = tl.load(cos_ptr + pos * ROPE_HALF + offs_r, mask=mask_r, other=1.0).to(tl.float32)
        s = tl.load(sin_ptr + pos * ROPE_HALF + offs_r, mask=mask_r, other=0.0).to(tl.float32)
        rope_dim = ROPE_HALF * 2

        if INTERLEAVED:
            idx0 = offs_r * 2
            idx1 = offs_r * 2 + 1
        else:
            idx0 = offs_r
            idx1 = offs_r + ROPE_HALF

        # Rotate Q heads
        for h in range(H_idx):
            base_qh = (t * H_idx + h) * D_idx
            x0 = tl.load(q_ptr + base_qh + idx0, mask=mask_r, other=0.0).to(tl.float32)
            x1 = tl.load(q_ptr + base_qh + idx1, mask=mask_r, other=0.0).to(tl.float32)
            tl.store(
                out_q_ptr + base_qh + idx0,
                (x0 * c - x1 * s).to(out_q_ptr.dtype.element_ty),
                mask=mask_r,
            )
            tl.store(
                out_q_ptr + base_qh + idx1,
                (x1 * c + x0 * s).to(out_q_ptr.dtype.element_ty),
                mask=mask_r,
            )
            if rope_dim < D_idx:
                offs_tail = rope_dim + tl.arange(0, D_idx_pad)
                mask_tail = offs_tail < D_idx
                xt = tl.load(q_ptr + base_qh + offs_tail, mask=mask_tail, other=0.0)
                tl.store(out_q_ptr + base_qh + offs_tail, xt, mask=mask_tail)

        # Rotate K & write to paged k_idx_cache
        if slot >= 0:
            base_k = t * D_idx
            base_kc = slot * D_idx
            kx0 = tl.load(k_ptr + base_k + idx0, mask=mask_r, other=0.0).to(tl.float32)
            kx1 = tl.load(k_ptr + base_k + idx1, mask=mask_r, other=0.0).to(tl.float32)
            tl.store(
                k_cache_ptr + base_kc + idx0,
                (kx0 * c - kx1 * s).to(k_cache_ptr.dtype.element_ty),
                mask=mask_r,
            )
            tl.store(
                k_cache_ptr + base_kc + idx1,
                (kx1 * c + kx0 * s).to(k_cache_ptr.dtype.element_ty),
                mask=mask_r,
            )
            if rope_dim < D_idx:
                offs_tail = rope_dim + tl.arange(0, D_idx_pad)
                mask_tail = offs_tail < D_idx
                kt = tl.load(k_ptr + base_k + offs_tail, mask=mask_tail, other=0.0)
                tl.store(
                    k_cache_ptr + base_kc + offs_tail,
                    kt.to(k_cache_ptr.dtype.element_ty),
                    mask=mask_tail,
                )

            if HAS_LATENT:
                for start in range(0, D_LAT, BLOCK_LAT):
                    ol = start + tl.arange(0, BLOCK_LAT)
                    ml = ol < D_LAT
                    lv = tl.load(kv_lat_ptr + t * D_LAT + ol, mask=ml, other=0.0)
                    tl.store(
                        kv_cache_ptr + slot * D_LAT + ol,
                        lv.to(kv_cache_ptr.dtype.element_ty),
                        mask=ml,
                    )


@register_kernel(
    op="indexer_rope_write_paged_kv",
    backend="triton",
    arches=("sm103", "sm100", "sm90"),
    dtypes=("bf16", "fp8_e4m3"),
    phases=("prefill", "decode", "verify"),
    priority=85,
    graph_safe=True,
    source="LightOps native Triton Indexer RoPE + paged KV write kernel",
)
def indexer_rope_write_paged_kv_triton(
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
    if not _HAS_TRITON:
        raise RuntimeError("Triton is not installed")
    t_len, h_idx, d_idx = q_idx.shape
    rope_half = cos.shape[-1]
    res_q = out_q if (out_q is not None and out_q.is_contiguous()) else torch.empty_like(q_idx)
    if t_len == 0:
        return res_q

    k_flat = k_idx_cache.reshape(-1, d_idx)
    has_lat = kv_latent is not None and kv_cache is not None
    d_lat = kv_latent.shape[-1] if has_lat else 0
    kv_flat = kv_cache.reshape(-1, d_lat) if has_lat else k_flat

    _indexer_rope_write_kv_kernel[(t_len,)](
        q_idx.contiguous(),
        k_idx.contiguous(),
        cos.contiguous(),
        sin.contiguous(),
        positions.contiguous(),
        k_flat,
        slot_mapping.contiguous(),
        res_q,
        kv_latent.contiguous() if has_lat else k_flat,
        kv_flat,
        h_idx,
        D_idx=d_idx,
        D_idx_pad=triton.next_power_of_2(d_idx),
        ROPE_HALF=rope_half,
        ROPE_HALF_PAD=max(16, triton.next_power_of_2(rope_half)),
        D_LAT=d_lat,
        INTERLEAVED=interleaved,
        HAS_LATENT=has_lat,
        BLOCK_LAT=512 if d_lat >= 512 else max(128, triton.next_power_of_2(max(1, d_lat))),
        num_warps=4,
    )
    if out_q is not None and out_q.data_ptr() != res_q.data_ptr():
        out_q.copy_(res_q)
        return out_q
    return res_q
