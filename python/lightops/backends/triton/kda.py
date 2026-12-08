from __future__ import annotations

import math

import torch

from lightops.dispatch.registry import register_kernel

try:
    import triton
    import triton.language as tl

    from lightops.primitives.triton.delta_rule import (
        invert_unit_lower_tri_16,
        kda_gate_log_decay,
        l2_normalize_rows,
    )

    _HAS_TRITON = True
except ImportError:
    _HAS_TRITON = False


if _HAS_TRITON:

    @triton.jit
    def _kda_chunk_prep_and_wy_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        a_ptr,
        b_ptr,
        A_log_ptr,
        dt_bias_ptr,
        q_norm_ptr,
        k_norm_ptr,
        g_cum_ptr,
        w_ptr,
        u_ptr,
        T,
        H,
        scale,
        safe_gate_lower_bound,
        beta_scale,
        SAFE_GATE: tl.constexpr,
        USE_QK_L2NORM: tl.constexpr,
        BT: tl.constexpr,
        D: tl.constexpr,
    ):
        """Stage 1: Per-chunk QK L2-norm + safe_gate cumsum + WY solve (I + A)^{-1} [beta*exp(g)*K, beta*V]."""
        pid_c = tl.program_id(0)
        pid_h = tl.program_id(1)

        offs_t = pid_c * BT + tl.arange(0, BT)
        offs_d = tl.arange(0, D)
        mask_t = offs_t < T

        base_th = offs_t[:, None] * (H * D) + pid_h * D + offs_d[None, :]
        q = tl.load(q_ptr + base_th, mask=mask_t[:, None], other=0.0).to(tl.float32)
        k = tl.load(k_ptr + base_th, mask=mask_t[:, None], other=0.0).to(tl.float32)
        v = tl.load(v_ptr + base_th, mask=mask_t[:, None], other=0.0).to(tl.float32)
        a = tl.load(a_ptr + base_th, mask=mask_t[:, None], other=0.0).to(tl.float32)
        b_val = tl.load(b_ptr + offs_t * H + pid_h, mask=mask_t, other=0.0).to(tl.float32)

        dt_b = tl.load(dt_bias_ptr + pid_h * D + offs_d).to(tl.float32)
        exp_A = tl.exp(tl.load(A_log_ptr + pid_h).to(tl.float32))

        if USE_QK_L2NORM:
            q = l2_normalize_rows(q)
            k = l2_normalize_rows(k)
        q = q * scale

        g = kda_gate_log_decay(a, dt_b, exp_A, safe_gate_lower_bound, SAFE_GATE)
        g = tl.where(mask_t[:, None], g, 0.0)
        g_cum = tl.cumsum(g, axis=0)  # [BT, D]

        beta = beta_scale * tl.sigmoid(b_val)  # [BT]
        beta = tl.where(mask_t, beta, 0.0)

        tl.store(q_norm_ptr + base_th, q, mask=mask_t[:, None])
        tl.store(k_norm_ptr + base_th, k, mask=mask_t[:, None])
        tl.store(g_cum_ptr + base_th, g_cum, mask=mask_t[:, None])

        # Solve (I + A) W = beta * exp(g_cum) * K and (I + A) U = beta * V in exact FP32.
        rhs_w = (k * tl.exp(g_cum)) * beta[:, None]  # [BT, D]
        rhs_u = v * beta[:, None]                    # [BT, D]

        # Shift by chunk midpoint so exp(+-delta) stays strictly within FP32 normal range.
        # Use IEEE FP32 tl.dot to prevent TF32 rounding from destabilizing Householder products
        # over hundreds of chunks (e.g. 2K-16K+ long-context prefill).
        idx = tl.arange(0, BT)
        g_mid = tl.sum(g_cum, axis=0) / BT  # [D]
        g_shift = g_mid[None, :]
        k_pos = k * tl.exp(tl.maximum(tl.minimum(g_cum - g_shift, 40.0), -40.0))
        k_neg = k * tl.exp(tl.maximum(tl.minimum(g_shift - g_cum, 40.0), -40.0))
        A = tl.dot(k_pos, tl.trans(k_neg), out_dtype=tl.float32, input_precision="ieee") * beta[:, None]
        A = tl.where(idx[:, None] > idx[None, :], A, 0.0)

        # Exact (I + A)^{-1} for strictly lower-triangular BT=16 via forward substitution
        inv = invert_unit_lower_tri_16(A, idx)

        W = tl.dot(inv, rhs_w, out_dtype=tl.float32, input_precision="ieee")
        U = tl.dot(inv, rhs_u, out_dtype=tl.float32, input_precision="ieee")

        tl.store(w_ptr + base_th, W, mask=mask_t[:, None])
        tl.store(u_ptr + base_th, U, mask=mask_t[:, None])

    @triton.jit
    def _kda_chunk_state_and_out_kernel(
        q_norm_ptr,
        k_norm_ptr,
        g_cum_ptr,
        w_ptr,
        u_ptr,
        ssm_state_ptr,
        out_ptr,
        T,
        H,
        slot,
        BT: tl.constexpr,
        D: tl.constexpr,
        BV: tl.constexpr,
    ):
        """Stage 2: Inter-chunk state recurrence + intra/inter output tiled along BV=64."""
        pid_h = tl.program_id(0)
        pid_v = tl.program_id(1)
        offs_k = tl.arange(0, D)
        offs_v = pid_v * BV + tl.arange(0, BV)
        idx = tl.arange(0, BT)

        # Load initial state h [K=128, BV=64] (stored as [slot, H, V, K] -> transpose to [K, BV])
        state_base = ssm_state_ptr + (slot * H + pid_h) * (D * D)
        h = tl.load(state_base + offs_v[None, :] * D + offs_k[:, None]).to(tl.float32)  # [K, BV]

        num_chunks = tl.cdiv(T, BT)
        for c in range(0, num_chunks):
            offs_t = c * BT + idx
            mask_t = offs_t < T
            base_k = offs_t[:, None] * (H * D) + pid_h * D + offs_k[None, :]
            base_v = offs_t[:, None] * (H * D) + pid_h * D + offs_v[None, :]

            q = tl.load(q_norm_ptr + base_k, mask=mask_t[:, None], other=0.0).to(tl.float32)
            k = tl.load(k_norm_ptr + base_k, mask=mask_t[:, None], other=0.0).to(tl.float32)
            g_cum = tl.load(g_cum_ptr + base_k, mask=mask_t[:, None], other=0.0).to(tl.float32)
            w = tl.load(w_ptr + base_k, mask=mask_t[:, None], other=0.0).to(tl.float32)
            u = tl.load(u_ptr + base_v, mask=mask_t[:, None], other=0.0).to(tl.float32)

            # v_new = U - W @ h  ([BT, BV])
            v_new = u - tl.dot(w, h, out_dtype=tl.float32)

            # Inter-chunk output: (q * exp(g_cum)) @ h  ([BT, BV])
            q_g = q * tl.exp(g_cum)
            o_inter = tl.dot(q_g, h, out_dtype=tl.float32)

            # Intra-chunk output: causal_mask(q_g @ k_inv_g^T) @ v_new (zero overflow for BT=16)
            g_mid = tl.sum(g_cum, axis=0) / BT
            q_pos = q * tl.exp(tl.maximum(tl.minimum(g_cum - g_mid[None, :], 40.0), -40.0))
            k_neg = k * tl.exp(tl.maximum(tl.minimum(g_mid[None, :] - g_cum, 40.0), -40.0))
            attn = tl.dot(q_pos, tl.trans(k_neg), out_dtype=tl.float32)
            attn = tl.where(idx[:, None] >= idx[None, :], attn, 0.0)
            o_intra = tl.dot(attn, v_new, out_dtype=tl.float32)

            o = o_inter + o_intra
            tl.store(out_ptr + base_v, o.to(tl.bfloat16), mask=mask_t[:, None])

            # Update state h [K, BV] for next chunk
            last_t = tl.minimum((c + 1) * BT, T) - 1
            g_last = tl.load(g_cum_ptr + last_t * (H * D) + pid_h * D + offs_k).to(tl.float32)
            h = h * tl.exp(g_last)[:, None]
            k_dec = k * tl.exp(tl.where(mask_t[:, None], g_last[None, :] - g_cum, -80.0))
            h = h + tl.dot(tl.trans(k_dec), v_new, out_dtype=tl.float32)

        # Store final state back as [BV, K]
        tl.store(state_base + offs_v[None, :] * D + offs_k[:, None], h.to(ssm_state_ptr.dtype.element_ty))

    @triton.jit
    def _kda_chunk_state_only_kernel(
        k_norm_ptr,
        g_cum_ptr,
        w_ptr,
        u_ptr,
        ssm_state_ptr,
        h_snap_ptr,      # [num_chunks, H, D, D] bf16 (K-major: [K, V])
        v_new_ptr,       # [T, H, D] fp32
        T,
        H,
        slot,
        BT: tl.constexpr,
        D: tl.constexpr,
        BV: tl.constexpr,
    ):
        """Stage 2 (FLA 3-stage split): Minimal sequential state recurrence (only 2 tl.dots/chunk)."""
        pid_h = tl.program_id(0)
        pid_v = tl.program_id(1)
        offs_k = tl.arange(0, D)
        offs_v = pid_v * BV + tl.arange(0, BV)
        idx = tl.arange(0, BT)

        state_base = ssm_state_ptr + (slot * H + pid_h) * (D * D)
        h = tl.load(state_base + offs_v[None, :] * D + offs_k[:, None]).to(tl.float32)  # [K, BV]

        num_chunks = tl.cdiv(T, BT)
        for c in range(0, num_chunks):
            # Snapshot pre-chunk state h [K, BV] in BF16 for parallel Stage 3
            snap_base = h_snap_ptr + (c * H + pid_h) * (D * D)
            tl.store(snap_base + offs_k[:, None] * D + offs_v[None, :], h.to(tl.bfloat16))

            offs_t = c * BT + idx
            mask_t = offs_t < T
            base_k = offs_t[:, None] * (H * D) + pid_h * D + offs_k[None, :]
            base_v = offs_t[:, None] * (H * D) + pid_h * D + offs_v[None, :]

            k = tl.load(k_norm_ptr + base_k, mask=mask_t[:, None], other=0.0).to(tl.float32)
            g_cum = tl.load(g_cum_ptr + base_k, mask=mask_t[:, None], other=0.0).to(tl.float32)
            w = tl.load(w_ptr + base_k, mask=mask_t[:, None], other=0.0).to(tl.float32)
            u = tl.load(u_ptr + base_v, mask=mask_t[:, None], other=0.0).to(tl.float32)

            v_new = u - tl.dot(w, h, out_dtype=tl.float32)
            tl.store(v_new_ptr + base_v, v_new, mask=mask_t[:, None])

            last_t = tl.minimum((c + 1) * BT, T) - 1
            g_last = tl.load(g_cum_ptr + last_t * (H * D) + pid_h * D + offs_k).to(tl.float32)
            h = h * tl.exp(g_last)[:, None]
            k_dec = k * tl.exp(tl.where(mask_t[:, None], g_last[None, :] - g_cum, -80.0))
            h = h + tl.dot(tl.trans(k_dec), v_new, out_dtype=tl.float32)

        tl.store(state_base + offs_v[None, :] * D + offs_k[:, None], h.to(ssm_state_ptr.dtype.element_ty))

    @triton.jit
    def _kda_chunk_out_parallel_kernel(
        q_norm_ptr,
        k_norm_ptr,
        g_cum_ptr,
        h_snap_ptr,
        v_new_ptr,
        out_ptr,
        T,
        H,
        BT: tl.constexpr,
        D: tl.constexpr,
        BV: tl.constexpr,
    ):
        """Stage 3 (100% parallel across all chunks & heads): Inter + Intra chunk output."""
        pid_c = tl.program_id(0)
        pid_h = tl.program_id(1)
        pid_v = tl.program_id(2)

        offs_k = tl.arange(0, D)
        offs_v = pid_v * BV + tl.arange(0, BV)
        idx = tl.arange(0, BT)
        offs_t = pid_c * BT + idx
        mask_t = offs_t < T

        base_k = offs_t[:, None] * (H * D) + pid_h * D + offs_k[None, :]
        base_v = offs_t[:, None] * (H * D) + pid_h * D + offs_v[None, :]

        q = tl.load(q_norm_ptr + base_k, mask=mask_t[:, None], other=0.0).to(tl.float32)
        k = tl.load(k_norm_ptr + base_k, mask=mask_t[:, None], other=0.0).to(tl.float32)
        g_cum = tl.load(g_cum_ptr + base_k, mask=mask_t[:, None], other=0.0).to(tl.float32)
        v_new = tl.load(v_new_ptr + base_v, mask=mask_t[:, None], other=0.0).to(tl.float32)

        snap_base = h_snap_ptr + (pid_c * H + pid_h) * (D * D)
        h = tl.load(snap_base + offs_k[:, None] * D + offs_v[None, :]).to(tl.float32)

        q_g = q * tl.exp(g_cum)
        o_inter = tl.dot(q_g, h, out_dtype=tl.float32)

        g_mid = tl.sum(g_cum, axis=0) / BT
        q_pos = q * tl.exp(tl.maximum(tl.minimum(g_cum - g_mid[None, :], 40.0), -40.0))
        k_neg = k * tl.exp(tl.maximum(tl.minimum(g_mid[None, :] - g_cum, 40.0), -40.0))
        attn = tl.dot(q_pos, tl.trans(k_neg), out_dtype=tl.float32)
        attn = tl.where(idx[:, None] >= idx[None, :], attn, 0.0)
        o_intra = tl.dot(attn, v_new, out_dtype=tl.float32)

        tl.store(out_ptr + base_v, (o_inter + o_intra).to(tl.bfloat16), mask=mask_t[:, None])

    @triton.jit
    def _kda_chunk_state_only_bf16_kernel(
        k_norm_ptr,      # [T, H, D] bf16
        g_cum_ptr,       # [T, H, D] fp32
        w_ptr,           # [T, H, D] bf16
        u_ptr,           # [T, H, D] bf16
        ssm_state_ptr,
        h_snap_ptr,      # [num_chunks, H, D, D] bf16 (K-major: [K, V])
        v_new_ptr,       # [T, H, D] bf16
        T,
        H,
        slot,
        BT: tl.constexpr,
        D: tl.constexpr,
        BV: tl.constexpr,
    ):
        """Stage 2 (BT=64, BF16 Tensor Core): FP32 recurrent state h, BF16 tl.dot with FP32 accum."""
        pid_h = tl.program_id(0)
        pid_v = tl.program_id(1)
        offs_k = tl.arange(0, D)
        offs_v = pid_v * BV + tl.arange(0, BV)
        idx = tl.arange(0, BT)

        state_base = ssm_state_ptr + (slot * H + pid_h) * (D * D)
        h = tl.load(state_base + offs_v[None, :] * D + offs_k[:, None]).to(tl.float32)

        num_chunks = tl.cdiv(T, BT)
        for c in range(0, num_chunks):
            h_bf16 = h.to(tl.bfloat16)
            snap_base = h_snap_ptr + (c * H + pid_h) * (D * D)
            tl.store(snap_base + offs_k[:, None] * D + offs_v[None, :], h_bf16)

            offs_t = c * BT + idx
            mask_t = offs_t < T
            base_k = offs_t[:, None] * (H * D) + pid_h * D + offs_k[None, :]
            base_v = offs_t[:, None] * (H * D) + pid_h * D + offs_v[None, :]

            k = tl.load(k_norm_ptr + base_k, mask=mask_t[:, None], other=0.0).to(tl.float32)
            g_cum = tl.load(g_cum_ptr + base_k, mask=mask_t[:, None], other=0.0).to(tl.float32)
            w = tl.load(w_ptr + base_k, mask=mask_t[:, None], other=0.0).to(tl.bfloat16)
            u = tl.load(u_ptr + base_v, mask=mask_t[:, None], other=0.0).to(tl.float32)

            v_new = u - tl.dot(w, h_bf16, out_dtype=tl.float32)
            v_new_bf16 = v_new.to(tl.bfloat16)
            tl.store(v_new_ptr + base_v, v_new_bf16, mask=mask_t[:, None])

            last_t = tl.minimum((c + 1) * BT, T) - 1
            g_last = tl.load(g_cum_ptr + last_t * (H * D) + pid_h * D + offs_k).to(tl.float32)
            h = h * tl.exp(g_last)[:, None]
            k_dec = (k * tl.exp(tl.where(mask_t[:, None], g_last[None, :] - g_cum, -80.0))).to(tl.bfloat16)
            h = h + tl.dot(tl.trans(k_dec), v_new_bf16, out_dtype=tl.float32)

        tl.store(state_base + offs_v[None, :] * D + offs_k[:, None], h.to(ssm_state_ptr.dtype.element_ty))

    @triton.jit
    def _kda_chunk_prep_and_wy64_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        a_ptr,
        b_ptr,
        A_log_ptr,
        dt_bias_ptr,
        q_norm_ptr,
        k_norm_ptr,
        g_cum_ptr,
        w_ptr,
        u_ptr,
        T,
        H,
        scale,
        safe_gate_lower_bound,
        beta_scale,
        SAFE_GATE: tl.constexpr,
        USE_QK_L2NORM: tl.constexpr,
        D: tl.constexpr,
    ):
        """Stage 1 (BT=64, zero-spill BF16-TC): Overflow-free hierarchical 4x16 WY solve.

        Loops over the four 16-row sub-blocks sequentially (keeping only one 16x128 tile in
        registers to avoid spilling) with exact FP32 diagonal forward substitution and
        boundary-pivoted off-diagonal BF16 Tensor Core updates.
        """
        pid_c = tl.program_id(0)
        pid_h = tl.program_id(1)

        offs_d = tl.arange(0, D)
        idx16 = tl.arange(0, 16)
        dt_b = tl.load(dt_bias_ptr + pid_h * D + offs_d).to(tl.float32)
        exp_A = tl.exp(tl.load(A_log_ptr + pid_h).to(tl.float32))

        c_base = pid_c * 64
        g_end = tl.zeros([D], dtype=tl.float32)

        for sub in range(4):
            t_p = c_base + sub * 16 + idx16
            m_p = t_p < T
            b_th = t_p[:, None] * (H * D) + pid_h * D + offs_d[None, :]

            q_p = tl.load(q_ptr + b_th, mask=m_p[:, None], other=0.0).to(tl.float32)
            k_p = tl.load(k_ptr + b_th, mask=m_p[:, None], other=0.0).to(tl.float32)
            v_p = tl.load(v_ptr + b_th, mask=m_p[:, None], other=0.0).to(tl.float32)
            a_p = tl.load(a_ptr + b_th, mask=m_p[:, None], other=0.0).to(tl.float32)
            bt_p = tl.where(
                m_p,
                beta_scale * tl.sigmoid(tl.load(b_ptr + t_p * H + pid_h, mask=m_p, other=0.0).to(tl.float32)),
                0.0,
            )

            if USE_QK_L2NORM:
                q_p = l2_normalize_rows(q_p)
                k_p = l2_normalize_rows(k_p)
            q_p = q_p * scale
            g_p = tl.where(m_p[:, None], kda_gate_log_decay(a_p, dt_b, exp_A, safe_gate_lower_bound, SAFE_GATE), 0.0)
            gc_loc = tl.cumsum(g_p, axis=0)
            gc_p = gc_loc + g_end[None, :]

            tl.store(q_norm_ptr + b_th, q_p.to(tl.bfloat16), mask=m_p[:, None])
            tl.store(k_norm_ptr + b_th, k_p.to(tl.bfloat16), mask=m_p[:, None])
            tl.store(g_cum_ptr + b_th, gc_p, mask=m_p[:, None])

            gm = tl.sum(gc_loc, axis=0) / 16.0
            kp = (k_p * tl.exp(tl.maximum(tl.minimum(gc_loc - gm[None, :], 40.0), -40.0))).to(tl.bfloat16)
            kn = (k_p * tl.exp(tl.maximum(tl.minimum(gm[None, :] - gc_loc, 40.0), -40.0))).to(tl.bfloat16)
            A_pp = tl.where(
                idx16[:, None] > idx16[None, :],
                tl.dot(kp, tl.trans(kn), out_dtype=tl.float32) * bt_p[:, None],
                0.0,
            )
            L_pp = invert_unit_lower_tri_16(A_pp, idx16).to(tl.bfloat16)

            rw = (k_p * tl.exp(gc_p)) * bt_p[:, None]
            ru = v_p * bt_p[:, None]

            if sub > 0:
                k_piv = (k_p * tl.exp(gc_loc)).to(tl.bfloat16)
                for q_sub in range(sub):
                    t_q = c_base + q_sub * 16 + idx16
                    m_q = t_q < T
                    bq_th = t_q[:, None] * (H * D) + pid_h * D + offs_d[None, :]
                    k_q = tl.load(k_norm_ptr + bq_th, mask=m_q[:, None], other=0.0).to(tl.float32)
                    gc_q = tl.load(g_cum_ptr + bq_th, mask=m_q[:, None], other=0.0).to(tl.float32)
                    W_q = tl.load(w_ptr + bq_th, mask=m_q[:, None], other=0.0).to(tl.bfloat16)
                    U_q = tl.load(u_ptr + bq_th, mask=m_q[:, None], other=0.0).to(tl.bfloat16)
                    kq_piv = (k_q * tl.exp(g_end[None, :] - gc_q)).to(tl.bfloat16)
                    A_pq = (tl.dot(k_piv, tl.trans(kq_piv), out_dtype=tl.float32) * bt_p[:, None]).to(tl.bfloat16)
                    rw = rw - tl.dot(A_pq, W_q, out_dtype=tl.float32)
                    ru = ru - tl.dot(A_pq, U_q, out_dtype=tl.float32)

            W_p = tl.dot(L_pp, rw.to(tl.bfloat16), out_dtype=tl.float32)
            U_p = tl.dot(L_pp, ru.to(tl.bfloat16), out_dtype=tl.float32)
            tl.store(w_ptr + b_th, W_p.to(tl.bfloat16), mask=m_p[:, None])
            tl.store(u_ptr + b_th, U_p.to(tl.bfloat16), mask=m_p[:, None])
            g_end = g_end + tl.sum(g_p, axis=0)

    @triton.jit
    def _kda_chunk_out_parallel64_kernel(
        q_norm_ptr,
        k_norm_ptr,
        g_cum_ptr,
        h_snap_ptr,
        v_new_ptr,
        out_ptr,
        T,
        H,
        D: tl.constexpr,
        BV: tl.constexpr,
    ):
        """Stage 3 (BT=64, 100% parallel BF16-TC across all 4x16 sub-blocks & chunks)."""
        pid_c = tl.program_id(0)
        pid_sub = tl.program_id(1)
        pid_h = tl.program_id(2) % H
        pid_v = tl.program_id(2) // H

        offs_k = tl.arange(0, D)
        offs_v = pid_v * BV + tl.arange(0, BV)
        idx16 = tl.arange(0, 16)
        c_base = pid_c * 64
        t_p = c_base + pid_sub * 16 + idx16
        m_p = t_p < T

        base_pk = t_p[:, None] * (H * D) + pid_h * D + offs_k[None, :]
        base_pv = t_p[:, None] * (H * D) + pid_h * D + offs_v[None, :]

        q_p = tl.load(q_norm_ptr + base_pk, mask=m_p[:, None], other=0.0).to(tl.float32)
        k_p = tl.load(k_norm_ptr + base_pk, mask=m_p[:, None], other=0.0).to(tl.float32)
        gc_p = tl.load(g_cum_ptr + base_pk, mask=m_p[:, None], other=0.0).to(tl.float32)
        vn_p = tl.load(v_new_ptr + base_pv, mask=m_p[:, None], other=0.0).to(tl.bfloat16)

        snap_base = h_snap_ptr + (pid_c * H + pid_h) * (D * D)
        h = tl.load(snap_base + offs_k[:, None] * D + offs_v[None, :]).to(tl.bfloat16)
        o = tl.dot((q_p * tl.exp(gc_p)).to(tl.bfloat16), h, out_dtype=tl.float32)

        gm_p = tl.sum(gc_p, axis=0) / 16.0
        qp_d = (q_p * tl.exp(tl.maximum(tl.minimum(gc_p - gm_p[None, :], 40.0), -40.0))).to(tl.bfloat16)
        kp_d = (k_p * tl.exp(tl.maximum(tl.minimum(gm_p[None, :] - gc_p, 40.0), -40.0))).to(tl.bfloat16)
        attn_d = tl.where(idx16[:, None] >= idx16[None, :], tl.dot(qp_d, tl.trans(kp_d), out_dtype=tl.float32), 0.0)
        o = o + tl.dot(attn_d.to(tl.bfloat16), vn_p, out_dtype=tl.float32)

        if pid_sub > 0:
            piv_t = tl.minimum(c_base + pid_sub * 16 - 1, T - 1)
            g_piv = tl.load(g_cum_ptr + piv_t * (H * D) + pid_h * D + offs_k).to(tl.float32)
            qp_piv = (q_p * tl.exp(gc_p - g_piv[None, :])).to(tl.bfloat16)
            for sub_q in range(0, pid_sub):
                t_q = c_base + sub_q * 16 + idx16
                m_q = t_q < T
                base_qk = t_q[:, None] * (H * D) + pid_h * D + offs_k[None, :]
                base_qv = t_q[:, None] * (H * D) + pid_h * D + offs_v[None, :]
                k_q = tl.load(k_norm_ptr + base_qk, mask=m_q[:, None], other=0.0).to(tl.float32)
                gc_q = tl.load(g_cum_ptr + base_qk, mask=m_q[:, None], other=0.0).to(tl.float32)
                vn_q = tl.load(v_new_ptr + base_qv, mask=m_q[:, None], other=0.0).to(tl.bfloat16)
                kq_piv = (k_q * tl.exp(g_piv[None, :] - gc_q)).to(tl.bfloat16)
                attn_q = tl.dot(qp_piv, tl.trans(kq_piv), out_dtype=tl.float32)
                o = o + tl.dot(attn_q.to(tl.bfloat16), vn_q, out_dtype=tl.float32)

        tl.store(out_ptr + base_pv, o.to(tl.bfloat16), mask=m_p[:, None])


_KDA_PREFILL_BUF_CACHE: dict[tuple[torch.device, torch.dtype], dict[str, torch.Tensor]] = {}


def _get_kda_prefill_bufs(
    device: torch.device,
    t_len: int,
    h: int,
    d: int,
    num_chunks: int,
    buf_dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, ...]:
    """Reuse pre-allocated scratch buffers across KDA layers to eliminate ~12 ms/prefill alloc overhead."""
    key = (device, buf_dtype)
    cache = _KDA_PREFILL_BUF_CACHE.get(key)
    need_elems = t_len * h * d
    need_snap = num_chunks * h * d * d
    if (
        cache is None
        or cache["q_norm"].numel() < need_elems
        or cache["h_snap"].numel() < need_snap
    ):
        alloc_t = max(t_len, 256)
        alloc_c = max(num_chunks, 16)
        cache = {
            "q_norm": torch.empty((alloc_t, h, d), dtype=buf_dtype, device=device),
            "k_norm": torch.empty((alloc_t, h, d), dtype=buf_dtype, device=device),
            "g_cum": torch.empty((alloc_t, h, d), dtype=torch.float32, device=device),
            "w": torch.empty((alloc_t, h, d), dtype=buf_dtype, device=device),
            "u": torch.empty((alloc_t, h, d), dtype=buf_dtype, device=device),
            "v_new": torch.empty((alloc_t, h, d), dtype=buf_dtype, device=device),
            "h_snap": torch.empty((alloc_c, h, d, d), dtype=torch.bfloat16, device=device),
        }
        _KDA_PREFILL_BUF_CACHE[key] = cache
    return (
        cache["q_norm"].view(-1)[:need_elems].view(t_len, h, d),
        cache["k_norm"].view(-1)[:need_elems].view(t_len, h, d),
        cache["g_cum"].view(-1)[:need_elems].view(t_len, h, d),
        cache["w"].view(-1)[:need_elems].view(t_len, h, d),
        cache["u"].view(-1)[:need_elems].view(t_len, h, d),
        cache["v_new"].view(-1)[:need_elems].view(t_len, h, d),
        cache["h_snap"].view(-1)[:need_snap].view(num_chunks, h, d, d),
    )


@register_kernel(
    op="kda_chunk_prefill",
    backend="triton",
    arches=("sm103", "sm100", "sm90"),
    dtypes=("bf16",),
    phases=("prefill",),
    priority=90,
    graph_safe=False,
    source="LightOps native Triton chunkwise WY KDA prefill (BT=64)",
)
def kda_chunk_prefill_triton(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b_gate: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    ssm_state: torch.Tensor,
    cache_index: int = 0,
    *,
    scale: float | None = None,
    safe_gate: bool = True,
    safe_gate_lower_bound: float = -5.0,
    beta_scale: float = 1.0,
    use_qk_l2norm: bool = True,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    if not _HAS_TRITON:
        raise RuntimeError("Triton is not installed")
    t_len, h, d = q.shape
    if scale is None:
        scale = 1.0 / math.sqrt(d)
    if out is None:
        out = torch.empty_like(v)
    if t_len == 0:
        return out

    # Fast hierarchical BT=64 FLA 3-stage BF16-TC path for medium/long prefill (4x fewer sequential chunks!)
    if t_len >= 256:
        bt64 = 64
        num_c64 = triton.cdiv(t_len, bt64)
        if num_c64 <= 2048:
            q_norm, k_norm, g_cum, w, u, v_new, h_snap = _get_kda_prefill_bufs(
                q.device, t_len, h, d, num_c64, buf_dtype=torch.bfloat16
            )
            _kda_chunk_prep_and_wy64_kernel[(num_c64, h)](
                q,
                k,
                v,
                a,
                b_gate,
                A_log,
                dt_bias,
                q_norm,
                k_norm,
                g_cum,
                w,
                u,
                t_len,
                h,
                float(scale),
                float(safe_gate_lower_bound),
                float(beta_scale),
                SAFE_GATE=safe_gate,
                USE_QK_L2NORM=use_qk_l2norm,
                D=d,
                num_warps=4,
            )
            bv_s = 32 if (d % 32 == 0) else (16 if d % 16 == 0 else 64)
            _kda_chunk_state_only_bf16_kernel[(h, d // bv_s)](
                k_norm,
                g_cum,
                w,
                u,
                ssm_state,
                h_snap,
                v_new,
                t_len,
                h,
                int(cache_index),
                BT=bt64,
                D=d,
                BV=bv_s,
                num_warps=4,
                num_stages=2,
            )
            bv_o = 128 if (d % 128 == 0) else (64 if d % 64 == 0 else bv_s)
            _kda_chunk_out_parallel64_kernel[(num_c64, 4, h * (d // bv_o))](
                q_norm,
                k_norm,
                g_cum,
                h_snap,
                v_new,
                out,
                t_len,
                h,
                D=d,
                BV=bv_o,
                num_warps=4,
                num_stages=2,
            )
            return out

    bt = 16
    num_chunks = triton.cdiv(t_len, bt)
    q_norm, k_norm, g_cum, w, u, v_new, h_snap = _get_kda_prefill_bufs(
        q.device, t_len, h, d, min(num_chunks, 2048)
    )

    grid1 = (num_chunks, h)
    _kda_chunk_prep_and_wy_kernel[grid1](
        q,
        k,
        v,
        a,
        b_gate,
        A_log,
        dt_bias,
        q_norm,
        k_norm,
        g_cum,
        w,
        u,
        t_len,
        h,
        float(scale),
        float(safe_gate_lower_bound),
        float(beta_scale),
        SAFE_GATE=safe_gate,
        USE_QK_L2NORM=use_qk_l2norm,
        BT=bt,
        D=d,
        num_warps=4,
    )

    if 16 <= num_chunks <= 2048:
        bv_s = 32 if d % 32 == 0 else 64
        _kda_chunk_state_only_kernel[(h, d // bv_s)](
            k_norm,
            g_cum,
            w,
            u,
            ssm_state,
            h_snap,
            v_new,
            t_len,
            h,
            int(cache_index),
            BT=bt,
            D=d,
            BV=bv_s,
            num_warps=4,
            num_stages=2,
        )
        bv_o = 64 if d % 64 == 0 else bv_s
        _kda_chunk_out_parallel_kernel[(num_chunks, h, d // bv_o)](
            q_norm,
            k_norm,
            g_cum,
            h_snap,
            v_new,
            out,
            t_len,
            h,
            BT=bt,
            D=d,
            BV=bv_o,
            num_warps=4,
            num_stages=2,
        )
        return out

    bv = 32 if (d % 32 == 0 and num_chunks >= 8) else 64
    _kda_chunk_state_and_out_kernel[(h, d // bv)](
        q_norm,
        k_norm,
        g_cum,
        w,
        u,
        ssm_state,
        out,
        t_len,
        h,
        int(cache_index),
        BT=bt,
        D=d,
        BV=bv,
        num_warps=4,
        num_stages=1,
    )
    return out


if _HAS_TRITON:

    @triton.jit
    def _causal_conv1d_prefill_kernel(
        x_ptr,
        w_ptr,
        bias_ptr,
        cu_seqlens_ptr,
        conv_state_ptr,
        cache_indices_ptr,
        out_ptr,
        D,
        state_w,
        T_const,
        HAS_BIAS: tl.constexpr,
        HAS_CU: tl.constexpr,
        WRITE_STATE: tl.constexpr,
        APPLY_SILU: tl.constexpr,
        BLOCK_T: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_t = tl.program_id(0)
        pid_d = tl.program_id(1)
        pid_b = tl.program_id(2)

        if HAS_CU:
            t0 = tl.load(cu_seqlens_ptr + pid_b)
            t1 = tl.load(cu_seqlens_ptr + pid_b + 1)
        else:
            t0 = 0
            t1 = T_const

        offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        mask_d = offs_d < D

        w0 = tl.load(w_ptr + offs_d * 4 + 0, mask=mask_d, other=0.0).to(tl.float32)
        w1 = tl.load(w_ptr + offs_d * 4 + 1, mask=mask_d, other=0.0).to(tl.float32)
        w2 = tl.load(w_ptr + offs_d * 4 + 2, mask=mask_d, other=0.0).to(tl.float32)
        w3 = tl.load(w_ptr + offs_d * 4 + 3, mask=mask_d, other=0.0).to(tl.float32)

        offs_t = t0 + pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
        mask_cur = (offs_t >= t0) & (offs_t < t1)

        m0 = (((offs_t - 3) >= t0) & ((offs_t - 3) < t1))[:, None] & mask_d[None, :]
        m1 = (((offs_t - 2) >= t0) & ((offs_t - 2) < t1))[:, None] & mask_d[None, :]
        m2 = (((offs_t - 1) >= t0) & ((offs_t - 1) < t1))[:, None] & mask_d[None, :]
        m3 = mask_cur[:, None] & mask_d[None, :]

        x0 = tl.load(x_ptr + (offs_t[:, None] - 3) * D + offs_d[None, :], mask=m0, other=0.0).to(tl.float32)
        x1 = tl.load(x_ptr + (offs_t[:, None] - 2) * D + offs_d[None, :], mask=m1, other=0.0).to(tl.float32)
        x2 = tl.load(x_ptr + (offs_t[:, None] - 1) * D + offs_d[None, :], mask=m2, other=0.0).to(tl.float32)
        x3 = tl.load(x_ptr + offs_t[:, None] * D + offs_d[None, :], mask=m3, other=0.0).to(tl.float32)

        acc = x0 * w0[None, :] + x1 * w1[None, :] + x2 * w2[None, :] + x3 * w3[None, :]
        if HAS_BIAS:
            b_val = tl.load(bias_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            acc = acc + b_val[None, :]
        if APPLY_SILU:
            acc = acc * tl.sigmoid(acc)
        tl.store(out_ptr + offs_t[:, None] * D + offs_d[None, :], acc.to(tl.bfloat16), mask=m3)

        if WRITE_STATE and pid_t == 0:
            slot = tl.load(cache_indices_ptr + pid_b)
            if slot >= 0:
                st_base = (slot * D + offs_d) * state_w
                for wi in tl.static_range(4):
                    if wi < state_w:
                        src_t = t1 - state_w + wi
                        valid = (src_t >= t0) & (src_t < t1) & mask_d
                        xv = tl.load(x_ptr + src_t * D + offs_d, mask=valid, other=0.0)
                        tl.store(conv_state_ptr + st_base + wi, xv.to(tl.bfloat16), mask=mask_d)

    @triton.jit
    def _kda_replayssm_verify_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        a_ptr,
        b_ptr,
        A_log_ptr,
        dt_bias_ptr,
        ssm_state_ptr,
        cache_indices_ptr,
        accept_lens_ptr,
        step_states_ptr,
        out_ptr,
        S,
        H,
        scale,
        safe_gate_lower_bound,
        beta_scale,
        commit_last_val,
        SAFE_GATE: tl.constexpr,
        USE_QK_L2NORM: tl.constexpr,
        HAS_ACCEPT_LENS: tl.constexpr,
        HAS_STEP_STATES: tl.constexpr,
        BV: tl.constexpr,
        K_DIM: tl.constexpr,
    ):
        pid_vb = tl.program_id(0)
        pid_h = tl.program_id(1)
        pid_b = tl.program_id(2)

        slot = tl.load(cache_indices_ptr + pid_b)
        if slot < 0:
            return

        if HAS_ACCEPT_LENS:
            raw_len = tl.load(accept_lens_ptr + pid_b)
            acc_len = tl.maximum(0, tl.minimum(S, raw_len))
        else:
            acc_len = S if commit_last_val > 0 else 0

        offs_v = pid_vb * BV + tl.arange(0, BV)
        offs_k = tl.arange(0, K_DIM)

        exp_A = tl.exp(tl.load(A_log_ptr + pid_h).to(tl.float32))
        dt_b = tl.load(dt_bias_ptr + pid_h * K_DIM + offs_k).to(tl.float32)

        state_base = (slot * H + pid_h) * (K_DIM * K_DIM)
        h_mat = tl.load(
            ssm_state_ptr + state_base + offs_v[:, None] * K_DIM + offs_k[None, :]
        ).to(tl.float32)

        for t in range(S):
            bh = ((pid_b * S + t) * H + pid_h)
            q_v = tl.load(q_ptr + bh * K_DIM + offs_k).to(tl.float32)
            k_v = tl.load(k_ptr + bh * K_DIM + offs_k).to(tl.float32)
            v_v = tl.load(v_ptr + bh * K_DIM + offs_v).to(tl.float32)
            a_v = tl.load(a_ptr + bh * K_DIM + offs_k).to(tl.float32)
            b_s = tl.load(b_ptr + bh).to(tl.float32)

            if USE_QK_L2NORM:
                q_v = q_v * tl.math.rsqrt(tl.sum(q_v * q_v, axis=0) + 1e-6)
                k_v = k_v * tl.math.rsqrt(tl.sum(k_v * k_v, axis=0) + 1e-6)
            q_v = q_v * scale

            x = a_v + dt_b
            if SAFE_GATE:
                g = safe_gate_lower_bound * tl.sigmoid(exp_A * x)
            else:
                g = -exp_A * tl.where(x <= 20.0, tl.log(1.0 + tl.exp(x)), x)
            decay = tl.exp(g)
            beta = beta_scale * tl.sigmoid(b_s)

            h_mat = h_mat * decay[None, :]
            v_pred = tl.sum(h_mat * k_v[None, :], axis=1)
            v_delta = (v_v - v_pred) * beta
            h_mat = h_mat + v_delta[:, None] * k_v[None, :]
            o_v = tl.sum(h_mat * q_v[None, :], axis=1)

            tl.store(out_ptr + bh * K_DIM + offs_v, o_v.to(tl.bfloat16))
            if HAS_STEP_STATES:
                ss_base = ((pid_b * S + t) * H + pid_h) * (K_DIM * K_DIM)
                tl.store(
                    step_states_ptr + ss_base + offs_v[:, None] * K_DIM + offs_k[None, :],
                    h_mat.to(ssm_state_ptr.dtype.element_ty),
                )
            if (t + 1) == acc_len:
                tl.store(
                    ssm_state_ptr + state_base + offs_v[:, None] * K_DIM + offs_k[None, :],
                    h_mat.to(ssm_state_ptr.dtype.element_ty),
                )


@register_kernel(
    op="causal_conv1d_prefill",
    backend="triton",
    arches=("sm103", "sm100", "sm90"),
    dtypes=("bf16",),
    phases=("prefill",),
    priority=70,
    graph_safe=True,
    source="LightOps native Triton width-4 causal conv1d prefill",
)
def causal_conv1d_prefill_triton(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    conv_state: torch.Tensor | None = None,
    cache_indices: torch.Tensor | None = None,
    cu_seqlens: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    apply_silu: bool = True,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    if not _HAS_TRITON:
        raise RuntimeError("Triton is not installed")
    if x.ndim == 3:
        b_sz, t_seq, d = x.shape
        x_flat = x.contiguous().view(b_sz * t_seq, d)
        cu = torch.arange(0, (b_sz + 1) * t_seq, t_seq, dtype=torch.int32, device=x.device)
        max_len = t_seq
    else:
        t_tot, d = x.shape
        x_flat = x.contiguous()
        cu = cu_seqlens.contiguous() if cu_seqlens is not None else None
        b_sz = (cu.numel() - 1) if cu is not None else 1
        max_len = t_tot

    res_flat = (
        out.view(x_flat.shape)
        if (out is not None and out.is_contiguous())
        else torch.empty_like(x_flat)
    )
    if x_flat.numel() == 0:
        return res_flat.view_as(x) if out is None else out

    w_c = (weight.squeeze(1) if weight.ndim == 3 else weight).contiguous()
    if conv_state is not None and cache_indices is None:
        cache_indices = torch.arange(b_sz, dtype=torch.int32, device=x.device)

    bt, bd = 64, 128
    grid = (triton.cdiv(max_len, bt), triton.cdiv(d, bd), b_sz)
    _causal_conv1d_prefill_kernel[grid](
        x_flat,
        w_c,
        bias if bias is not None else x_flat,
        cu if cu is not None else x_flat,
        conv_state if conv_state is not None else x_flat,
        cache_indices if cache_indices is not None else x_flat,
        res_flat,
        d,
        conv_state.shape[2] if conv_state is not None else 0,
        x_flat.shape[0],
        HAS_BIAS=bias is not None,
        HAS_CU=cu is not None,
        WRITE_STATE=conv_state is not None,
        APPLY_SILU=apply_silu,
        BLOCK_T=bt,
        BLOCK_D=bd,
        num_warps=4,
    )
    if out is not None and out.data_ptr() != res_flat.data_ptr():
        out.copy_(res_flat.view_as(x))
        return out
    return res_flat.view_as(x)


@register_kernel(
    op="kda_replayssm_verify",
    backend="triton",
    arches=("sm103", "sm100", "sm90"),
    dtypes=("bf16",),
    phases=("verify",),
    priority=70,
    graph_safe=True,
    source="LightOps native Triton KDA ReplaySSM speculative verify",
)
def kda_replayssm_verify_triton(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b_gate: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    ssm_state: torch.Tensor,
    cache_indices: torch.Tensor,
    *,
    accept_lens: torch.Tensor | None = None,
    commit_last: bool = False,
    step_states: torch.Tensor | None = None,
    scale: float | None = None,
    safe_gate: bool = True,
    safe_gate_lower_bound: float = -5.0,
    beta_scale: float = 1.0,
    use_qk_l2norm: bool = True,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    if not _HAS_TRITON:
        raise RuntimeError("Triton is not installed")
    b_sz, s_len, h, k_dim = q.shape
    if scale is None:
        scale = 1.0 / math.sqrt(k_dim)
    if out is None:
        out = torch.zeros_like(v)
    if b_sz == 0 or s_len == 0:
        return out

    bv = 16
    grid = (k_dim // bv, h, b_sz)
    _kda_replayssm_verify_kernel[grid](
        q.contiguous(),
        k.contiguous(),
        v.contiguous(),
        a.contiguous(),
        b_gate.contiguous(),
        A_log.contiguous(),
        dt_bias.contiguous(),
        ssm_state,
        cache_indices.contiguous(),
        accept_lens.contiguous() if accept_lens is not None else cache_indices,
        step_states if step_states is not None else ssm_state,
        out,
        s_len,
        h,
        float(scale),
        float(safe_gate_lower_bound),
        float(beta_scale),
        1 if commit_last else 0,
        SAFE_GATE=safe_gate,
        USE_QK_L2NORM=use_qk_l2norm,
        HAS_ACCEPT_LENS=accept_lens is not None,
        HAS_STEP_STATES=step_states is not None,
        BV=bv,
        K_DIM=k_dim,
        num_warps=4,
    )
    return out
