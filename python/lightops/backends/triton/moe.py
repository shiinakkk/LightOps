"""Native Triton fused Prefill MoE contiguous permute (FP8) & weighted unpermute kernels.

Eliminates multi-gigabyte PyTorch fancy-index intermediates (`[M, K, H]` FP32 gather in unpermute
and full-buffer zero/ones memsets + scatter in permute) for high-throughput large-T prefill.
"""

from __future__ import annotations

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
    def _moe_permute_hist_kernel(
        ids_ptr,
        counts_ptr,
        N,
        E,
        BLOCK_N: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = offs < N
        e = tl.load(ids_ptr + offs, mask=mask, other=-1)
        valid = mask & (e >= 0) & (e < E)
        tl.atomic_add(counts_ptr + tl.where(valid, e, 0), tl.where(valid, 1, 0), mask=valid)

    @triton.jit
    def _moe_permute_prefix_sum_kernel(
        counts_ptr,
        padded_ptr,
        offsets_ptr,
        E: tl.constexpr,
        E_PAD: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        offs = tl.arange(0, E_PAD)
        mask = offs < E
        c = tl.load(counts_ptr + offs, mask=mask, other=0)
        p = ((c + BLOCK_SIZE - 1) // BLOCK_SIZE) * BLOCK_SIZE
        o = tl.cumsum(p, axis=0) - p
        tl.store(padded_ptr + offs, p, mask=mask)
        tl.store(offsets_ptr + offs, o, mask=mask)

    @triton.jit
    def _moe_permute_fill_m_and_zero_pad_kernel(
        offsets_ptr,     # [E] int32
        counts_ptr,      # [E] int32
        padded_ptr,      # [E] int32
        m_indices_ptr,   # [max_rows] int32
        out_fp8_ptr,     # [max_rows, H] fp8_e4m3
        out_sc_ptr,      # [max_rows, N_SC] fp32
        max_rows,
        E,
        H,
        N_SC,
        stride_om,
        stride_osm,
        BLOCK_H: tl.constexpr,
        BLOCK_SC: tl.constexpr,
    ):
        """Fill m_indices per expert (and -1 tail) + zero only padding rows (no full-buffer memset)."""
        pid = tl.program_id(0)
        if pid < E:
            off = tl.load(offsets_ptr + pid)
            cnt = tl.load(counts_ptr + pid)
            pad = tl.load(padded_ptr + pid)
            if pad == 0:
                return
            # Fill m_indices[off : off + pad] = pid
            for r0 in range(0, pad, 128):
                offs_r = r0 + tl.arange(0, 128)
                mask_r = offs_r < pad
                tl.store(m_indices_ptr + off + offs_r, pid, mask=mask_r)

            # Zero only the (pad - cnt) padding rows for this expert
            zero_fp8 = tl.zeros([BLOCK_H], dtype=tl.float32).to(out_fp8_ptr.dtype.element_ty)
            one_sc = tl.full([BLOCK_SC], 1.0, dtype=tl.float32)
            offs_s = tl.arange(0, BLOCK_SC)
            mask_s = offs_s < N_SC
            for r in range(cnt, pad):
                row_i64 = (off + r).to(tl.int64)
                for h0 in range(0, H, BLOCK_H):
                    offs_h = h0 + tl.arange(0, BLOCK_H)
                    mask_h = offs_h < H
                    tl.store(out_fp8_ptr + row_i64 * stride_om + offs_h, zero_fp8, mask=mask_h)
                tl.store(out_sc_ptr + row_i64 * stride_osm + offs_s, one_sc, mask=mask_s)
        else:
            # Fill unused tail m_indices[total_rows : max_rows] = -1
            last_off = tl.load(offsets_ptr + E - 1)
            last_pad = tl.load(padded_ptr + E - 1)
            total_rows = last_off + last_pad
            neg1 = tl.full([256], -1, dtype=tl.int32)
            r0 = total_rows
            while r0 < max_rows:
                offs_r = r0 + tl.arange(0, 256)
                mask_r = offs_r < max_rows
                tl.store(m_indices_ptr + offs_r, neg1, mask=mask_r)
                r0 += 256

    @triton.jit
    def _moe_permute_atomic_scatter_fp8_kernel(
        x_fp8_ptr,        # [M, H] fp8_e4m3
        x_sc_ptr,         # [M, N_SC] fp32
        topk_ids_ptr,     # [M * K_TOP] int32
        offsets_ptr,      # [E] int32
        cursor_ptr,       # [E] int32 (zero-initialized)
        scatter_map_ptr,  # [M * K_TOP] int32
        out_fp8_ptr,      # [max_rows, H] fp8_e4m3
        out_sc_ptr,       # [max_rows, N_SC] fp32
        E,
        K_TOP,
        H,
        N_SC,
        stride_xm,
        stride_xsm,
        stride_om,
        stride_osm,
        BLOCK_H: tl.constexpr,
        BLOCK_SC: tl.constexpr,
    ):
        """Zero-sync, zero-argsort atomic scatter of FP8 activations + scales."""
        pair = tl.program_id(0)
        e = tl.load(topk_ids_ptr + pair)
        if e < 0 or e >= E:
            tl.store(scatter_map_ptr + pair, -1)
            return

        off = tl.load(offsets_ptr + e)
        local_idx = tl.atomic_add(cursor_ptr + e, 1)
        dst_row = off + local_idx
        tl.store(scatter_map_ptr + pair, dst_row)

        src_tok = (pair // K_TOP).to(tl.int64)
        dst_i64 = dst_row.to(tl.int64)

        for h0 in range(0, H, BLOCK_H):
            offs_h = h0 + tl.arange(0, BLOCK_H)
            mask_h = offs_h < H
            vals = tl.load(x_fp8_ptr + src_tok * stride_xm + offs_h, mask=mask_h)
            tl.store(out_fp8_ptr + dst_i64 * stride_om + offs_h, vals, mask=mask_h)

        offs_s = tl.arange(0, BLOCK_SC)
        mask_s = offs_s < N_SC
        sc = tl.load(x_sc_ptr + src_tok * stride_xsm + offs_s, mask=mask_s, other=1.0)
        tl.store(out_sc_ptr + dst_i64 * stride_osm + offs_s, sc, mask=mask_s)

    @triton.jit
    def _moe_contiguous_unpermute_kernel(
        w2_out_ptr,       # [total_rows, H] bf16
        scatter_map_ptr,  # [M, K_TOP] int32 (-1 = invalid)
        topk_w_ptr,       # [M, K_TOP] fp32
        shared_out_ptr,   # [M, H] bf16 (optional)
        out_ptr,          # [M, H] bf16
        H,
        stride_w2m,
        stride_sm,
        stride_twm,
        stride_shm,
        stride_om,
        K_TOP: tl.constexpr,
        HAS_SHARED: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        pid_m = tl.program_id(0).to(tl.int64)
        pid_h = tl.program_id(1)
        offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
        mask_h = offs_h < H

        if HAS_SHARED:
            acc = tl.load(shared_out_ptr + pid_m * stride_shm + offs_h, mask=mask_h, other=0.0).to(tl.float32)
        else:
            acc = tl.zeros([BLOCK_H], dtype=tl.float32)

        sm_base = scatter_map_ptr + pid_m * stride_sm
        tw_base = topk_w_ptr + pid_m * stride_twm
        for k in tl.static_range(K_TOP):
            slot = tl.load(sm_base + k).to(tl.int64)
            if slot >= 0:
                w = tl.load(tw_base + k).to(tl.float32)
                v = tl.load(w2_out_ptr + slot * stride_w2m + offs_h, mask=mask_h, other=0.0).to(tl.float32)
                acc += w * v

        tl.store(out_ptr + pid_m * stride_om + offs_h, acc.to(out_ptr.dtype.element_ty), mask=mask_h)


_MOE_PERMUTE_META_CACHE: dict[tuple[torch.device, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def _get_moe_meta_bufs(device: torch.device, num_experts: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    key = (device, num_experts)
    bufs = _MOE_PERMUTE_META_CACHE.get(key)
    if bufs is None:
        bufs = (
            torch.empty((num_experts,), dtype=torch.int32, device=device),
            torch.empty((num_experts,), dtype=torch.int32, device=device),
            torch.empty((num_experts,), dtype=torch.int32, device=device),
            torch.empty((num_experts,), dtype=torch.int32, device=device),
        )
        _MOE_PERMUTE_META_CACHE[key] = bufs
    return bufs


@register_kernel(
    op="moe_contiguous_permute_fp8",
    backend="triton",
    arches=("sm103", "sm100", "sm90"),
    dtypes=("fp8_e4m3",),
    phases=("prefill",),
    priority=90,
    graph_safe=False,
    source="LightOps native Triton single-pass 128-aligned FP8 MoE permute",
)
def moe_contiguous_permute_fp8_triton(
    x_fp8: torch.Tensor,
    x_scale: torch.Tensor,
    topk_ids: torch.Tensor,
    num_experts: int,
    *,
    block_size: int = 128,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if not _HAS_TRITON:
        raise RuntimeError("Triton is not installed")

    m, h = x_fp8.shape
    n_sc = x_scale.shape[1]
    k_top = topk_ids.shape[1]
    dev = x_fp8.device
    total_pairs = m * k_top

    if total_pairs == 0 or num_experts == 0:
        return (
            torch.empty((0, h), dtype=torch.float8_e4m3fn, device=dev),
            torch.empty((0, n_sc), dtype=torch.float32, device=dev),
            torch.empty((0,), dtype=torch.int32, device=dev),
            torch.full((m, k_top), -1, dtype=torch.int32, device=dev),
        )

    # Zero-sync upper bound on 128-aligned contiguous rows (unused tail marked m_indices=-1).
    bound_by_pairs = total_pairs * block_size
    bound_by_experts = ((total_pairs + num_experts * (block_size - 1) + block_size - 1) // block_size) * block_size
    max_rows = min(bound_by_pairs, bound_by_experts)

    flat_ids = (topk_ids if topk_ids.dtype == torch.int32 else topk_ids.to(torch.int32)).contiguous().reshape(-1)
    counts, padded, offsets, cursor = _get_moe_meta_bufs(dev, num_experts)
    counts.zero_()
    cursor.zero_()
    e_pad = max(16, triton.next_power_of_2(num_experts))
    if e_pad <= 1024:
        _moe_permute_hist_kernel[(triton.cdiv(total_pairs, 1024),)](
            flat_ids,
            counts,
            total_pairs,
            num_experts,
            BLOCK_N=1024,
            num_warps=4,
        )
        _moe_permute_prefix_sum_kernel[(1,)](
            counts,
            padded,
            offsets,
            E=num_experts,
            E_PAD=e_pad,
            BLOCK_SIZE=block_size,
            num_warps=1,
        )
    else:
        safe_ids = torch.where((flat_ids >= 0) & (flat_ids < num_experts), flat_ids, num_experts).to(torch.int64)
        counts.copy_(torch.bincount(safe_ids, minlength=num_experts + 1)[:num_experts].to(torch.int32))
        padded.copy_((((counts + (block_size - 1)) // block_size) * block_size).to(torch.int32))
        offsets.copy_(torch.cumsum(padded, dim=0, dtype=torch.int32) - padded)

    out_fp8 = torch.empty((max_rows, h), dtype=torch.float8_e4m3fn, device=dev)
    out_sc = torch.empty((max_rows, n_sc), dtype=torch.float32, device=dev)
    m_indices = torch.empty((max_rows,), dtype=torch.int32, device=dev)
    scatter_map_flat = torch.empty((total_pairs,), dtype=torch.int32, device=dev)

    x_fp8_c = x_fp8.contiguous()
    x_sc_c = x_scale.contiguous()
    block_h_pad = 1024 if h >= 1024 else max(128, triton.next_power_of_2(h))
    block_h_scat = 4096 if h >= 4096 else max(128, triton.next_power_of_2(h))
    block_sc = max(16, triton.next_power_of_2(n_sc))

    _moe_permute_fill_m_and_zero_pad_kernel[(num_experts + 1,)](
        offsets,
        counts,
        padded,
        m_indices,
        out_fp8,
        out_sc,
        max_rows,
        num_experts,
        h,
        n_sc,
        out_fp8.stride(0),
        out_sc.stride(0),
        BLOCK_H=block_h_pad,
        BLOCK_SC=block_sc,
        num_warps=4,
    )
    _moe_permute_atomic_scatter_fp8_kernel[(total_pairs,)](
        x_fp8_c,
        x_sc_c,
        flat_ids,
        offsets,
        cursor,
        scatter_map_flat,
        out_fp8,
        out_sc,
        num_experts,
        k_top,
        h,
        n_sc,
        x_fp8_c.stride(0),
        x_sc_c.stride(0),
        out_fp8.stride(0),
        out_sc.stride(0),
        BLOCK_H=block_h_scat,
        BLOCK_SC=block_sc,
        num_warps=4,
    )
    return out_fp8, out_sc, m_indices, scatter_map_flat.view(m, k_top)


@register_kernel(
    op="moe_contiguous_unpermute",
    backend="triton",
    arches=("sm103", "sm100", "sm90"),
    dtypes=("bf16",),
    phases=("prefill",),
    priority=90,
    graph_safe=True,
    source="LightOps native Triton zero-temp fused MoE contiguous weighted unpermute + shared add",
)
def moe_contiguous_unpermute_triton(
    w2_out: torch.Tensor,
    scatter_map: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    shared_out: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    if not _HAS_TRITON:
        raise RuntimeError("Triton is not installed")

    m, k_top = scatter_map.shape
    h = shared_out.shape[-1] if shared_out is not None else w2_out.shape[-1]
    dtype = shared_out.dtype if shared_out is not None else w2_out.dtype
    res = (
        out
        if (out is not None and out.is_contiguous() and out.shape == (m, h) and out.dtype == dtype)
        else torch.empty((m, h), dtype=dtype, device=scatter_map.device)
    )
    if m == 0:
        return res
    if w2_out.shape[0] == 0:
        if shared_out is not None:
            res.copy_(shared_out)
        else:
            res.zero_()
        if out is not None and out.data_ptr() != res.data_ptr():
            out.copy_(res)
            return out
        return res

    w2_c = w2_out.contiguous()
    sm_c = scatter_map.to(torch.int32).contiguous()
    tw_c = topk_weights.float().contiguous()
    has_shared = shared_out is not None
    sh_c = shared_out.contiguous() if has_shared else w2_c

    block_h = 1024 if h >= 1024 else max(128, triton.next_power_of_2(h))
    grid = (m, triton.cdiv(h, block_h))
    _moe_contiguous_unpermute_kernel[grid](
        w2_c,
        sm_c,
        tw_c,
        sh_c,
        res,
        h,
        w2_c.stride(0),
        sm_c.stride(0),
        tw_c.stride(0),
        sh_c.stride(0),
        res.stride(0),
        K_TOP=k_top,
        HAS_SHARED=has_shared,
        BLOCK_H=block_h,
        num_warps=4,
    )
    if out is not None and out.data_ptr() != res.data_ptr():
        out.copy_(res)
        return out
    return res
