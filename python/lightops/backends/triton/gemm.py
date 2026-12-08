from __future__ import annotations

import torch

from lightops.dispatch.registry import register_kernel

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:
    _HAS_TRITON = False

try:
    from triton.tools.tensor_descriptor import TensorDescriptor as _TritonTensorDescriptor

    _HAS_HOST_TMA = True
except Exception:
    _TritonTensorDescriptor = None
    _HAS_HOST_TMA = False

_DEVICE_SM_CACHE: dict[int, tuple[int, int]] = {}


def _get_blackwell_tma_sms(device: torch.device) -> int:
    """Return SM count if Blackwell (sm100+) host TMA + warp_specialize is supported, else 0."""
    if not (_HAS_TRITON and _HAS_HOST_TMA and device.type == "cuda"):
        return 0
    idx = device.index if device.index is not None else torch.cuda.current_device()
    info = _DEVICE_SM_CACHE.get(idx)
    if info is None:
        props = torch.cuda.get_device_properties(idx)
        info = (props.major, props.multi_processor_count)
        _DEVICE_SM_CACHE[idx] = info
    return info[1] if info[0] >= 10 else 0


if _HAS_TRITON:

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_M": 16, "BLOCK_N": 128, "BLOCK_K": 128, "GROUP_M": 8}, num_stages=3, num_warps=4),
            triton.Config({"BLOCK_M": 32, "BLOCK_N": 128, "BLOCK_K": 128, "GROUP_M": 8}, num_stages=4, num_warps=4),
            triton.Config({"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 128, "GROUP_M": 8}, num_stages=3, num_warps=4),
            triton.Config({"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 128, "GROUP_M": 8}, num_stages=3, num_warps=8),
            triton.Config({"BLOCK_M": 128, "BLOCK_N": 256, "BLOCK_K": 128, "GROUP_M": 8}, num_stages=3, num_warps=8),
        ],
        key=["M", "N", "K"],
    )
    @triton.jit
    def _fp8_block_gemm_kernel(
        a_ptr,
        as_ptr,
        b_ptr,
        bs_ptr,
        c_ptr,
        M,
        N,
        K,
        stride_am,
        stride_ak,
        stride_asm,
        stride_ask,
        stride_bn,
        stride_bk,
        stride_bsn,
        stride_bsk,
        stride_cm,
        stride_cn,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        GROUP_M: tl.constexpr,
    ):
        pid = tl.program_id(0)
        num_pid_m = tl.cdiv(M, BLOCK_M)
        num_pid_n = tl.cdiv(N, BLOCK_N)
        num_pid_in_group = GROUP_M * num_pid_n
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * GROUP_M
        group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
        pid_m = first_pid_m + (pid % group_size_m)
        pid_n = (pid % num_pid_in_group) // group_size_m

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, BLOCK_K)

        mask_m = offs_m < M
        mask_n = offs_n < N

        a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
        # B is [N, K], load transposed as [K, BLOCK_N] for tl.dot(a, b_t)
        b_ptrs = b_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn

        as_ptrs = as_ptr + offs_m * stride_asm
        # For BLOCK_N == 128, all N in this tile share 1 B_scale; for 256, 2 B_scales
        n_blk_offs = offs_n // 128
        bs_ptrs = bs_ptr + n_blk_offs * stride_bsn

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        num_k_blocks = K // BLOCK_K
        for kb in range(0, num_k_blocks):
            a_tile = tl.load(a_ptrs, mask=mask_m[:, None], other=0.0)
            b_tile = tl.load(b_ptrs, mask=mask_n[None, :], other=0.0)
            sa = tl.load(as_ptrs + kb * stride_ask, mask=mask_m, other=0.0)
            sb = tl.load(bs_ptrs + kb * stride_bsk, mask=mask_n, other=0.0)

            partial = tl.dot(a_tile, b_tile, out_dtype=tl.float32)
            acc += partial * (sa[:, None] * sb[None, :])

            a_ptrs += BLOCK_K * stride_ak
            b_ptrs += BLOCK_K * stride_bk

        c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
        tl.store(c_ptrs, acc.to(tl.bfloat16), mask=mask_m[:, None] & mask_n[None, :])

    @triton.jit
    def _fp8_block_gemm_tma_ws_kernel(
        a_desc,
        b_desc,
        c_ptr,
        as_ptr,
        bs_ptr,
        M,
        N,
        K,
        stride_cm,
        stride_cn,
        stride_asm,
        stride_ask,
        stride_bsn,
        stride_bsk,
        NUM_SMS: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        GROUP_M: tl.constexpr,
    ):
        """Blackwell persistent warp-specialized Host-TMA FP8 block-scaled GEMM (exact FP32 scales)."""
        start_pid = tl.program_id(0)
        num_pid_m = tl.cdiv(M, BLOCK_M)
        num_pid_n = tl.cdiv(N, BLOCK_N)
        num_tiles = num_pid_m * num_pid_n
        num_pid_in_group = GROUP_M * num_pid_n
        num_k = tl.cdiv(K, BLOCK_K)

        for tile_id in tl.range(start_pid, num_tiles, NUM_SMS, flatten=True, warp_specialize=True):
            group_id = tile_id // num_pid_in_group
            first_pid_m = group_id * GROUP_M
            group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
            pid_m = first_pid_m + (tile_id % group_size_m)
            pid_n = (tile_id % num_pid_in_group) // group_size_m

            offs_m = pid_m * BLOCK_M
            offs_n = pid_n * BLOCK_N
            rm = offs_m + tl.arange(0, BLOCK_M)
            rn = offs_n + tl.arange(0, BLOCK_N)
            n_blk = offs_n // 128

            acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
            for kb in tl.range(0, num_k, warp_specialize=True):
                offs_k = kb * BLOCK_K
                a_tile = a_desc.load([offs_m, offs_k])
                b_tile = b_desc.load([offs_n, offs_k])
                sa = tl.load(as_ptr + rm * stride_asm + kb * stride_ask, mask=rm < M, other=0.0)
                partial = tl.dot(a_tile, tl.trans(b_tile), out_dtype=tl.float32)
                sb = tl.load(bs_ptr + n_blk * stride_bsn + kb * stride_bsk)
                acc += partial * (sa[:, None] * sb)

            c_ptrs = c_ptr + rm[:, None] * stride_cm + rn[None, :] * stride_cn
            tl.store(c_ptrs, acc.to(tl.bfloat16), mask=(rm[:, None] < M) & (rn[None, :] < N))


@register_kernel(
    op="fp8_block_gemm",
    backend="triton",
    arches=("sm103", "sm100", "sm90"),
    dtypes=("fp8_e4m3",),
    phases=("prefill", "decode", "verify"),
    priority=80,
    graph_safe=True,
    source="LightOps native Triton block-scaled FP8 GEMM (Blackwell TMA WS + 1x128/128x128)",
)
def fp8_block_gemm_triton(
    a: torch.Tensor,
    a_scale: torch.Tensor,
    b: torch.Tensor,
    b_scale: torch.Tensor,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    if not _HAS_TRITON:
        raise RuntimeError("Triton is not installed")
    m, k = a.shape
    n = b.shape[0]
    if out is None:
        out = torch.empty((m, n), dtype=torch.bfloat16, device=a.device)
    if m == 0:
        return out

    num_sms = _get_blackwell_tma_sms(a.device)
    if (
        num_sms > 0
        and m > 128
        and n >= 128
        and k >= 128
        and (k % 128 == 0)
        and (n % 128 == 0)
        and a.is_contiguous()
        and b.is_contiguous()
        and (a.data_ptr() % 16 == 0)
        and (b.data_ptr() % 16 == 0)
    ):
        a_desc = _TritonTensorDescriptor.from_tensor(a, [128, 128])
        b_desc = _TritonTensorDescriptor.from_tensor(b, [128, 128])
        _fp8_block_gemm_tma_ws_kernel[(num_sms,)](
            a_desc,
            b_desc,
            out,
            a_scale,
            b_scale,
            m,
            n,
            k,
            out.stride(0),
            out.stride(1),
            a_scale.stride(0),
            a_scale.stride(1),
            b_scale.stride(0),
            b_scale.stride(1),
            NUM_SMS=num_sms,
            BLOCK_M=128,
            BLOCK_N=128,
            BLOCK_K=128,
            GROUP_M=8,
            num_warps=8,
            num_stages=4,
        )
        return out

    grid = lambda meta: (triton.cdiv(m, meta["BLOCK_M"]) * triton.cdiv(n, meta["BLOCK_N"]),)
    _fp8_block_gemm_kernel[grid](
        a,
        a_scale,
        b,
        b_scale,
        out,
        m,
        n,
        k,
        a.stride(0),
        a.stride(1),
        a_scale.stride(0),
        a_scale.stride(1),
        b.stride(0),
        b.stride(1),
        b_scale.stride(0),
        b_scale.stride(1),
        out.stride(0),
        out.stride(1),
    )
    return out


if _HAS_TRITON:

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 128}, num_stages=3, num_warps=4),
            triton.Config({"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 128}, num_stages=3, num_warps=8),
            triton.Config({"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 128}, num_stages=4, num_warps=8),
            triton.Config({"BLOCK_M": 128, "BLOCK_N": 256, "BLOCK_K": 128}, num_stages=3, num_warps=8),
            triton.Config({"BLOCK_M": 64, "BLOCK_N": 256, "BLOCK_K": 128}, num_stages=3, num_warps=4),
        ],
        key=["N", "K"],
    )
    @triton.jit
    def _fp8_grouped_gemm_contiguous_kernel(
        a_ptr,
        as_ptr,
        b_ptr,
        bs_ptr,
        m_indices_ptr,
        c_ptr,
        M_total,
        N,
        K,
        stride_am,
        stride_ak,
        stride_asm,
        stride_ask,
        stride_bg,
        stride_bn,
        stride_bk,
        stride_bsg,
        stride_bsn,
        stride_bsk,
        stride_cm,
        stride_cn,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        # Every 128-row aligned block in `a` belongs to a single expert `m_indices[row]`.
        # With BLOCK_M in {64, 128}, all rows inside a tile share the same expert ID.
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        row_start = pid_m * BLOCK_M
        expert_id = tl.load(m_indices_ptr + row_start)
        if expert_id < 0:
            return

        offs_m = row_start + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, BLOCK_K)

        mask_m = offs_m < M_total
        mask_n = offs_n < N

        a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
        b_base = b_ptr + expert_id.to(tl.int64) * stride_bg
        b_ptrs = b_base + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn

        as_ptrs = as_ptr + offs_m * stride_asm
        bs_base = bs_ptr + expert_id.to(tl.int64) * stride_bsg
        bs_ptrs = bs_base + (offs_n // 128) * stride_bsn

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        num_k_blocks = K // BLOCK_K
        for kb in range(0, num_k_blocks):
            a_tile = tl.load(a_ptrs, mask=mask_m[:, None], other=0.0)
            b_tile = tl.load(b_ptrs, mask=mask_n[None, :], other=0.0)
            sa = tl.load(as_ptrs + kb * stride_ask, mask=mask_m, other=0.0)
            sb = tl.load(bs_ptrs + kb * stride_bsk, mask=mask_n, other=0.0)

            partial = tl.dot(a_tile, b_tile, out_dtype=tl.float32)
            acc += partial * (sa[:, None] * sb[None, :])

            a_ptrs += BLOCK_K * stride_ak
            b_ptrs += BLOCK_K * stride_bk

        c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
        tl.store(c_ptrs, acc.to(tl.bfloat16), mask=mask_m[:, None] & mask_n[None, :])

    @triton.jit
    def _fp8_grouped_gemm_tma_ws_kernel(
        a_desc,
        b_desc,
        c_ptr,
        as_ptr,
        bs_ptr,
        m_indices_ptr,
        M_total,
        N,
        K,
        stride_cm,
        stride_cn,
        stride_asm,
        stride_ask,
        stride_bsg,
        stride_bsn,
        stride_bsk,
        NUM_SMS: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """Blackwell persistent warp-specialized Host-TMA GroupedContiguous FP8 GEMM (exact FP32 scales)."""
        start_pid = tl.program_id(0)
        num_pid_m = tl.cdiv(M_total, BLOCK_M)
        # Trim trailing -1 padding blocks (from zero-sync permute upper bound) in L2 with zero CPU sync
        valid_pid_m = num_pid_m
        while valid_pid_m > 0 and tl.load(m_indices_ptr + (valid_pid_m - 1) * BLOCK_M) < 0:
            valid_pid_m -= 1

        num_pid_n = tl.cdiv(N, BLOCK_N)
        num_tiles = valid_pid_m * num_pid_n
        num_k = tl.cdiv(K, BLOCK_K)

        for tile_id in tl.range(start_pid, num_tiles, NUM_SMS, flatten=True, warp_specialize=True):
            pid_m = tile_id // num_pid_n
            pid_n = tile_id % num_pid_n
            offs_m = pid_m * BLOCK_M
            expert_id = tl.load(m_indices_ptr + offs_m)
            valid_e = expert_id >= 0
            safe_e = tl.maximum(expert_id, 0)

            offs_n = pid_n * BLOCK_N
            rm = offs_m + tl.arange(0, BLOCK_M)
            rn = offs_n + tl.arange(0, BLOCK_N)
            b_row_base = safe_e * N + offs_n
            n_blk = offs_n // 128

            acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
            for kb in tl.range(0, num_k, warp_specialize=True):
                offs_k = kb * BLOCK_K
                a_tile = a_desc.load([offs_m, offs_k])
                b_tile = b_desc.load([b_row_base, offs_k])
                sa = tl.load(as_ptr + rm * stride_asm + kb * stride_ask, mask=rm < M_total, other=0.0)
                partial = tl.dot(a_tile, tl.trans(b_tile), out_dtype=tl.float32)
                sb = tl.load(bs_ptr + safe_e.to(tl.int64) * stride_bsg + n_blk * stride_bsn + kb * stride_bsk)
                acc += partial * (sa[:, None] * sb)

            c_ptrs = c_ptr + rm[:, None] * stride_cm + rn[None, :] * stride_cn
            tl.store(c_ptrs, acc.to(tl.bfloat16), mask=valid_e & (rm[:, None] < M_total) & (rn[None, :] < N))


@register_kernel(
    op="fp8_grouped_gemm_contiguous",
    backend="triton",
    arches=("sm103", "sm100", "sm90"),
    dtypes=("fp8_e4m3",),
    phases=("prefill", "decode", "verify"),
    priority=90,
    graph_safe=True,
    source="LightOps native Triton Blackwell TMA WS exact FP32 block-scaled GroupedContiguous FP8 GEMM",
)
def fp8_grouped_gemm_contiguous_triton(
    a: torch.Tensor,
    a_scale: torch.Tensor,
    b: torch.Tensor,
    b_scale: torch.Tensor,
    m_indices: torch.Tensor,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    if not _HAS_TRITON:
        raise RuntimeError("Triton is not installed")
    m_total, k = a.shape
    g, n, _ = b.shape
    if out is None:
        out = torch.empty((m_total, n), dtype=torch.bfloat16, device=a.device)
    if m_total == 0:
        return out

    num_sms = _get_blackwell_tma_sms(a.device)
    if (
        num_sms > 0
        and m_total >= 512
        and (m_total % 128 == 0)
        and n >= 128
        and k >= 128
        and (k % 128 == 0)
        and (n % 128 == 0)
        and a.is_contiguous()
        and b.is_contiguous()
        and (a.data_ptr() % 16 == 0)
        and (b.data_ptr() % 16 == 0)
    ):
        b_2d = b.view(g * n, k)
        a_desc = _TritonTensorDescriptor.from_tensor(a, [128, 128])
        b_desc = _TritonTensorDescriptor.from_tensor(b_2d, [128, 128])
        _fp8_grouped_gemm_tma_ws_kernel[(num_sms,)](
            a_desc,
            b_desc,
            out,
            a_scale,
            b_scale,
            m_indices,
            m_total,
            n,
            k,
            out.stride(0),
            out.stride(1),
            a_scale.stride(0),
            a_scale.stride(1),
            b_scale.stride(0),
            b_scale.stride(1),
            b_scale.stride(2),
            NUM_SMS=num_sms,
            BLOCK_M=128,
            BLOCK_N=128,
            BLOCK_K=128,
            num_warps=8,
            num_stages=4,
        )
        return out

    grid = lambda meta: (triton.cdiv(m_total, meta["BLOCK_M"]), triton.cdiv(n, meta["BLOCK_N"]))
    _fp8_grouped_gemm_contiguous_kernel[grid](
        a,
        a_scale,
        b,
        b_scale,
        m_indices,
        out,
        m_total,
        n,
        k,
        a.stride(0),
        a.stride(1),
        a_scale.stride(0),
        a_scale.stride(1),
        b.stride(0),
        b.stride(1),
        b.stride(2),
        b_scale.stride(0),
        b_scale.stride(1),
        b_scale.stride(2),
        out.stride(0),
        out.stride(1),
    )
    return out
