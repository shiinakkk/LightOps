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

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 128, "GROUP_M": 8}, num_stages=3, num_warps=4),
            triton.Config({"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 128, "GROUP_M": 8}, num_stages=3, num_warps=8),
            triton.Config({"BLOCK_M": 128, "BLOCK_N": 256, "BLOCK_K": 128, "GROUP_M": 8}, num_stages=3, num_warps=8),
            triton.Config({"BLOCK_M": 32, "BLOCK_N": 128, "BLOCK_K": 128, "GROUP_M": 8}, num_stages=4, num_warps=4),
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


@register_kernel(
    op="fp8_block_gemm",
    backend="triton",
    arches=("sm103", "sm100", "sm90"),
    dtypes=("fp8_e4m3",),
    phases=("prefill", "decode", "verify"),
    priority=80,
    graph_safe=True,
    source="LightOps native Triton block-scaled FP8 GEMM (1x128 / 128x128)",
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
