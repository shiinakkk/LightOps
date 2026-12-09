from __future__ import annotations

import torch

from lightops.common.triton_utils import configure_triton_cache, is_triton_available
from lightops.dispatch.registry import register_kernel
from lightops.primitives.triton.fp8_quant import quant_1x128_fp8_e4m3_block

if is_triton_available():
    import triton
    import triton.language as tl

    configure_triton_cache()

    @triton.jit
    def _silu_and_mul_fp8_quant_kernel(
        gate_up_ptr,
        out_fp8_ptr,
        out_scale_ptr,
        stride_in_m,
        stride_out_m,
        stride_scale_m,
        D: tl.constexpr,
    ):
        row = tl.program_id(0)
        group = tl.program_id(1)
        offs = group * 128 + tl.arange(0, 128)

        g = tl.load(gate_up_ptr + row * stride_in_m + offs).to(tl.float32)
        u = tl.load(gate_up_ptr + row * stride_in_m + D + offs).to(tl.float32)
        y = (g * tl.sigmoid(g)) * u

        q, scale = quant_1x128_fp8_e4m3_block(y)

        tl.store(out_fp8_ptr + row * stride_out_m + offs, q)
        tl.store(out_scale_ptr + row * stride_scale_m + group, scale)

    @triton.jit
    def _mhc4_sinkhorn_mix_norm_fp8_kernel(
        res_ptr,         # [M, 4, H] bf16
        mixes_raw_ptr,   # [M, 24] bf16 (pre-computed via Tensor Core GEMM res @ hc_fn^T)
        hc_scale_ptr,    # [3] fp32
        hc_base_ptr,     # [24] fp32
        norm_w_ptr,      # [H] bf16
        y_bf16_ptr,      # [M, H] bf16
        post_mix_ptr,    # [M, 4] fp32
        comb_mix_ptr,    # [M, 4, 4] fp32
        y_fp8_ptr,       # [M, H] fp8_e4m3 (optional)
        y_scale_ptr,     # [M, H // 128] fp32 (optional)
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        post_mult,
        norm_eps,
        H: tl.constexpr,
        NUM_G: tl.constexpr,
        SINKHORN_ITERS: tl.constexpr,
        QUANTIZE_FP8: tl.constexpr,
    ):
        """Single-pass large-M Prefill mHC4 Sinkhorn-20 + Stream Mix + RMSNorm + 1x128 FP8 quant."""
        m = tl.program_id(0).to(tl.int64)
        offs_g = tl.arange(0, NUM_G)
        offs_b = tl.arange(0, 128)
        offs_h = offs_g[:, None] * 128 + offs_b[None, :]  # [NUM_G, 128]

        res_base = res_ptr + m * (4 * H)
        # Keep the 4 residual streams in BF16 registers (32KB vs 64KB FP32) to eliminate spilling
        r0_bf = tl.load(res_base + 0 * H + offs_h)
        r1_bf = tl.load(res_base + 1 * H + offs_h)
        r2_bf = tl.load(res_base + 2 * H + offs_h)
        r3_bf = tl.load(res_base + 3 * H + offs_h)

        r0_f = r0_bf.to(tl.float32)
        sum_sq_4h = tl.sum(r0_f * r0_f)
        r1_f = r1_bf.to(tl.float32)
        sum_sq_4h += tl.sum(r1_f * r1_f)
        r2_f = r2_bf.to(tl.float32)
        sum_sq_4h += tl.sum(r2_f * r2_f)
        r3_f = r3_bf.to(tl.float32)
        sum_sq_4h += tl.sum(r3_f * r3_f)
        rms_inv = tl.math.rsqrt(sum_sq_4h / (4.0 * H) + rms_eps)

        mix_base = mixes_raw_ptr + m * 24
        s0 = tl.load(hc_scale_ptr + 0).to(tl.float32)
        s1 = tl.load(hc_scale_ptr + 1).to(tl.float32)
        s2 = tl.load(hc_scale_ptr + 2).to(tl.float32)

        # Pre-mix scalars (4 streams)
        p0 = tl.sigmoid(tl.load(mix_base + 0).to(tl.float32) * rms_inv * s0 + tl.load(hc_base_ptr + 0)) + hc_pre_eps
        p1 = tl.sigmoid(tl.load(mix_base + 1).to(tl.float32) * rms_inv * s0 + tl.load(hc_base_ptr + 1)) + hc_pre_eps
        p2 = tl.sigmoid(tl.load(mix_base + 2).to(tl.float32) * rms_inv * s0 + tl.load(hc_base_ptr + 2)) + hc_pre_eps
        p3 = tl.sigmoid(tl.load(mix_base + 3).to(tl.float32) * rms_inv * s0 + tl.load(hc_base_ptr + 3)) + hc_pre_eps

        # Post-mix (4 streams)
        offs_4 = tl.arange(0, 4)
        raw_post = tl.load(mix_base + 4 + offs_4).to(tl.float32) * rms_inv * s1 + tl.load(hc_base_ptr + 4 + offs_4)
        tl.store(post_mix_ptr + m * 4 + offs_4, tl.sigmoid(raw_post) * post_mult)

        # 4x4 Sinkhorn-Knopp combine matrix
        offs_rc = offs_4[:, None] * 4 + offs_4[None, :]
        cm = tl.load(mix_base + 8 + offs_rc).to(tl.float32) * rms_inv * s2 + tl.load(hc_base_ptr + 8 + offs_rc)
        cm = cm - tl.max(cm, axis=1)[:, None]
        cm = tl.exp(cm)
        cm = cm / tl.sum(cm, axis=1)[:, None] + hc_sinkhorn_eps
        cm = cm / (tl.sum(cm, axis=0)[None, :] + hc_sinkhorn_eps)
        for _ in tl.static_range(SINKHORN_ITERS - 1):
            cm = cm / (tl.sum(cm, axis=1)[:, None] + hc_sinkhorn_eps)
            cm = cm / (tl.sum(cm, axis=0)[None, :] + hc_sinkhorn_eps)
        tl.store(comb_mix_ptr + m * 16 + offs_rc, cm)

        # Stream mix + RMSNorm + optional 1x128 FP8 quant (zero 2nd read of residual!)
        h_mix = (
            p0 * r0_bf.to(tl.float32)
            + p1 * r1_bf.to(tl.float32)
            + p2 * r2_bf.to(tl.float32)
            + p3 * r3_bf.to(tl.float32)
        )
        inv_norm = tl.math.rsqrt(tl.sum(h_mix * h_mix) / H + norm_eps)
        nw = tl.load(norm_w_ptr + offs_h).to(tl.float32)
        y = h_mix * inv_norm * nw
        tl.store(y_bf16_ptr + m * H + offs_h, y.to(tl.bfloat16))

        if QUANTIZE_FP8:
            amax = tl.max(tl.abs(y), axis=1)  # [NUM_G]
            scale = tl.maximum(amax, 1e-12) / 448.0
            q = tl.clamp(y / scale[:, None], -448.0, 448.0).to(tl.float8e4nv)
            tl.store(y_scale_ptr + m * NUM_G + offs_g, scale)
            tl.store(y_fp8_ptr + m * H + offs_h, q)

    @triton.jit
    def _rms_norm_kernel(
        x_ptr,
        w_ptr,
        out_ptr,
        stride_m,
        stride_out_m,
        D,
        eps,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0)
        x_row = x_ptr + row * stride_m
        out_row = out_ptr + row * stride_out_m

        if D <= BLOCK_D:
            offs = tl.arange(0, BLOCK_D)
            mask = offs < D
            x = tl.load(x_row + offs, mask=mask, other=0.0)
            x_f = x.to(tl.float32)
            mean_sq = tl.sum(x_f * x_f, axis=0) / D
            inv_rms = tl.math.rsqrt(mean_sq + eps)
            w = tl.load(w_ptr + offs, mask=mask, other=1.0)
            y = (x_f * inv_rms).to(x.dtype) * w
            tl.store(out_row + offs, y, mask=mask)
        else:
            acc = tl.zeros([BLOCK_D], dtype=tl.float32)
            for start in range(0, D, BLOCK_D):
                offs = start + tl.arange(0, BLOCK_D)
                mask = offs < D
                x_f = tl.load(x_row + offs, mask=mask, other=0.0).to(tl.float32)
                acc += x_f * x_f
            inv_rms = tl.math.rsqrt(tl.sum(acc, axis=0) / D + eps)
            for start in range(0, D, BLOCK_D):
                offs = start + tl.arange(0, BLOCK_D)
                mask = offs < D
                x = tl.load(x_row + offs, mask=mask, other=0.0)
                w = tl.load(w_ptr + offs, mask=mask, other=1.0)
                y = (x.to(tl.float32) * inv_rms).to(x.dtype) * w
                tl.store(out_row + offs, y, mask=mask)


@register_kernel(
    op="rms_norm",
    backend="triton",
    arches=("sm103", "sm100", "sm90"),
    dtypes=("bf16", "fp16", "fp32"),
    phases=("prefill", "decode", "verify"),
    priority=75,
    graph_safe=True,
    source="LightOps native Triton RMSNorm kernel",
)
def rms_norm_triton(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    orig_shape = x.shape
    d = orig_shape[-1]
    x_2d = x.contiguous().view(-1, d)
    m = x_2d.shape[0]
    w = weight.contiguous().view(-1)

    res = out if out is not None else torch.empty_like(x)
    out_2d = res.view(-1, d) if res.is_contiguous() else torch.empty_like(x_2d)
    if m == 0:
        return res

    block_d = min(8192, max(128, triton.next_power_of_2(d)))
    _rms_norm_kernel[(m,)](
        x_2d,
        w,
        out_2d,
        x_2d.stride(0),
        out_2d.stride(0),
        d,
        float(eps),
        BLOCK_D=block_d,
    )
    if out is not None and not res.is_contiguous():
        out.copy_(out_2d.view(orig_shape))
        return out
    return res


def mhc4_pre_norm_fp8_quant_prefill_triton(
    residual: torch.Tensor,
    hc_fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    norm_weight: torch.Tensor,
    *,
    rms_eps: float = 1e-6,
    hc_pre_eps: float = 1e-6,
    hc_sinkhorn_eps: float = 1e-6,
    post_mult: float = 2.0,
    sinkhorn_iters: int = 20,
    norm_eps: float = 1e-5,
    quantize_fp8: bool = True,
    y_bf16: torch.Tensor | None = None,
    post_mix: torch.Tensor | None = None,
    comb_mix: torch.Tensor | None = None,
    y_fp8: torch.Tensor | None = None,
    y_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Large-M Prefill mHC4: Tensor Core projection + single-pass Triton Sinkhorn/Norm/FP8."""
    m, _, h = residual.shape
    dev = residual.device
    num_g = h // 128

    if y_bf16 is None:
        y_bf16 = torch.empty((m, h), dtype=torch.bfloat16, device=dev)
    if post_mix is None:
        post_mix = torch.empty((m, 4), dtype=torch.float32, device=dev)
    if comb_mix is None:
        comb_mix = torch.empty((m, 4, 4), dtype=torch.float32, device=dev)
    if quantize_fp8:
        if y_fp8 is None:
            y_fp8 = torch.empty((m, h), dtype=torch.float8_e4m3fn, device=dev)
        if y_scale is None:
            y_scale = torch.empty((m, num_g), dtype=torch.float32, device=dev)
    else:
        y_fp8 = None
        y_scale = None

    if m == 0:
        return y_bf16, post_mix, comb_mix, y_fp8, y_scale

    res_c = residual if residual.is_contiguous() else residual.contiguous()
    hc_sc_f = hc_scale if (hc_scale.dtype == torch.float32 and hc_scale.is_contiguous()) else hc_scale.float().contiguous()
    hc_bs_f = hc_base if (hc_base.dtype == torch.float32 and hc_base.is_contiguous()) else hc_base.float().contiguous()
    nw_c = norm_weight if norm_weight.is_contiguous() else norm_weight.contiguous()
    mixes_raw = torch.mm(res_c.view(m, 4 * h), hc_fn.t())
    _mhc4_sinkhorn_mix_norm_fp8_kernel[(m,)](
        res_c,
        mixes_raw,
        hc_sc_f,
        hc_bs_f,
        nw_c,
        y_bf16,
        post_mix,
        comb_mix,
        y_fp8 if quantize_fp8 else y_bf16,
        y_scale if quantize_fp8 else post_mix,
        float(rms_eps),
        float(hc_pre_eps),
        float(hc_sinkhorn_eps),
        float(post_mult),
        float(norm_eps),
        H=h,
        NUM_G=num_g,
        SINKHORN_ITERS=int(sinkhorn_iters),
        QUANTIZE_FP8=bool(quantize_fp8),
        num_warps=4,
    )
    return y_bf16, post_mix, comb_mix, y_fp8, y_scale


@register_kernel(
    op="mhc4_post_pre_norm_fp8_quant",
    backend="triton",
    arches=("sm103", "sm100", "sm90"),
    dtypes=("bf16",),
    phases=("prefill", "decode", "verify"),
    priority=80,
    graph_safe=True,
    source="LightOps native Triton large-M prefill mHC4 post + pre-norm-FP8 (delegates small-M to CUDA)",
)
def mhc4_post_pre_norm_fp8_quant_triton(
    residual: torch.Tensor,
    branch_out: torch.Tensor,
    prev_post_mix: torch.Tensor,
    prev_comb_mix: torch.Tensor,
    hc_fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    norm_weight: torch.Tensor,
    *,
    rms_eps: float = 1e-6,
    hc_pre_eps: float = 1e-6,
    hc_sinkhorn_eps: float = 1e-6,
    post_mult: float = 2.0,
    sinkhorn_iters: int = 20,
    norm_eps: float = 1e-5,
    quantize_fp8: bool = True,
    workspace: object | None = None,
    out_residual: torch.Tensor | None = None,
    y_bf16: torch.Tensor | None = None,
    post_mix: torch.Tensor | None = None,
    comb_mix: torch.Tensor | None = None,
    y_fp8: torch.Tensor | None = None,
    y_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    import lightops._lightops_C  # noqa: F401

    m, _, h = residual.shape
    if m > 32 and h <= 4096 and (h % 128 == 0) and ((h // 128) & ((h // 128) - 1)) == 0:
        if out_residual is None:
            out_residual = torch.empty_like(residual)
        torch.ops._lightops_C.mhc4_post_expand(
            residual, branch_out, prev_post_mix, prev_comb_mix, out_residual
        )
        yb, pm, cm, yf, ys = mhc4_pre_norm_fp8_quant_prefill_triton(
            out_residual,
            hc_fn,
            hc_scale,
            hc_base,
            norm_weight,
            rms_eps=rms_eps,
            hc_pre_eps=hc_pre_eps,
            hc_sinkhorn_eps=hc_sinkhorn_eps,
            post_mult=post_mult,
            sinkhorn_iters=sinkhorn_iters,
            norm_eps=norm_eps,
            quantize_fp8=quantize_fp8,
            y_bf16=y_bf16,
            post_mix=post_mix,
            comb_mix=comb_mix,
            y_fp8=y_fp8,
            y_scale=y_scale,
        )
        return out_residual, yb, pm, cm, yf, ys

    from lightops.backends.cuda.norm_residual import mhc4_post_pre_norm_fp8_quant_cuda

    return mhc4_post_pre_norm_fp8_quant_cuda(
        residual,
        branch_out,
        prev_post_mix,
        prev_comb_mix,
        hc_fn,
        hc_scale,
        hc_base,
        norm_weight,
        rms_eps=rms_eps,
        hc_pre_eps=hc_pre_eps,
        hc_sinkhorn_eps=hc_sinkhorn_eps,
        post_mult=post_mult,
        sinkhorn_iters=sinkhorn_iters,
        norm_eps=norm_eps,
        quantize_fp8=quantize_fp8,
        workspace=workspace,
        out_residual=out_residual,
        y_bf16=y_bf16,
        post_mix=post_mix,
        comb_mix=comb_mix,
        y_fp8=y_fp8,
        y_scale=y_scale,
    )


@register_kernel(
    op="silu_and_mul_fp8_quant",
    backend="triton",
    arches=("sm103", "sm100", "sm90"),
    dtypes=("bf16", "fp16"),
    phases=("prefill", "decode", "verify"),
    priority=60,
    graph_safe=True,
    source="LightOps Triton rewrite reusing primitives.triton.fp8_quant (inspired by sgl-kernel)",
)
def silu_and_mul_fp8_quant_triton(
    gate_up: torch.Tensor,
    masked_m: torch.Tensor | None = None,
    out_fp8: torch.Tensor | None = None,
    out_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    del masked_m
    orig_prefix = gate_up.shape[:-1]
    two_d = gate_up.shape[-1]
    d = two_d // 2
    m = gate_up.numel() // two_d
    num_groups = d // 128

    gu_2d = gate_up.reshape(m, two_d)
    if out_fp8 is None:
        out_fp8 = torch.empty((*orig_prefix, d), dtype=torch.float8_e4m3fn, device=gate_up.device)
    if out_scale is None:
        out_scale = torch.empty((*orig_prefix, num_groups), dtype=torch.float32, device=gate_up.device)
    if m == 0:
        return out_fp8, out_scale

    of_2d = out_fp8.view(m, d)
    os_2d = out_scale.view(m, num_groups)
    grid = (m, num_groups)
    _silu_and_mul_fp8_quant_kernel[grid](
        gu_2d,
        of_2d,
        os_2d,
        gu_2d.stride(0),
        of_2d.stride(0),
        os_2d.stride(0),
        D=d,
    )
    return out_fp8, out_scale
