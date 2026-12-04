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


@register_kernel(
    op="silu_and_mul_fp8_quant",
    backend="triton",
    arches=("sm103", "sm100", "sm90"),
    dtypes=("bf16", "fp16"),
    phases=("prefill", "decode"),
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
