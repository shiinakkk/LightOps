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
    out_fp8: torch.Tensor | None = None,
    out_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    m, two_d = gate_up.shape
    d = two_d // 2
    num_groups = d // 128

    if out_fp8 is None:
        out_fp8 = torch.empty((m, d), dtype=torch.float8_e4m3fn, device=gate_up.device)
    if out_scale is None:
        out_scale = torch.empty((m, num_groups), dtype=torch.float32, device=gate_up.device)
    if m == 0:
        return out_fp8, out_scale

    grid = (m, num_groups)
    _silu_and_mul_fp8_quant_kernel[grid](
        gate_up,
        out_fp8,
        out_scale,
        gate_up.stride(0),
        out_fp8.stride(0),
        out_scale.stride(0),
        D=d,
    )
    return out_fp8, out_scale
