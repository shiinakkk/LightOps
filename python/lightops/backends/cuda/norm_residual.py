from __future__ import annotations

import torch

from lightops.dispatch.registry import register_kernel


@register_kernel(
    op="silu_and_mul_fp8_quant",
    backend="cuda",
    arches=("sm103", "sm100", "sm90"),
    dtypes=("bf16",),
    phases=("prefill", "decode"),
    priority=90,
    graph_safe=True,
    source="LightOps native CUDA kernel (csrc/kernels/norm_residual/silu_and_mul_fp8_quant.cu)",
)
def silu_and_mul_fp8_quant_cuda(
    gate_up: torch.Tensor,
    out_fp8: torch.Tensor | None = None,
    out_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    import lightops._lightops_C  # noqa: F401

    m, two_d = gate_up.shape
    d = two_d // 2
    if out_fp8 is None:
        out_fp8 = torch.empty((m, d), dtype=torch.float8_e4m3fn, device=gate_up.device)
    if out_scale is None:
        out_scale = torch.empty((m, d // 128), dtype=torch.float32, device=gate_up.device)
    torch.ops._lightops_C.silu_and_mul_fp8_quant(gate_up, out_fp8, out_scale)
    return out_fp8, out_scale
