from __future__ import annotations

import torch
import torch.nn.functional as F

from lightops.dispatch.registry import register_kernel

FP8_E4M3_MAX = 448.0
FP8_BLOCK_SIZE = 128


@register_kernel(
    op="silu_and_mul_fp8_quant",
    backend="reference",
    arches=("any",),
    dtypes=("any",),
    phases=("prefill", "decode"),
    priority=1,
    graph_safe=True,
    source="LightOps pure PyTorch golden reference",
)
def silu_and_mul_fp8_quant_ref(
    gate_up: torch.Tensor,
    out_fp8: torch.Tensor | None = None,
    out_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Golden reference for fused SwiGLU + 1x128 block-wise FP8 E4M3 quantization.

    Args:
        gate_up: [M, 2 * D] in bf16/fp16/fp32 (D divisible by 128).
    Returns:
        (out_fp8 [M, D] float8_e4m3fn, out_scale [M, D // 128] float32).
    """
    m, two_d = gate_up.shape
    d = two_d // 2
    if two_d != 2 * d or d % FP8_BLOCK_SIZE != 0:
        raise ValueError(f"Expected gate_up shape [M, 2*D] with D % 128 == 0, got {gate_up.shape}")

    gate, up = gate_up.float().chunk(2, dim=-1)
    y = F.silu(gate) * up
    y_grouped = y.view(m, d // FP8_BLOCK_SIZE, FP8_BLOCK_SIZE)
    amax = y_grouped.abs().amax(dim=-1).clamp(min=1e-12)
    scale = amax / FP8_E4M3_MAX
    q = (y_grouped / scale.unsqueeze(-1)).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX)
    q_fp8 = q.view(m, d).to(torch.float8_e4m3fn)

    if out_fp8 is not None:
        out_fp8.copy_(q_fp8)
        q_fp8 = out_fp8
    if out_scale is not None:
        out_scale.copy_(scale)
        scale = out_scale
    return q_fp8, scale


@register_kernel(
    op="rms_norm",
    backend="reference",
    arches=("any",),
    dtypes=("any",),
    phases=("prefill", "decode"),
    priority=1,
    graph_safe=True,
    source="LightOps pure PyTorch golden reference",
)
def rms_norm_ref(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    x_f = x.float()
    inv_rms = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + eps)
    y = (x_f * inv_rms).to(x.dtype) * weight
    if out is not None:
        out.copy_(y)
        return out
    return y
