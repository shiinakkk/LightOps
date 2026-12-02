from __future__ import annotations

import torch

from lightops.common.contract import TensorSpec, validate_tensor
from lightops.dispatch.router import dispatch

_GATE_UP_SPEC = TensorSpec(
    name="gate_up",
    ndim=2,
    dtypes=(torch.bfloat16, torch.float16, torch.float32),
    contiguous=True,
    last_dim_multiple=256,
)

_DTYPE_TAG = {
    torch.bfloat16: "bf16",
    torch.float16: "fp16",
    torch.float32: "fp32",
    torch.float8_e4m3fn: "fp8_e4m3",
}


def silu_and_mul_fp8_quant(
    gate_up: torch.Tensor,
    *,
    out_fp8: torch.Tensor | None = None,
    out_scale: torch.Tensor | None = None,
    phase: str = "decode",
    backend: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused SwiGLU (SiLU(gate) * up) + 1x128 dynamic FP8 E4M3 quantization."""
    validate_tensor(gate_up, _GATE_UP_SPEC)
    return dispatch(
        "silu_and_mul_fp8_quant",
        gate_up,
        out_fp8=out_fp8,
        out_scale=out_scale,
        phase=phase,
        dtype=_DTYPE_TAG.get(gate_up.dtype, "any"),
        num_tokens=gate_up.shape[0],
        backend=backend,
    )


def rms_norm(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    *,
    out: torch.Tensor | None = None,
    phase: str = "decode",
    backend: str | None = None,
) -> torch.Tensor:
    """RMSNorm."""
    return dispatch(
        "rms_norm",
        x,
        weight,
        eps=eps,
        out=out,
        phase=phase,
        dtype=_DTYPE_TAG.get(x.dtype, "any"),
        num_tokens=x.shape[0] if x.ndim >= 2 else 1,
        backend=backend,
    )
