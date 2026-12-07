from __future__ import annotations

import torch

from lightops.common.contract import TensorSpec, validate_tensor
from lightops.dispatch.router import dispatch
from lightops.ops.isa import OpISASpec, register_isa

register_isa(
    OpISASpec(
        name="silu_and_mul_fp8_quant",
        domain="norm_residual",
        supported_dtypes=("bf16", "fp16"),
        fuses_from=("silu_and_mul", "fp8_dynamic_quant"),
        shape_infer=lambda x_shape: (
            (x_shape[0], x_shape[1] // 2),
            (x_shape[0], (x_shape[1] // 2) // 128),
        ),
    )
)

register_isa(
    OpISASpec(
        name="rms_norm",
        domain="norm_residual",
        supported_dtypes=("bf16", "fp16", "fp32"),
        shape_infer=lambda x_shape, w_shape: (x_shape,),
    )
)

register_isa(
    OpISASpec(
        name="mhc4_pre_norm_fp8_quant",
        domain="norm_residual",
        supported_dtypes=("bf16",),
        fuses_from=("mhc4_pre", "rms_norm", "fp8_dynamic_quant"),
    )
)

register_isa(
    OpISASpec(
        name="mhc4_post_expand",
        domain="norm_residual",
        supported_dtypes=("bf16",),
    )
)
register_isa(
    OpISASpec(
        name="mhc4_post_pre_norm_fp8_quant",
        domain="norm_residual",
        supported_dtypes=("bf16",),
        fuses_from=("mhc4_post_expand", "mhc4_pre_norm_fp8_quant"),
    )
)
register_isa(
    OpISASpec(name="mhc4_pre", domain="norm_residual", supported_dtypes=("bf16",))
)
register_isa(
    OpISASpec(name="silu_and_mul", domain="norm_residual", supported_dtypes=("bf16", "fp16"))
)
register_isa(
    OpISASpec(name="fp8_dynamic_quant", domain="quant", supported_dtypes=("bf16", "fp16"))
)
register_isa(
    OpISASpec(
        name="fused_rms_norm_fp8_quant",
        domain="norm_residual",
        supported_dtypes=("bf16",),
        fuses_from=("rms_norm", "fp8_dynamic_quant"),
    )
)
register_isa(
    OpISASpec(
        name="rms_norm_gated",
        domain="norm_residual",
        supported_dtypes=("bf16", "fp16", "fp32"),
        fuses_from=("rms_norm", "sigmoid", "mul"),
    )
)
register_isa(
    OpISASpec(
        name="layer_norm",
        domain="norm_residual",
        supported_dtypes=("bf16", "fp16", "fp32"),
    )
)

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


def silu_and_mul(
    gate_up: torch.Tensor,
    *,
    swiglu_limit: float | None = None,
    out: torch.Tensor | None = None,
    phase: str = "decode",
    backend: str | None = None,
) -> torch.Tensor:
    """Unfused SwiGLU activation: SiLU(gate) * up (with optional swiglu_limit clamp)."""
    return dispatch(
        "silu_and_mul",
        gate_up,
        swiglu_limit=swiglu_limit,
        out=out,
        phase=phase,
        dtype=_DTYPE_TAG.get(gate_up.dtype, "any"),
        num_tokens=gate_up.shape[0] if gate_up.ndim >= 2 else 1,
        backend=backend,
    )


def mhc4_pre(
    residual: torch.Tensor,
    hc_fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    *,
    rms_eps: float = 1e-6,
    hc_pre_eps: float = 1e-6,
    hc_sinkhorn_eps: float = 1e-6,
    post_mult: float = 2.0,
    sinkhorn_iters: int = 20,
    workspace: object | None = None,
    phase: str = "decode",
    backend: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Unfused 4-stream mHC pre-projection + Sinkhorn-20 -> (layer_in, post_mix, comb_mix)."""
    return dispatch(
        "mhc4_pre",
        residual,
        hc_fn,
        hc_scale,
        hc_base,
        rms_eps=rms_eps,
        hc_pre_eps=hc_pre_eps,
        hc_sinkhorn_eps=hc_sinkhorn_eps,
        post_mult=post_mult,
        sinkhorn_iters=sinkhorn_iters,
        workspace=workspace,
        phase=phase,
        dtype=_DTYPE_TAG.get(residual.dtype, "any"),
        num_tokens=residual.shape[0],
        backend=backend,
    )


def silu_and_mul_fp8_quant(
    gate_up: torch.Tensor,
    *,
    masked_m: torch.Tensor | None = None,
    out_fp8: torch.Tensor | None = None,
    out_scale: torch.Tensor | None = None,
    phase: str = "decode",
    backend: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused SwiGLU (SiLU(gate) * up) + 1x128 dynamic FP8 E4M3 quantization (2D or masked 3D)."""
    if masked_m is None:
        validate_tensor(gate_up, _GATE_UP_SPEC)
    return dispatch(
        "silu_and_mul_fp8_quant",
        gate_up,
        masked_m=masked_m,
        out_fp8=out_fp8,
        out_scale=out_scale,
        phase=phase,
        dtype=_DTYPE_TAG.get(gate_up.dtype, "any"),
        num_tokens=gate_up.shape[0] if masked_m is None else gate_up.shape[0] * gate_up.shape[1],
        backend=backend,
    )


def fp8_dynamic_quant(
    x: torch.Tensor,
    *,
    out_fp8: torch.Tensor | None = None,
    out_scale: torch.Tensor | None = None,
    phase: str = "decode",
    backend: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dynamic per-token 1x128 FP8 E4M3 quantization."""
    return dispatch(
        "fp8_dynamic_quant",
        x,
        out_fp8=out_fp8,
        out_scale=out_scale,
        phase=phase,
        dtype=_DTYPE_TAG.get(x.dtype, "bf16"),
        num_tokens=x.shape[0] if x.ndim >= 2 else 1,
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


def fused_rms_norm_fp8_quant(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    *,
    return_bf16: bool = True,
    out_bf16: torch.Tensor | None = None,
    out_fp8: torch.Tensor | None = None,
    out_scale: torch.Tensor | None = None,
    phase: str = "decode",
    backend: str | None = None,
) -> tuple[torch.Tensor | None, torch.Tensor, torch.Tensor]:
    """Fused RMSNorm + dynamic 1x128 FP8 E4M3 quantization in a single kernel."""
    return dispatch(
        "fused_rms_norm_fp8_quant",
        x,
        weight,
        eps=eps,
        return_bf16=return_bf16,
        out_bf16=out_bf16,
        out_fp8=out_fp8,
        out_scale=out_scale,
        phase=phase,
        dtype=_DTYPE_TAG.get(x.dtype, "bf16"),
        num_tokens=x.shape[0] if x.ndim >= 2 else 1,
        backend=backend,
    )


def rms_norm_gated(
    x: torch.Tensor,
    weight: torch.Tensor,
    gate: torch.Tensor,
    eps: float = 1e-6,
    *,
    out: torch.Tensor | None = None,
    phase: str = "decode",
    backend: str | None = None,
) -> torch.Tensor:
    """Fused RMSNorm(x, weight, eps) * sigmoid(gate) in a single kernel."""
    return dispatch(
        "rms_norm_gated",
        x,
        weight,
        gate,
        eps=eps,
        out=out,
        phase=phase,
        dtype=_DTYPE_TAG.get(x.dtype, "bf16"),
        num_tokens=x.shape[0] if x.ndim >= 2 else 1,
        backend=backend,
    )


def layer_norm(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    eps: float = 1e-5,
    *,
    out: torch.Tensor | None = None,
    phase: str = "decode",
    backend: str | None = None,
) -> torch.Tensor:
    """Native LayerNorm (eliminates at::native::vectorized_layer_norm)."""
    return dispatch(
        "layer_norm",
        x,
        weight,
        bias=bias,
        eps=eps,
        out=out,
        phase=phase,
        dtype=_DTYPE_TAG.get(x.dtype, "bf16"),
        num_tokens=x.shape[0] if x.ndim >= 2 else 1,
        backend=backend,
    )


def mhc4_post_expand(
    residual: torch.Tensor,
    branch_out: torch.Tensor,
    post_mix: torch.Tensor,
    comb_mix: torch.Tensor,
    *,
    out_residual: torch.Tensor | None = None,
    phase: str = "decode",
    backend: str | None = None,
) -> torch.Tensor:
    """4-stream mHC residual combination + branch output expansion."""
    return dispatch(
        "mhc4_post_expand",
        residual,
        branch_out,
        post_mix,
        comb_mix,
        out_residual=out_residual,
        phase=phase,
        dtype=_DTYPE_TAG.get(residual.dtype, "any"),
        num_tokens=residual.shape[0],
        backend=backend,
    )


def mhc4_pre_norm_fp8_quant(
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
    workspace: object | None = None,
    y_bf16: torch.Tensor | None = None,
    post_mix: torch.Tensor | None = None,
    comb_mix: torch.Tensor | None = None,
    y_fp8: torch.Tensor | None = None,
    y_scale: torch.Tensor | None = None,
    phase: str = "decode",
    backend: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Fused 4-stream mHC pre-projection + Sinkhorn-20 + RMSNorm + optional 1x128 FP8 quant."""
    return dispatch(
        "mhc4_pre_norm_fp8_quant",
        residual,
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
        y_bf16=y_bf16,
        post_mix=post_mix,
        comb_mix=comb_mix,
        y_fp8=y_fp8,
        y_scale=y_scale,
        phase=phase,
        dtype=_DTYPE_TAG.get(residual.dtype, "any"),
        num_tokens=residual.shape[0],
        backend=backend,
    )


def mhc4_post_pre_norm_fp8_quant(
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
    phase: str = "decode",
    backend: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Cross-layer fused mHC4 post-expand (sublayer i) + pre-norm-FP8-quant (sublayer i+1)."""
    return dispatch(
        "mhc4_post_pre_norm_fp8_quant",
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
        phase=phase,
        dtype=_DTYPE_TAG.get(residual.dtype, "any"),
        num_tokens=residual.shape[0],
        backend=backend,
    )
