from __future__ import annotations

import math

import torch

from lightops.dispatch.registry import register_kernel


@register_kernel(
    op="kda_recurrent_decode",
    backend="cuda",
    arches=("sm103", "sm100", "sm90"),
    dtypes=("bf16",),
    phases=("decode", "verify"),
    priority=95,
    graph_safe=True,
    source="LightOps native CUDA KDA recurrent decode (csrc/kernels/kda/kda_decode.cu)",
)
def kda_recurrent_decode_cuda(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b_gate: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    ssm_state: torch.Tensor,
    cache_indices: torch.Tensor,
    *,
    scale: float | None = None,
    safe_gate: bool = True,
    safe_gate_lower_bound: float = -5.0,
    beta_scale: float = 1.0,
    use_qk_l2norm: bool = True,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    import lightops._lightops_C  # noqa: F401

    if scale is None:
        scale = 1.0 / math.sqrt(q.shape[-1])
    if out is None:
        out = torch.empty_like(v)
    torch.ops._lightops_C.kda_recurrent_decode(
        q,
        k,
        v,
        a,
        b_gate,
        A_log,
        dt_bias,
        ssm_state,
        cache_indices,
        out,
        float(scale),
        bool(safe_gate),
        float(safe_gate_lower_bound),
        float(beta_scale),
        bool(use_qk_l2norm),
    )
    return out


@register_kernel(
    op="causal_conv1d_update",
    backend="cuda",
    arches=("sm103", "sm100", "sm90"),
    dtypes=("bf16",),
    phases=("decode", "verify"),
    priority=95,
    graph_safe=True,
    source="LightOps native CUDA causal conv1d update (csrc/kernels/kda/kda_decode.cu)",
)
def causal_conv1d_update_cuda(
    x: torch.Tensor,
    conv_state: torch.Tensor,
    weight: torch.Tensor,
    cache_indices: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    apply_silu: bool = True,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    import lightops._lightops_C  # noqa: F401

    if out is None:
        out = torch.empty_like(x)
    w = weight.squeeze(1).contiguous() if weight.ndim == 3 else weight
    torch.ops._lightops_C.causal_conv1d_update(
        x, conv_state, w, bias, cache_indices, out, bool(apply_silu)
    )
    return out
