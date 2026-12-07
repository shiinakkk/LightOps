from __future__ import annotations

import torch
import torch.nn.functional as F

from lightops.dispatch.registry import register_kernel

FP8_E4M3_MAX = 448.0
FP8_BLOCK_SIZE = 128


@register_kernel(
    op="silu_and_mul",
    backend="reference",
    arches=("any",),
    dtypes=("any",),
    phases=("prefill", "decode", "verify"),
    priority=1,
    graph_safe=True,
    source="LightOps pure PyTorch SwiGLU reference",
)
def silu_and_mul_ref(
    gate_up: torch.Tensor,
    *,
    swiglu_limit: float | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    gate, up = gate_up.float().chunk(2, dim=-1)
    y = F.silu(gate) * up
    if swiglu_limit is not None:
        y = y.clamp(-swiglu_limit, swiglu_limit)
    res = y.to(gate_up.dtype)
    if out is not None:
        out.copy_(res)
        return out
    return res


@register_kernel(
    op="silu_and_mul_fp8_quant",
    backend="reference",
    arches=("any",),
    dtypes=("any",),
    phases=("prefill", "decode", "verify"),
    priority=1,
    graph_safe=True,
    source="LightOps pure PyTorch golden reference",
)
def silu_and_mul_fp8_quant_ref(
    gate_up: torch.Tensor,
    masked_m: torch.Tensor | None = None,
    out_fp8: torch.Tensor | None = None,
    out_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Golden reference for fused SwiGLU + 1x128 block-wise FP8 E4M3 quantization."""
    del masked_m
    orig_prefix = gate_up.shape[:-1]
    two_d = gate_up.shape[-1]
    d = two_d // 2
    if two_d != 2 * d or d % FP8_BLOCK_SIZE != 0:
        raise ValueError(f"Expected gate_up shape [..., 2*D] with D % 128 == 0, got {gate_up.shape}")
    m = gate_up.numel() // two_d

    gate, up = gate_up.reshape(m, two_d).float().chunk(2, dim=-1)
    y = F.silu(gate) * up
    y_grouped = y.view(m, d // FP8_BLOCK_SIZE, FP8_BLOCK_SIZE)
    amax = y_grouped.abs().amax(dim=-1).clamp(min=1e-12)
    scale = (amax / FP8_E4M3_MAX).view(*orig_prefix, d // FP8_BLOCK_SIZE)
    q = (y_grouped / (amax / FP8_E4M3_MAX).unsqueeze(-1)).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX)
    q_fp8 = q.view(*orig_prefix, d).to(torch.float8_e4m3fn)

    if out_fp8 is not None:
        out_fp8.copy_(q_fp8)
        q_fp8 = out_fp8
    if out_scale is not None:
        out_scale.copy_(scale)
        scale = out_scale
    return q_fp8, scale


@register_kernel(
    op="fp8_dynamic_quant",
    backend="reference",
    arches=("any",),
    dtypes=("any",),
    phases=("prefill", "decode", "verify"),
    priority=1,
    graph_safe=True,
    source="LightOps pure PyTorch 1x128 FP8 dynamic quantization reference",
)
def fp8_dynamic_quant_ref(
    x: torch.Tensor,
    out_fp8: torch.Tensor | None = None,
    out_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    orig_prefix = x.shape[:-1]
    d = x.shape[-1]
    m = x.numel() // d
    x_g = x.reshape(m, d // FP8_BLOCK_SIZE, FP8_BLOCK_SIZE).float()
    amax = x_g.abs().amax(dim=-1).clamp(min=1e-12)
    sc = (amax / FP8_E4M3_MAX).view(*orig_prefix, d // FP8_BLOCK_SIZE)
    q = (x_g / (amax / FP8_E4M3_MAX).unsqueeze(-1)).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).view(*orig_prefix, d).to(torch.float8_e4m3fn)
    if out_fp8 is not None:
        out_fp8.copy_(q)
        q = out_fp8
    if out_scale is not None:
        out_scale.copy_(sc)
        sc = out_scale
    return q, sc


@register_kernel(
    op="rms_norm",
    backend="reference",
    arches=("any",),
    dtypes=("any",),
    phases=("prefill", "decode", "verify"),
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


@register_kernel(
    op="fused_rms_norm_fp8_quant",
    backend="reference",
    arches=("any",),
    dtypes=("any",),
    phases=("prefill", "decode", "verify"),
    priority=1,
    graph_safe=True,
    source="LightOps pure PyTorch golden reference",
)
def fused_rms_norm_fp8_quant_ref(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    *,
    return_bf16: bool = True,
    out_bf16: torch.Tensor | None = None,
    out_fp8: torch.Tensor | None = None,
    out_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor | None, torch.Tensor, torch.Tensor]:
    y = rms_norm_ref(x, weight, eps=eps, out=out_bf16 if return_bf16 else None)
    q, s = fp8_dynamic_quant_ref(y, out_fp8=out_fp8, out_scale=out_scale)
    return (y if return_bf16 else None), q, s


@register_kernel(
    op="rms_norm_gated",
    backend="reference",
    arches=("any",),
    dtypes=("any",),
    phases=("prefill", "decode", "verify"),
    priority=1,
    graph_safe=True,
    source="LightOps pure PyTorch golden reference",
)
def rms_norm_gated_ref(
    x: torch.Tensor,
    weight: torch.Tensor,
    gate: torch.Tensor,
    eps: float = 1e-6,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    y = rms_norm_ref(x, weight, eps=eps)
    res = (y.float() * torch.sigmoid(gate.float())).to(x.dtype)
    if out is not None:
        out.copy_(res)
        return out
    return res


@register_kernel(
    op="layer_norm",
    backend="reference",
    arches=("any",),
    dtypes=("any",),
    phases=("prefill", "decode", "verify"),
    priority=1,
    graph_safe=True,
    source="LightOps pure PyTorch golden reference",
)
def layer_norm_ref(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    eps: float = 1e-5,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    y = F.layer_norm(x, (x.shape[-1],), weight, bias, eps)
    if out is not None:
        out.copy_(y)
        return out
    return y


@register_kernel(
    op="mhc4_post_expand",
    backend="reference",
    arches=("any",),
    dtypes=("any",),
    phases=("prefill", "decode", "verify"),
    priority=1,
    graph_safe=True,
    source="LightOps pure PyTorch golden reference",
)
def mhc4_post_expand_ref(
    residual: torch.Tensor,
    branch_out: torch.Tensor,
    post_mix: torch.Tensor,
    comb_mix: torch.Tensor,
    out_residual: torch.Tensor | None = None,
) -> torch.Tensor:
    """Golden reference for 4-stream mHC residual combination + branch output expansion.

    out[m, s_out, h] = post_mix[m, s_out] * branch_out[m, h]
                     + sum_{s_in} comb_mix[m, s_in, s_out] * residual[m, s_in, h]
    """
    res_f = residual.float()
    b_f = branch_out.float()
    comb = torch.einsum("mij,mih->mjh", comb_mix.float(), res_f)
    out_f = comb + post_mix.float().unsqueeze(-1) * b_f.unsqueeze(1)
    y = out_f.to(residual.dtype)
    if out_residual is not None:
        out_residual.copy_(y)
        return out_residual
    return y


@register_kernel(
    op="mhc4_pre",
    backend="reference",
    arches=("any",),
    dtypes=("any",),
    phases=("prefill", "decode", "verify"),
    priority=1,
    graph_safe=True,
    source="LightOps pure PyTorch unfused mHC4 pre-combine golden reference",
)
def mhc4_pre_ref(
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
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    del workspace
    m, hc, h = residual.shape
    x_flat = residual.float().reshape(m, hc * h)
    rms_inv = torch.rsqrt(x_flat.pow(2).mean(dim=-1, keepdim=True) + rms_eps)
    mixes = (x_flat @ hc_fn.float().t()) * rms_inv  # [M, 24]

    scale = hc_scale.float()
    base = hc_base.float()
    pre = torch.sigmoid(mixes[:, :hc] * scale[0] + base[:hc]) + hc_pre_eps
    post = torch.sigmoid(mixes[:, hc : 2 * hc] * scale[1] + base[hc : 2 * hc]) * post_mult

    cm = (mixes[:, 2 * hc :] * scale[2] + base[2 * hc :]).reshape(m, hc, hc)
    cm = cm - cm.amax(dim=-1, keepdim=True)
    cm = torch.exp(cm)
    cm = cm / cm.sum(dim=-1, keepdim=True) + hc_sinkhorn_eps
    cm = cm / (cm.sum(dim=-2, keepdim=True) + hc_sinkhorn_eps)
    for _ in range(sinkhorn_iters - 1):
        cm = cm / (cm.sum(dim=-1, keepdim=True) + hc_sinkhorn_eps)
        cm = cm / (cm.sum(dim=-2, keepdim=True) + hc_sinkhorn_eps)

    layer_in = torch.einsum("ms,msh->mh", pre, residual.float()).to(residual.dtype)
    return layer_in, post, cm


@register_kernel(
    op="mhc4_pre_norm_fp8_quant",
    backend="reference",
    arches=("any",),
    dtypes=("any",),
    phases=("prefill", "decode", "verify"),
    priority=1,
    graph_safe=True,
    source="LightOps pure PyTorch golden reference",
)
def mhc4_pre_norm_fp8_quant_ref(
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
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Golden reference for fused 4-stream mHC pre-projection + Sinkhorn-20 + RMSNorm + optional 1x128 FP8 quant."""
    m, hc, h = residual.shape
    x_flat = residual.float().reshape(m, hc * h)
    rms_inv = torch.rsqrt(x_flat.pow(2).mean(dim=-1, keepdim=True) + rms_eps)
    mixes = (x_flat @ hc_fn.float().t()) * rms_inv  # [M, 24]

    scale = hc_scale.float()
    base = hc_base.float()
    pre = torch.sigmoid(mixes[:, :hc] * scale[0] + base[:hc]) + hc_pre_eps
    post = torch.sigmoid(mixes[:, hc : 2 * hc] * scale[1] + base[hc : 2 * hc]) * post_mult

    cm = (mixes[:, 2 * hc :] * scale[2] + base[2 * hc :]).reshape(m, hc, hc)
    cm = cm - cm.amax(dim=-1, keepdim=True)
    cm = torch.exp(cm)
    cm = cm / cm.sum(dim=-1, keepdim=True) + hc_sinkhorn_eps
    cm = cm / (cm.sum(dim=-2, keepdim=True) + hc_sinkhorn_eps)
    for _ in range(sinkhorn_iters - 1):
        cm = cm / (cm.sum(dim=-1, keepdim=True) + hc_sinkhorn_eps)
        cm = cm / (cm.sum(dim=-2, keepdim=True) + hc_sinkhorn_eps)

    layer_in = torch.einsum("ms,msh->mh", pre, residual.float())
    inv_norm = torch.rsqrt(layer_in.pow(2).mean(dim=-1, keepdim=True) + norm_eps)
    y_f = layer_in * inv_norm * norm_weight.float()
    y_b = y_f.to(residual.dtype)

    if y_bf16 is not None:
        y_bf16.copy_(y_b)
        y_b = y_bf16
    if post_mix is not None:
        post_mix.copy_(post)
        post = post_mix
    if comb_mix is not None:
        comb_mix.copy_(cm)
        cm = comb_mix

    if not quantize_fp8:
        return y_b, post, cm, None, None

    y_g = y_f.reshape(m, h // FP8_BLOCK_SIZE, FP8_BLOCK_SIZE)
    amax = y_g.abs().amax(dim=-1).clamp(min=1e-12)
    sc = amax / FP8_E4M3_MAX
    q = (y_g / sc.unsqueeze(-1)).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).reshape(m, h).to(torch.float8_e4m3fn)
    if y_fp8 is not None:
        y_fp8.copy_(q)
        q = y_fp8
    if y_scale is not None:
        y_scale.copy_(sc)
        sc = y_scale
    return y_b, post, cm, q, sc


@register_kernel(
    op="mhc4_post_pre_norm_fp8_quant",
    backend="reference",
    arches=("any",),
    dtypes=("any",),
    phases=("prefill", "decode", "verify"),
    priority=1,
    graph_safe=True,
    source="LightOps pure PyTorch golden reference",
)
def mhc4_post_pre_norm_fp8_quant_ref(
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
    res_new = mhc4_post_expand_ref(residual, branch_out, prev_post_mix, prev_comb_mix, out_residual=out_residual)
    yb, pm, cm, yq, ys = mhc4_pre_norm_fp8_quant_ref(
        res_new,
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
    )
    return res_new, yb, pm, cm, yq, ys
