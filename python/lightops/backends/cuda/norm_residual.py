from __future__ import annotations

import torch

from lightops.dispatch.registry import register_kernel


@register_kernel(
    op="silu_and_mul_fp8_quant",
    backend="cuda",
    arches=("sm103", "sm100", "sm90"),
    dtypes=("bf16",),
    phases=("prefill", "decode", "verify"),
    priority=90,
    graph_safe=True,
    source="LightOps native CUDA kernel (csrc/kernels/norm_residual/silu_and_mul_fp8_quant.cu)",
)
def silu_and_mul_fp8_quant_cuda(
    gate_up: torch.Tensor,
    masked_m: torch.Tensor | None = None,
    out_fp8: torch.Tensor | None = None,
    out_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    import lightops._lightops_C  # noqa: F401

    if masked_m is not None and gate_up.ndim == 3:
        g, m_max, two_d = gate_up.shape
        d = two_d // 2
        if out_fp8 is None:
            out_fp8 = torch.empty((g, m_max, d), dtype=torch.float8_e4m3fn, device=gate_up.device)
        if out_scale is None:
            out_scale = torch.empty((g, m_max, d // 128), dtype=torch.float32, device=gate_up.device)
        torch.ops._lightops_C.silu_and_mul_fp8_quant_masked(
            gate_up.contiguous(), masked_m.contiguous(), out_fp8, out_scale
        )
        return out_fp8, out_scale

    m, two_d = gate_up.shape
    d = two_d // 2
    if out_fp8 is None:
        out_fp8 = torch.empty((m, d), dtype=torch.float8_e4m3fn, device=gate_up.device)
    if out_scale is None:
        out_scale = torch.empty((m, d // 128), dtype=torch.float32, device=gate_up.device)
    torch.ops._lightops_C.silu_and_mul_fp8_quant(gate_up, out_fp8, out_scale)
    return out_fp8, out_scale


@register_kernel(
    op="fp8_dynamic_quant",
    backend="cuda",
    arches=("sm103", "sm100", "sm90"),
    dtypes=("bf16",),
    phases=("prefill", "decode", "verify"),
    priority=95,
    graph_safe=True,
    source="LightOps native CUDA 1x128 FP8 dynamic quant (csrc/kernels/norm_residual/silu_and_mul_fp8_quant.cu)",
)
def fp8_dynamic_quant_cuda(
    x: torch.Tensor,
    out_fp8: torch.Tensor | None = None,
    out_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    import lightops._lightops_C  # noqa: F401

    x_c = x.contiguous()
    d = x_c.shape[-1]
    if out_fp8 is None:
        out_fp8 = torch.empty(x_c.shape, dtype=torch.float8_e4m3fn, device=x_c.device)
    if out_scale is None:
        out_scale = torch.empty((*x_c.shape[:-1], d // 128), dtype=torch.float32, device=x_c.device)
    torch.ops._lightops_C.fp8_dynamic_quant(x_c, out_fp8, out_scale)
    return out_fp8, out_scale


_CUDA_DTYPE_SUPPORTED = (torch.bfloat16, torch.float16, torch.float32)


@register_kernel(
    op="rms_norm",
    backend="cuda",
    arches=("sm103", "sm100", "sm90"),
    dtypes=("bf16", "fp16", "fp32"),
    phases=("prefill", "decode", "verify"),
    priority=90,
    graph_safe=True,
    source="LightOps native CUDA kernel (csrc/kernels/norm_residual/rms_norm.cu)",
)
def rms_norm_cuda(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    import lightops._lightops_C  # noqa: F401

    if x.dtype not in _CUDA_DTYPE_SUPPORTED:
        raise ValueError(f"Unsupported dtype {x.dtype} for rms_norm_cuda")
    x_c = x.contiguous()
    w_c = weight.contiguous().to(dtype=x.dtype)
    res = out if (out is not None and out.is_contiguous() and out.dtype == x.dtype) else torch.empty_like(x_c)
    torch.ops._lightops_C.rms_norm(x_c, w_c, res, float(eps))
    if out is not None and res is not out:
        out.copy_(res)
        return out
    return res


@register_kernel(
    op="fused_rms_norm_fp8_quant",
    backend="cuda",
    arches=("sm103", "sm100", "sm90"),
    dtypes=("bf16",),
    phases=("prefill", "decode", "verify"),
    priority=95,
    graph_safe=True,
    source="LightOps native CUDA fused RMSNorm + 1x128 FP8 quant (csrc/kernels/norm_residual/rms_norm.cu)",
)
def fused_rms_norm_fp8_quant_cuda(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    *,
    return_bf16: bool = True,
    out_bf16: torch.Tensor | None = None,
    out_fp8: torch.Tensor | None = None,
    out_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor | None, torch.Tensor, torch.Tensor]:
    import lightops._lightops_C  # noqa: F401

    x_c = x.contiguous()
    w_c = weight.contiguous()
    d = x_c.shape[-1]
    y_bf = (
        (out_bf16 if out_bf16 is not None else torch.empty_like(x_c))
        if return_bf16
        else None
    )
    q = out_fp8 if out_fp8 is not None else torch.empty(x_c.shape, dtype=torch.float8_e4m3fn, device=x_c.device)
    s = out_scale if out_scale is not None else torch.empty((*x_c.shape[:-1], d // 128), dtype=torch.float32, device=x_c.device)
    torch.ops._lightops_C.fused_rms_norm_fp8_quant(x_c, w_c, y_bf, q, s, float(eps))
    return y_bf, q, s


@register_kernel(
    op="rms_norm_gated",
    backend="cuda",
    arches=("sm103", "sm100", "sm90"),
    dtypes=("bf16",),
    phases=("prefill", "decode", "verify"),
    priority=95,
    graph_safe=True,
    source="LightOps native CUDA fused RMSNorm * sigmoid(gate) (csrc/kernels/norm_residual/rms_norm.cu)",
)
def rms_norm_gated_cuda(
    x: torch.Tensor,
    weight: torch.Tensor,
    gate: torch.Tensor,
    eps: float = 1e-6,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    import lightops._lightops_C  # noqa: F401

    x_c = x.contiguous()
    w_c = weight.contiguous()
    g_c = gate.contiguous()
    res = out if (out is not None and out.is_contiguous() and out.dtype == x_c.dtype) else torch.empty_like(x_c)
    torch.ops._lightops_C.rms_norm_gated(x_c, w_c, g_c, res, float(eps))
    if out is not None and res is not out:
        out.copy_(res)
        return out
    return res


@register_kernel(
    op="layer_norm",
    backend="cuda",
    arches=("sm103", "sm100", "sm90"),
    dtypes=("bf16",),
    phases=("prefill", "decode", "verify"),
    priority=95,
    graph_safe=True,
    source="LightOps native CUDA LayerNorm (csrc/kernels/norm_residual/rms_norm.cu)",
)
def layer_norm_cuda(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    eps: float = 1e-5,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    import lightops._lightops_C  # noqa: F401

    x_c = x.contiguous()
    w_c = weight.contiguous()
    b_c = bias.contiguous() if bias is not None else None
    res = out if (out is not None and out.is_contiguous() and out.dtype == x_c.dtype) else torch.empty_like(x_c)
    torch.ops._lightops_C.layer_norm(x_c, w_c, b_c, res, float(eps))
    if out is not None and res is not out:
        out.copy_(res)
        return out
    return res


@register_kernel(
    op="mhc4_post_expand",
    backend="cuda",
    arches=("sm103", "sm100", "sm90"),
    dtypes=("bf16",),
    phases=("prefill", "decode", "verify"),
    priority=95,
    graph_safe=True,
    source="LightOps native CUDA kernel (csrc/kernels/norm_residual/mhc4.cu)",
)
def mhc4_post_expand_cuda(
    residual: torch.Tensor,
    branch_out: torch.Tensor,
    post_mix: torch.Tensor,
    comb_mix: torch.Tensor,
    out_residual: torch.Tensor | None = None,
) -> torch.Tensor:
    import lightops._lightops_C  # noqa: F401

    if out_residual is None:
        out_residual = torch.empty_like(residual)
    torch.ops._lightops_C.mhc4_post_expand(residual, branch_out, post_mix, comb_mix, out_residual)
    return out_residual


@register_kernel(
    op="mhc4_pre_norm_fp8_quant",
    backend="cuda",
    arches=("sm103", "sm100", "sm90"),
    dtypes=("bf16",),
    phases=("prefill", "decode", "verify"),
    priority=95,
    graph_safe=True,
    source="LightOps native CUDA kernel (csrc/kernels/norm_residual/mhc4.cu)",
)
def mhc4_pre_norm_fp8_quant_cuda(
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
    import lightops._lightops_C  # noqa: F401

    m, _, h = residual.shape
    dev = residual.device

    # Large-M prefill path: replace per-token Split-K GEMV with Tensor Core GEMM + single-pass Triton
    if m > 32 and h <= 4096 and (h % 128 == 0) and ((h // 128) & ((h // 128) - 1)) == 0:
        from lightops.backends.triton.norm_residual import (
            is_triton_available,
            mhc4_pre_norm_fp8_quant_prefill_triton,
        )

        if is_triton_available():
            return mhc4_pre_norm_fp8_quant_prefill_triton(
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
                y_bf16=y_bf16,
                post_mix=post_mix,
                comb_mix=comb_mix,
                y_fp8=y_fp8,
                y_scale=y_scale,
            )

    saved_ws_off = getattr(workspace, "offset", None) if workspace is not None else None
    if workspace is not None and hasattr(workspace, "slice"):
        scratch = workspace.slice((32, m, 25), torch.float32)
    else:
        scratch = torch.empty((32, m, 25), dtype=torch.float32, device=dev)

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
            y_scale = torch.empty((m, h // 128), dtype=torch.float32, device=dev)
    else:
        y_fp8 = None
        y_scale = None

    torch.ops._lightops_C.mhc4_pre_norm_fp8_quant(
        residual,
        hc_fn,
        hc_scale,
        hc_base,
        norm_weight,
        scratch,
        y_bf16,
        post_mix,
        comb_mix,
        y_fp8,
        y_scale,
        float(rms_eps),
        float(hc_pre_eps),
        float(hc_sinkhorn_eps),
        float(post_mult),
        int(sinkhorn_iters),
        float(norm_eps),
    )
    if saved_ws_off is not None:
        workspace.offset = saved_ws_off
    return y_bf16, post_mix, comb_mix, y_fp8, y_scale


@register_kernel(
    op="mhc4_post_pre_norm_fp8_quant",
    backend="cuda",
    arches=("sm103", "sm100", "sm90"),
    dtypes=("bf16",),
    phases=("prefill", "decode", "verify"),
    priority=95,
    graph_safe=True,
    source="LightOps native CUDA cross-layer fused mHC4 post + next pre-norm-FP8-quant (csrc/kernels/norm_residual/mhc4.cu)",
)
def mhc4_post_pre_norm_fp8_quant_cuda(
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
    dev = residual.device

    # Large-M prefill path: fast mhc4_post_expand + Tensor Core GEMM + single-pass Triton mHC4 pre-norm-FP8
    if m > 32 and h <= 4096 and (h % 128 == 0) and ((h // 128) & ((h // 128) - 1)) == 0:
        from lightops.backends.triton.norm_residual import (
            is_triton_available,
            mhc4_pre_norm_fp8_quant_prefill_triton,
        )

        if is_triton_available():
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

    saved_ws_off = getattr(workspace, "offset", None) if workspace is not None else None
    if workspace is not None and hasattr(workspace, "slice"):
        scratch = workspace.slice((32, m, 25), torch.float32)
    else:
        scratch = torch.empty((32, m, 25), dtype=torch.float32, device=dev)

    if out_residual is None:
        out_residual = torch.empty_like(residual)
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
            y_scale = torch.empty((m, h // 128), dtype=torch.float32, device=dev)
    else:
        y_fp8 = None
        y_scale = None

    torch.ops._lightops_C.mhc4_post_pre_norm_fp8_quant(
        residual,
        branch_out,
        prev_post_mix,
        prev_comb_mix,
        hc_fn,
        hc_scale,
        hc_base,
        norm_weight,
        scratch,
        out_residual,
        y_bf16,
        post_mix,
        comb_mix,
        y_fp8,
        y_scale,
        float(rms_eps),
        float(hc_pre_eps),
        float(hc_sinkhorn_eps),
        float(post_mult),
        int(sinkhorn_iters),
        float(norm_eps),
    )
    if saved_ws_off is not None:
        workspace.offset = saved_ws_off
    return out_residual, y_bf16, post_mix, comb_mix, y_fp8, y_scale
