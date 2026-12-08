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


@register_kernel(
    op="causal_conv1d_prefill",
    backend="cuda",
    arches=("sm103", "sm100", "sm90"),
    dtypes=("bf16",),
    phases=("prefill",),
    priority=95,
    graph_safe=True,
    source="LightOps native CUDA causal conv1d prefill (csrc/kernels/kda/kda_prefill_verify.cu)",
)
def causal_conv1d_prefill_cuda(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    conv_state: torch.Tensor | None = None,
    cache_indices: torch.Tensor | None = None,
    cu_seqlens: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    apply_silu: bool = True,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    import lightops._lightops_C  # noqa: F401

    if x.ndim == 3:
        b_sz, t_seq, d = x.shape
        x_flat = x.contiguous().view(b_sz * t_seq, d)
        cu = torch.arange(0, (b_sz + 1) * t_seq, t_seq, dtype=torch.int32, device=x.device)
    else:
        x_flat = x.contiguous()
        cu = cu_seqlens.contiguous() if cu_seqlens is not None else None
        b_sz = (cu.numel() - 1) if cu is not None else 1

    res_flat = (
        out.view(x_flat.shape)
        if (out is not None and out.is_contiguous())
        else torch.empty_like(x_flat)
    )
    if x_flat.numel() == 0:
        return res_flat.view_as(x) if out is None else out

    # For large-T prefill, the CUDA kernel loops sequentially over T per channel;
    # route T > 64 to the T-parallel Triton kernel for ~30-50x speedup on long context.
    if x_flat.shape[0] > 64:
        from lightops.backends.triton.kda import _HAS_TRITON, causal_conv1d_prefill_triton

        if _HAS_TRITON:
            return causal_conv1d_prefill_triton(
                x,
                weight,
                conv_state=conv_state,
                cache_indices=cache_indices,
                cu_seqlens=cu_seqlens,
                bias=bias,
                apply_silu=apply_silu,
                out=out,
            )

    w_c = (weight.squeeze(1) if weight.ndim == 3 else weight).contiguous()
    if conv_state is not None and cache_indices is None:
        cache_indices = torch.arange(b_sz, dtype=torch.int32, device=x.device)

    torch.ops._lightops_C.causal_conv1d_prefill(
        x_flat,
        w_c,
        bias.contiguous() if bias is not None else None,
        cu,
        conv_state,
        cache_indices.contiguous() if cache_indices is not None else None,
        res_flat,
        bool(apply_silu),
    )
    if out is not None and out.data_ptr() != res_flat.data_ptr():
        out.copy_(res_flat.view_as(x))
        return out
    return res_flat.view_as(x)


@register_kernel(
    op="kda_replayssm_verify",
    backend="cuda",
    arches=("sm103", "sm100", "sm90"),
    dtypes=("bf16",),
    phases=("verify",),
    priority=95,
    graph_safe=True,
    source="LightOps native CUDA KDA ReplaySSM verify (csrc/kernels/kda/kda_prefill_verify.cu)",
)
def kda_replayssm_verify_cuda(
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
    accept_lens: torch.Tensor | None = None,
    commit_last: bool = False,
    step_states: torch.Tensor | None = None,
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
        out = torch.zeros_like(v)
    torch.ops._lightops_C.kda_replayssm_verify(
        q.contiguous(),
        k.contiguous(),
        v.contiguous(),
        a.contiguous(),
        b_gate.contiguous(),
        A_log.contiguous(),
        dt_bias.contiguous(),
        ssm_state,
        cache_indices.contiguous(),
        accept_lens.contiguous() if accept_lens is not None else None,
        step_states,
        out,
        float(scale),
        bool(safe_gate),
        float(safe_gate_lower_bound),
        float(beta_scale),
        bool(use_qk_l2norm),
        bool(commit_last),
    )
    return out
