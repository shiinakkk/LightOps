"""KDA (Kimi Delta Attention) & ReplaySSM operator interfaces (34/45 layers in GLM-5.3-Flash)."""

from __future__ import annotations

import torch

from lightops.dispatch.router import dispatch
from lightops.ops.isa import OpISASpec, register_isa, register_phase_variants

register_isa(
    OpISASpec(name="kda_chunk_prefill", domain="kda", supported_dtypes=("bf16",), phases=("prefill",))
)
register_isa(
    OpISASpec(name="kda_recurrent_decode", domain="kda", supported_dtypes=("bf16",), phases=("decode",))
)
register_isa(
    OpISASpec(name="kda_replayssm_verify", domain="kda", supported_dtypes=("bf16",), phases=("verify",))
)
register_isa(
    OpISASpec(name="causal_conv1d_prefill", domain="kda", supported_dtypes=("bf16",), phases=("prefill",))
)
register_isa(
    OpISASpec(name="causal_conv1d_update", domain="kda", supported_dtypes=("bf16",), phases=("decode", "verify"))
)
register_phase_variants(
    "kda_core",
    {
        "prefill": "kda_chunk_prefill",
        "decode": "kda_recurrent_decode",
        "verify": "kda_replayssm_verify",
    },
)
register_phase_variants(
    "causal_conv1d",
    {
        "prefill": "causal_conv1d_prefill",
        "decode": "causal_conv1d_update",
        "verify": "causal_conv1d_update",
    },
)


def kda_recurrent_decode(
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
    phase: str = "decode",
    backend: str | None = None,
) -> torch.Tensor:
    """1-step KDA recurrent state update & output (CUDA Graph safe)."""
    return dispatch(
        "kda_recurrent_decode",
        q,
        k,
        v,
        a,
        b_gate,
        A_log,
        dt_bias,
        ssm_state,
        cache_indices,
        scale=scale,
        safe_gate=safe_gate,
        safe_gate_lower_bound=safe_gate_lower_bound,
        beta_scale=beta_scale,
        use_qk_l2norm=use_qk_l2norm,
        out=out,
        phase=phase,
        dtype="bf16",
        num_tokens=q.shape[0],
        backend=backend,
    )


def causal_conv1d_update(
    x: torch.Tensor,
    conv_state: torch.Tensor,
    weight: torch.Tensor,
    cache_indices: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    apply_silu: bool = True,
    out: torch.Tensor | None = None,
    phase: str = "decode",
    backend: str | None = None,
) -> torch.Tensor:
    """Fused width-4 causal conv1d decode update + in-place state shift + optional SiLU."""
    return dispatch(
        "causal_conv1d_update",
        x,
        conv_state,
        weight,
        cache_indices,
        bias=bias,
        apply_silu=apply_silu,
        out=out,
        phase=phase,
        dtype="bf16",
        num_tokens=x.shape[0],
        backend=backend,
    )


def kda_chunk_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b_gate: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    ssm_state: torch.Tensor,
    cache_index: int = 0,
    *,
    scale: float | None = None,
    safe_gate: bool = True,
    safe_gate_lower_bound: float = -5.0,
    beta_scale: float = 1.0,
    use_qk_l2norm: bool = True,
    out: torch.Tensor | None = None,
    phase: str = "prefill",
    backend: str | None = None,
) -> torch.Tensor:
    """Chunkwise WY-representation KDA prefill."""
    return dispatch(
        "kda_chunk_prefill",
        q,
        k,
        v,
        a,
        b_gate,
        A_log,
        dt_bias,
        ssm_state,
        cache_index,
        scale=scale,
        safe_gate=safe_gate,
        safe_gate_lower_bound=safe_gate_lower_bound,
        beta_scale=beta_scale,
        use_qk_l2norm=use_qk_l2norm,
        out=out,
        phase=phase,
        dtype="bf16",
        num_tokens=q.shape[0],
        backend=backend,
    )


def causal_conv1d_prefill(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    conv_state: torch.Tensor | None = None,
    cache_indices: torch.Tensor | None = None,
    cu_seqlens: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    apply_silu: bool = True,
    out: torch.Tensor | None = None,
    phase: str = "prefill",
    backend: str | None = None,
) -> torch.Tensor:
    """Width-4 causal conv1d prefill over [T, D] or [B, T, D] + optional tail conv_state writeback."""
    num_tokens = x.shape[0] if x.ndim == 2 else x.shape[0] * x.shape[1]
    return dispatch(
        "causal_conv1d_prefill",
        x,
        weight,
        conv_state=conv_state,
        cache_indices=cache_indices,
        cu_seqlens=cu_seqlens,
        bias=bias,
        apply_silu=apply_silu,
        out=out,
        phase=phase,
        dtype="bf16",
        num_tokens=num_tokens,
        backend=backend,
    )


def kda_replayssm_verify(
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
    phase: str = "verify",
    backend: str | None = None,
) -> torch.Tensor:
    """Multi-step speculative KDA verification & ReplaySSM selective state commit."""
    return dispatch(
        "kda_replayssm_verify",
        q,
        k,
        v,
        a,
        b_gate,
        A_log,
        dt_bias,
        ssm_state,
        cache_indices,
        accept_lens=accept_lens,
        commit_last=commit_last,
        step_states=step_states,
        scale=scale,
        safe_gate=safe_gate,
        safe_gate_lower_bound=safe_gate_lower_bound,
        beta_scale=beta_scale,
        use_qk_l2norm=use_qk_l2norm,
        out=out,
        phase=phase,
        dtype="bf16",
        num_tokens=q.shape[0] * q.shape[1],
        backend=backend,
    )
