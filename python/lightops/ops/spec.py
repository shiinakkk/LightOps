"""Speculative decoding (5-step MTP Verify + ReplaySSM accept) & Sampling operators."""

from __future__ import annotations

import torch

from lightops.dispatch.router import dispatch
from lightops.ops.isa import OpISASpec, register_isa

register_isa(
    OpISASpec(
        name="mtp_verify_accept",
        domain="spec",
        supported_dtypes=("bf16", "fp16", "fp32", "int32"),
        phases=("verify",),
    )
)
register_isa(
    OpISASpec(
        name="sample_tokens",
        domain="spec",
        supported_dtypes=("bf16", "fp16", "fp32"),
        phases=("decode", "verify"),
    )
)

_DTYPE_TAG = {
    torch.bfloat16: "bf16",
    torch.float16: "fp16",
    torch.float32: "fp32",
}


def mtp_verify_accept(
    draft_ids: torch.Tensor,
    target_logits: torch.Tensor,
    *,
    draft_probs: torch.Tensor | None = None,
    temperature: float = 0.0,
    uniform_samples: torch.Tensor | None = None,
    out_tokens: torch.Tensor | None = None,
    out_accept_lens: torch.Tensor | None = None,
    out_bonus_tokens: torch.Tensor | None = None,
    phase: str = "verify",
    backend: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Verify K draft tokens against [B, K+1, V] target logits on GPU (zero host sync).

    Returns (accepted_tokens [B, K+1] int32 padded with -1, accept_lens [B] int32, bonus_tokens [B] int32).
    """
    return dispatch(
        "mtp_verify_accept",
        draft_ids,
        target_logits,
        draft_probs=draft_probs,
        temperature=temperature,
        uniform_samples=uniform_samples,
        out_tokens=out_tokens,
        out_accept_lens=out_accept_lens,
        out_bonus_tokens=out_bonus_tokens,
        phase=phase,
        dtype=_DTYPE_TAG.get(target_logits.dtype, "bf16"),
        num_tokens=target_logits.shape[0] * target_logits.shape[1],
        backend=backend,
    )


def sample_tokens(
    logits: torch.Tensor,
    *,
    temperature: float = 1.0,
    top_k: int = -1,
    top_p: float = 1.0,
    uniform_samples: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    phase: str = "decode",
    backend: str | None = None,
) -> torch.Tensor:
    """Sample next token ids [B] int32 from [B, V] logits (greedy or temperature/top-k/top-p)."""
    return dispatch(
        "sample_tokens",
        logits,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        uniform_samples=uniform_samples,
        out=out,
        phase=phase,
        dtype=_DTYPE_TAG.get(logits.dtype, "bf16"),
        num_tokens=logits.shape[0],
        backend=backend,
    )
