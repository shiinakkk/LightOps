from __future__ import annotations

import torch

from lightops.backends.reference.spec import mtp_verify_accept_ref, sample_tokens_ref
from lightops.dispatch.registry import register_kernel


@register_kernel(
    op="sample_tokens",
    backend="cuda",
    arches=("sm103", "sm100", "sm90"),
    dtypes=("bf16", "fp16", "fp32"),
    phases=("decode", "verify"),
    priority=95,
    graph_safe=True,
    source="LightOps native CUDA Split-V parallel argmax + sampling (csrc/kernels/spec/spec_ops.cu)",
)
def sample_tokens_cuda(
    logits: torch.Tensor,
    *,
    temperature: float = 1.0,
    top_k: int = -1,
    top_p: float = 1.0,
    uniform_samples: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    b_sz = logits.shape[0]
    res = out if (out is not None and out.is_contiguous() and out.dtype == torch.int32) else torch.empty((b_sz,), dtype=torch.int32, device=logits.device)
    if temperature <= 0.0 or top_k == 1:
        import lightops._lightops_C  # noqa: F401

        if b_sz > 0:
            scratch_val = torch.empty((b_sz, 32), dtype=torch.float32, device=logits.device)
            scratch_idx = torch.empty((b_sz, 32), dtype=torch.int32, device=logits.device)
            torch.ops._lightops_C.sample_argmax(logits.contiguous(), scratch_val, scratch_idx, res)
        if out is not None and out.data_ptr() != res.data_ptr():
            out.copy_(res)
            return out
        return res

    return sample_tokens_ref(
        logits,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        uniform_samples=uniform_samples,
        out=out,
    )


@register_kernel(
    op="mtp_verify_accept",
    backend="cuda",
    arches=("sm103", "sm100", "sm90"),
    dtypes=("bf16", "fp16", "fp32", "int32"),
    phases=("verify",),
    priority=95,
    graph_safe=True,
    source="LightOps native CUDA MTP greedy verify + accept (csrc/kernels/spec/spec_ops.cu)",
)
def mtp_verify_accept_cuda(
    draft_ids: torch.Tensor,
    target_logits: torch.Tensor,
    *,
    draft_probs: torch.Tensor | None = None,
    temperature: float = 0.0,
    uniform_samples: torch.Tensor | None = None,
    out_tokens: torch.Tensor | None = None,
    out_accept_lens: torch.Tensor | None = None,
    out_bonus_tokens: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if temperature <= 0.0 or draft_probs is None:
        import lightops._lightops_C  # noqa: F401

        b_sz, k_draft = draft_ids.shape
        dev = target_logits.device
        tokens = out_tokens if out_tokens is not None else torch.full((b_sz, k_draft + 1), -1, dtype=torch.int32, device=dev)
        accept_lens = out_accept_lens if out_accept_lens is not None else torch.ones((b_sz,), dtype=torch.int32, device=dev)
        bonus = out_bonus_tokens if out_bonus_tokens is not None else torch.zeros((b_sz,), dtype=torch.int32, device=dev)
        if b_sz > 0:
            m = b_sz * (k_draft + 1)
            scratch_val = torch.empty((m, 32), dtype=torch.float32, device=dev)
            scratch_idx = torch.empty((m, 32), dtype=torch.int32, device=dev)
            scratch_tok = torch.empty((m,), dtype=torch.int32, device=dev)
            torch.ops._lightops_C.mtp_verify_greedy(
                draft_ids.to(torch.int32).contiguous(),
                target_logits.contiguous(),
                scratch_val,
                scratch_idx,
                scratch_tok,
                tokens,
                accept_lens,
                bonus,
            )
        return tokens, accept_lens, bonus

    return mtp_verify_accept_ref(
        draft_ids,
        target_logits,
        draft_probs=draft_probs,
        temperature=temperature,
        uniform_samples=uniform_samples,
        out_tokens=out_tokens,
        out_accept_lens=out_accept_lens,
        out_bonus_tokens=out_bonus_tokens,
    )
