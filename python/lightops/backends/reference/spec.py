from __future__ import annotations

import torch
import torch.nn.functional as F

from lightops.dispatch.registry import register_kernel


def _sample_probs_top_k_top_p(
    logits: torch.Tensor,
    temperature: float,
    top_k: int,
    top_p: float,
    uniform_samples: torch.Tensor | None,
) -> torch.Tensor:
    """Graph-safe vectorized Top-K + Top-P sampling returning int32 [B]."""
    b_sz, vocab = logits.shape
    if temperature <= 0.0 or top_k == 1:
        return torch.argmax(logits, dim=-1).to(torch.int32)

    scaled = logits.float() / float(temperature)
    if 0 < top_k < vocab:
        kth_vals = torch.topk(scaled, k=top_k, dim=-1).values[..., -1:]
        scaled = scaled.masked_fill(scaled < kth_vals, float("-inf"))

    probs = F.softmax(scaled, dim=-1)
    if 0.0 < top_p < 1.0:
        sorted_probs, sorted_idx = torch.sort(probs, dim=-1, descending=True)
        cum_probs = torch.cumsum(sorted_probs, dim=-1)
        remove_mask = (cum_probs - sorted_probs) > top_p
        remove_mask[..., 0] = False
        keep_mask = torch.ones_like(probs, dtype=torch.bool).scatter_(
            -1, sorted_idx, ~remove_mask
        )
        probs = probs.masked_fill(~keep_mask, 0.0)
        probs = probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-12)

    if uniform_samples is not None:
        cdf = torch.cumsum(probs, dim=-1)
        u = uniform_samples.float().view(b_sz, 1).clamp(min=0.0, max=1.0 - 1e-7)
        tok = (cdf < u).sum(dim=-1).clamp(max=vocab - 1)
        return tok.to(torch.int32)

    return torch.multinomial(probs, num_samples=1).squeeze(-1).to(torch.int32)


@register_kernel(
    op="sample_tokens",
    backend="reference",
    arches=("any",),
    dtypes=("any",),
    phases=("decode", "verify"),
    priority=1,
    graph_safe=True,
    source="LightOps pure PyTorch sampling (greedy / temperature / top-k / top-p) reference",
)
def sample_tokens_ref(
    logits: torch.Tensor,
    *,
    temperature: float = 1.0,
    top_k: int = -1,
    top_p: float = 1.0,
    uniform_samples: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    tok = _sample_probs_top_k_top_p(logits, temperature, top_k, top_p, uniform_samples)
    if out is not None:
        out.copy_(tok)
        return out
    return tok


@register_kernel(
    op="mtp_verify_accept",
    backend="reference",
    arches=("any",),
    dtypes=("any",),
    phases=("verify",),
    priority=1,
    graph_safe=True,
    source="LightOps pure PyTorch MTP speculative verification & acceptance reference",
)
def mtp_verify_accept_ref(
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
    """Golden reference for K-step MTP verify + accept_len & bonus token computation."""
    b_sz, k_draft = draft_ids.shape
    dev = target_logits.device
    tokens = out_tokens if out_tokens is not None else torch.full((b_sz, k_draft + 1), -1, dtype=torch.int32, device=dev)
    accept_lens = out_accept_lens if out_accept_lens is not None else torch.ones((b_sz,), dtype=torch.int32, device=dev)
    bonus = out_bonus_tokens if out_bonus_tokens is not None else torch.zeros((b_sz,), dtype=torch.int32, device=dev)
    tokens.fill_(-1)

    if temperature <= 0.0 or draft_probs is None:
        target_toks = torch.argmax(target_logits, dim=-1).to(torch.int32)  # [B, K+1]
        if k_draft == 0:
            bonus.copy_(target_toks[:, 0])
            tokens[:, 0].copy_(bonus)
            accept_lens.fill_(1)
            return tokens, accept_lens, bonus

        matches = (target_toks[:, :k_draft] == draft_ids.to(torch.int32))  # [B, K]
        # Cumulative all-true prefix along dim=1
        cum_match = torch.cumprod(matches.to(torch.int32), dim=1)  # [B, K]
        matched_cnt = cum_match.sum(dim=1)  # [B] in [0, K]
        accept_lens.copy_(matched_cnt + 1)

        row_idx = torch.arange(b_sz, device=dev)
        bonus_tok = target_toks[row_idx, matched_cnt]
        bonus.copy_(bonus_tok)

        pos = torch.arange(k_draft + 1, device=dev).unsqueeze(0)  # [1, K+1]
        is_draft = pos < matched_cnt.unsqueeze(1)
        is_bonus = pos == matched_cnt.unsqueeze(1)
        tokens[:, :k_draft] = torch.where(is_draft[:, :k_draft], draft_ids.to(torch.int32), tokens[:, :k_draft])
        tokens.scatter_(1, matched_cnt.unsqueeze(1).long(), bonus_tok.unsqueeze(1))
        _ = is_bonus
        return tokens, accept_lens, bonus

    # Stochastic rejection sampling
    p_tgt = F.softmax(target_logits.float() / float(temperature), dim=-1)  # [B, K+1, V]
    u = (
        uniform_samples.float()
        if uniform_samples is not None
        else torch.rand((b_sz, k_draft + 1), dtype=torch.float32, device=dev)
    )
    row_idx = torch.arange(b_sz, device=dev)
    accepted_prefix = torch.ones((b_sz,), dtype=torch.bool, device=dev)
    matched_cnt = torch.zeros((b_sz,), dtype=torch.int32, device=dev)
    draft_i32 = draft_ids.to(torch.int32)

    for i in range(k_draft):
        p_t_tok = p_tgt[row_idx, i, draft_i32[:, i].long()]
        p_d_tok = draft_probs[row_idx, i, draft_i32[:, i].long()].float().clamp(min=1e-12)
        ok = (u[:, i] * p_d_tok) <= p_t_tok
        accepted_prefix = accepted_prefix & ok
        matched_cnt = matched_cnt + accepted_prefix.to(torch.int32)
        tokens[:, i] = torch.where(accepted_prefix, draft_i32[:, i], -1)

    accept_lens.copy_(matched_cnt + 1)
    # Bonus token from residual at first reject, or p_tgt[:, K] when all matched
    all_ok = matched_cnt == k_draft
    safe_m = matched_cnt.clamp(max=k_draft - 1).long()
    p_res = (p_tgt[row_idx, safe_m] - draft_probs[row_idx, safe_m].float()).clamp(min=0.0)
    res_sum = p_res.sum(dim=-1, keepdim=True)
    p_res = torch.where(res_sum > 1e-12, p_res / res_sum.clamp(min=1e-12), p_tgt[row_idx, safe_m])
    dist_bonus = torch.where(all_ok.unsqueeze(-1), p_tgt[:, k_draft], p_res)
    cdf = torch.cumsum(dist_bonus, dim=-1)
    bonus_tok = (cdf < u[:, k_draft : k_draft + 1]).sum(dim=-1).clamp(max=target_logits.shape[-1] - 1).to(torch.int32)
    bonus.copy_(bonus_tok)
    tokens.scatter_(1, matched_cnt.unsqueeze(1).long(), bonus_tok.unsqueeze(1))
    return tokens, accept_lens, bonus
