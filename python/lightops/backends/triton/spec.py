from __future__ import annotations

import torch

from lightops.backends.reference.spec import mtp_verify_accept_ref, sample_tokens_ref
from lightops.common.triton_utils import configure_triton_cache, is_triton_available
from lightops.dispatch.registry import register_kernel

if is_triton_available():
    import triton
    import triton.language as tl

    configure_triton_cache()

    @triton.jit
    def _argmax_stage1_kernel(
        logits_ptr,
        out_val_ptr,
        out_idx_ptr,
        stride_m,
        V,
        SPLITS: tl.constexpr,
        BLOCK_V: tl.constexpr,
    ):
        row = tl.program_id(0)
        split = tl.program_id(1)
        chunk = tl.cdiv(V, SPLITS)
        start = split * chunk
        end = tl.minimum(V, start + chunk)

        best_val = -1e38
        best_idx = 0
        for off in range(start, end, BLOCK_V):
            offs = off + tl.arange(0, BLOCK_V)
            mask = offs < end
            vals = tl.load(logits_ptr + row * stride_m + offs, mask=mask, other=-1e38).to(tl.float32)
            local_max, local_pos = tl.max(vals, axis=0, return_indices=True)
            if local_max > best_val:
                best_val = local_max
                best_idx = off + local_pos

        tl.store(out_val_ptr + row * SPLITS + split, best_val)
        tl.store(out_idx_ptr + row * SPLITS + split, best_idx)

    @triton.jit
    def _argmax_stage2_kernel(
        in_val_ptr,
        in_idx_ptr,
        out_ptr,
        SPLITS: tl.constexpr,
        SPLITS_PAD: tl.constexpr,
    ):
        row = tl.program_id(0)
        offs = tl.arange(0, SPLITS_PAD)
        mask = offs < SPLITS
        vals = tl.load(in_val_ptr + row * SPLITS + offs, mask=mask, other=-1e38)
        idxs = tl.load(in_idx_ptr + row * SPLITS + offs, mask=mask, other=0)
        _, pos = tl.max(vals, axis=0, return_indices=True)
        winner = tl.load(in_idx_ptr + row * SPLITS + pos)
        tl.store(out_ptr + row, winner)

    @triton.jit
    def _mtp_greedy_accept_kernel(
        draft_ptr,
        target_tok_ptr,
        out_tokens_ptr,
        out_len_ptr,
        out_bonus_ptr,
        K_DRAFT: tl.constexpr,
    ):
        b = tl.program_id(0)
        matched = 0
        still_matching = True
        for i in range(K_DRAFT):
            d = tl.load(draft_ptr + b * K_DRAFT + i)
            t = tl.load(target_tok_ptr + b * (K_DRAFT + 1) + i)
            ok = (d == t) & still_matching
            still_matching = ok
            if ok:
                matched += 1
                tl.store(out_tokens_ptr + b * (K_DRAFT + 1) + i, d)
            else:
                tl.store(out_tokens_ptr + b * (K_DRAFT + 1) + i, -1)
        tl.store(out_tokens_ptr + b * (K_DRAFT + 1) + K_DRAFT, -1)

        bonus = tl.load(target_tok_ptr + b * (K_DRAFT + 1) + matched)
        tl.store(out_tokens_ptr + b * (K_DRAFT + 1) + matched, bonus)
        tl.store(out_len_ptr + b, matched + 1)
        tl.store(out_bonus_ptr + b, bonus)


def _triton_argmax(logits_2d: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    m, v = logits_2d.shape
    if m == 0:
        return out
    splits = 32 if v >= 32768 else 8
    tmp_val = torch.empty((m, splits), dtype=torch.float32, device=logits_2d.device)
    tmp_idx = torch.empty((m, splits), dtype=torch.int32, device=logits_2d.device)
    _argmax_stage1_kernel[(m, splits)](
        logits_2d.contiguous(),
        tmp_val,
        tmp_idx,
        logits_2d.stride(0),
        v,
        SPLITS=splits,
        BLOCK_V=1024,
        num_warps=4,
    )
    _argmax_stage2_kernel[(m,)](
        tmp_val,
        tmp_idx,
        out,
        SPLITS=splits,
        SPLITS_PAD=triton.next_power_of_2(splits),
        num_warps=1,
    )
    return out


@register_kernel(
    op="sample_tokens",
    backend="triton",
    arches=("sm103", "sm100", "sm90"),
    dtypes=("bf16", "fp16", "fp32"),
    phases=("decode", "verify"),
    priority=75,
    graph_safe=True,
    source="LightOps native Triton parallel argmax + sampling",
)
def sample_tokens_triton(
    logits: torch.Tensor,
    *,
    temperature: float = 1.0,
    top_k: int = -1,
    top_p: float = 1.0,
    uniform_samples: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    b_sz, _ = logits.shape
    res = out if out is not None else torch.empty((b_sz,), dtype=torch.int32, device=logits.device)
    if (temperature <= 0.0 or top_k == 1) and is_triton_available():
        return _triton_argmax(logits, res)
    return sample_tokens_ref(
        logits,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        uniform_samples=uniform_samples,
        out=res,
    )


@register_kernel(
    op="mtp_verify_accept",
    backend="triton",
    arches=("sm103", "sm100", "sm90"),
    dtypes=("bf16", "fp16", "fp32", "int32"),
    phases=("verify",),
    priority=75,
    graph_safe=True,
    source="LightOps native Triton MTP verify & GPU acceptance",
)
def mtp_verify_accept_triton(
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
    if (temperature <= 0.0 or draft_probs is None) and is_triton_available():
        b_sz, k_draft = draft_ids.shape
        dev = target_logits.device
        tokens = out_tokens if out_tokens is not None else torch.full((b_sz, k_draft + 1), -1, dtype=torch.int32, device=dev)
        accept_lens = out_accept_lens if out_accept_lens is not None else torch.ones((b_sz,), dtype=torch.int32, device=dev)
        bonus = out_bonus_tokens if out_bonus_tokens is not None else torch.zeros((b_sz,), dtype=torch.int32, device=dev)
        if b_sz == 0:
            return tokens, accept_lens, bonus
        tgt_tok = torch.empty((b_sz * (k_draft + 1),), dtype=torch.int32, device=dev)
        _triton_argmax(target_logits.contiguous().view(b_sz * (k_draft + 1), -1), tgt_tok)
        _mtp_greedy_accept_kernel[(b_sz,)](
            draft_ids.to(torch.int32).contiguous(),
            tgt_tok,
            tokens,
            accept_lens,
            bonus,
            K_DRAFT=k_draft,
            num_warps=1,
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
