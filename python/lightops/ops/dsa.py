"""DSA (DeepSeek Sparse Attention / KPool-DSA + MLA) operator interfaces (11/45 layers)."""

from __future__ import annotations

import torch

from lightops.dispatch.router import dispatch
from lightops.ops.isa import OpISASpec, register_isa, register_phase_variants

register_isa(
    OpISASpec(name="dsa_indexer_topk", domain="dsa", supported_dtypes=("bf16", "fp8_e4m3"))
)
register_isa(
    OpISASpec(name="dsa_sparse_mla_prefill", domain="dsa", supported_dtypes=("fp8_e4m3", "bf16"), phases=("prefill",))
)
register_isa(
    OpISASpec(name="dsa_sparse_mla_decode", domain="dsa", supported_dtypes=("fp8_e4m3", "bf16"), phases=("decode", "verify"))
)
register_phase_variants(
    "dsa_sparse_mla",
    {
        "prefill": "dsa_sparse_mla_prefill",
        "decode": "dsa_sparse_mla_decode",
        "verify": "dsa_sparse_mla_decode",
    },
)
register_isa(
    OpISASpec(
        name="indexer_rope_write_paged_kv",
        domain="dsa",
        supported_dtypes=("bf16", "fp8_e4m3"),
        fuses_from=("rope", "write_paged_kv"),
    )
)


def dsa_indexer_topk(
    q_idx: torch.Tensor,
    k_cache: torch.Tensor,
    weights: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    *,
    topk: int = 2048,
    max_seq_len: int | None = None,
    workspace: object | None = None,
    out_slots: torch.Tensor | None = None,
    phase: str = "decode",
    backend: str | None = None,
) -> torch.Tensor:
    """DSA Indexer MQA ReLU-weighted logits + Top-K physical KV slot selection."""
    return dispatch(
        "dsa_indexer_topk",
        q_idx,
        k_cache,
        weights,
        block_table,
        seq_lens,
        topk=topk,
        max_seq_len=max_seq_len,
        workspace=workspace,
        out_slots=out_slots,
        phase=phase,
        dtype="bf16",
        num_tokens=q_idx.shape[0],
        backend=backend,
    )


def dsa_sparse_mla_decode(
    q_absorbed: torch.Tensor,
    kv_cache: torch.Tensor,
    topk_indices: torch.Tensor,
    *,
    sm_scale: float | None = None,
    workspace: object | None = None,
    out: torch.Tensor | None = None,
    phase: str = "decode",
    backend: str | None = None,
) -> torch.Tensor:
    """DSA absorbed Sparse MLA decode (Split-K FlashDecoding, CUDA Graph safe)."""
    return dispatch(
        "dsa_sparse_mla_decode",
        q_absorbed,
        kv_cache,
        topk_indices,
        sm_scale=sm_scale,
        workspace=workspace,
        out=out,
        phase=phase,
        dtype="bf16",
        num_tokens=q_absorbed.shape[0],
        backend=backend,
    )


def dsa_sparse_mla_prefill(
    q_absorbed: torch.Tensor,
    kv_cache: torch.Tensor,
    topk_indices: torch.Tensor,
    *,
    sm_scale: float | None = None,
    workspace: object | None = None,
    out: torch.Tensor | None = None,
    phase: str = "prefill",
    backend: str | None = None,
) -> torch.Tensor:
    """DSA absorbed Sparse MLA prefill."""
    return dispatch(
        "dsa_sparse_mla_prefill",
        q_absorbed,
        kv_cache,
        topk_indices,
        sm_scale=sm_scale,
        workspace=workspace,
        out=out,
        phase=phase,
        dtype="bf16",
        num_tokens=q_absorbed.shape[0],
        backend=backend,
    )


def indexer_rope_write_paged_kv(
    q_idx: torch.Tensor,
    k_idx: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    positions: torch.Tensor,
    k_idx_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    *,
    kv_latent: torch.Tensor | None = None,
    kv_cache: torch.Tensor | None = None,
    interleaved: bool = True,
    out_q: torch.Tensor | None = None,
    phase: str = "decode",
    backend: str | None = None,
) -> torch.Tensor:
    """Fused Indexer RoPE (Q/K) + paged k_idx_cache & optional MLA latent kv_cache write."""
    dtype_tag = "fp8_e4m3" if (kv_cache is not None and kv_cache.dtype == torch.float8_e4m3fn) else "bf16"
    return dispatch(
        "indexer_rope_write_paged_kv",
        q_idx,
        k_idx,
        cos,
        sin,
        positions,
        k_idx_cache,
        slot_mapping,
        kv_latent=kv_latent,
        kv_cache=kv_cache,
        interleaved=interleaved,
        out_q=out_q,
        phase=phase,
        dtype=dtype_tag,
        num_tokens=q_idx.shape[0],
        backend=backend,
    )
