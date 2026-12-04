"""L0 Unified Operator API & Target ISA Registry (the sole entry point for LightInfer)."""

import lightops.backends  # noqa: F401 - register all native backends on import

from lightops.ops import comm, dsa, gemm, kda, memory, moe, spec  # noqa: F401
from lightops.ops.comm import ep_combine, ep_dispatch, tp_allreduce
from lightops.ops.dsa import (
    dsa_indexer_topk,
    dsa_sparse_mla_decode,
    dsa_sparse_mla_prefill,
    indexer_rope_write_paged_kv,
)
from lightops.ops.fusion_rules import (
    FusionRule,
    get_fusion_rule,
    list_fusion_rules,
    register_fusion_rule,
)
from lightops.ops.gemm import (
    fp8_block_gemm,
    fp8_grouped_gemm_contiguous,
    fp8_grouped_gemm_masked,
)
from lightops.ops.isa import OpISASpec, find_fused_op, get_isa, list_isa, register_isa
from lightops.ops.kda import (
    causal_conv1d_prefill,
    causal_conv1d_update,
    kda_chunk_prefill,
    kda_recurrent_decode,
    kda_replayssm_verify,
)
from lightops.ops.memory import hicache_dma_transfer
from lightops.ops.moe import moe_fp8_w2_combine, moe_masked_combine, moe_masked_scatter_fp8, moe_topk_route
from lightops.ops.norm_residual import (
    fp8_dynamic_quant,
    fused_rms_norm_fp8_quant,
    layer_norm,
    mhc4_post_expand,
    mhc4_post_pre_norm_fp8_quant,
    mhc4_pre_norm_fp8_quant,
    rms_norm,
    rms_norm_gated,
    silu_and_mul_fp8_quant,
)
from lightops.ops.spec import mtp_verify_accept, sample_tokens
from lightops.ops.standard import bf16_gemm, embedding

__all__ = [
    "FusionRule",
    "OpISASpec",
    "bf16_gemm",
    "causal_conv1d_prefill",
    "causal_conv1d_update",
    "dsa_indexer_topk",
    "dsa_sparse_mla_decode",
    "dsa_sparse_mla_prefill",
    "embedding",
    "ep_combine",
    "ep_dispatch",
    "find_fused_op",
    "fp8_block_gemm",
    "fp8_dynamic_quant",
    "fp8_grouped_gemm_contiguous",
    "fp8_grouped_gemm_masked",
    "fused_rms_norm_fp8_quant",
    "get_fusion_rule",
    "get_isa",
    "hicache_dma_transfer",
    "indexer_rope_write_paged_kv",
    "kda_chunk_prefill",
    "kda_recurrent_decode",
    "kda_replayssm_verify",
    "layer_norm",
    "list_fusion_rules",
    "list_isa",
    "mhc4_post_expand",
    "mhc4_post_pre_norm_fp8_quant",
    "mhc4_pre_norm_fp8_quant",
    "moe_fp8_w2_combine",
    "moe_masked_combine",
    "moe_masked_scatter_fp8",
    "moe_topk_route",
    "mtp_verify_accept",
    "register_fusion_rule",
    "register_isa",
    "rms_norm",
    "rms_norm_gated",
    "sample_tokens",
    "silu_and_mul_fp8_quant",
    "tp_allreduce",
]
