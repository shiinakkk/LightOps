"""L0 Unified Operator API & Target ISA Registry (the sole entry point for LightInfer)."""

import lightops.backends  # noqa: F401 - register all native backends on import

from lightops.ops import comm, dsa, gemm, kda, memory, moe, spec  # noqa: F401
from lightops.ops.dsa import dsa_indexer_topk, dsa_sparse_mla_decode, dsa_sparse_mla_prefill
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
from lightops.ops.kda import causal_conv1d_update, kda_chunk_prefill, kda_recurrent_decode
from lightops.ops.moe import moe_topk_route
from lightops.ops.norm_residual import (
    mhc4_post_expand,
    mhc4_pre_norm_fp8_quant,
    rms_norm,
    silu_and_mul_fp8_quant,
)
from lightops.ops.standard import bf16_gemm, embedding

__all__ = [
    "FusionRule",
    "OpISASpec",
    "bf16_gemm",
    "causal_conv1d_update",
    "dsa_indexer_topk",
    "dsa_sparse_mla_decode",
    "dsa_sparse_mla_prefill",
    "embedding",
    "find_fused_op",
    "fp8_block_gemm",
    "fp8_grouped_gemm_contiguous",
    "fp8_grouped_gemm_masked",
    "get_fusion_rule",
    "get_isa",
    "kda_chunk_prefill",
    "kda_recurrent_decode",
    "list_fusion_rules",
    "list_isa",
    "mhc4_post_expand",
    "mhc4_pre_norm_fp8_quant",
    "moe_topk_route",
    "register_fusion_rule",
    "register_isa",
    "rms_norm",
    "silu_and_mul_fp8_quant",
]
