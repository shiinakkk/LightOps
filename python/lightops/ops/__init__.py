"""L0 Unified Operator API & Target ISA Registry (the sole entry point for LightInfer)."""

import lightops.backends  # noqa: F401 - register all native backends on import

from lightops.ops import comm, dsa, gemm, kda, memory, moe, spec  # noqa: F401
from lightops.ops.isa import OpISASpec, find_fused_op, get_isa, list_isa, register_isa
from lightops.ops.norm_residual import rms_norm, silu_and_mul_fp8_quant
from lightops.ops.standard import bf16_gemm, embedding

__all__ = [
    "OpISASpec",
    "bf16_gemm",
    "embedding",
    "find_fused_op",
    "get_isa",
    "list_isa",
    "register_isa",
    "rms_norm",
    "silu_and_mul_fp8_quant",
]
