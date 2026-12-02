"""L0 Unified Operator API (the sole entry point for LightInfer)."""

import lightops.backends  # noqa: F401 - register all native backends on import

from lightops.ops.norm_residual import rms_norm, silu_and_mul_fp8_quant

__all__ = [
    "rms_norm",
    "silu_and_mul_fp8_quant",
]
