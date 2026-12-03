"""Reusable Triton device primitives for KDA / DeltaNet chunkwise & ReplaySSM kernels."""

from __future__ import annotations

try:
    import triton
    import triton.language as tl

    @triton.jit
    def l2_normalize_rows(x, eps: tl.constexpr = 1e-6):
        """Row-wise L2 normalization on a [BT, D] FP32 block."""
        return x * tl.rsqrt(tl.sum(x * x, axis=1)[:, None] + eps)

    @triton.jit
    def kda_gate_log_decay(a, dt_b, exp_A, lower_bound, SAFE_GATE: tl.constexpr):
        """Compute KDA per-dimension log decay g[BT, D] (bounded safe_gate or softplus)."""
        x = a + dt_b[None, :]
        if SAFE_GATE:
            return lower_bound * tl.sigmoid(exp_A * x)
        sp = tl.where(x <= 20.0, tl.log(1.0 + tl.exp(x)), x)
        return -exp_A * sp

    @triton.jit
    def invert_unit_lower_tri_16(A, idx):
        """Exact (I + A)^{-1} for a strictly lower-triangular 16x16 matrix via 4 Tensor Core doublings."""
        M = -A
        inv = tl.where(idx[:, None] == idx[None, :], 1.0, 0.0) + M
        M2 = tl.dot(M, M, out_dtype=tl.float32)
        inv = inv + tl.dot(inv, M2, out_dtype=tl.float32)
        M4 = tl.dot(M2, M2, out_dtype=tl.float32)
        inv = inv + tl.dot(inv, M4, out_dtype=tl.float32)
        M8 = tl.dot(M4, M4, out_dtype=tl.float32)
        inv = inv + tl.dot(inv, M8, out_dtype=tl.float32)
        return inv

except ImportError:
    pass
