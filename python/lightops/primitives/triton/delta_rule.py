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
        """Exact, numerically stable (I + A)^{-1} for strictly lower-triangular 16x16 A.

        Uses exact FP32 forward substitution rather than Neumann power-doubling (M^2/M^4/M^8),
        whose intermediate binomial entries reach C(15, 7) = 6435 and suffer catastrophic
        cancellation in TF32/FP32 when beta ~ 1 and keys repeat over long sequences.
        """
        inv = tl.where(idx[:, None] == idx[None, :], 1.0, 0.0)
        for i in tl.static_range(1, 16):
            a_i = tl.sum(tl.where(idx[:, None] == i, A, 0.0), axis=0)
            row_i = -tl.sum(a_i[:, None] * inv, axis=0)
            row_i = tl.where(idx == i, 1.0, row_i)
            inv = tl.where(idx[:, None] == i, row_i[None, :], inv)
        return inv

except ImportError:
    pass
