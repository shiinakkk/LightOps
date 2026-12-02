"""Reusable Triton 1x128 FP8 E4M3 dynamic quantization primitive."""

from __future__ import annotations

try:
    import triton
    import triton.language as tl

    @triton.jit
    def quant_1x128_fp8_e4m3_block(x_f32):
        """Quantize a 128-element float32 vector into (fp8_e4m3fn, fp32_scale)."""
        amax = tl.max(tl.abs(x_f32), axis=0)
        scale = tl.maximum(amax, 1e-12) / 448.0
        q = tl.clamp(x_f32 / scale, -448.0, 448.0).to(tl.float8e4nv)
        return q, scale

except Exception:
    quant_1x128_fp8_e4m3_block = None
