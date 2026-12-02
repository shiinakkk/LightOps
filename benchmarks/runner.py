from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch

# NVIDIA B300 (SXM6) theoretical roofline ceilings
B300_HBM_BW_TB_S = 8.0
B300_FP8_TFLOPS = 15000.0


@dataclass(frozen=True)
class BenchResult:
    name: str
    latency_us: float
    bw_tb_s: float | None = None
    bw_pct: float | None = None
    tflops: float | None = None
    tflops_pct: float | None = None

    def format_row(self) -> str:
        bw_str = f"{self.bw_tb_s:.2f} TB/s ({self.bw_pct:.1f}%)" if self.bw_tb_s else "-"
        tf_str = f"{self.tflops:.1f} TFLOPS ({self.tflops_pct:.1f}%)" if self.tflops else "-"
        return f"| {self.name:<32} | {self.latency_us:>9.2f} us | {bw_str:<20} | {tf_str:<22} |"


def benchmark_cuda_fn(
    name: str,
    fn: Callable[[], object],
    *,
    bytes_moved: int | None = None,
    flops: int | None = None,
    warmup: int = 20,
    iters: int = 100,
    flush_l2: bool = True,
) -> BenchResult:
    """Measure GPU kernel latency with optional L2 cache flush and B300 Roofline metrics."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA device required for GPU benchmarking")

    l2_buf = torch.empty((64 * 1024 * 1024,), dtype=torch.int8, device="cuda") if flush_l2 else None

    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]

    for i in range(iters):
        if l2_buf is not None:
            l2_buf.zero_()
        starts[i].record()
        fn()
        ends[i].record()
    torch.cuda.synchronize()

    times_ms = sorted(s.elapsed_time(e) for s, e in zip(starts, ends))
    median_us = times_ms[len(times_ms) // 2] * 1e3
    sec = median_us * 1e-6

    bw_tb_s = (bytes_moved / sec / 1e12) if bytes_moved else None
    bw_pct = (bw_tb_s / B300_HBM_BW_TB_S * 100.0) if bw_tb_s else None
    tflops = (flops / sec / 1e12) if flops else None
    tflops_pct = (tflops / B300_FP8_TFLOPS * 100.0) if tflops else None

    return BenchResult(
        name=name,
        latency_us=median_us,
        bw_tb_s=bw_tb_s,
        bw_pct=bw_pct,
        tflops=tflops,
        tflops_pct=tflops_pct,
    )
