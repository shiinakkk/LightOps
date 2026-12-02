from __future__ import annotations

import torch

import lightops
from benchmarks.runner import benchmark_cuda_fn
from lightops.dispatch.registry import get_kernels


def main() -> None:
    shapes = [(1, 2304), (32, 2304), (256, 2304), (4096, 2304), (16384, 2304)]
    backends = [k for k, v in sorted(get_kernels("silu_and_mul_fp8_quant").items()) if v.is_available()]

    print("| Case                             |     Latency | Effective BW         | Compute                |")
    print("| :------------------------------- | ----------: | :------------------- | :--------------------- |")
    for m, d in shapes:
        gate_up = torch.randn((m, 2 * d), dtype=torch.bfloat16, device="cuda")
        out_fp8 = torch.empty((m, d), dtype=torch.float8_e4m3fn, device="cuda")
        out_scale = torch.empty((m, d // 128), dtype=torch.float32, device="cuda")
        # Read BF16 [M, 2D] + write FP8 [M, D] + write F32 [M, D/128]
        bytes_moved = m * 2 * d * 2 + m * d * 1 + m * (d // 128) * 4

        for b in backends:
            res = benchmark_cuda_fn(
                f"M={m},D={d} [{b}]",
                lambda: lightops.ops.silu_and_mul_fp8_quant(
                    gate_up, out_fp8=out_fp8, out_scale=out_scale, backend=b
                ),
                bytes_moved=bytes_moved,
            )
            print(res.format_row())


if __name__ == "__main__":
    main()
