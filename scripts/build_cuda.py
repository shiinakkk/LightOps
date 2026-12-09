#!/usr/bin/env python3
"""Zero-CMake incremental CUDA extension builder using torch.utils.cpp_extension + ninja.

Ideal inside containers (e.g., B300 SGLang images) that ship nvcc + ninja without cmake.
Example:
    python3 scripts/build_cuda.py --arch sm_103a --modules norm_residual
"""

from __future__ import annotations

import argparse
import glob
import os
import shutil
from pathlib import Path

from torch.utils.cpp_extension import load

MODULE_SOURCES: dict[str, list[str]] = {
    "norm_residual": [
        "csrc/kernels/norm_residual/rms_norm.cu",
        "csrc/kernels/norm_residual/silu_and_mul_fp8_quant.cu",
        "csrc/kernels/norm_residual/mhc4.cu",
    ],
    "gemm": [
        "csrc/kernels/gemm/bf16_gemm_sm100.cu",
        "csrc/kernels/gemm/fp8_block_gemm_decode.cu",
        "csrc/kernels/gemm/fp8_block_gemm_sm100.cu",
    ],
    "kda": [
        "csrc/kernels/kda/kda_decode.cu",
        "csrc/kernels/kda/kda_prefill_verify.cu",
    ],
    "dsa": [
        "csrc/kernels/dsa/dsa_ops.cu",
        "csrc/kernels/dsa/dsa_rope_kv.cu",
        "csrc/kernels/dsa/dsa_sparse_mla_prefill_sm100.cu",
    ],
    "moe": [
        "csrc/kernels/moe/moe_topk_route.cu",
        "csrc/kernels/moe/moe_masked_ops.cu",
    ],
    "spec": [
        "csrc/kernels/spec/spec_ops.cu",
    ],
    "comm": [
        "csrc/kernels/comm/comm_ops.cu",
    ],
    "memory": [
        "csrc/kernels/memory/hicache_dma.cu",
    ],
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arch", default="sm_103a", help="CUDA SM target (e.g., sm_103a, sm_100a)")
    parser.add_argument(
        "--modules",
        default="ALL",
        help="Comma-separated list of CUDA kernel modules to build, or ALL",
    )
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    os.chdir(root)

    # Ensure torch.utils.cpp_extension emits architecture-accelerated target (e.g., sm_103a)
    # required for Blackwell tcgen05 instructions instead of stripping the 'a' suffix.
    if args.arch == "sm_103a":
        os.environ["TORCH_CUDA_ARCH_LIST"] = "10.3a"
    elif args.arch == "sm_100a":
        os.environ["TORCH_CUDA_ARCH_LIST"] = "10.0a"
    elif args.arch == "sm_90a":
        os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"

    selected = (
        list(MODULE_SOURCES.keys())
        if args.modules.upper() == "ALL"
        else [m.strip() for m in args.modules.split(",") if m.strip()]
    )

    sources = ["csrc/bindings/torch_bindings.cpp"]
    defines = []
    for mod in selected:
        if mod not in MODULE_SOURCES:
            raise ValueError(f"Unknown module '{mod}'. Available: {sorted(MODULE_SOURCES)}")
        sources.extend(MODULE_SOURCES[mod])
        defines.append(f"-DLIGHTOPS_HAS_{mod}=1")

    build_dir = root / "build"
    build_dir.mkdir(parents=True, exist_ok=True)

    arch_suffix = args.arch.removeprefix("sm_")
    load(
        name="_lightops_C",
        sources=sources,
        extra_include_paths=["csrc/include"],
        extra_cflags=["-O3", "-std=c++17", *defines],
        extra_cuda_cflags=[
            "-O3",
            "-std=c++17",
            "--use_fast_math",
            f"-gencode=arch=compute_{arch_suffix},code={args.arch}",
            *defines,
        ],
        extra_ldflags=["-lcuda"],
        build_directory=str(build_dir),
        verbose=args.verbose,
    )

    dst_dir = root / "python" / "lightops"
    built = []
    for so in glob.glob(str(build_dir / "_lightops_C*.so")):
        shutil.copy2(so, dst_dir)
        built.append(str(dst_dir / Path(so).name))
    print(f"Successfully built LightOps CUDA extension ({args.arch}, modules={selected}): {built}")


if __name__ == "__main__":
    main()
