# LightOps

Pure, self-contained, multi-backend (**CUDA / TileLang / Triton + Reference**) LLM inference operator library targeting **NVIDIA B300 (`SM100 / sm_100a`, CUDA 13.0)** and **GLM-5.3-Flash (`320B-A18B, FP8`)**.

## Design Principles

1. **Self-Contained & Zero Runtime Wrappers**: No runtime dependency on third-party inference op libraries. Depends only on compiler/hardware foundations (CUDA Toolkit, CUTLASS headers, PyTorch/NCCL, Triton, TileLang).
2. **SOTA-First Rewrite (Decompose & Internalize)**: Every operator starts with a pure PyTorch `reference` golden implementation, followed by rewriting the strongest open-source SM100 SOTA kernels (`DeepGEMM`, `FLA`/`FlashKDA`, `ReplaySSM`, `FlashMLA`/`DeepSelect`/`TileLang`, `sgl-kernel`, `vLLM` MNNVL AllReduce). Existing common primitives are reused; missing primitives are sunk into `csrc/include/lightops/` or `python/lightops/primitives/`.
3. **CUDA Graph First**: All hot-path kernels enforce **zero host sync** (no `.item()`) and **zero dynamic malloc** (explicit pre-allocated `Workspace`), supporting both Decode CUDA Graphs and Breakable Prefill CUDA Graphs.
4. **Built-in Verification & Roofline Harness**: Supports `LIGHTOPS_VERIFY_REF=1` shadow verification against `reference`, automated multi-backend `pytest` + CUDA Graph capture audits, and B300 Roofline micro-benchmarks.

## 5-Layer Architecture

```mermaid
flowchart TD
    M["LightInfer Engine"] --> API

    subgraph L0["L0: Unified Op API (lightops/ops/)"]
        API["Unified Contracts + TensorSpec Validation<br/>kda / dsa / gemm / moe / norm_residual / comm / spec / memory"]
    end

    subgraph L1["L1: Dispatcher & Policy Router (lightops/dispatch/)"]
        POL["Env Override -> b300_sm100.yaml Policy -> Registry Priority<br/>+ Shadow Verify (LIGHTOPS_VERIFY_REF=1)"]
    end

    subgraph L2["L2: Pure Native Backends (lightops/backends/)"]
        B_CUDA["CUDA / CUTLASS (csrc/kernels/* -> _lightops_C)"]
        B_TL["TileLang DSL (AOT/JIT Persistent Cache)"]
        B_TR["Triton DSL (SM100 Autotune Cache)"]
        B_REF["Golden Reference (Pure PyTorch)"]
    end

    subgraph L3["L3: Shared Reusable Primitives & Infrastructure"]
        P_CPP["C++/CUDA Primitives (csrc/include/lightops/*.cuh)<br/>layouts / fp8_utils / warp_reduce / cuda_graph_safe"]
        P_DSL["DSL Primitives (lightops/primitives/{triton,tilelang}/)<br/>1x128 FP8 quant / norm / rope / paged_kv"]
        INFRA["Common Infra (lightops/common/)<br/>arch / workspace / contract / compile_cache"]
    end

    API --> POL --> B_CUDA & B_TL & B_TR & B_REF
    B_CUDA --> P_CPP
    B_TL & B_TR --> P_DSL & INFRA
```

## Directory Structure

```text
LightOps/
├── docs/                              # architecture.md, operator_inventory.md
├── pyproject.toml                     # Packaging (extras: [triton, tilelang, dev])
├── CMakeLists.txt                     # Modular incremental CMake builds
├── scripts/build_cuda.py              # Zero-CMake SM103 ninja builder (ideal inside GPU containers)
├── cmake/CUDAArchFlags.cmake          # Default sm_103a;sm_100a + ptxas register stats
├── csrc/
│   ├── include/lightops/              # Reusable C++/CUDA primitive headers (.cuh)
│   ├── kernels/                       # Per-domain static libs (norm_residual / kda / dsa / gemm / moe / comm / spec / memory)
│   └── bindings/torch_bindings.cpp    # Unified TORCH_LIBRARY(_lightops_C) registration
├── python/lightops/
│   ├── common/                        # arch / workspace / contract / compile_cache / triton_utils / tilelang_utils
│   ├── primitives/{triton,tilelang}/  # Reusable device-side DSL building blocks
│   ├── dispatch/                      # registry / router / verify / configs/b300_sm103.yaml
│   ├── ops/                           # L0 Target ISA + isa.py metadata (sole entry point for LightInfer)
│   └── backends/{reference,triton,tilelang,cuda}/
├── tests/                             # Multi-backend accuracy regression + CUDA Graph audit
└── benchmarks/                        # L2 flush + B300 Roofline (8 TB/s HBM, FP8 TFLOPS)
```

## Core Operator Domains (GLM-5.3-Flash)

Call operators through `lightops.ops` from a model or a weight loader. For example,
`lightops.ops.bf16_head_gemm_nt(x, w, phase="decode")` returns the per-head projection
and accepts an optional `out` buffer. The CUDA backend calls the native kernel;
CPU and unsupported layouts use the reference implementation. For optional Blackwell
weight preparation, `lightops.ops.pack_sf_ue8m0(scales)` packs FP32 block scales.

- **FP8 Dense & Grouped GEMM** (DeepGEMM SM100 lineage): `fp8_block_gemm`, `fp8_grouped_gemm_{contiguous,masked}`
- **KDA Linear Attention (34 layers)**: `kda_chunk_prefill` (with state checkpoint), `kda_recurrent_decode`, `kda_replayssm_verify`, `causal_conv1d_*`
- **DSA Sparse Latent Attention (11 layers)**: `dsa_indexer_topk`, `dsa_sparse_mla_{prefill,decode}`, `rope_and_write_paged_kv`
- **Fused Elementwise & MoE Routing**: `mhc4_norm_fp8_quant` (90×/step), `silu_and_mul_fp8_quant` (87×/step, shared across Dense/Shared/MoE), `moe_topk_route` / `permute` / `unpermute`, `rms_norm`
- **Comm, Speculation & HiCache**: `tp_allreduce` (SM100 NVLink SymmMem/Multimem), `mtp_verify_accept`, `sample_tokens`, `hicache_dma_transfer`

## Quick Start

```bash
# Editable Python install
pip install -e ".[dev]"

# Selective SM103 CUDA build on B300 (zero-CMake ninja builder)
python3 scripts/build_cuda.py --arch sm_103a --modules norm_residual

# Or via CMake + Ninja
cmake -B build -G Ninja -DLIGHTOPS_CUDA_ARCHS="103a" -DLIGHTOPS_BUILD_MODULES="norm_residual"
cmake --build build -j

# Run unit tests across all available backends
pytest

# Run B300 Roofline micro-benchmark
python -m benchmarks.bench_silu_fp8_quant
```
