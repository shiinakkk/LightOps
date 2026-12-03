# LightOps Architecture (v0.3)

> **Role**: The sole **Target Operator ISA** for `LightInfer` — a pure, self-contained, multi-backend (**CUDA / TileLang / Triton + Reference**) inference operator library.  
> **Primary Hardware**: NVIDIA B300 (`SM103 / sm_103a`, CUDA 13.0), with SM100 and SM90 compatibility.  
> **Lead Model**: GLM-5.3-Flash (`320B-A18B, FP8`, 34×KDA + 11×DSA + 42×MoE + 4-stream mHC + MTP).

---

## 1. Core Design Principles

1. **Pure & Self-Contained (Zero Runtime Wrappers)**:
   - `LightOps` has zero runtime dependencies on third-party inference op libraries (no wrappers around FlashInfer / TRT-LLM / DeepGEMM / FLA). It depends strictly on compiler/hardware foundations: CUDA Toolkit, CUTLASS/CuTe headers, PyTorch/NCCL, Triton, and TileLang.
   - **SOTA-First Rewrite (Decompose & Internalize)**: Every operator starts with a pure PyTorch `reference` golden implementation. We then locate the strongest open-source SM100/SM103 SOTA implementation, decompose it, **reuse existing primitives or sink missing primitives into our shared primitive layer**, and rewrite the kernel cleanly to the `LightOps` contract.
   - External libraries are allowed *only* inside `benchmarks/external_baselines/` for offline speed comparison.
2. **Strict Stateless Boundary**:
   - `LightOps` owns stateless GPU compute and data-movement kernels only. Request state, page/slot allocation, caching policies, and multi-layer scheduling belong strictly in `LightInfer` (or its plugins).
3. **Reusable Primitives as First-Class Citizens Across All 3 Languages**:
   - C++/CUDA: `csrc/include/lightops/*.cuh`
   - Triton: `python/lightops/primitives/triton/`
   - TileLang: `python/lightops/primitives/tilelang/`
4. **CUDA Graph First**:
   - All hot-path kernels enforce **zero host sync** (no `.item()`) and **zero dynamic malloc** (explicit pre-allocated `Workspace`), natively supporting Decode CUDA Graphs and Breakable Prefill CUDA Graphs.
5. **Accuracy First & Automated Verification**:
   - Every op ships with `reference` golden truth, supports runtime Shadow Verify (`LIGHTOPS_VERIFY_REF=1`), automated multi-backend `pytest` + CUDA Graph capture audits, and B300 Roofline benchmarks.

---

## 2. 5-Layer Architecture

```mermaid
flowchart TD
    M["LightInfer Compiler & Runtime"] --> API

    subgraph L0["L0: Unified Op API & Metadata (lightops/ops/)"]
        API["torch.library.custom_op + TensorSpec + Capability Metadata<br/>kda / dsa / gemm / moe / norm_residual / comm / spec / memory"]
    end

    subgraph L1["L1: Dispatcher & Policy Router (lightops/dispatch/)"]
        POL["Env Override -> b300_sm100.yaml Policy -> Registry Priority<br/>+ Shadow Verify (LIGHTOPS_VERIFY_REF=1)"]
    end

    subgraph L2["L2: Pure Native Backends (lightops/backends/)"]
        B_CUDA["CUDA / CUTLASS (csrc/kernels/* -> _lightops_C)"]
        B_TL["TileLang DSL (AOT/JIT Disk Cache)"]
        B_TR["Triton DSL (SM103 Autotune Disk Cache)"]
        B_REF["Golden Reference (Pure PyTorch)"]
    end

    subgraph L3["L3: Shared Reusable Primitives & Infrastructure"]
        P_CPP["C++/CUDA Primitives (csrc/include/lightops/*.cuh)<br/>layouts / fp8_utils / sm100_mma / warp_reduce / symm_mem / cuda_graph_safe"]
        P_DSL["DSL Primitives (lightops/primitives/{triton,tilelang}/)<br/>1x128 FP8 quant / norm / rope / paged_kv / tma_copy"]
        INFRA["Common Infra (lightops/common/)<br/>arch / workspace / contract / compile_cache"]
    end

    subgraph L4["L4: Verification & B300 Roofline Suite"]
        QA["pytest (All Backends vs Reference + CUDA Graph Audit)<br/>benchmarks/ (L2 Flush + 8 TB/s HBM & FP8 TFLOPS Roofline)"]
    end

    API --> POL --> B_CUDA & B_TL & B_TR & B_REF
    B_CUDA --> P_CPP
    B_TL & B_TR --> P_DSL & INFRA
    QA --> API
```

---

## 3. Multi-Backend Roles & Caching Strategy

| Backend | Sweet-Spot Workloads | Shared Primitives | Compilation & Caching |
| :--- | :--- | :--- | :--- |
| **CUDA / CUTLASS** | Ultra-low-latency Decode (`fp8_block_gemm`, `fp8_grouped_gemm_masked`, `kda_replayssm_verify`), NVLink SymmMem/Multimem AllReduce, coalesced HiCache DMA | `csrc/include/lightops/*.cuh` | Modular incremental build (`CMake` / `cpp_extension + ninja`, `-arch=sm_103a`) |
| **TileLang** | Structured tile compute (`kda_chunk_prefill`, `dsa_sparse_mla`, `mhc4_pre/post`, FP8 tiles) leveraging Blackwell TMA & `tcgen05` | `primitives/tilelang/` | Persistent disk cache keyed by `(op, sm_arch, dtype, shape_bucket)` |
| **Triton** | High-frequency fused elementwise (`silu_and_mul_fp8_quant`, `mhc4_norm_fp8_quant`, `rope_and_write_paged_kv`, `kda_recurrent_decode`) & fast prototyping | `primitives/triton/` | Persistent `TRITON_CACHE_DIR` autotune cache + CUDA Graph safe wrappers |
| **Reference** | Day-0 new op bring-up, golden accuracy baseline, Shadow Verify | Pure PyTorch | Zero compile; mandatory for every op |

---

## 4. Standard SOTA-First Rewrite Workflow (SOP)

1. **Define Contract**: Add op signature, `TensorSpec`, and capability metadata in `python/lightops/ops/<domain>.py`.
2. **Implement Reference**: Add pure PyTorch golden truth in `backends/reference/<domain>.py`.
3. **Locate SOTA Source**: Identify the best open-source SM100/SM103 reference implementation (see `docs/operator_inventory.md`).
4. **Decompose & Sink Primitives**: Strip external frameworks and implicit allocations; reuse existing primitives or sink missing reusable blocks into `csrc/include/lightops/` or `primitives/{triton,tilelang}/`.
5. **Rewrite & Register**: Implement in `backends/{cuda,tilelang,triton}/` with `@register_kernel(...)`, zero malloc, and zero host sync.
6. **Verify & Benchmark**: Pass multi-backend accuracy + CUDA Graph capture audit (`pytest`) and confirm B300 Roofline parity/gain (`benchmarks/`).
