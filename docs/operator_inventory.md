# LightOps Operator Inventory & SOTA Rewrite Targets (GLM-5.3-Flash FP8 on B300)

> **Target Model**: `zai-org/GLM-5.3-Flash` (`glm5_next`, 320B-A18B, FP8 E4M3 `128×128` block-wise)  
> **Verified Spec**: 45 layers (**34×KDA** w/ `short_conv_kernel_size=4` + **11×DSA** w/ `mla_nope=true`, `qk_rope_head_dim=0`, `index_topk=2048`), Layer 0–2 Dense FFN (`12288`) + Layer 3–44 MoE (`288+1, top-8, moe_inter=2048, swiglu_limit=10.0`), 4-stream mHC (`hc_sinkhorn_iters=20`), Layer 45 MTP (DSA + MoE), `vocab_size=154880`.  
> **Target Hardware**: NVIDIA B300 (`sm_103a`, CUDA 13.0), primary `TP=4`.  
> **GEMM Strategy**: All FP8 Dense & MoE Grouped GEMMs follow the **DeepGEMM SM100/SM103** architecture; SwiGLU + `1×128` dynamic FP8 quantization is split into a shared fused operator (`silu_and_mul_fp8_quant` with optional `swiglu_limit`).

---

## 1. P0 Core Compute Operators

| # | Op (`lightops.ops.*`) | Scope / Calls | Precision & Contract | Target Backend & Exact SOTA Rewrite Source | Graph Safety |
| :-: | :--- | :--- | :--- | :--- | :--- |
| **1** | `kda_chunk_prefill` | 34L Prefill | BF16 Q/K/V, FP32/BF16 state; emits **chunk state checkpoint** | **Triton / TileLang / CUDA**: `fla-org/flash-linear-attention` (`fla/ops/kda/chunk.py`, `naive.py`); `MoonshotAI/FlashKDA` (16-tok chunk, two-kernel split) | Breakable Prefill |
| **2** | `kda_recurrent_decode` | 34L Decode | Fixed-slot KDA state update | **Triton / CUDA**: `fla-org/flash-linear-attention` (`fla/ops/kda/fused_recurrent.py`); `MoonshotAI/FlashKDA` | Decode Graph |
| **3** | `kda_replayssm_verify` | 34L MTP Verify | 6 draft tokens parallel verify + Ring Buffer rollback/commit | **CUDA / Triton**: SGLang `ReplaySSM` (NVIDIA & Dao AI Lab: input ring buffer + lazy state reconstruction) | Decode Graph |
| **4** | `causal_conv1d_{prefill,update}` | 34L KDA (`k=4`) | BF16 + fixed conv state slots | **CUDA / Triton**: `Dao-AILab/causal-conv1d` (`csrc/causal_conv1d_{fwd,update}.cu`), `sgl-kernel/csrc/mamba/` | Prefill & Decode |
| **5** | `dsa_indexer_topk` | 11L DSA (`topk=2048`, `kpool=4`) | Indexer Q/K (interleaved RoPE + kpool compress) → top-k indices | **CUDA / TileLang**: `deepseek-ai/DeepSelect` (`csrc/`), `tile-ai/tilelang` DSA Indexer | Prefill & Decode |
| **6** | `dsa_sparse_mla_{prefill,decode}` | 11L DSA (`mla_nope=true`) | Paged `fp8_e4m3` latent KV (`kv_lora_rank=512`, `page_size=64`) | **TileLang + CUDA**: `deepseek-ai/FlashMLA` (`csrc/sm100/`), `tile-ai/tilelang` (`examples/deepseek_mla/`) | Prefill & Decode |
| **7** | `fp8_block_gemm` | DSA proj + 3L Dense + 42L Shared | A: FP8 E4M3 (`1×128`), B: FP8 E4M3 (`128×128`), Out: BF16 | **CUDA (DeepGEMM lineage)**: `deepseek-ai/DeepGEMM` (`fp8_gemm.cuh`, `fp8_gemm_nt`, SM100/103 `tcgen05` + TMEM) | Prefill & Decode |
| **8** | `fp8_grouped_gemm_{contiguous,masked}` | 42L MoE (`w13`, `w2`) | FP8 `128×128`; Prefill Contiguous / Decode Masked | **CUDA (DeepGEMM lineage)**: `deepseek-ai/DeepGEMM` (`m_grouped_fp8_gemm_nt_{contiguous,masked}`) | Prefill & Decode |
| **9** | `moe_topk_route` / `permute` / `unpermute` | 42L MoE (`288, top-8`, `sigmoid noaux_tc`, scale `2.5`) | Router F32 → aligned expert blocks & weighted combine | **CUDA / Triton**: `sgl-project/sglang` (`sgl-kernel/csrc/moe/`: `moe_align_block_size`, `topk_sigmoid`) | Prefill & Decode |

---

## 2. P1 High-Frequency Fused & Collective Operators

| # | Op (`lightops.ops.*`) | Scope / Calls | Precision & Contract | Target Backend & Exact SOTA Rewrite Source | Graph Safety |
| :-: | :--- | :--- | :--- | :--- | :--- |
| **10** | `tp_allreduce` | **90× / step** | TP=4 BF16 low-latency all-reduce | **CUDA**: `vllm-project/vllm` (`csrc/custom_all_reduce.cuh`, SM100 `mnnvl_multimem` / Lamport), PyTorch `symm_mem.one_shot_all_reduce` | Prefill & Decode |
| **11** | `mhc4_pre_norm_fp8_quant` & `mhc4_post_expand` | **90× / step** | 4-stream mHC (`sinkhorn=20`) + RMSNorm (`eps=1e-5`) + optional `1×128` FP8 quant | **TileLang / Triton / CUDA**: `glm5_next` math spec + `AndreSlavescu/mHC.cu` + `tile-ai/tilelang` mHC + `sgl-kernel` RMSNorm/FP8 *(B300 profile showed ~1.19 ms/step!)* | Prefill & Decode |
| **12** | `silu_and_mul_fp8_quant` | **87× / step** (3 Dense + 42 Shared + 42 MoE) | BF16 `gate_up [M, 2D]` → `SiLU(gate)*up` (with `swiglu_limit=10.0`) → FP8 E4M3 + `1×128` scale | **CUDA / Triton**: Implemented & verified on B300 `sm_103a` (`7.04 us` @ `M=1..32`, 11.6× vs PyTorch) | Prefill & Decode |
| **13** | `indexer_rope_write_paged_kv` | 11L DSA | Interleaved RoPE (Indexer) + FP8 latent write to `page_size=64` pool | **Triton / CUDA**: `sgl-kernel/csrc/`, `flashinfer` fused RoPE + paged KV append | Prefill & Decode |
| **14** | `rms_norm` / `fp8_dynamic_quant` / `bf16_gemm` | General & boundary layers (34L KDA BF16 proj, `lm_head`, `embed_tokens`) | Standard ISA coverage so `LightInfer` calls `lightops.ops.*` exclusively | **Triton / CUDA / cuBLASLt**: `sgl-kernel/csrc/elementwise/` (`rmsnorm`, `per_token_group_quant_fp8`) | Prefill & Decode |

---

## 3. P2 Speculation, Sampling & Tiered DMA Operators

| # | Op (`lightops.ops.*`) | Scope / Calls | Precision & Contract | Target Backend & Exact SOTA Rewrite Source | Graph Safety |
| :-: | :--- | :--- | :--- | :--- | :--- |
| **15** | `mtp_verify_accept` | 1× / decode step | 5-step / 6-token verify, GPU-side `accept_len` & pointer commit (zero `.item()`) | **CUDA / Triton**: `sgl-kernel/csrc/speculative/` (`tree_speculative_sampling`) | Decode Graph |
| **16** | `sample_tokens` | 1× / decode step (`vocab=154880`) | Temperature + Top-K / Top-P / Greedy | **CUDA / Triton**: `sgl-kernel/csrc/sampling/` (`top_k_top_p`), `deepseek-ai/DeepSelect` | Decode Graph |
| **17** | `hicache_dma_transfer` | Milestone 5 (HiCache / HiSparse) | Coalesced async H2D/D2H page/chunk DMA on dedicated copy stream | **CUDA**: `cuMemcpyAsync` coalesced batch worker (SGLang HiCache lineage) | Async Copy Stream |

---

## 4. Shared Reusable Primitives (Sink First)

- `csrc/include/lightops/fp8_utils.cuh` & `primitives/triton/fp8_quant.py`: `1×128` / `128×128` FP8 E4M3 quantization & dequantization.
- `csrc/include/lightops/layouts.cuh` & `primitives/{triton,tilelang}/paged_layout.py`: Single source of truth for `page_size=64` MLA KV, Indexer KV, KDA State, and ReplaySSM Ring layouts.
- `csrc/include/lightops/warp_reduce.cuh`: Warp/Block sum, max, and online softmax reductions.
- `csrc/include/lightops/mhc.cuh`: 4-stream Sinkhorn projection & combine/expand primitives.
- `csrc/include/lightops/symm_mem.cuh`: NVLink SymmMem / Multimem barrier primitives.
- `csrc/include/lightops/cuda_graph_safe.cuh` & `common/workspace.py`: Device-side metadata indexing and static workspace slicing.
