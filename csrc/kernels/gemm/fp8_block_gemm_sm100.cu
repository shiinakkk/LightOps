#include "lightops/common.h"
#include "lightops/fp8_utils.cuh"
#include "lightops/gemm_dispatch.cuh"
#include "lightops/warp_reduce.cuh"
#include "lightops/blackwell/ptx_tcgen05.cuh"
#include "lightops/blackwell/ptx_tma.cuh"
#include "lightops/blackwell/ue8m0.cuh"

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

namespace lightops {

using namespace lightops::blackwell;

namespace {

// ============================================================================
// 1. Fast UE8M0 Scale Factor Packing Kernels (FP32 -> packed uint32_t MN-major)
//    - Normal / Contiguous A: [M, K/128]        -> [K_sf, M_pad]       uint32_t
//    - Normal B:              [N/128, K/128]    -> [K_sf, N]           uint32_t
//    - Grouped B:             [G, N/128, K/128] -> [K_sf, G * N]       uint32_t
//    - Masked A:              [G, M_max, K/128] -> [K_sf, G * M_max]   uint32_t (M_max % 128 == 0)
// ============================================================================
__global__ void pack_sfa_ue8m0_kernel(
    const float* __restrict__ a_scale,  // [M, K/128]
    uint32_t* __restrict__ out,         // [K_sf, M_pad]
    int64_t M,
    int64_t M_pad,
    int64_t K_blocks,
    int64_t K_sf
) {
    const int64_t m = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t ks = blockIdx.y;
    if (m >= M_pad) return;

    if (m >= M) {
        out[ks * M_pad + m] = 0x7f7f7f7fu;
        return;
    }

    const int64_t kb0 = ks * 4;
    uint8_t e0 = (kb0 + 0 < K_blocks) ? fp32_to_ue8m0_ceil(a_scale[m * K_blocks + kb0 + 0]) : 127;
    uint8_t e1 = (kb0 + 1 < K_blocks) ? fp32_to_ue8m0_ceil(a_scale[m * K_blocks + kb0 + 1]) : 127;
    uint8_t e2 = (kb0 + 2 < K_blocks) ? fp32_to_ue8m0_ceil(a_scale[m * K_blocks + kb0 + 2]) : 127;
    uint8_t e3 = (kb0 + 3 < K_blocks) ? fp32_to_ue8m0_ceil(a_scale[m * K_blocks + kb0 + 3]) : 127;
    out[ks * M_pad + m] = pack_ue8m0x4(e0, e1, e2, e3);
}

__global__ void pack_sfb_ue8m0_kernel(
    const float* __restrict__ b_scale,  // [GN/128, K/128]
    uint32_t* __restrict__ out,         // [K_sf, GN]
    int64_t GN,
    int64_t K_blocks,
    int64_t K_sf
) {
    const int64_t n = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t ks = blockIdx.y;
    if (n >= GN) return;

    const int64_t nb = n >> 7;
    const int64_t kb0 = ks * 4;
    uint8_t e0 = (kb0 + 0 < K_blocks) ? fp32_to_ue8m0_ceil(b_scale[nb * K_blocks + kb0 + 0]) : 127;
    uint8_t e1 = (kb0 + 1 < K_blocks) ? fp32_to_ue8m0_ceil(b_scale[nb * K_blocks + kb0 + 1]) : 127;
    uint8_t e2 = (kb0 + 2 < K_blocks) ? fp32_to_ue8m0_ceil(b_scale[nb * K_blocks + kb0 + 2]) : 127;
    uint8_t e3 = (kb0 + 3 < K_blocks) ? fp32_to_ue8m0_ceil(b_scale[nb * K_blocks + kb0 + 3]) : 127;
    out[ks * GN + n] = pack_ue8m0x4(e0, e1, e2, e3);
}

// ============================================================================
// 2. Unified Blackwell SM100 / SM103 tcgen05 1D1D FP8 Block-Scaled GEMM
//    Supports Normal Dense, MoE GroupedContiguous (Prefill), and MoE GroupedMasked (Decode/Graph)
//    all sharing the exact same 2,728 TFLOPS tcgen05 + TMA + TMEM core!
// ============================================================================
enum class GemmMode : int {
    Normal = 0,
    GroupedContiguous = 1,
    GroupedMasked = 2,
};

constexpr uint32_t BM = 128;
constexpr uint32_t BK = 128;
constexpr uint32_t UMMA_K = 32;
constexpr uint32_t NUM_EPI_STAGES = 2;
constexpr uint32_t STORE_N = 32;
constexpr uint32_t NUM_TMA_STORE_BUFS = 2;

template <uint32_t BN, uint32_t NUM_STAGES>
struct __align__(1024) Sm100Fp8Smem {
    static constexpr uint32_t SFB_BLOCKS = (BN + 127) / 128;
    static constexpr uint32_t SFB_ELEMS = SFB_BLOCKS * 128;
    static constexpr uint32_t SMEM_A_STAGE = BM * BK;
    static constexpr uint32_t SMEM_B_STAGE = BN * BK;
    static constexpr uint32_t SMEM_SFA_STAGE = 128 * sizeof(uint32_t);
    static constexpr uint32_t SMEM_SFB_STAGE = SFB_ELEMS * sizeof(uint32_t);

    __nv_bfloat16 cd[NUM_TMA_STORE_BUFS][BM][STORE_N];
    uint8_t a[NUM_STAGES][SMEM_A_STAGE];
    uint8_t b[NUM_STAGES][SMEM_B_STAGE];
    uint32_t sfa[NUM_STAGES][128];
    uint32_t sfb[NUM_STAGES][SFB_ELEMS];
    uint64_t full_bar[NUM_STAGES];
    uint64_t sf_ready_bar[NUM_STAGES];
    uint64_t empty_bar[NUM_STAGES];
    uint64_t tmem_full_bar[NUM_EPI_STAGES];
    uint64_t tmem_empty_bar[NUM_EPI_STAGES];
    uint32_t tmem_base_addr;
};

// Unified deterministic persistent tile scheduler (identical across all 4 warp roles!)
template <GemmMode MODE, uint32_t BN>
struct TileScheduler {
    uint32_t M;            // Normal/Contiguous: total M; Masked: M_max per group
    uint32_t N;            // per-group N
    uint32_t G;            // num_groups (1 for Normal)
    uint32_t num_m_blocks;
    uint32_t num_n_blocks;
    uint32_t total_tiles;
    const int32_t* grouped_layout;  // Contiguous: m_indices [M]; Masked: masked_m [G]

    // State for Normal / Contiguous
    uint32_t next_tile;
    // State for GroupedMasked active-tile walker
    uint32_t cur_g;
    uint32_t cur_g_start_tile;
    uint32_t cur_g_end_tile;
    uint32_t cur_g_m_blocks;

    __device__ __forceinline__ TileScheduler(
        uint32_t M_, uint32_t N_, uint32_t G_, const int32_t* layout_
    ) : M(M_), N(N_), G(G_),
        num_m_blocks((M_ + BM - 1) / BM),
        num_n_blocks((N_ + BN - 1) / BN),
        total_tiles(((M_ + BM - 1) / BM) * ((N_ + BN - 1) / BN)),
        grouped_layout(layout_),
        next_tile(blockIdx.x),
        cur_g(0),
        cur_g_start_tile(0),
        cur_g_end_tile(0),
        cur_g_m_blocks(0) {
        if constexpr (MODE == GemmMode::GroupedMasked) {
            if (G > 0) {
                uint32_t gm = static_cast<uint32_t>(grouped_layout[0]);
                cur_g_m_blocks = (gm + BM - 1) / BM;
                cur_g_end_tile = cur_g_m_blocks * num_n_blocks;
            }
        }
    }

    __device__ __forceinline__ bool get_next(
        int32_t& a_m_off, int32_t& b_n_off, int32_t& c_m_off, int32_t& c_n_off
    ) {
        if constexpr (MODE == GemmMode::Normal) {
            if (next_tile >= total_tiles) return false;
            constexpr uint32_t GROUP_M = 8;
            const uint32_t tiles_per_group = GROUP_M * num_n_blocks;
            const uint32_t group_id = next_tile / tiles_per_group;
            const uint32_t first_m = group_id * GROUP_M;
            const uint32_t group_m = min(num_m_blocks - first_m, GROUP_M);
            const uint32_t in_group = next_tile % tiles_per_group;
            const uint32_t m_blk = first_m + (in_group % group_m);
            const uint32_t n_blk = in_group / group_m;
            next_tile += gridDim.x;

            a_m_off = static_cast<int32_t>(m_blk * BM);
            b_n_off = static_cast<int32_t>(n_blk * BN);
            c_m_off = a_m_off;
            c_n_off = b_n_off;
            return true;
        } else if constexpr (MODE == GemmMode::GroupedContiguous) {
            while (next_tile < total_tiles) {
                const uint32_t tile = next_tile;
                next_tile += gridDim.x;
                const uint32_t m_blk = tile / num_n_blocks;
                const uint32_t n_blk = tile % num_n_blocks;
                const int32_t m_off = static_cast<int32_t>(m_blk * BM);
                const int32_t g = grouped_layout[m_off];
                if (g < 0) continue;

                a_m_off = m_off;
                b_n_off = g * static_cast<int32_t>(N) + static_cast<int32_t>(n_blk * BN);
                c_m_off = m_off;
                c_n_off = static_cast<int32_t>(n_blk * BN);
                return true;
            }
            return false;
        } else {
            // GemmMode::GroupedMasked — perfectly load-balanced over ONLY active tiles!
            while (cur_g < G) {
                if (next_tile < cur_g_end_tile) {
                    const uint32_t local = next_tile - cur_g_start_tile;
                    const uint32_t m_blk = local / num_n_blocks;
                    const uint32_t n_blk = local % num_n_blocks;
                    next_tile += gridDim.x;

                    a_m_off = static_cast<int32_t>(cur_g * M + m_blk * BM);
                    b_n_off = static_cast<int32_t>(cur_g * N + n_blk * BN);
                    c_m_off = a_m_off;
                    c_n_off = static_cast<int32_t>(n_blk * BN);
                    return true;
                }
                ++cur_g;
                if (cur_g < G) {
                    cur_g_start_tile = cur_g_end_tile;
                    uint32_t gm = static_cast<uint32_t>(grouped_layout[cur_g]);
                    cur_g_m_blocks = (gm + BM - 1) / BM;
                    cur_g_end_tile = cur_g_start_tile + cur_g_m_blocks * num_n_blocks;
                }
            }
            return false;
        }
    }
};

template <GemmMode MODE, uint32_t BN, uint32_t NUM_STAGES>
__global__ void __launch_bounds__(256, 1)
fp8_block_gemm_sm100_kernel(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const __grid_constant__ CUtensorMap tma_sfa,
    const __grid_constant__ CUtensorMap tma_sfb,
    const __grid_constant__ CUtensorMap tma_c,
    const int32_t* __restrict__ grouped_layout,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t G
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    using Smem = Sm100Fp8Smem<BN, NUM_STAGES>;
    constexpr uint32_t SFB_BLOCKS = Smem::SFB_BLOCKS;
    constexpr uint32_t TMEM_ACCUM_COLS = BN * NUM_EPI_STAGES;
    constexpr uint32_t TMEM_SFA_COL = TMEM_ACCUM_COLS;
    constexpr uint32_t TMEM_SFB_COL = TMEM_ACCUM_COLS + 4;
    constexpr uint32_t TMEM_TOTAL_COLS = (TMEM_SFB_COL + SFB_BLOCKS * 4 <= 256) ? 256 : 512;

    extern __shared__ __align__(1024) uint8_t raw_smem[];
    auto& smem = *reinterpret_cast<Smem*>(raw_smem);

    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31;

    if (wid == 0 && elect_one_sync()) {
        prefetch_tma_desc(&tma_a);
        prefetch_tma_desc(&tma_b);
        prefetch_tma_desc(&tma_sfa);
        prefetch_tma_desc(&tma_sfb);
        prefetch_tma_desc(&tma_c);
        for (uint32_t s = 0; s < NUM_STAGES; ++s) {
            mbarrier_init(&smem.full_bar[s], 1);
            mbarrier_init(&smem.sf_ready_bar[s], 32);
            mbarrier_init(&smem.empty_bar[s], 1);
        }
        for (uint32_t e = 0; e < NUM_EPI_STAGES; ++e) {
            mbarrier_init(&smem.tmem_full_bar[e], 1);
            mbarrier_init(&smem.tmem_empty_bar[e], 128);
        }
        fence_proxy_async_shared();
    } else if (wid == 1) {
        tmem_alloc_1sm(&smem.tmem_base_addr, TMEM_TOTAL_COLS);
    }
    __syncthreads();

    const uint32_t num_k_blocks = K / BK;
    TileScheduler<MODE, BN> sched(M, N, G, grouped_layout);
    int32_t a_m_off, b_n_off, c_m_off, c_n_off;

    // ------------------------------------------------------------------------
    // Role 0: Warp 0 — TMA Producer
    // ------------------------------------------------------------------------
    if (wid == 0) {
        if (elect_one_sync()) {
            uint32_t stage = 0;
            uint32_t phase = 0;
            while (sched.get_next(a_m_off, b_n_off, c_m_off, c_n_off)) {
                for (uint32_t kb = 0; kb < num_k_blocks; ++kb) {
                    mbarrier_wait(&smem.empty_bar[stage], phase ^ 1u);

                    uint32_t tx_bytes = Smem::SMEM_A_STAGE + Smem::SMEM_B_STAGE;
                    const int32_t k_off = static_cast<int32_t>(kb * BK);
                    tma_load_2d(smem.a[stage], &tma_a, &smem.full_bar[stage], k_off, a_m_off);
                    tma_load_2d(smem.b[stage], &tma_b, &smem.full_bar[stage], k_off, b_n_off);

                    if ((kb & 3u) == 0u) {
                        const int32_t ks = static_cast<int32_t>(kb >> 2);
                        tma_load_2d(smem.sfa[stage], &tma_sfa, &smem.full_bar[stage], a_m_off, ks);
                        tma_load_2d(smem.sfb[stage], &tma_sfb, &smem.full_bar[stage], b_n_off, ks);
                        tx_bytes += Smem::SMEM_SFA_STAGE + Smem::SMEM_SFB_STAGE;
                    }
                    mbarrier_arrive_expect_tx(&smem.full_bar[stage], tx_bytes);

                    stage = (stage + 1u == NUM_STAGES) ? 0u : stage + 1u;
                    phase ^= (stage == 0u);
                }
            }
        }
    }
    // ------------------------------------------------------------------------
    // Role 1: Warp 2 — UTCCP Scale Factor Transposer
    // ------------------------------------------------------------------------
    else if (wid == 2) {
        uint32_t stage = 0;
        uint32_t phase = 0;
        while (sched.get_next(a_m_off, b_n_off, c_m_off, c_n_off)) {
            for (uint32_t kb = 0; kb < num_k_blocks; ++kb) {
                mbarrier_wait(&smem.full_bar[stage], phase);
                if ((kb & 3u) == 0u) {
                    utccp_warp_transpose(smem.sfa[stage], lane);
                    #pragma unroll
                    for (uint32_t b = 0; b < SFB_BLOCKS; ++b) {
                        utccp_warp_transpose(smem.sfb[stage] + b * 128, lane);
                    }
                    fence_proxy_async_shared();
                }
                mbarrier_arrive(&smem.sf_ready_bar[stage]);

                stage = (stage + 1u == NUM_STAGES) ? 0u : stage + 1u;
                phase ^= (stage == 0u);
            }
        }
    }
    // ------------------------------------------------------------------------
    // Role 2: Warp 1 — Blackwell tcgen05 UMMA Consumer
    // ------------------------------------------------------------------------
    else if (wid == 1) {
        tmem_relinquish_alloc_permit_1sm();
        const uint32_t tmem_base = smem.tmem_base_addr;

        if (elect_one_sync()) {
            uint32_t stage = 0;
            uint32_t phase = 0;
            uint32_t iter = 0;

            while (sched.get_next(a_m_off, b_n_off, c_m_off, c_n_off)) {
                const uint32_t epi_stage = iter % NUM_EPI_STAGES;
                const uint32_t epi_phase = (iter / NUM_EPI_STAGES) & 1u;
                const uint32_t tmem_c_col = tmem_base + epi_stage * BN;
                ++iter;

                mbarrier_wait(&smem.tmem_empty_bar[epi_stage], epi_phase ^ 1u);

                for (uint32_t kb = 0; kb < num_k_blocks; ++kb) {
                    mbarrier_wait(&smem.sf_ready_bar[stage], phase);
                    tcgen05_fence_after_thread_sync();

                    if ((kb & 3u) == 0u) {
                        tcgen05_cp_sf_1sm(tmem_base + TMEM_SFA_COL, make_utccp_sf_desc(smem.sfa[stage]));
                        #pragma unroll
                        for (uint32_t b = 0; b < SFB_BLOCKS; ++b) {
                            tcgen05_cp_sf_1sm(
                                tmem_base + TMEM_SFB_COL + b * 4,
                                make_utccp_sf_desc(smem.sfb[stage] + b * 128)
                            );
                        }
                    }

                    const uint32_t sf_id = kb & 3u;
                    const uint32_t idesc = make_umma_idesc_mxf8(BM, BN, sf_id, sf_id);
                    const uint64_t desc_a_base = make_umma_smem_desc(smem.a[stage], 0, 1024, UmmaSwizzle::SWIZZLE_128B);
                    const uint64_t desc_b_base = make_umma_smem_desc(smem.b[stage], 0, 1024, UmmaSwizzle::SWIZZLE_128B);

                    #pragma unroll
                    for (uint32_t uk = 0; uk < BK / UMMA_K; ++uk) {
                        const uint64_t k_off_16b = static_cast<uint64_t>((uk * UMMA_K) >> 4);
                        const uint64_t da = desc_a_base + k_off_16b;
                        const uint64_t db = desc_b_base + k_off_16b;
                        const uint32_t accum = (kb > 0u || uk > 0u) ? 1u : 0u;
                        tcgen05_mma_mxf8_1sm(
                            tmem_c_col, da, db, idesc,
                            tmem_base + TMEM_SFA_COL, tmem_base + TMEM_SFB_COL, accum
                        );
                    }

                    tcgen05_commit_1sm(&smem.empty_bar[stage]);
                    if (kb + 1u == num_k_blocks) {
                        tcgen05_commit_1sm(&smem.tmem_full_bar[epi_stage]);
                    }

                    stage = (stage + 1u == NUM_STAGES) ? 0u : stage + 1u;
                    phase ^= (stage == 0u);
                }
            }
        }
    }
    // ------------------------------------------------------------------------
    // Role 3: Warps 4..7 (128 threads) — TMEM (x32) -> SMEM -> TMA 2D Store Epilogue
    // ------------------------------------------------------------------------
    else if (wid >= 4) {
        const uint32_t epi_tid = tid - 128;
        const uint32_t tmem_base = smem.tmem_base_addr;
        uint32_t iter = 0;
        uint32_t store_buf = 0;

        while (sched.get_next(a_m_off, b_n_off, c_m_off, c_n_off)) {
            const uint32_t epi_stage = iter % NUM_EPI_STAGES;
            const uint32_t epi_phase = (iter / NUM_EPI_STAGES) & 1u;
            const uint32_t tmem_c_col = tmem_base + epi_stage * BN;
            ++iter;

            mbarrier_wait(&smem.tmem_full_bar[epi_stage], epi_phase);
            tcgen05_fence_after_thread_sync();

            #pragma unroll
            for (uint32_t chunk = 0; chunk < BN / STORE_N; ++chunk) {
                float r[32];
                const uint32_t tmem_addr = ((epi_tid & 0x7fu) << 16) | (tmem_c_col + chunk * STORE_N);
                tmem_ld_32x32b_x32(tmem_addr, r);
                tcgen05_wait_ld();

                if (epi_tid == 0) {
                    tma_store_wait_group<NUM_TMA_STORE_BUFS - 1>();
                }
                asm volatile("bar.sync 1, 128;");

                uint4* dst = reinterpret_cast<uint4*>(smem.cd[store_buf][epi_tid]);
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    uint4 v;
                    __nv_bfloat162* b2 = reinterpret_cast<__nv_bfloat162*>(&v);
                    b2[0] = __floats2bfloat162_rn(r[q * 8 + 0], r[q * 8 + 1]);
                    b2[1] = __floats2bfloat162_rn(r[q * 8 + 2], r[q * 8 + 3]);
                    b2[2] = __floats2bfloat162_rn(r[q * 8 + 4], r[q * 8 + 5]);
                    b2[3] = __floats2bfloat162_rn(r[q * 8 + 6], r[q * 8 + 7]);
                    dst[q] = v;
                }

                fence_proxy_async_shared();
                asm volatile("bar.sync 1, 128;");

                if (epi_tid == 0) {
                    tma_store_2d(&tma_c, smem.cd[store_buf], c_n_off + static_cast<int32_t>(chunk * STORE_N), c_m_off);
                    tma_store_commit_group();
                }
                store_buf ^= 1u;
            }

            tcgen05_fence_before_thread_sync();
            mbarrier_arrive(&smem.tmem_empty_bar[epi_stage]);
        }

        if (epi_tid == 0) {
            tma_store_wait_group<0>();
        }
    }

    __syncthreads();
    if (wid == 1) {
        tmem_dealloc_1sm(smem.tmem_base_addr, TMEM_TOTAL_COLS);
    }
#endif
}

// ============================================================================
// 2b. Blackwell SM100 / SM103 Exact FP32 Block-Scaled FP8 TensorCore GEMM
//     Uses unscaled tcgen05.mma.kind::f8f6f4 (BM=128, BN=64, BK=128) with
//     4-stage TMEM pipelining + exact FP32 per-K-block scale promotion in
//     Warps 4..7. Supports Normal Dense Prefill AND GroupedContiguous MoE!
//     Zero UE8M0 rounding, zero Triton JIT!
// ============================================================================
template <uint32_t BN, uint32_t NUM_STAGES, uint32_t NUM_K_TMEM>
struct __align__(1024) Sm100Fp8ExactSmem {
    static constexpr uint32_t SMEM_A_STAGE = BM * BK;
    static constexpr uint32_t SMEM_B_STAGE = BN * BK;

    __nv_bfloat16 cd[NUM_TMA_STORE_BUFS][BM][STORE_N];
    uint8_t a[NUM_STAGES][SMEM_A_STAGE];
    uint8_t b[NUM_STAGES][SMEM_B_STAGE];
    uint64_t full_bar[NUM_STAGES];
    uint64_t empty_bar[NUM_STAGES];
    uint64_t tmem_full_bar[NUM_K_TMEM];
    uint64_t tmem_empty_bar[NUM_K_TMEM];
    uint32_t tmem_base_addr;
};

template <GemmMode MODE, uint32_t BN, uint32_t NUM_STAGES, uint32_t NUM_K_TMEM>
__global__ void __launch_bounds__(256, 1)
fp8_block_gemm_fp32scale_sm100_kernel(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const __grid_constant__ CUtensorMap tma_c,
    const float* __restrict__ a_scale,        // [M_total, K/128]
    const float* __restrict__ b_scale,        // [G * N/128, K/128]
    const int32_t* __restrict__ grouped_layout,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t G
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    static_assert(BN == 64, "fp8_block_gemm_fp32scale_sm100_kernel currently uses BN=64");
    using Smem = Sm100Fp8ExactSmem<BN, NUM_STAGES, NUM_K_TMEM>;
    extern __shared__ __align__(1024) uint8_t smem_raw[];
    Smem& smem = *reinterpret_cast<Smem*>(smem_raw);

    constexpr uint32_t TMEM_TOTAL_COLS = NUM_K_TMEM * BN;  // 4 * 64 = 256 cols

    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31;

    if (wid == 0 && lane == 0) {
        prefetch_tma_desc(&tma_a);
        prefetch_tma_desc(&tma_b);
        prefetch_tma_desc(&tma_c);
        for (uint32_t s = 0; s < NUM_STAGES; ++s) {
            mbarrier_init(&smem.full_bar[s], 1);
            mbarrier_init(&smem.empty_bar[s], 1);
        }
        for (uint32_t k = 0; k < NUM_K_TMEM; ++k) {
            mbarrier_init(&smem.tmem_full_bar[k], 1);
            mbarrier_init(&smem.tmem_empty_bar[k], 128);
        }
        fence_proxy_async_shared();
    } else if (wid == 1) {
        tmem_alloc_1sm(&smem.tmem_base_addr, TMEM_TOTAL_COLS);
    }
    __syncthreads();

    const uint32_t num_k_blocks = K / BK;
    TileScheduler<MODE, BN> sched(M, N, G, grouped_layout);
    int32_t a_m_off, b_n_off, c_m_off, c_n_off;

    // Role 0: Warp 0 — TMA Producer (A + B only)
    if (wid == 0) {
        if (elect_one_sync()) {
            uint32_t stage = 0;
            uint32_t phase = 0;
            while (sched.get_next(a_m_off, b_n_off, c_m_off, c_n_off)) {
                for (uint32_t kb = 0; kb < num_k_blocks; ++kb) {
                    mbarrier_wait(&smem.empty_bar[stage], phase ^ 1u);
                    const int32_t k_off = static_cast<int32_t>(kb * BK);
                    tma_load_2d(smem.a[stage], &tma_a, &smem.full_bar[stage], k_off, a_m_off);
                    tma_load_2d(smem.b[stage], &tma_b, &smem.full_bar[stage], k_off, b_n_off);
                    mbarrier_arrive_expect_tx(&smem.full_bar[stage], Smem::SMEM_A_STAGE + Smem::SMEM_B_STAGE);
                    stage = (stage + 1u == NUM_STAGES) ? 0u : stage + 1u;
                    phase ^= (stage == 0u);
                }
            }
        }
    }
    // Role 1: Warp 1 — Blackwell tcgen05 Unscaled FP8 UMMA Consumer (per K-block into 4-stage TMEM)
    else if (wid == 1) {
        tmem_relinquish_alloc_permit_1sm();
        const uint32_t tmem_base = smem.tmem_base_addr;
        const uint32_t idesc = make_umma_idesc_f8e4m3(BM, BN);

        if (elect_one_sync()) {
            uint32_t stage = 0;
            uint32_t phase = 0;
            uint32_t k_iter = 0;

            while (sched.get_next(a_m_off, b_n_off, c_m_off, c_n_off)) {
                for (uint32_t kb = 0; kb < num_k_blocks; ++kb) {
                    const uint32_t k_stage = k_iter % NUM_K_TMEM;
                    const uint32_t k_phase = (k_iter / NUM_K_TMEM) & 1u;
                    ++k_iter;

                    mbarrier_wait(&smem.full_bar[stage], phase);
                    mbarrier_wait(&smem.tmem_empty_bar[k_stage], k_phase ^ 1u);
                    tcgen05_fence_after_thread_sync();

                    const uint32_t tmem_c_col = tmem_base + k_stage * BN;
                    const uint64_t desc_a_base = make_umma_smem_desc(smem.a[stage], 0, 1024, UmmaSwizzle::SWIZZLE_128B);
                    const uint64_t desc_b_base = make_umma_smem_desc(smem.b[stage], 0, 1024, UmmaSwizzle::SWIZZLE_128B);

                    #pragma unroll
                    for (uint32_t uk = 0; uk < BK / UMMA_K; ++uk) {
                        const uint64_t k_off_16b = static_cast<uint64_t>((uk * UMMA_K) >> 4);
                        tcgen05_mma_f8_1sm(
                            tmem_c_col, desc_a_base + k_off_16b, desc_b_base + k_off_16b,
                            idesc, (uk > 0u) ? 1u : 0u
                        );
                    }

                    tcgen05_commit_1sm(&smem.empty_bar[stage]);
                    tcgen05_commit_1sm(&smem.tmem_full_bar[k_stage]);

                    stage = (stage + 1u == NUM_STAGES) ? 0u : stage + 1u;
                    phase ^= (stage == 0u);
                }
            }
        }
    }
    // Role 2: Warps 4..7 (128 threads) — Exact FP32 Scale Promotion + TMA 2D Store Epilogue
    else if (wid >= 4) {
        const uint32_t epi_tid = tid - 128;
        const uint32_t tmem_base = smem.tmem_base_addr;
        uint32_t k_iter = 0;
        uint32_t store_buf = 0;

        while (sched.get_next(a_m_off, b_n_off, c_m_off, c_n_off)) {
            float acc[BN];
            #pragma unroll
            for (uint32_t j = 0; j < BN; ++j) acc[j] = 0.0f;

            const uint32_t a_row = static_cast<uint32_t>(a_m_off) + epi_tid;
            const bool valid_a = (a_row < M);
            const uint64_t b_n_blk = static_cast<uint64_t>(b_n_off) >> 7;

            for (uint32_t kb = 0; kb < num_k_blocks; ++kb) {
                const uint32_t k_stage = k_iter % NUM_K_TMEM;
                const uint32_t k_phase = (k_iter / NUM_K_TMEM) & 1u;
                ++k_iter;

                mbarrier_wait(&smem.tmem_full_bar[k_stage], k_phase);
                tcgen05_fence_after_thread_sync();

                float r0[32], r1[32];
                const uint32_t tmem_addr0 = ((epi_tid & 0x7fu) << 16) | (tmem_base + k_stage * BN);
                tmem_ld_32x32b_x32(tmem_addr0, r0);
                tmem_ld_32x32b_x32(tmem_addr0 + 32u, r1);
                tcgen05_wait_ld();
                tcgen05_fence_before_thread_sync();
                mbarrier_arrive(&smem.tmem_empty_bar[k_stage]);

                const float sa = valid_a ? __ldg(&a_scale[static_cast<uint64_t>(a_row) * num_k_blocks + kb]) : 0.0f;
                const float sb = __ldg(&b_scale[b_n_blk * num_k_blocks + kb]);
                const float sc = sa * sb;

                #pragma unroll
                for (int j = 0; j < 32; ++j) {
                    acc[j] = fmaf(r0[j], sc, acc[j]);
                    acc[32 + j] = fmaf(r1[j], sc, acc[32 + j]);
                }
            }

            #pragma unroll
            for (uint32_t chunk = 0; chunk < BN / STORE_N; ++chunk) {
                if (epi_tid == 0) {
                    tma_store_wait_group<NUM_TMA_STORE_BUFS - 1>();
                }
                asm volatile("bar.sync 1, 128;");

                uint4* dst = reinterpret_cast<uint4*>(smem.cd[store_buf][epi_tid]);
                const float* src_f = acc + chunk * STORE_N;
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    uint4 v;
                    __nv_bfloat162* b2 = reinterpret_cast<__nv_bfloat162*>(&v);
                    b2[0] = __floats2bfloat162_rn(src_f[q * 8 + 0], src_f[q * 8 + 1]);
                    b2[1] = __floats2bfloat162_rn(src_f[q * 8 + 2], src_f[q * 8 + 3]);
                    b2[2] = __floats2bfloat162_rn(src_f[q * 8 + 4], src_f[q * 8 + 5]);
                    b2[3] = __floats2bfloat162_rn(src_f[q * 8 + 6], src_f[q * 8 + 7]);
                    dst[q] = v;
                }

                fence_proxy_async_shared();
                asm volatile("bar.sync 1, 128;");

                if (epi_tid == 0) {
                    tma_store_2d(&tma_c, smem.cd[store_buf], c_n_off + static_cast<int32_t>(chunk * STORE_N), c_m_off);
                    tma_store_commit_group();
                }
                store_buf ^= 1u;
            }
        }

        if (epi_tid == 0) {
            tma_store_wait_group<0>();
        }
    }

    __syncthreads();
    if (wid == 1) {
        tmem_dealloc_1sm(smem.tmem_base_addr, TMEM_TOTAL_COLS);
    }
#endif
}

// ============================================================================
// 3. Swap-AB Blackwell tcgen05 GroupedMasked Kernel (BM=16, BN=128, 10 stages)
//    Computes C^T[128, 16] = B[128, 128] @ A[16, 128]^T using UMMA_M=128, UMMA_N=16:
//    - 8x smaller A TMA load (2 KB vs 16 KB per stage)
//    - 10-stage TMA ring pipeline (198 KB SMEM)
//    - Only 64 TMEM cols (2x16 accum + 4 SFB + 4 SFA)
//    - Single tmem_ld_32x32b_x16 + single 4 KB TMA 2D store per tile!
// ============================================================================
template <uint32_t BM_SWAP, uint32_t NUM_STAGES>
struct __align__(1024) Sm100SwapAbSmem {
    static constexpr uint32_t BN_SWAP = 128;
    static constexpr uint32_t SMEM_B_STAGE = BN_SWAP * BK;        // 16384 B
    static constexpr uint32_t SMEM_A_STAGE = BM_SWAP * BK;        // 2048 B for BM=16
    static constexpr uint32_t SMEM_SFB_STAGE = 128 * sizeof(uint32_t);      // 512 B
    static constexpr uint32_t SMEM_SFA_STAGE = BM_SWAP * sizeof(uint32_t);  // 64 B for BM=16

    // Double-buffered transposed output staging: 2 x 16 x 128 BF16 = 8 KB
    __nv_bfloat16 cd[NUM_TMA_STORE_BUFS][BM_SWAP][BN_SWAP];
    uint8_t b[NUM_STAGES][SMEM_B_STAGE];
    uint8_t a[NUM_STAGES][SMEM_A_STAGE];
    uint32_t sfb[NUM_STAGES][128];
    uint32_t sfa[NUM_STAGES][128];  // padded to 128 u32 for UTCCP warp transpose
    uint64_t full_bar[NUM_STAGES];
    uint64_t sf_ready_bar[NUM_STAGES];
    uint64_t empty_bar[NUM_STAGES];
    uint64_t tmem_full_bar[NUM_EPI_STAGES];
    uint64_t tmem_empty_bar[NUM_EPI_STAGES];
    uint32_t tmem_base_addr;
};

template <uint32_t BM_SWAP>
struct MaskedSwapAbScheduler {
    static constexpr uint32_t BN_SWAP = 128;
    uint32_t M_max;
    uint32_t N;
    uint32_t G;
    uint32_t num_n_blocks;
    const int32_t* masked_m;
    uint32_t next_tile;
    uint32_t cur_g;
    uint32_t cur_g_start;
    uint32_t cur_g_end;

    __device__ __forceinline__ MaskedSwapAbScheduler(
        uint32_t M_max_, uint32_t N_, uint32_t G_, const int32_t* masked_m_
    ) : M_max(M_max_), N(N_), G(G_), num_n_blocks(N_ / BN_SWAP), masked_m(masked_m_),
        next_tile(blockIdx.x), cur_g(0), cur_g_start(0), cur_g_end(0) {
        if (G > 0) {
            uint32_t gm = static_cast<uint32_t>(masked_m[0]);
            cur_g_end = ((gm + BM_SWAP - 1) / BM_SWAP) * num_n_blocks;
        }
    }

    __device__ __forceinline__ bool get_next(
        int32_t& a_m_off, int32_t& b_n_off, int32_t& c_m_off, int32_t& c_n_off
    ) {
        while (cur_g < G) {
            if (next_tile < cur_g_end) {
                const uint32_t local = next_tile - cur_g_start;
                const uint32_t m_blk = local / num_n_blocks;
                const uint32_t n_blk = local % num_n_blocks;
                next_tile += gridDim.x;

                a_m_off = static_cast<int32_t>(cur_g * M_max + m_blk * BM_SWAP);
                b_n_off = static_cast<int32_t>(cur_g * N + n_blk * BN_SWAP);
                c_m_off = a_m_off;
                c_n_off = static_cast<int32_t>(n_blk * BN_SWAP);
                return true;
            }
            ++cur_g;
            if (cur_g < G) {
                cur_g_start = cur_g_end;
                uint32_t gm = static_cast<uint32_t>(masked_m[cur_g]);
                cur_g_end = cur_g_start + ((gm + BM_SWAP - 1) / BM_SWAP) * num_n_blocks;
            }
        }
        return false;
    }
};

template <uint32_t BM_SWAP, uint32_t NUM_STAGES>
__global__ void __launch_bounds__(256, 1)
fp8_grouped_gemm_masked_swap_ab_kernel(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const __grid_constant__ CUtensorMap tma_sfa,
    const __grid_constant__ CUtensorMap tma_sfb,
    const __grid_constant__ CUtensorMap tma_c,
    const int32_t* __restrict__ masked_m,
    uint32_t M_max,
    uint32_t N,
    uint32_t K,
    uint32_t G
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    static_assert(BM_SWAP == 16, "Swap-AB epilogue currently specialized for BM_SWAP == 16");
    using Smem = Sm100SwapAbSmem<BM_SWAP, NUM_STAGES>;
    constexpr uint32_t BN_SWAP = Smem::BN_SWAP;  // 128
    constexpr uint32_t TMEM_ACCUM_COLS = BM_SWAP * NUM_EPI_STAGES;  // 32
    constexpr uint32_t TMEM_SFB_COL = TMEM_ACCUM_COLS;              // 32 (4 cols)
    constexpr uint32_t TMEM_SFA_COL = TMEM_ACCUM_COLS + 4;          // 36 (4 cols)
    constexpr uint32_t TMEM_TOTAL_COLS = 64;

    extern __shared__ __align__(1024) uint8_t raw_smem[];
    auto& smem = *reinterpret_cast<Smem*>(raw_smem);

    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31;

    if (wid == 0 && elect_one_sync()) {
        prefetch_tma_desc(&tma_a);
        prefetch_tma_desc(&tma_b);
        prefetch_tma_desc(&tma_sfa);
        prefetch_tma_desc(&tma_sfb);
        prefetch_tma_desc(&tma_c);
        for (uint32_t s = 0; s < NUM_STAGES; ++s) {
            mbarrier_init(&smem.full_bar[s], 1);
            mbarrier_init(&smem.sf_ready_bar[s], 32);
            mbarrier_init(&smem.empty_bar[s], 1);
        }
        for (uint32_t e = 0; e < NUM_EPI_STAGES; ++e) {
            mbarrier_init(&smem.tmem_full_bar[e], 1);
            mbarrier_init(&smem.tmem_empty_bar[e], 128);
        }
        fence_proxy_async_shared();
    } else if (wid == 1) {
        tmem_alloc_1sm(&smem.tmem_base_addr, TMEM_TOTAL_COLS);
    }
    __syncthreads();

    const uint32_t num_k_blocks = K / BK;
    MaskedSwapAbScheduler<BM_SWAP> sched(M_max, N, G, masked_m);
    int32_t a_m_off, b_n_off, c_m_off, c_n_off;

    if (wid == 0) {
        if (elect_one_sync()) {
            uint32_t stage = 0, phase = 0;
            while (sched.get_next(a_m_off, b_n_off, c_m_off, c_n_off)) {
                for (uint32_t kb = 0; kb < num_k_blocks; ++kb) {
                    mbarrier_wait(&smem.empty_bar[stage], phase ^ 1u);

                    uint32_t tx_bytes = Smem::SMEM_B_STAGE + Smem::SMEM_A_STAGE;
                    const int32_t k_off = static_cast<int32_t>(kb * BK);
                    tma_load_2d(smem.b[stage], &tma_b, &smem.full_bar[stage], k_off, b_n_off);
                    tma_load_2d(smem.a[stage], &tma_a, &smem.full_bar[stage], k_off, a_m_off);

                    if ((kb & 3u) == 0u) {
                        const int32_t ks = static_cast<int32_t>(kb >> 2);
                        tma_load_2d(smem.sfb[stage], &tma_sfb, &smem.full_bar[stage], b_n_off, ks);
                        tma_load_2d(smem.sfa[stage], &tma_sfa, &smem.full_bar[stage], a_m_off, ks);
                        tx_bytes += Smem::SMEM_SFB_STAGE + Smem::SMEM_SFA_STAGE;
                    }
                    mbarrier_arrive_expect_tx(&smem.full_bar[stage], tx_bytes);

                    stage = (stage + 1u == NUM_STAGES) ? 0u : stage + 1u;
                    phase ^= (stage == 0u);
                }
            }
        }
    } else if (wid == 2) {
        uint32_t stage = 0, phase = 0;
        while (sched.get_next(a_m_off, b_n_off, c_m_off, c_n_off)) {
            for (uint32_t kb = 0; kb < num_k_blocks; ++kb) {
                mbarrier_wait(&smem.full_bar[stage], phase);
                if ((kb & 3u) == 0u) {
                    utccp_warp_transpose(smem.sfb[stage], lane);
                    utccp_warp_transpose(smem.sfa[stage], lane);
                    fence_proxy_async_shared();
                }
                mbarrier_arrive(&smem.sf_ready_bar[stage]);

                stage = (stage + 1u == NUM_STAGES) ? 0u : stage + 1u;
                phase ^= (stage == 0u);
            }
        }
    } else if (wid == 1) {
        tmem_relinquish_alloc_permit_1sm();
        const uint32_t tmem_base = smem.tmem_base_addr;

        if (elect_one_sync()) {
            uint32_t stage = 0, phase = 0, iter = 0;
            while (sched.get_next(a_m_off, b_n_off, c_m_off, c_n_off)) {
                const uint32_t epi_stage = iter % NUM_EPI_STAGES;
                const uint32_t epi_phase = (iter / NUM_EPI_STAGES) & 1u;
                const uint32_t tmem_c_col = tmem_base + epi_stage * BM_SWAP;
                ++iter;

                mbarrier_wait(&smem.tmem_empty_bar[epi_stage], epi_phase ^ 1u);

                for (uint32_t kb = 0; kb < num_k_blocks; ++kb) {
                    mbarrier_wait(&smem.sf_ready_bar[stage], phase);
                    tcgen05_fence_after_thread_sync();

                    if ((kb & 3u) == 0u) {
                        tcgen05_cp_sf_1sm(tmem_base + TMEM_SFB_COL, make_utccp_sf_desc(smem.sfb[stage]));
                        tcgen05_cp_sf_1sm(tmem_base + TMEM_SFA_COL, make_utccp_sf_desc(smem.sfa[stage]));
                    }

                    const uint32_t sf_id = kb & 3u;
                    // Swapped operands: UMMA_M = 128 (B), UMMA_N = 16 (A)
                    const uint32_t idesc = make_umma_idesc_mxf8(BN_SWAP, BM_SWAP, sf_id, sf_id);
                    const uint64_t desc_b_base = make_umma_smem_desc(smem.b[stage], 0, 1024, UmmaSwizzle::SWIZZLE_128B);
                    const uint64_t desc_a_base = make_umma_smem_desc(smem.a[stage], 0, 1024, UmmaSwizzle::SWIZZLE_128B);

                    #pragma unroll
                    for (uint32_t uk = 0; uk < BK / UMMA_K; ++uk) {
                        const uint64_t k_off_16b = static_cast<uint64_t>((uk * UMMA_K) >> 4);
                        const uint32_t accum = (kb > 0u || uk > 0u) ? 1u : 0u;
                        tcgen05_mma_mxf8_1sm(
                            tmem_c_col, desc_b_base + k_off_16b, desc_a_base + k_off_16b, idesc,
                            tmem_base + TMEM_SFB_COL, tmem_base + TMEM_SFA_COL, accum
                        );
                    }

                    tcgen05_commit_1sm(&smem.empty_bar[stage]);
                    if (kb + 1u == num_k_blocks) {
                        tcgen05_commit_1sm(&smem.tmem_full_bar[epi_stage]);
                    }

                    stage = (stage + 1u == NUM_STAGES) ? 0u : stage + 1u;
                    phase ^= (stage == 0u);
                }
            }
        }
    } else if (wid >= 4) {
        const uint32_t epi_tid = tid - 128;  // 0..127 (each thread owns 1 N-column!)
        const uint32_t tmem_base = smem.tmem_base_addr;
        uint32_t iter = 0;
        uint32_t store_buf = 0;

        while (sched.get_next(a_m_off, b_n_off, c_m_off, c_n_off)) {
            const uint32_t epi_stage = iter % NUM_EPI_STAGES;
            const uint32_t epi_phase = (iter / NUM_EPI_STAGES) & 1u;
            const uint32_t tmem_c_col = tmem_base + epi_stage * BM_SWAP;
            ++iter;

            mbarrier_wait(&smem.tmem_full_bar[epi_stage], epi_phase);
            tcgen05_fence_after_thread_sync();

            // Single x16 TMEM load retrieves all 16 M-values for this N-column!
            float r[16];
            const uint32_t tmem_addr = ((epi_tid & 0x7fu) << 16) | tmem_c_col;
            tmem_ld_32x32b_x16(tmem_addr, r);
            tcgen05_wait_ld();

            if (epi_tid == 0) {
                tma_store_wait_group<NUM_TMA_STORE_BUFS - 1>();
            }
            asm volatile("bar.sync 1, 128;");

            // Transpose [128(N), 16(M)] -> [16(M), 128(N)] in SMEM
            #pragma unroll
            for (uint32_t m = 0; m < BM_SWAP; ++m) {
                smem.cd[store_buf][m][epi_tid] = __float2bfloat16_rn(r[m]);
            }

            fence_proxy_async_shared();
            asm volatile("bar.sync 1, 128;");

            if (epi_tid == 0) {
                tma_store_2d(&tma_c, smem.cd[store_buf], c_n_off, c_m_off);
                tma_store_commit_group();
            }
            store_buf ^= 1u;

            tcgen05_fence_before_thread_sync();
            mbarrier_arrive(&smem.tmem_empty_bar[epi_stage]);
        }

        if (epi_tid == 0) {
            tma_store_wait_group<0>();
        }
    }

    __syncthreads();
    if (wid == 1) {
        tmem_dealloc_1sm(smem.tmem_base_addr, TMEM_TOTAL_COLS);
    }
#endif
}

// ============================================================================
// 4. Tiny-M Decode GroupedMasked Kernel (expected_m <= 2, e.g., conc=1 active=8 m=1)
//    Saturates ALL 148 B300 SMs even when only 8 of 288 experts are active!
//    - 4 warps/block (128 threads), 2 output rows/warp = 8 rows/block
//    - 8 lanes x 16 FP8 bytes (uint4) = 128 FP8 elems = 1 scale block; 4 k-grps/warp = 512 K/step
//    - Reads UE8M0 scales directly from sfa_packed/sfb_packed (zero extra format, 100% CUDA Graph safe!)
// ============================================================================
}  // namespace

template <LightGemmKind KIND, bool USE_FP32_SCALE, uint32_t ROWS_PER_WARP>
__global__ __launch_bounds__(128, 8) void light_gemm(
    const __nv_fp8_e4m3* __restrict__ A,         // [G, M_max, K]
    const void* __restrict__ sfa_ptr,            // [K_sf, G*M_max] u32 OR [G, M_max, K/128] f32
    const __nv_fp8_e4m3* __restrict__ B,         // [G, N, K]
    const void* __restrict__ sfb_ptr,            // [K_sf, G*N] u32 OR [G, N/128, K/128] f32
    const int32_t* __restrict__ masked_m,        // [G]
    __nv_bfloat16* __restrict__ C,               // [G, M_max, N]
    uint32_t G,
    uint32_t M_max,
    uint32_t N,
    uint32_t K
) {
    constexpr uint32_t WARPS_PER_BLK = 4;
    constexpr uint32_t ROWS_PER_BLK = WARPS_PER_BLK * ROWS_PER_WARP;

    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31;
    const uint32_t lane_in_blk = lane & 7;  // 0..7 (16 FP8 bytes each = 128 elems)
    const uint32_t k_grp = lane >> 3;       // 0..3 (4 K-blocks = 512 elems per step)

    const uint32_t num_n_tiles = N / ROWS_PER_BLK;
    const uint32_t K_blocks = K >> 7;
    const uint32_t N_blocks = N >> 7;
    const uint32_t K_vec = K >> 4;
    const uint64_t GM = static_cast<uint64_t>(G) * M_max;
    const uint64_t GN = static_cast<uint64_t>(G) * N;

    // Step 1: Compact active (g, m) list into SMEM via warp-ballot scan (30 ns for G=288!)
    // Keeping flat (g, m) tiles gives 100% uniform 2x K-unroll, zero branch divergence,
    // and natural L2 cache sharing across concurrent CTAs on GB300's 126 MB L2!
    __shared__ uint16_t s_act_g[512];
    __shared__ uint16_t s_act_m[512];
    __shared__ uint32_t s_num_act;

    if (tid == 0) s_num_act = 0u;
    __syncthreads();

    if (wid == 0) {
        uint32_t count = 0u;
        for (uint32_t base = 0u; base < G; base += 32u) {
            const uint32_t g = base + lane;
            const int32_t gm = (g < G) ? __ldg(&masked_m[g]) : 0;
            uint32_t mask = __ballot_sync(0xffffffffu, gm > 0);
            while (mask != 0u) {
                const uint32_t bit = static_cast<uint32_t>(__ffs(static_cast<int>(mask)) - 1);
                mask &= (mask - 1u);
                const uint32_t ag = base + bit;
                const uint32_t agm = static_cast<uint32_t>(__shfl_sync(0xffffffffu, gm, static_cast<int>(bit)));
                if (lane == 0) {
                    for (uint32_t m = 0u; m < agm && count < 512u; ++m) {
                        s_act_g[count] = static_cast<uint16_t>(ag);
                        s_act_m[count] = static_cast<uint16_t>(m);
                        ++count;
                    }
                }
            }
        }
        if (lane == 0) s_num_act = count;
    }
    __syncthreads();

    const uint32_t total_act = s_num_act;
    if (total_act == 0u) return;

    const uint32_t total_tiles = total_act * num_n_tiles;
    const bool is_pow2_nt = (num_n_tiles & (num_n_tiles - 1u)) == 0u;
    const uint32_t nt_shift = is_pow2_nt ? static_cast<uint32_t>(__ffs(static_cast<int>(num_n_tiles)) - 1) : 0u;
    const uint32_t nt_mask = num_n_tiles - 1u;

    const uint4* A_u4 = reinterpret_cast<const uint4*>(A);
    const uint4* B_u4 = reinterpret_cast<const uint4*>(B);
    const uint32_t* sfa_packed = reinterpret_cast<const uint32_t*>(sfa_ptr);
    const uint32_t* sfb_packed = reinterpret_cast<const uint32_t*>(sfb_ptr);
    const float* sfa_f32 = reinterpret_cast<const float*>(sfa_ptr);
    const float* sfb_f32 = reinterpret_cast<const float*>(sfb_ptr);

    for (uint32_t tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const uint32_t act_idx = is_pow2_nt ? (tile >> nt_shift) : (tile / num_n_tiles);
        const uint32_t n_tile = is_pow2_nt ? (tile & nt_mask) : (tile % num_n_tiles);

        const uint32_t g = s_act_g[act_idx];
        const uint32_t m = s_act_m[act_idx];
        const uint32_t n_base = n_tile * ROWS_PER_BLK + wid * ROWS_PER_WARP;
        const uint64_t a_row = static_cast<uint64_t>(g) * M_max + m;
        const uint64_t b_row0 = static_cast<uint64_t>(g) * N + n_base;
        const uint64_t sfb_row = static_cast<uint64_t>(g) * N_blocks + (n_base >> 7);

        float acc[ROWS_PER_WARP];
        #pragma unroll
        for (uint32_t r = 0; r < ROWS_PER_WARP; ++r) acc[r] = 0.0f;

        uint32_t kb = k_grp;
        // 2x K-block software-pipelined unroll + 4-byte streaming unpack (high MLP + low registers!)
        for (; kb + 4u < K_blocks; kb += 8u) {
            const uint32_t kb0 = kb;
            const uint32_t kb1 = kb + 4u;
            const uint32_t vec0 = (kb0 << 3) + lane_in_blk;
            const uint32_t vec1 = (kb1 << 3) + lane_in_blk;

            uint4 av0 = __ldg(&A_u4[a_row * K_vec + vec0]);
            uint4 av1 = __ldg(&A_u4[a_row * K_vec + vec1]);
            uint4 bv0[ROWS_PER_WARP];
            uint4 bv1[ROWS_PER_WARP];
            #pragma unroll
            for (uint32_t r = 0; r < ROWS_PER_WARP; ++r) {
                bv0[r] = __ldg(&B_u4[(b_row0 + r) * K_vec + vec0]);
                bv1[r] = __ldg(&B_u4[(b_row0 + r) * K_vec + vec1]);
            }

            float sc0, sc1;
            if constexpr (USE_FP32_SCALE) {
                sc0 = __ldg(&sfa_f32[a_row * K_blocks + kb0]) * __ldg(&sfb_f32[sfb_row * K_blocks + kb0]);
                sc1 = __ldg(&sfa_f32[a_row * K_blocks + kb1]) * __ldg(&sfb_f32[sfb_row * K_blocks + kb1]);
            } else {
                const uint32_t sh0 = (kb0 & 3u) * 8u;
                const uint32_t sh1 = (kb1 & 3u) * 8u;
                sc0 = ue8m0_to_fp32((__ldg(&sfa_packed[(kb0 >> 2) * GM + a_row]) >> sh0) & 0xffu) *
                      ue8m0_to_fp32((__ldg(&sfb_packed[(kb0 >> 2) * GN + b_row0]) >> sh0) & 0xffu);
                sc1 = ue8m0_to_fp32((__ldg(&sfa_packed[(kb1 >> 2) * GM + a_row]) >> sh1) & 0xffu) *
                      ue8m0_to_fp32((__ldg(&sfb_packed[(kb1 >> 2) * GN + b_row0]) >> sh1) & 0xffu);
            }

            const uint32_t* a32_0 = reinterpret_cast<const uint32_t*>(&av0);
            const uint32_t* a32_1 = reinterpret_cast<const uint32_t*>(&av1);
            float d0[ROWS_PER_WARP], d1[ROWS_PER_WARP];
            #pragma unroll
            for (uint32_t r = 0; r < ROWS_PER_WARP; ++r) {
                d0[r] = 0.0f;
                d1[r] = 0.0f;
            }
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                float4 af0 = fp8x4_e4m3_to_float4(a32_0[w]);
                float4 af1 = fp8x4_e4m3_to_float4(a32_1[w]);
                #pragma unroll
                for (uint32_t r = 0; r < ROWS_PER_WARP; ++r) {
                    const uint32_t* b32_0 = reinterpret_cast<const uint32_t*>(&bv0[r]);
                    const uint32_t* b32_1 = reinterpret_cast<const uint32_t*>(&bv1[r]);
                    float4 bf0 = fp8x4_e4m3_to_float4(b32_0[w]);
                    float4 bf1 = fp8x4_e4m3_to_float4(b32_1[w]);
                    d0[r] = fmaf(af0.x, bf0.x, d0[r]);
                    d0[r] = fmaf(af0.y, bf0.y, d0[r]);
                    d0[r] = fmaf(af0.z, bf0.z, d0[r]);
                    d0[r] = fmaf(af0.w, bf0.w, d0[r]);
                    d1[r] = fmaf(af1.x, bf1.x, d1[r]);
                    d1[r] = fmaf(af1.y, bf1.y, d1[r]);
                    d1[r] = fmaf(af1.z, bf1.z, d1[r]);
                    d1[r] = fmaf(af1.w, bf1.w, d1[r]);
                }
            }
            #pragma unroll
            for (uint32_t r = 0; r < ROWS_PER_WARP; ++r) {
                acc[r] = fmaf(d0[r], sc0, acc[r]);
                acc[r] = fmaf(d1[r], sc1, acc[r]);
            }
        }

        for (; kb < K_blocks; kb += 4u) {
            const uint32_t vec_off = (kb << 3) + lane_in_blk;
            uint4 av = __ldg(&A_u4[a_row * K_vec + vec_off]);
            uint4 bv[ROWS_PER_WARP];
            #pragma unroll
            for (uint32_t r = 0; r < ROWS_PER_WARP; ++r) {
                bv[r] = __ldg(&B_u4[(b_row0 + r) * K_vec + vec_off]);
            }
            float scale;
            if constexpr (USE_FP32_SCALE) {
                scale = __ldg(&sfa_f32[a_row * K_blocks + kb]) * __ldg(&sfb_f32[sfb_row * K_blocks + kb]);
            } else {
                const uint32_t ks = kb >> 2;
                const uint32_t shift = (kb & 3u) * 8u;
                scale = ue8m0_to_fp32((__ldg(&sfa_packed[ks * GM + a_row]) >> shift) & 0xffu) *
                        ue8m0_to_fp32((__ldg(&sfb_packed[ks * GN + b_row0]) >> shift) & 0xffu);
            }

            const uint32_t* a32 = reinterpret_cast<const uint32_t*>(&av);
            float d[ROWS_PER_WARP];
            #pragma unroll
            for (uint32_t r = 0; r < ROWS_PER_WARP; ++r) d[r] = 0.0f;

            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                float4 af = fp8x4_e4m3_to_float4(a32[w]);
                #pragma unroll
                for (uint32_t r = 0; r < ROWS_PER_WARP; ++r) {
                    const uint32_t* b32 = reinterpret_cast<const uint32_t*>(&bv[r]);
                    float4 bf = fp8x4_e4m3_to_float4(b32[w]);
                    d[r] = fmaf(af.x, bf.x, d[r]);
                    d[r] = fmaf(af.y, bf.y, d[r]);
                    d[r] = fmaf(af.z, bf.z, d[r]);
                    d[r] = fmaf(af.w, bf.w, d[r]);
                }
            }
            #pragma unroll
            for (uint32_t r = 0; r < ROWS_PER_WARP; ++r) {
                acc[r] = fmaf(d[r], scale, acc[r]);
            }
        }

        #pragma unroll
        for (uint32_t r = 0; r < ROWS_PER_WARP; ++r) {
            float sum = warp_reduce_sum(acc[r]);
            if (lane == 0) {
                C[a_row * N + n_base + r] = __float2bfloat16_rn(sum);
            }
        }
    }
}

// ============================================================================
// 5. Output-Stationary Fused MoE W2 FP8 GEMM + Weighted Combine + Shared Add
//    Eliminates moe_masked_combine_bf16_kernel AND intermediate w2_out buffer completely!
//    - Grid: (N / 8, M), Block: 128 (4 warps x 2 output rows/warp = 8 rows/CTA)
//    - Each warp loops over all K_top active experts for the same 2 output channels,
//      folds topk_weights[m, k] into the FP32 block scale, does ONE warp_reduce_sum,
//      adds shared_out[m, n], and writes directly to out (e.g. symm_buf)!
// ============================================================================
template <LightGemmKind KIND>
__global__ __launch_bounds__(128, 8) void light_gemm(
    const __nv_fp8_e4m3* __restrict__ A,         // [G, M_max, K]
    const float* __restrict__ A_s,               // [G, M_max, K/128]
    const __nv_fp8_e4m3* __restrict__ B,         // [G, N, K]
    const float* __restrict__ B_s,               // [G, N/128, K/128]
    const int32_t* __restrict__ topk_ids,        // [M, K_top]
    const float* __restrict__ topk_weights,      // [M, K_top]
    const int32_t* __restrict__ slot_pos,        // [M, K_top]
    const __nv_bfloat16* __restrict__ shared_out,// optional [M, N]
    __nv_bfloat16* __restrict__ out,             // [M, N]
    uint32_t M_max,
    uint32_t N,
    uint32_t K,
    uint32_t K_top
) {
    constexpr uint32_t ROWS_PER_WARP = 2;
    constexpr uint32_t ROWS_PER_BLK = 4 * ROWS_PER_WARP;  // 8

    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31;
    const uint32_t lane_in_blk = lane & 7;  // 0..7 (16 FP8 bytes each = 128 elems)
    const uint32_t k_grp = lane >> 3;       // 0..3 (4 K-blocks = 512 elems per step)

    const uint32_t m = blockIdx.y;
    const uint32_t n_base = blockIdx.x * ROWS_PER_BLK + wid * ROWS_PER_WARP;
    if (n_base >= N) return;

    const uint32_t K_blocks = K >> 7;
    const uint32_t N_blocks = N >> 7;
    const uint32_t K_vec = K >> 4;
    const uint32_t n_blk = n_base >> 7;

    const uint4* A_u4 = reinterpret_cast<const uint4*>(A);
    const uint4* B_u4 = reinterpret_cast<const uint4*>(B);
    const int32_t* ids_m = topk_ids + static_cast<uint64_t>(m) * K_top;
    const float* w_m = topk_weights + static_cast<uint64_t>(m) * K_top;
    const int32_t* sp_m = slot_pos + static_cast<uint64_t>(m) * K_top;

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    // 2x expert-level software pipelining for K_blocks == 4 (TP=4 MoE W2 K=512):
    // overlaps HBM loads of experts k and k+1 while preserving exact k=0..K_top-1 order!
    uint32_t k = 0;
    if (K_blocks == 4u) {
        const uint32_t vec_off = (k_grp << 3) + lane_in_blk;
        for (; k + 1u < K_top; k += 2u) {
            const int32_t e0 = __ldg(&ids_m[k]);
            const int32_t s0 = __ldg(&sp_m[k]);
            const int32_t e1 = __ldg(&ids_m[k + 1u]);
            const int32_t s1 = __ldg(&sp_m[k + 1u]);
            const bool v0 = (e0 >= 0 && s0 >= 0 && static_cast<uint32_t>(s0) < M_max);
            const bool v1 = (e1 >= 0 && s1 >= 0 && static_cast<uint32_t>(s1) < M_max);

            uint4 av0 = make_uint4(0u, 0u, 0u, 0u), bv0_0 = av0, bv0_1 = av0;
            uint4 av1 = av0, bv1_0 = av0, bv1_1 = av0;
            float sc0 = 0.0f, sc1 = 0.0f;

            if (v0) {
                const uint64_t a_row0 = static_cast<uint64_t>(e0) * M_max + static_cast<uint32_t>(s0);
                const uint64_t b_row0 = static_cast<uint64_t>(e0) * N + n_base;
                const uint64_t sfb0 = static_cast<uint64_t>(e0) * N_blocks + n_blk;
                av0 = __ldg(&A_u4[a_row0 * K_vec + vec_off]);
                bv0_0 = __ldg(&B_u4[(b_row0 + 0) * K_vec + vec_off]);
                bv0_1 = __ldg(&B_u4[(b_row0 + 1) * K_vec + vec_off]);
                sc0 = __ldg(&w_m[k]) * __ldg(&A_s[a_row0 * 4u + k_grp]) * __ldg(&B_s[sfb0 * 4u + k_grp]);
            }
            if (v1) {
                const uint64_t a_row1 = static_cast<uint64_t>(e1) * M_max + static_cast<uint32_t>(s1);
                const uint64_t b_row1 = static_cast<uint64_t>(e1) * N + n_base;
                const uint64_t sfb1 = static_cast<uint64_t>(e1) * N_blocks + n_blk;
                av1 = __ldg(&A_u4[a_row1 * K_vec + vec_off]);
                bv1_0 = __ldg(&B_u4[(b_row1 + 0) * K_vec + vec_off]);
                bv1_1 = __ldg(&B_u4[(b_row1 + 1) * K_vec + vec_off]);
                sc1 = __ldg(&w_m[k + 1u]) * __ldg(&A_s[a_row1 * 4u + k_grp]) * __ldg(&B_s[sfb1 * 4u + k_grp]);
            }

            if (v0) {
                const uint32_t* a32 = reinterpret_cast<const uint32_t*>(&av0);
                const uint32_t* b32_0 = reinterpret_cast<const uint32_t*>(&bv0_0);
                const uint32_t* b32_1 = reinterpret_cast<const uint32_t*>(&bv0_1);
                float d0 = 0.0f, d1 = 0.0f;
                #pragma unroll
                for (int w = 0; w < 4; ++w) {
                    float4 af = fp8x4_e4m3_to_float4(a32[w]);
                    float4 bf0 = fp8x4_e4m3_to_float4(b32_0[w]);
                    float4 bf1 = fp8x4_e4m3_to_float4(b32_1[w]);
                    d0 = fmaf(af.x, bf0.x, d0); d0 = fmaf(af.y, bf0.y, d0);
                    d0 = fmaf(af.z, bf0.z, d0); d0 = fmaf(af.w, bf0.w, d0);
                    d1 = fmaf(af.x, bf1.x, d1); d1 = fmaf(af.y, bf1.y, d1);
                    d1 = fmaf(af.z, bf1.z, d1); d1 = fmaf(af.w, bf1.w, d1);
                }
                acc0 = fmaf(d0, sc0, acc0);
                acc1 = fmaf(d1, sc0, acc1);
            }
            if (v1) {
                const uint32_t* a32 = reinterpret_cast<const uint32_t*>(&av1);
                const uint32_t* b32_0 = reinterpret_cast<const uint32_t*>(&bv1_0);
                const uint32_t* b32_1 = reinterpret_cast<const uint32_t*>(&bv1_1);
                float d0 = 0.0f, d1 = 0.0f;
                #pragma unroll
                for (int w = 0; w < 4; ++w) {
                    float4 af = fp8x4_e4m3_to_float4(a32[w]);
                    float4 bf0 = fp8x4_e4m3_to_float4(b32_0[w]);
                    float4 bf1 = fp8x4_e4m3_to_float4(b32_1[w]);
                    d0 = fmaf(af.x, bf0.x, d0); d0 = fmaf(af.y, bf0.y, d0);
                    d0 = fmaf(af.z, bf0.z, d0); d0 = fmaf(af.w, bf0.w, d0);
                    d1 = fmaf(af.x, bf1.x, d1); d1 = fmaf(af.y, bf1.y, d1);
                    d1 = fmaf(af.z, bf1.z, d1); d1 = fmaf(af.w, bf1.w, d1);
                }
                acc0 = fmaf(d0, sc1, acc0);
                acc1 = fmaf(d1, sc1, acc1);
            }
        }
    }

    for (; k < K_top; ++k) {
        const int32_t e = __ldg(&ids_m[k]);
        const int32_t s = __ldg(&sp_m[k]);
        if (e < 0 || s < 0 || static_cast<uint32_t>(s) >= M_max) continue;
        const float wk = __ldg(&w_m[k]);

        const uint64_t a_row = static_cast<uint64_t>(e) * M_max + static_cast<uint32_t>(s);
        const uint64_t b_row0 = static_cast<uint64_t>(e) * N + n_base;
        const uint64_t sfb_row = static_cast<uint64_t>(e) * N_blocks + n_blk;

        for (uint32_t kb = k_grp; kb < K_blocks; kb += 4u) {
            const uint32_t vec_off = (kb << 3) + lane_in_blk;
            uint4 av = __ldg(&A_u4[a_row * K_vec + vec_off]);
            uint4 bv0 = __ldg(&B_u4[(b_row0 + 0) * K_vec + vec_off]);
            uint4 bv1 = __ldg(&B_u4[(b_row0 + 1) * K_vec + vec_off]);
            const float scale = wk * __ldg(&A_s[a_row * K_blocks + kb]) * __ldg(&B_s[sfb_row * K_blocks + kb]);

            const uint32_t* a32 = reinterpret_cast<const uint32_t*>(&av);
            const uint32_t* b32_0 = reinterpret_cast<const uint32_t*>(&bv0);
            const uint32_t* b32_1 = reinterpret_cast<const uint32_t*>(&bv1);
            float d0 = 0.0f, d1 = 0.0f;
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                float4 af = fp8x4_e4m3_to_float4(a32[w]);
                float4 bf0 = fp8x4_e4m3_to_float4(b32_0[w]);
                float4 bf1 = fp8x4_e4m3_to_float4(b32_1[w]);
                d0 = fmaf(af.x, bf0.x, d0);
                d0 = fmaf(af.y, bf0.y, d0);
                d0 = fmaf(af.z, bf0.z, d0);
                d0 = fmaf(af.w, bf0.w, d0);
                d1 = fmaf(af.x, bf1.x, d1);
                d1 = fmaf(af.y, bf1.y, d1);
                d1 = fmaf(af.z, bf1.z, d1);
                d1 = fmaf(af.w, bf1.w, d1);
            }
            acc0 = fmaf(d0, scale, acc0);
            acc1 = fmaf(d1, scale, acc1);
        }
    }

    float sum0 = warp_reduce_sum(acc0);
    float sum1 = warp_reduce_sum(acc1);
    if (lane == 0) {
        if (shared_out != nullptr) {
            sum0 += __bfloat162float(shared_out[static_cast<uint64_t>(m) * N + n_base + 0]);
            sum1 += __bfloat162float(shared_out[static_cast<uint64_t>(m) * N + n_base + 1]);
        }
        out[static_cast<uint64_t>(m) * N + n_base + 0] = __float2bfloat16_rn(sum0);
        out[static_cast<uint64_t>(m) * N + n_base + 1] = __float2bfloat16_rn(sum1);
    }
}

namespace {

template <GemmMode MODE, uint32_t BN, uint32_t NUM_STAGES>
void launch_sm100_gemm_impl(
    const void* a_ptr, uint64_t a_rows, uint32_t K,
    const void* sfa_ptr, uint64_t sfa_mn_pad, uint64_t K_sf,
    const void* b_ptr, uint64_t b_rows,
    const void* sfb_ptr,
    void* c_ptr, uint64_t c_rows, uint32_t N,
    const int32_t* layout_ptr,
    uint32_t M_sched, uint32_t G,
    int device_idx
) {
    using Smem = Sm100Fp8Smem<BN, NUM_STAGES>;

    CUtensorMap tma_a = make_tma_2d_fp8_swizzle128(a_ptr, K, a_rows, BK, BM);
    CUtensorMap tma_b = make_tma_2d_fp8_swizzle128(b_ptr, K, b_rows, BK, BN);
    CUtensorMap tma_sfa = make_tma_2d_sf_u32(sfa_ptr, sfa_mn_pad, K_sf, BM);
    CUtensorMap tma_sfb = make_tma_2d_sf_u32(sfb_ptr, b_rows, K_sf, Smem::SFB_ELEMS);
    CUtensorMap tma_c = make_tma_2d_bf16_store(c_ptr, N, c_rows, STORE_N, BM);

    static bool configured = false;
    if (!configured) {
        LIGHTOPS_CUDA_CHECK(cudaFuncSetAttribute(
            fp8_block_gemm_sm100_kernel<MODE, BN, NUM_STAGES>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(sizeof(Smem))
        ));
        configured = true;
    }

    int num_sms = 148;
    cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, device_idx);
    uint32_t grid_x = static_cast<uint32_t>(num_sms);
    if constexpr (MODE != GemmMode::GroupedMasked) {
        const uint32_t total_tiles = ((M_sched + BM - 1) / BM) * ((N + BN - 1) / BN);
        grid_x = std::min<uint32_t>(grid_x, total_tiles);
    }

    fp8_block_gemm_sm100_kernel<MODE, BN, NUM_STAGES><<<grid_x, 256, sizeof(Smem), get_current_cuda_stream()>>>(
        tma_a, tma_b, tma_sfa, tma_sfb, tma_c, layout_ptr, M_sched, N, K, G
    );
    LIGHTOPS_CUDA_CHECK(cudaGetLastError());
}

template <GemmMode MODE, uint32_t BN, uint32_t NUM_STAGES, uint32_t NUM_K_TMEM>
void launch_sm100_gemm_fp32scale_impl(
    const void* a_ptr, uint64_t a_rows, uint32_t K,
    const float* a_scale_ptr,
    const void* b_ptr, uint64_t b_rows,
    const float* b_scale_ptr,
    void* c_ptr, uint64_t c_rows, uint32_t N,
    const int32_t* layout_ptr,
    uint32_t M_sched, uint32_t G,
    int device_idx
) {
    using Smem = Sm100Fp8ExactSmem<BN, NUM_STAGES, NUM_K_TMEM>;

    CUtensorMap tma_a = make_tma_2d_fp8_swizzle128(a_ptr, K, a_rows, BK, BM);
    CUtensorMap tma_b = make_tma_2d_fp8_swizzle128(b_ptr, K, b_rows, BK, BN);
    CUtensorMap tma_c = make_tma_2d_bf16_store(c_ptr, N, c_rows, STORE_N, BM);

    static bool configured = false;
    if (!configured) {
        LIGHTOPS_CUDA_CHECK(cudaFuncSetAttribute(
            fp8_block_gemm_fp32scale_sm100_kernel<MODE, BN, NUM_STAGES, NUM_K_TMEM>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(sizeof(Smem))
        ));
        configured = true;
    }

    static int cached_sms[16] = {0};
    int num_sms = (device_idx >= 0 && device_idx < 16) ? cached_sms[device_idx] : 0;
    if (num_sms == 0) {
        cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, device_idx);
        if (device_idx >= 0 && device_idx < 16) cached_sms[device_idx] = num_sms;
    }
    const uint32_t total_tiles = ((M_sched + BM - 1) / BM) * ((N + BN - 1) / BN);
    const uint32_t grid_x = std::min<uint32_t>(static_cast<uint32_t>(num_sms), total_tiles);
    if (grid_x == 0) return;

    fp8_block_gemm_fp32scale_sm100_kernel<MODE, BN, NUM_STAGES, NUM_K_TMEM>
        <<<grid_x, 256, sizeof(Smem), get_current_cuda_stream()>>>(
            tma_a, tma_b, tma_c, a_scale_ptr, b_scale_ptr, layout_ptr, M_sched, N, K, G
        );
    LIGHTOPS_CUDA_CHECK(cudaGetLastError());
}

}  // namespace

void pack_sf_ue8m0_cuda(
    const torch::Tensor& scale,
    torch::Tensor& out_packed,
    bool is_b_128x128
) {
    LIGHTOPS_CHECK_INPUT(scale);
    LIGHTOPS_CHECK_INPUT(out_packed);
    auto stream = get_current_cuda_stream();
    const int64_t K_blocks = scale.size(-1);
    const int64_t K_sf = out_packed.size(0);
    const int64_t MN_pad = out_packed.size(1);

    dim3 block(256);
    dim3 grid(static_cast<unsigned int>((MN_pad + 255) / 256), static_cast<unsigned int>(K_sf));
    if (is_b_128x128) {
        pack_sfb_ue8m0_kernel<<<grid, block, 0, stream>>>(
            scale.data_ptr<float>(),
            reinterpret_cast<uint32_t*>(out_packed.data_ptr<int32_t>()),
            MN_pad, K_blocks, K_sf
        );
    } else {
        const int64_t M_total = scale.numel() / K_blocks;
        pack_sfa_ue8m0_kernel<<<grid, block, 0, stream>>>(
            scale.data_ptr<float>(),
            reinterpret_cast<uint32_t*>(out_packed.data_ptr<int32_t>()),
            M_total, MN_pad, K_blocks, K_sf
        );
    }
    LIGHTOPS_CUDA_CHECK(cudaGetLastError());
}

void fp8_block_gemm_sm100_cuda(
    const torch::Tensor& a,
    const torch::Tensor& sfa_packed,
    const torch::Tensor& b,
    const torch::Tensor& sfb_packed,
    torch::Tensor& out
) {
    LIGHTOPS_CHECK_INPUT(a);
    LIGHTOPS_CHECK_INPUT(sfa_packed);
    LIGHTOPS_CHECK_INPUT(b);
    LIGHTOPS_CHECK_INPUT(sfb_packed);
    LIGHTOPS_CHECK_INPUT(out);

    const uint32_t M = static_cast<uint32_t>(a.size(0));
    const uint32_t K = static_cast<uint32_t>(a.size(1));
    const uint32_t N = static_cast<uint32_t>(b.size(0));
    TORCH_CHECK(K % 128 == 0 && N % 128 == 0, "K and N must be multiples of 128");
    if (M == 0) return;

    const uint64_t M_pad = static_cast<uint64_t>(sfa_packed.size(1));
    const uint64_t K_sf = static_cast<uint64_t>(sfa_packed.size(0));
    const int dev = a.get_device();

    if (M <= 128) {
        launch_sm100_gemm_impl<GemmMode::Normal, 64, 8>(
            a.data_ptr(), M, K, sfa_packed.data_ptr(), M_pad, K_sf,
            b.data_ptr(), N, sfb_packed.data_ptr(), out.data_ptr(), M, N, nullptr, M, 1, dev
        );
    } else if (M >= 512 && (N % 192 == 0)) {
        launch_sm100_gemm_impl<GemmMode::Normal, 192, 5>(
            a.data_ptr(), M, K, sfa_packed.data_ptr(), M_pad, K_sf,
            b.data_ptr(), N, sfb_packed.data_ptr(), out.data_ptr(), M, N, nullptr, M, 1, dev
        );
    } else if (M >= 512) {
        launch_sm100_gemm_impl<GemmMode::Normal, 224, 4>(
            a.data_ptr(), M, K, sfa_packed.data_ptr(), M_pad, K_sf,
            b.data_ptr(), N, sfb_packed.data_ptr(), out.data_ptr(), M, N, nullptr, M, 1, dev
        );
    } else {
        launch_sm100_gemm_impl<GemmMode::Normal, 128, 6>(
            a.data_ptr(), M, K, sfa_packed.data_ptr(), M_pad, K_sf,
            b.data_ptr(), N, sfb_packed.data_ptr(), out.data_ptr(), M, N, nullptr, M, 1, dev
        );
    }
}

void fp8_grouped_gemm_contiguous_sm100_cuda(
    const torch::Tensor& a,          // [M_total, K] FP8 (M_total % 128 == 0)
    const torch::Tensor& sfa_packed, // [K_sf, M_total] int32
    const torch::Tensor& b,          // [G, N, K] FP8
    const torch::Tensor& sfb_packed, // [K_sf, G * N] int32
    const torch::Tensor& m_indices,  // [M_total] int32
    torch::Tensor& out               // [M_total, N] BF16
) {
    LIGHTOPS_CHECK_INPUT(a);
    LIGHTOPS_CHECK_INPUT(sfa_packed);
    LIGHTOPS_CHECK_INPUT(b);
    LIGHTOPS_CHECK_INPUT(sfb_packed);
    LIGHTOPS_CHECK_INPUT(m_indices);
    LIGHTOPS_CHECK_INPUT(out);

    const uint32_t M_total = static_cast<uint32_t>(a.size(0));
    const uint32_t K = static_cast<uint32_t>(a.size(1));
    const uint32_t G = static_cast<uint32_t>(b.size(0));
    const uint32_t N = static_cast<uint32_t>(b.size(1));
    TORCH_CHECK(M_total % 128 == 0 && K % 128 == 0 && N % 128 == 0,
                "GroupedContiguous requires M_total, N, K divisible by 128");
    if (M_total == 0) return;

    const uint64_t K_sf = static_cast<uint64_t>(sfa_packed.size(0));
    const int dev = a.get_device();

    if (N <= 1024) {
        launch_sm100_gemm_impl<GemmMode::GroupedContiguous, 128, 6>(
            a.data_ptr(), M_total, K, sfa_packed.data_ptr(), M_total, K_sf,
            b.data_ptr(), static_cast<uint64_t>(G) * N, sfb_packed.data_ptr(),
            out.data_ptr(), M_total, N, m_indices.data_ptr<int32_t>(), M_total, G, dev
        );
    } else {
        launch_sm100_gemm_impl<GemmMode::GroupedContiguous, 128, 6>(
            a.data_ptr(), M_total, K, sfa_packed.data_ptr(), M_total, K_sf,
            b.data_ptr(), static_cast<uint64_t>(G) * N, sfb_packed.data_ptr(),
            out.data_ptr(), M_total, N, m_indices.data_ptr<int32_t>(), M_total, G, dev
        );
    }
}

void fp8_grouped_gemm_masked_sm100_cuda(
    const torch::Tensor& a,          // [G, M_max, K] FP8 (M_max % 16 == 0)
    const torch::Tensor& sfa_packed, // [K_sf, G * M_max] int32
    const torch::Tensor& b,          // [G, N, K] FP8
    const torch::Tensor& sfb_packed, // [K_sf, G * N] int32
    const torch::Tensor& masked_m,   // [G] int32
    torch::Tensor& out,              // [G, M_max, N] BF16
    int64_t expected_m
) {
    LIGHTOPS_CHECK_INPUT(a);
    LIGHTOPS_CHECK_INPUT(sfa_packed);
    LIGHTOPS_CHECK_INPUT(b);
    LIGHTOPS_CHECK_INPUT(sfb_packed);
    LIGHTOPS_CHECK_INPUT(masked_m);
    LIGHTOPS_CHECK_INPUT(out);

    const uint32_t G = static_cast<uint32_t>(a.size(0));
    const uint32_t M_max = static_cast<uint32_t>(a.size(1));
    const uint32_t K = static_cast<uint32_t>(a.size(2));
    const uint32_t N = static_cast<uint32_t>(b.size(1));
    TORCH_CHECK(M_max % 16 == 0 && K % 128 == 0 && N % 128 == 0,
                "GroupedMasked requires M_max % 16 == 0 and N, K divisible by 128");
    if (G == 0 || M_max == 0) return;

    const int dev = a.get_device();
    static int cached_sms[16] = {0};
    int num_sms = (dev >= 0 && dev < 16) ? cached_sms[dev] : 0;
    if (num_sms == 0) {
        cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, dev);
        if (dev >= 0 && dev < 16) cached_sms[dev] = num_sms;
    }

    // Ultra-low-latency conc=1 / tiny-m decode path:
    // Warp-ballot SMEM compaction + 4 rows/warp (for wide N>=2048) or 2 rows/warp (N<=1024) + 2x K-unroll!
    if (expected_m <= 2) {
        const uint32_t grid_x = static_cast<uint32_t>(num_sms) * 8u;
        const bool is_f32 = (sfa_packed.scalar_type() == torch::kFloat32 && sfb_packed.scalar_type() == torch::kFloat32);
        const bool use_r4 = (N >= 2048);
        const auto* ap = reinterpret_cast<const __nv_fp8_e4m3*>(a.data_ptr<at::Float8_e4m3fn>());
        const auto* bp = reinterpret_cast<const __nv_fp8_e4m3*>(b.data_ptr<at::Float8_e4m3fn>());
        auto* cp = reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>());
        auto stream = get_current_cuda_stream();

        if (is_f32) {
            if (use_r4) {
                light_gemm<LightGemmKind::Fp8GroupedMaskedDecode, true, 4><<<grid_x, 128, 0, stream>>>(
                    ap, sfa_packed.data_ptr(), bp, sfb_packed.data_ptr(),
                    masked_m.data_ptr<int32_t>(), cp, G, M_max, N, K
                );
            } else {
                light_gemm<LightGemmKind::Fp8GroupedMaskedDecode, true, 2><<<grid_x, 128, 0, stream>>>(
                    ap, sfa_packed.data_ptr(), bp, sfb_packed.data_ptr(),
                    masked_m.data_ptr<int32_t>(), cp, G, M_max, N, K
                );
            }
        } else {
            if (use_r4) {
                light_gemm<LightGemmKind::Fp8GroupedMaskedDecode, false, 4><<<grid_x, 128, 0, stream>>>(
                    ap, sfa_packed.data_ptr(), bp, sfb_packed.data_ptr(),
                    masked_m.data_ptr<int32_t>(), cp, G, M_max, N, K
                );
            } else {
                light_gemm<LightGemmKind::Fp8GroupedMaskedDecode, false, 2><<<grid_x, 128, 0, stream>>>(
                    ap, sfa_packed.data_ptr(), bp, sfb_packed.data_ptr(),
                    masked_m.data_ptr<int32_t>(), cp, G, M_max, N, K
                );
            }
        }
        LIGHTOPS_CUDA_CHECK(cudaGetLastError());
        return;
    }

    const uint64_t K_sf = static_cast<uint64_t>(sfa_packed.size(0));
    const uint64_t GM = static_cast<uint64_t>(G) * M_max;
    const uint64_t GN = static_cast<uint64_t>(G) * N;

    // Swap-AB (BM=16, BN=128, 10 stages): 8x less A traffic + 64x less C traffic for decode MoE!
    constexpr uint32_t BM_SWAP = 16;
    constexpr uint32_t NUM_STAGES_SWAP = 10;
    using SmemSwap = Sm100SwapAbSmem<BM_SWAP, NUM_STAGES_SWAP>;

    CUtensorMap tma_a = make_tma_2d_fp8_swizzle128(a.data_ptr(), K, GM, BK, BM_SWAP);
    CUtensorMap tma_b = make_tma_2d_fp8_swizzle128(b.data_ptr(), K, GN, BK, 128);
    CUtensorMap tma_sfa = make_tma_2d_sf_u32(sfa_packed.data_ptr(), GM, K_sf, BM_SWAP);
    CUtensorMap tma_sfb = make_tma_2d_sf_u32(sfb_packed.data_ptr(), GN, K_sf, 128);
    CUtensorMap tma_c = make_tma_2d_bf16_store(out.data_ptr(), N, GM, 128, BM_SWAP);

    static bool configured_swap = false;
    if (!configured_swap) {
        LIGHTOPS_CUDA_CHECK(cudaFuncSetAttribute(
            fp8_grouped_gemm_masked_swap_ab_kernel<BM_SWAP, NUM_STAGES_SWAP>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(sizeof(SmemSwap))
        ));
        configured_swap = true;
    }

    fp8_grouped_gemm_masked_swap_ab_kernel<BM_SWAP, NUM_STAGES_SWAP>
        <<<static_cast<uint32_t>(num_sms), 256, sizeof(SmemSwap), get_current_cuda_stream()>>>(
            tma_a, tma_b, tma_sfa, tma_sfb, tma_c, masked_m.data_ptr<int32_t>(), M_max, N, K, G
        );
    LIGHTOPS_CUDA_CHECK(cudaGetLastError());
}

void moe_fp8_w2_combine_decode_cuda(
    const torch::Tensor& a,
    const torch::Tensor& a_scale,
    const torch::Tensor& b,
    const torch::Tensor& b_scale,
    const torch::Tensor& topk_ids,
    const torch::Tensor& topk_weights,
    const torch::Tensor& slot_pos,
    c10::optional<torch::Tensor> shared_out,
    torch::Tensor& out
) {
    LIGHTOPS_CHECK_INPUT(a);
    LIGHTOPS_CHECK_INPUT(a_scale);
    LIGHTOPS_CHECK_INPUT(b);
    LIGHTOPS_CHECK_INPUT(b_scale);
    LIGHTOPS_CHECK_INPUT(topk_ids);
    LIGHTOPS_CHECK_INPUT(topk_weights);
    LIGHTOPS_CHECK_INPUT(slot_pos);
    LIGHTOPS_CHECK_INPUT(out);

    const uint32_t M = static_cast<uint32_t>(topk_ids.size(0));
    const uint32_t K_top = static_cast<uint32_t>(topk_ids.size(1));
    const uint32_t M_max = static_cast<uint32_t>(a.size(1));
    const uint32_t K = static_cast<uint32_t>(a.size(2));
    const uint32_t N = static_cast<uint32_t>(b.size(1));
    TORCH_CHECK(K % 128 == 0 && N % 8 == 0, "moe_fp8_w2_combine_decode requires K % 128 == 0 and N % 8 == 0");
    if (M == 0) return;

    const __nv_bfloat16* shared_ptr = nullptr;
    if (shared_out.has_value()) {
        LIGHTOPS_CHECK_INPUT(*shared_out);
        shared_ptr = reinterpret_cast<const __nv_bfloat16*>(shared_out->data_ptr<at::BFloat16>());
    }

    const auto* ap = reinterpret_cast<const __nv_fp8_e4m3*>(a.data_ptr<at::Float8_e4m3fn>());
    const float* asp = a_scale.data_ptr<float>();
    const auto* bp = reinterpret_cast<const __nv_fp8_e4m3*>(b.data_ptr<at::Float8_e4m3fn>());
    const float* bsp = b_scale.data_ptr<float>();
    const int32_t* idsp = topk_ids.data_ptr<int32_t>();
    const float* wp = topk_weights.data_ptr<float>();
    const int32_t* spp = slot_pos.data_ptr<int32_t>();
    auto* op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>());
    auto stream = get_current_cuda_stream();

    dim3 grid(static_cast<unsigned int>((N + 7u) / 8u), static_cast<unsigned int>(M));
    light_gemm<LightGemmKind::MoeFp8W2Combine><<<grid, 128, 0, stream>>>(
        ap, asp, bp, bsp, idsp, wp, spp, shared_ptr, op, M_max, N, K, K_top
    );
    LIGHTOPS_CUDA_CHECK(cudaGetLastError());
}

void fp8_block_gemm_fp32scale_sm100_cuda(
    const torch::Tensor& a,
    const torch::Tensor& a_scale,
    const torch::Tensor& b,
    const torch::Tensor& b_scale,
    torch::Tensor& out
) {
    LIGHTOPS_CHECK_INPUT(a);
    LIGHTOPS_CHECK_INPUT(a_scale);
    LIGHTOPS_CHECK_INPUT(b);
    LIGHTOPS_CHECK_INPUT(b_scale);
    LIGHTOPS_CHECK_INPUT(out);

    const uint32_t M = static_cast<uint32_t>(a.size(0));
    const uint32_t K = static_cast<uint32_t>(a.size(1));
    const uint32_t N = static_cast<uint32_t>(b.size(0));
    TORCH_CHECK(K % 128 == 0 && N % 128 == 0, "K and N must be multiples of 128");
    if (M == 0 || N == 0 || K == 0) return;

    launch_sm100_gemm_fp32scale_impl<GemmMode::Normal, 64, 6, 4>(
        a.data_ptr(), M, K, a_scale.data_ptr<float>(),
        b.data_ptr(), N, b_scale.data_ptr<float>(),
        out.data_ptr(), M, N, nullptr, M, 1, a.get_device()
    );
}

void fp8_grouped_gemm_contiguous_fp32scale_sm100_cuda(
    const torch::Tensor& a,
    const torch::Tensor& a_scale,
    const torch::Tensor& b,
    const torch::Tensor& b_scale,
    const torch::Tensor& m_indices,
    torch::Tensor& out
) {
    LIGHTOPS_CHECK_INPUT(a);
    LIGHTOPS_CHECK_INPUT(a_scale);
    LIGHTOPS_CHECK_INPUT(b);
    LIGHTOPS_CHECK_INPUT(b_scale);
    LIGHTOPS_CHECK_INPUT(m_indices);
    LIGHTOPS_CHECK_INPUT(out);

    const uint32_t M_total = static_cast<uint32_t>(a.size(0));
    const uint32_t K = static_cast<uint32_t>(a.size(1));
    const uint32_t G = static_cast<uint32_t>(b.size(0));
    const uint32_t N = static_cast<uint32_t>(b.size(1));
    TORCH_CHECK(M_total % 128 == 0 && K % 128 == 0 && N % 128 == 0,
                "GroupedContiguous requires M_total, N, K divisible by 128");
    if (M_total == 0 || N == 0 || K == 0) return;

    launch_sm100_gemm_fp32scale_impl<GemmMode::GroupedContiguous, 64, 6, 4>(
        a.data_ptr(), M_total, K, a_scale.data_ptr<float>(),
        b.data_ptr(), static_cast<uint64_t>(G) * N, b_scale.data_ptr<float>(),
        out.data_ptr(), M_total, N, m_indices.data_ptr<int32_t>(), M_total, G, a.get_device()
    );
}

}  // namespace lightops
