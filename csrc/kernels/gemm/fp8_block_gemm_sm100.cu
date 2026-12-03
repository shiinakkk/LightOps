#include "lightops/common.h"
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
//    sfa_packed: [K/512, M_pad] uint32_t (4 UE8M0 bytes per uint32_t)
//    sfb_packed: [K/512, N_pad] uint32_t (128x128 broadcast to N rows)
// ============================================================================
__global__ void pack_sfa_ue8m0_kernel(
    const float* __restrict__ a_scale,  // [M, K/128]
    uint32_t* __restrict__ out,         // [K_sf, M_pad]
    int64_t M,
    int64_t M_pad,
    int64_t K_blocks,                   // K / 128
    int64_t K_sf                        // ceil(K_blocks / 4)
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
    const float* __restrict__ b_scale,  // [N/128, K/128]
    uint32_t* __restrict__ out,         // [K_sf, N]
    int64_t N,
    int64_t K_blocks,
    int64_t K_sf
) {
    const int64_t n = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t ks = blockIdx.y;
    if (n >= N) return;

    const int64_t nb = n >> 7;
    const int64_t kb0 = ks * 4;
    uint8_t e0 = (kb0 + 0 < K_blocks) ? fp32_to_ue8m0_ceil(b_scale[nb * K_blocks + kb0 + 0]) : 127;
    uint8_t e1 = (kb0 + 1 < K_blocks) ? fp32_to_ue8m0_ceil(b_scale[nb * K_blocks + kb0 + 1]) : 127;
    uint8_t e2 = (kb0 + 2 < K_blocks) ? fp32_to_ue8m0_ceil(b_scale[nb * K_blocks + kb0 + 2]) : 127;
    uint8_t e3 = (kb0 + 3 < K_blocks) ? fp32_to_ue8m0_ceil(b_scale[nb * K_blocks + kb0 + 3]) : 127;
    out[ks * N + n] = pack_ue8m0x4(e0, e1, e2, e3);
}

// ============================================================================
// 2. Blackwell SM100 / SM103 Native tcgen05 1D1D FP8 Block-Scaled GEMM
//    - Templated over BN (64 / 128 / 192 / 224) & NUM_STAGES
//    - Double-buffered TMEM epilogue (2 * BN + 4 + 4*SFB_BLOCKS <= 512 cols)
//    - Double-buffered SMEM + TMA 2D Store Epilogue (tmem_ld_32x32b_x32 -> TMA store)
//    - 4 warp-specialized roles (256 threads):
//        Warp 0: TMA Producer (A, B, SFA, SFB)
//        Warp 1: UMMA Consumer (tcgen05.cp UTCCP + tcgen05.mma.kind::mxf8f6f4.block_scale)
//        Warp 2: UTCCP SMEM Transposer (128 u32 -> 32x4 layout)
//        Warps 4..7: TMEM -> SMEM -> TMA 2D Store Epilogue
// ============================================================================
constexpr uint32_t BM = 128;
constexpr uint32_t BK = 128;
constexpr uint32_t UMMA_K = 32;
constexpr uint32_t NUM_EPI_STAGES = 2;
constexpr uint32_t STORE_N = 32;            // 32 BF16 = 64B/row, 2 stages x 128 x 64B = 16 KB
constexpr uint32_t NUM_TMA_STORE_BUFS = 2;

template <uint32_t BN, uint32_t NUM_STAGES>
struct __align__(1024) Sm100Fp8Smem {
    static constexpr uint32_t SFB_BLOCKS = (BN + 127) / 128;
    static constexpr uint32_t SFB_ELEMS = SFB_BLOCKS * 128;
    static constexpr uint32_t SMEM_A_STAGE = BM * BK;
    static constexpr uint32_t SMEM_B_STAGE = BN * BK;
    static constexpr uint32_t SMEM_SFA_STAGE = 128 * sizeof(uint32_t);
    static constexpr uint32_t SMEM_SFB_STAGE = SFB_ELEMS * sizeof(uint32_t);

    // Double-buffered TMA store staging buffer: 2 x 128 x 32 BF16 = 16 KB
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

__device__ __forceinline__ void utccp_warp_transpose(uint32_t* smem_ptr, int lane) {
    uint32_t v0 = smem_ptr[0 * 32 + lane];
    uint32_t v1 = smem_ptr[1 * 32 + lane];
    uint32_t v2 = smem_ptr[2 * 32 + lane];
    uint32_t v3 = smem_ptr[3 * 32 + lane];
    __syncwarp();
    reinterpret_cast<uint4*>(smem_ptr)[lane] = make_uint4(v0, v1, v2, v3);
}

__device__ __forceinline__ void decode_tile_id(
    uint32_t tile_id,
    uint32_t num_m_blocks,
    uint32_t num_n_blocks,
    uint32_t& m_blk,
    uint32_t& n_blk
) {
    constexpr uint32_t GROUP_M = 8;
    const uint32_t tiles_per_group = GROUP_M * num_n_blocks;
    const uint32_t group_id = tile_id / tiles_per_group;
    const uint32_t first_m = group_id * GROUP_M;
    const uint32_t group_m = min(num_m_blocks - first_m, GROUP_M);
    const uint32_t in_group = tile_id % tiles_per_group;
    m_blk = first_m + (in_group % group_m);
    n_blk = in_group / group_m;
}

template <uint32_t BN, uint32_t NUM_STAGES>
__global__ void __launch_bounds__(256, 1)
fp8_block_gemm_sm100_kernel(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const __grid_constant__ CUtensorMap tma_sfa,
    const __grid_constant__ CUtensorMap tma_sfb,
    const __grid_constant__ CUtensorMap tma_c,
    uint32_t M,
    uint32_t N,
    uint32_t K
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

    const uint32_t num_m_blocks = (M + BM - 1) / BM;
    const uint32_t num_n_blocks = (N + BN - 1) / BN;
    const uint32_t total_tiles = num_m_blocks * num_n_blocks;
    const uint32_t num_k_blocks = K / BK;

    // ------------------------------------------------------------------------
    // Role 0: Warp 0 — TMA Producer
    // ------------------------------------------------------------------------
    if (wid == 0) {
        if (elect_one_sync()) {
            uint32_t stage = 0;
            uint32_t phase = 0;
            for (uint32_t tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
                uint32_t m_blk, n_blk;
                decode_tile_id(tile, num_m_blocks, num_n_blocks, m_blk, n_blk);
                const int32_t m_off = static_cast<int32_t>(m_blk * BM);
                const int32_t n_off = static_cast<int32_t>(n_blk * BN);

                for (uint32_t kb = 0; kb < num_k_blocks; ++kb) {
                    mbarrier_wait(&smem.empty_bar[stage], phase ^ 1u);

                    uint32_t tx_bytes = Smem::SMEM_A_STAGE + Smem::SMEM_B_STAGE;
                    const int32_t k_off = static_cast<int32_t>(kb * BK);
                    tma_load_2d(smem.a[stage], &tma_a, &smem.full_bar[stage], k_off, m_off);
                    tma_load_2d(smem.b[stage], &tma_b, &smem.full_bar[stage], k_off, n_off);

                    if ((kb & 3u) == 0u) {
                        const int32_t ks = static_cast<int32_t>(kb >> 2);
                        tma_load_2d(smem.sfa[stage], &tma_sfa, &smem.full_bar[stage], m_off, ks);
                        tma_load_2d(smem.sfb[stage], &tma_sfb, &smem.full_bar[stage], n_off, ks);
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
        for (uint32_t tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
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

            for (uint32_t tile = blockIdx.x; tile < total_tiles; tile += gridDim.x, ++iter) {
                const uint32_t epi_stage = iter % NUM_EPI_STAGES;
                const uint32_t epi_phase = (iter / NUM_EPI_STAGES) & 1u;
                const uint32_t tmem_c_col = tmem_base + epi_stage * BN;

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
        const uint32_t epi_tid = tid - 128;  // 0..127 (1 row per thread)
        const uint32_t tmem_base = smem.tmem_base_addr;
        uint32_t iter = 0;
        uint32_t store_buf = 0;

        for (uint32_t tile = blockIdx.x; tile < total_tiles; tile += gridDim.x, ++iter) {
            const uint32_t epi_stage = iter % NUM_EPI_STAGES;
            const uint32_t epi_phase = (iter / NUM_EPI_STAGES) & 1u;
            const uint32_t tmem_c_col = tmem_base + epi_stage * BN;

            uint32_t m_blk, n_blk;
            decode_tile_id(tile, num_m_blocks, num_n_blocks, m_blk, n_blk);
            const int32_t m_base = static_cast<int32_t>(m_blk * BM);
            const int32_t n_base = static_cast<int32_t>(n_blk * BN);

            mbarrier_wait(&smem.tmem_full_bar[epi_stage], epi_phase);
            tcgen05_fence_after_thread_sync();

            #pragma unroll
            for (uint32_t chunk = 0; chunk < BN / STORE_N; ++chunk) {
                float r[32];
                const uint32_t tmem_addr = ((epi_tid & 0x7fu) << 16) | (tmem_c_col + chunk * STORE_N);
                tmem_ld_32x32b_x32(tmem_addr, r);
                tcgen05_wait_ld();

                // Ensure the TMA store using `store_buf` has completed before overwriting SMEM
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
                    tma_store_2d(&tma_c, smem.cd[store_buf], n_base + static_cast<int32_t>(chunk * STORE_N), m_base);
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

inline CUtensorMap make_tma_2d_fp8_swizzle128(
    const void* gmem_ptr,
    uint64_t dim_x_inner,
    uint64_t dim_y_outer,
    uint32_t box_x,
    uint32_t box_y
) {
    CUtensorMap map{};
    cuuint64_t global_dim[2] = {dim_x_inner, dim_y_outer};
    cuuint64_t global_stride[1] = {dim_x_inner};
    cuuint32_t box_dim[2] = {box_x, box_y};
    cuuint32_t elem_stride[2] = {1, 1};
    CUresult res = cuTensorMapEncodeTiled(
        &map,
        CU_TENSOR_MAP_DATA_TYPE_UINT8,
        2,
        const_cast<void*>(gmem_ptr),
        global_dim,
        global_stride,
        box_dim,
        elem_stride,
        CU_TENSOR_MAP_INTERLEAVE_NONE,
        CU_TENSOR_MAP_SWIZZLE_128B,
        CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE
    );
    TORCH_CHECK(res == CUDA_SUCCESS, "cuTensorMapEncodeTiled (FP8) failed with CUresult=", static_cast<int>(res));
    return map;
}

inline CUtensorMap make_tma_2d_sf_u32(
    const void* gmem_ptr,
    uint64_t dim_mn_inner,
    uint64_t dim_ks_outer,
    uint32_t box_mn
) {
    CUtensorMap map{};
    cuuint64_t global_dim[2] = {dim_mn_inner, dim_ks_outer};
    cuuint64_t global_stride[1] = {dim_mn_inner * sizeof(uint32_t)};
    cuuint32_t box_dim[2] = {box_mn, 1};
    cuuint32_t elem_stride[2] = {1, 1};
    CUresult res = cuTensorMapEncodeTiled(
        &map,
        CU_TENSOR_MAP_DATA_TYPE_UINT32,
        2,
        const_cast<void*>(gmem_ptr),
        global_dim,
        global_stride,
        box_dim,
        elem_stride,
        CU_TENSOR_MAP_INTERLEAVE_NONE,
        CU_TENSOR_MAP_SWIZZLE_NONE,
        CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE
    );
    TORCH_CHECK(res == CUDA_SUCCESS, "cuTensorMapEncodeTiled (SF) failed with CUresult=", static_cast<int>(res));
    return map;
}

inline CUtensorMap make_tma_2d_bf16_store(
    void* gmem_ptr,
    uint64_t N_inner,
    uint64_t M_outer,
    uint32_t box_n,
    uint32_t box_m
) {
    CUtensorMap map{};
    cuuint64_t global_dim[2] = {N_inner, M_outer};
    cuuint64_t global_stride[1] = {N_inner * sizeof(uint16_t)};
    cuuint32_t box_dim[2] = {box_n, box_m};
    cuuint32_t elem_stride[2] = {1, 1};
    CUresult res = cuTensorMapEncodeTiled(
        &map,
        CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
        2,
        gmem_ptr,
        global_dim,
        global_stride,
        box_dim,
        elem_stride,
        CU_TENSOR_MAP_INTERLEAVE_NONE,
        CU_TENSOR_MAP_SWIZZLE_NONE,
        CU_TENSOR_MAP_L2_PROMOTION_NONE,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE
    );
    TORCH_CHECK(res == CUDA_SUCCESS, "cuTensorMapEncodeTiled (BF16 C) failed with CUresult=", static_cast<int>(res));
    return map;
}

template <uint32_t BN, uint32_t NUM_STAGES>
void launch_sm100_fp8_gemm(
    const torch::Tensor& a,
    const torch::Tensor& sfa_packed,
    const torch::Tensor& b,
    const torch::Tensor& sfb_packed,
    torch::Tensor& out
) {
    using Smem = Sm100Fp8Smem<BN, NUM_STAGES>;
    const uint32_t M = static_cast<uint32_t>(a.size(0));
    const uint32_t K = static_cast<uint32_t>(a.size(1));
    const uint32_t N = static_cast<uint32_t>(b.size(0));
    const uint64_t M_pad = static_cast<uint64_t>(sfa_packed.size(1));
    const uint64_t K_sf = static_cast<uint64_t>(sfa_packed.size(0));

    CUtensorMap tma_a = make_tma_2d_fp8_swizzle128(a.data_ptr(), K, M, BK, BM);
    CUtensorMap tma_b = make_tma_2d_fp8_swizzle128(b.data_ptr(), K, N, BK, BN);
    CUtensorMap tma_sfa = make_tma_2d_sf_u32(sfa_packed.data_ptr(), M_pad, K_sf, BM);
    CUtensorMap tma_sfb = make_tma_2d_sf_u32(sfb_packed.data_ptr(), N, K_sf, Smem::SFB_ELEMS);
    CUtensorMap tma_c = make_tma_2d_bf16_store(out.data_ptr(), N, M, STORE_N, BM);

    static bool configured = false;
    if (!configured) {
        LIGHTOPS_CUDA_CHECK(cudaFuncSetAttribute(
            fp8_block_gemm_sm100_kernel<BN, NUM_STAGES>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(sizeof(Smem))
        ));
        configured = true;
    }

    int num_sms = 148;
    cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, a.get_device());
    const uint32_t total_tiles = ((M + BM - 1) / BM) * ((N + BN - 1) / BN);
    const uint32_t grid_x = std::min<uint32_t>(static_cast<uint32_t>(num_sms), total_tiles);

    fp8_block_gemm_sm100_kernel<BN, NUM_STAGES><<<grid_x, 256, sizeof(Smem), get_current_cuda_stream()>>>(
        tma_a, tma_b, tma_sfa, tma_sfb, tma_c, M, N, K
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
    const int64_t K_blocks = scale.size(1);
    const int64_t K_sf = out_packed.size(0);
    const int64_t MN_pad = out_packed.size(1);

    dim3 block(256);
    dim3 grid(static_cast<unsigned int>((MN_pad + 255) / 256), static_cast<unsigned int>(K_sf));
    if (is_b_128x128) {
        pack_sfb_ue8m0_kernel<<<grid, block, 0, stream>>>(
            scale.data_ptr<float>(),
            reinterpret_cast<uint32_t*>(out_packed.data_ptr<int32_t>()),
            MN_pad,
            K_blocks,
            K_sf
        );
    } else {
        pack_sfa_ue8m0_kernel<<<grid, block, 0, stream>>>(
            scale.data_ptr<float>(),
            reinterpret_cast<uint32_t*>(out_packed.data_ptr<int32_t>()),
            scale.size(0),
            MN_pad,
            K_blocks,
            K_sf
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

    // Smart B300 SM-occupancy & arithmetic-intensity tile selection:
    // - M <= 128:  BN = 64  (8 stages) -> doubles SM occupancy (96 blocks for N=6144)
    // - M >= 512:  BN = 224 (4 stages) or BN = 192 (5 stages) -> 1.5x-1.75x FLOPs/UMMA + double-buffered TMEM!
    // - Otherwise: BN = 128 (6 stages)
    if (M <= 128) {
        launch_sm100_fp8_gemm<64, 8>(a, sfa_packed, b, sfb_packed, out);
    } else if (M >= 512 && (N % 192 == 0)) {
        launch_sm100_fp8_gemm<192, 5>(a, sfa_packed, b, sfb_packed, out);
    } else if (M >= 512) {
        launch_sm100_fp8_gemm<224, 4>(a, sfa_packed, b, sfb_packed, out);
    } else {
        launch_sm100_fp8_gemm<128, 6>(a, sfa_packed, b, sfb_packed, out);
    }
}

}  // namespace lightops
