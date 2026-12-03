/*
 * LightOps Native Blackwell (sm_103a/sm_100a) FlashMLA-Aligned Hybrid Kernel:
 * 256-Thread Parallel `cp.async.cg` Producer (~14 TB/s L2)
 * + `M=64(pad) x N=64/256` `tcgen05.mma.cta_group::1.kind::f16` (100% N=256 width!)
 * + O-Resident-in-TMEM + Warp-0 Register-Local Zero-Sync Softmax
 * (GLM-5.3-Flash DSA, H=16, D=512, zero CUTLASS/CuTe).
 *
 * 10 Warps (320 threads/CTA), 512 TMEM cols, 209 KB SMEM:
 *   - Warps 2..9 (256t): Dedicated `cp.async.cg` SWIZZLE_128B 2-stage KV loader.
 *   - Warp 1 (32t):      Dedicated `tcgen05.mma.cta_group::1.kind::f16` issuer:
 *       QK^T: Q[64,512] @ K^T[512,64] -> tmem_s [64,64] (cols 448..511)
 *       PV:   P[64,64]  @ V[64,256]   -> tmem_o0 (cols 0..255, accum=1, 4 MMAs!)
 *             P[64,64]  @ V[64,128]   -> tmem_o1 (cols 256..383, accum=1, 4 MMAs!)
 *             P[64,64]  @ V[64,128]   -> tmem_pv_tail (cols 384..511, accum=0, 4 MMAs!)
 *   - Warp 0 (32t):      Lanes 0..15 own all 16 real heads:
 *       Register-local Softmax (0 shuffles, 0 barriers, ex2.approx.f32),
 *       in-place TMEM O rescale (skipped when alpha==1), and tail accumulate.
 */

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cstdint>
#include <cmath>

#include "lightops/blackwell/ptx_tma.cuh"
#include "lightops/blackwell/ptx_tcgen05.cuh"

namespace lightops::dsa {

using namespace lightops::blackwell;

constexpr int kH = 16;
constexpr int kMPad = 64;
constexpr int kD = 512;
constexpr int kBKV = 64;
constexpr int kNumDTiles64 = 8;
constexpr int kStages = 2;

__device__ __forceinline__ void bar_sync_producer() {
    asm volatile("bar.sync 2, 256;\n" ::: "memory");
}

__device__ __forceinline__ float fast_exp2f(float x) {
    float r;
    asm volatile("ex2.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

template <uint32_t RegCount>
__device__ __forceinline__ void warpgroup_reg_alloc() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(RegCount));
#endif
}

template <uint32_t RegCount>
__device__ __forceinline__ void warpgroup_reg_dealloc() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(RegCount));
#endif
}

// All SWIZZLE_128B buffers placed at 1024-byte aligned offsets!
struct alignas(1024) FlashMLAStyleSmem {
    __nv_bfloat16 k_buf[kStages][kNumDTiles64][kBKV * 64];  // 128 KB (offset 0)
    __nv_bfloat16 q_buf[kNumDTiles64][kMPad * 64];          //  64 KB (offset 128 KB)
    __nv_bfloat16 p_buf[kMPad * kBKV];                      //   8 KB (offset 192 KB)
    float o_tail[kH][128];                                  //   8 KB (offset 200 KB)
    int32_t slots_smem[kStages][kBKV];                      // 512 B
    uint8_t valid_smem[kStages][kBKV];                      // 128 B
    uint32_t tmem_base;
    alignas(8) uint64_t k_full[kStages];
    alignas(8) uint64_t k_empty[kStages];
    alignas(8) uint64_t qk_done;
    alignas(8) uint64_t p_ready;
    alignas(8) uint64_t pv_done;
    alignas(8) uint64_t tail_read;
};

__global__ void __launch_bounds__(320, 1)
dsa_sparse_mla_prefill_flashmla_kernel(
    const __nv_bfloat16* __restrict__ q_ptr,      // [T, 16, 512]
    const __nv_bfloat16* __restrict__ kv_ptr,     // [num_slots, 512]
    const int32_t* __restrict__ topk_ptr,         // [T, topk]
    __nv_bfloat16* __restrict__ out_ptr,          // [T, 16, 512]
    int32_t topk,
    float sm_scale_log2
) {
    extern __shared__ __align__(1024) char smem_raw[];
    FlashMLAStyleSmem& smem = *reinterpret_cast<FlashMLAStyleSmem*>(smem_raw);

    const int tid = threadIdx.x;  // 0..319
    const int warp_id = tid >> 5; // 0..9
    const int lane = tid & 31;
    const int pid_t = blockIdx.x;

    // 1. Allocate 512 TMEM cols (warp 0) + init mbarriers
    if (warp_id == 0) {
        tmem_alloc_1sm(&smem.tmem_base, 512);
        tmem_relinquish_alloc_permit_1sm();
    }
    if (tid == 0) {
        #pragma unroll
        for (int s = 0; s < kStages; ++s) {
            mbarrier_init(&smem.k_full[s], 1);
            mbarrier_init(&smem.k_empty[s], 1);
        }
        mbarrier_init(&smem.qk_done, 1);
        mbarrier_init(&smem.p_ready, 1);
        mbarrier_init(&smem.pv_done, 1);
        mbarrier_init(&smem.tail_read, 1);
        fence_proxy_async_shared();
    }

    // 2. Load Q[pid_t, 0..15, 0..511] into rows 0..15 of smem.q_buf (SWIZZLE_128B), zero rows 16..63
    const __nv_bfloat16* q_tok = q_ptr + static_cast<int64_t>(pid_t) * kH * kD;
    const uint4 zero4 = make_uint4(0, 0, 0, 0);
    for (int idx = tid; idx < kMPad * (kD / 8); idx += 320) {
        const int r = idx >> 6;     // 0..63
        const int c64 = idx & 63;   // 0..63
        const int dt = c64 >> 3;    // 0..7
        const int c = c64 & 7;      // 0..7
        const int sc = c ^ (r & 7);
        reinterpret_cast<uint4*>(smem.q_buf[dt])[r * 8 + sc] =
            (r < kH) ? reinterpret_cast<const uint4*>(q_tok + r * kD + dt * 64)[c] : zero4;
    }
    // Zero rows 16..63 of smem.p_buf once
    for (int idx = tid; idx < (kMPad - kH) * 8; idx += 320) {
        const int r = kH + (idx >> 3);
        const int c = idx & 7;
        reinterpret_cast<uint4*>(smem.p_buf)[r * 8 + c] = zero4;
    }
    // Zero o_tail [16, 128]
    for (int idx = tid; idx < kH * 32; idx += 320) {
        reinterpret_cast<float4*>(smem.o_tail)[idx] = make_float4(0.f, 0.f, 0.f, 0.f);
    }
    __syncthreads();

    const uint32_t tmem_base = smem.tmem_base;
    const int num_iters = (topk + kBKV - 1) / kBKV;

    // =========================================================================
    // WARPS 2..9 (256 threads): Parallel cp.async.cg SWIZZLE_128B Producer
    // =========================================================================
    if (warp_id >= 2) {
        warpgroup_reg_dealloc<40>();
        const int ptid = tid - 64;  // 0..255
        const int32_t* row_topk = topk_ptr + static_cast<int64_t>(pid_t) * topk;

        for (int iter = 0; iter < num_iters; ++iter) {
            const int st = iter & 1;
            if (iter >= kStages) {
                const int empty_phase = ((iter - kStages) >> 1) & 1;
                mbarrier_wait(&smem.k_empty[st], empty_phase);
            }

            if (ptid < kBKV) {
                const int j = iter * kBKV + ptid;
                int32_t slot = (j < topk) ? row_topk[j] : -1;
                smem.valid_smem[st][ptid] = (slot >= 0) ? 1 : 0;
                smem.slots_smem[st][ptid] = (slot >= 0) ? slot : 0;
            }
            bar_sync_producer();

            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                const int idx = i * 256 + ptid;
                const int r = idx >> 6;
                const int c64 = idx & 63;
                const int dt = c64 >> 3;
                const int c = c64 & 7;
                const int sc = c ^ (r & 7);
                const int64_t slot = smem.slots_smem[st][r];
                const void* gsrc = reinterpret_cast<const uint4*>(kv_ptr + slot * kD) + c64;
                uint32_t sdst = smem_ptr_to_u32(&reinterpret_cast<uint4*>(smem.k_buf[st][dt])[r * 8 + sc]);
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(sdst), "l"(gsrc) : "memory");
            }
            asm volatile("cp.async.commit_group;\n" ::: "memory");
            asm volatile("cp.async.wait_group 0;\n" ::: "memory");
            bar_sync_producer();

            if (ptid == 0) {
                mbarrier_arrive(&smem.k_full[st]);
            }
        }
    }
    // =========================================================================
    // WARP 1 (32 threads): Dedicated Blackwell tcgen05.mma (M=64, N=64/256/128)
    // =========================================================================
    else if (warp_id == 1) {
        warpgroup_reg_dealloc<40>();
        const uint32_t tmem_o0 = tmem_base;            // cols   0..255 (D=  0..255, accum=1)
        const uint32_t tmem_o1 = tmem_base + 256;      // cols 256..383 (D=256..383, accum=1)
        const uint32_t tmem_pv_tail = tmem_base + 384; // cols 384..511 (D=384..511, accum=0)
        const uint32_t tmem_s = tmem_base + 448;       // cols 448..511 (QK^T [64, 64])

        constexpr uint32_t idesc_qk  = make_umma_idesc_bf16(64, 64,  false, false);
        constexpr uint32_t idesc_pv0 = make_umma_idesc_bf16(64, 256, false, true);
        constexpr uint32_t idesc_pv1 = make_umma_idesc_bf16(64, 128, false, true);

        // Precompute ONLY 1 base descriptor per buffer (0 register pressure!)
        const uint64_t q_desc0 = make_umma_smem_desc(smem.q_buf[0], 16, 1024, UmmaSwizzle::SWIZZLE_128B);
        const uint64_t p_desc0 = make_umma_smem_desc(smem.p_buf, 16, 1024, UmmaSwizzle::SWIZZLE_128B);
        const uint64_t k_desc_s0 = make_umma_smem_desc(smem.k_buf[0][0], 16, 1024, UmmaSwizzle::SWIZZLE_128B);
        const uint64_t k_desc_s1 = make_umma_smem_desc(smem.k_buf[1][0], 16, 1024, UmmaSwizzle::SWIZZLE_128B);
        const uint64_t v_desc_s0 = make_umma_smem_desc(smem.k_buf[0][0], 8192, 1024, UmmaSwizzle::SWIZZLE_128B);
        const uint64_t v_desc_s1 = make_umma_smem_desc(smem.k_buf[1][0], 8192, 1024, UmmaSwizzle::SWIZZLE_128B);

        for (int iter = 0; iter < num_iters; ++iter) {
            const int st = iter & 1;
            const int full_phase = (iter >> 1) & 1;

            if (iter > 0) {
                mbarrier_wait(&smem.tail_read, (iter - 1) & 1);
            }
            mbarrier_wait(&smem.k_full[st], full_phase);

            // 1) QK^T: Q[64, 512] @ K^T[512, 64] -> tmem_s [64, 64] (M=64, N=64)
            if (elect_one_sync()) {
                const uint64_t k_base = st ? k_desc_s1 : k_desc_s0;
                #pragma unroll
                for (int dt = 0; dt < kNumDTiles64; ++dt) {
                    const uint64_t q_dt = q_desc0 + static_cast<uint64_t>(dt * 512);  // 8192B >> 4 = 512
                    const uint64_t k_dt = k_base  + static_cast<uint64_t>(dt * 512);
                    #pragma unroll
                    for (int ks = 0; ks < 4; ++ks) {
                        tcgen05_mma_f16_1sm(
                            tmem_s, q_dt + ks * 2ULL, k_dt + ks * 2ULL,
                            idesc_qk, (dt > 0 || ks > 0) ? 1u : 0u
                        );
                    }
                }
                tcgen05_commit_1sm(&smem.qk_done);
            }

            // Wait for Warp 0 to finish Softmax + O_tmem rescale
            mbarrier_wait(&smem.p_ready, iter & 1);

            // 2) PV: P[64, 64] @ V[64, 512] in ONLY 12 MMAs (N=256 + N=128 + N=128)!
            if (elect_one_sync()) {
                const uint32_t acc_o = (iter > 0) ? 1u : 0u;
                const uint64_t v_base = st ? v_desc_s1 : v_desc_s0;
                // D = 0..255 -> tmem_o0 (M=64, N=256, 100% Blackwell width!)
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    tcgen05_mma_f16_1sm(
                        tmem_o0, p_desc0 + ks * 2ULL, v_base + ks * 128ULL,
                        idesc_pv0, (acc_o || ks > 0) ? 1u : 0u
                    );
                }
                // D = 256..383 -> tmem_o1 (M=64, N=128)
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    tcgen05_mma_f16_1sm(
                        tmem_o1, p_desc0 + ks * 2ULL, v_base + 4ULL * 512ULL + ks * 128ULL,
                        idesc_pv1, (acc_o || ks > 0) ? 1u : 0u
                    );
                }
                // D = 384..511 -> tmem_pv_tail (M=64, N=128, fresh accum=0, reuses tmem_s cols!)
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    tcgen05_mma_f16_1sm(
                        tmem_pv_tail, p_desc0 + ks * 2ULL, v_base + 6ULL * 512ULL + ks * 128ULL,
                        idesc_pv1, ks > 0 ? 1u : 0u
                    );
                }
                tcgen05_commit_1sm(&smem.pv_done);
                tcgen05_commit_1sm(&smem.k_empty[st]);
            }
        }
    }
    // =========================================================================
    // WARP 0 (32 threads): Lanes 0..15 own all 16 heads! Zero-sync Softmax + Batched TMEM Rescale
    // =========================================================================
    else {
        warpgroup_reg_alloc<232>();
        const uint32_t tmem_o0 = tmem_base;
        const uint32_t tmem_pv_tail = tmem_base + 384;
        const uint32_t tmem_s = tmem_base + 448;

        float m_i = -1e38f;
        float l_i = 0.0f;
        const bool is_head = (lane < kH);

        for (int iter = 0; iter < num_iters; ++iter) {
            const int st = iter & 1;

            // 1) Read S[0..15, 0..63] from tmem_s + pure register-local Softmax
            mbarrier_wait(&smem.qk_done, iter & 1);
            float alpha = 1.0f;
            {
                float s0[32], s1[32];
                tmem_ld_32x32b_x32(tmem_s, s0);
                tmem_ld_32x32b_x32(tmem_s + 32, s1);
                tmem_wait_ld();

                if (is_head) {
                    float m_ij = -1e38f;
                    #pragma unroll
                    for (int c = 0; c < 32; ++c) {
                        float v = smem.valid_smem[st][c] ? (s0[c] * sm_scale_log2) : -1e38f;
                        s0[c] = v;
                        m_ij = fmaxf(m_ij, v);
                    }
                    #pragma unroll
                    for (int c = 0; c < 32; ++c) {
                        float v = smem.valid_smem[st][c + 32] ? (s1[c] * sm_scale_log2) : -1e38f;
                        s1[c] = v;
                        m_ij = fmaxf(m_ij, v);
                    }

                    float m_new = fmaxf(m_i, m_ij);
                    alpha = (l_i > 0.0f) ? fast_exp2f(m_i - m_new) : 0.0f;
                    float sum_p = 0.0f;
                    const int h7 = lane & 7;
                    __nv_bfloat16* p_row = smem.p_buf + lane * 64;

                    #pragma unroll
                    for (int c = 0; c < 32; c += 2) {
                        float p0 = smem.valid_smem[st][c] ? fast_exp2f(s0[c] - m_new) : 0.0f;
                        float p1 = smem.valid_smem[st][c + 1] ? fast_exp2f(s0[c + 1] - m_new) : 0.0f;
                        sum_p += p0 + p1;
                        const int sc = (c >> 3) ^ h7;
                        *reinterpret_cast<__nv_bfloat162*>(p_row + sc * 8 + (c & 7)) =
                            __floats2bfloat162_rn(p0, p1);
                    }
                    #pragma unroll
                    for (int c = 0; c < 32; c += 2) {
                        const int c2 = c + 32;
                        float p0 = smem.valid_smem[st][c2] ? fast_exp2f(s1[c] - m_new) : 0.0f;
                        float p1 = smem.valid_smem[st][c2 + 1] ? fast_exp2f(s1[c + 1] - m_new) : 0.0f;
                        sum_p += p0 + p1;
                        const int sc = (c2 >> 3) ^ h7;
                        *reinterpret_cast<__nv_bfloat162*>(p_row + sc * 8 + (c2 & 7)) =
                            __floats2bfloat162_rn(p0, p1);
                    }
                    l_i = l_i * alpha + sum_p;
                    m_i = m_new;
                }
            }

            // 2) Batched 64-col TMEM O rescale (6 waits instead of 12; skipped when alpha == 1!)
            if (iter > 0 && __any_sync(0xffffffff, is_head && (alpha < 0.999999f))) {
                #pragma unroll
                for (int c64 = 0; c64 < 6; ++c64) {
                    float va[32], vb[32];
                    const uint32_t base = tmem_o0 + c64 * 64;
                    tmem_ld_32x32b_x32(base, va);
                    tmem_ld_32x32b_x32(base + 32, vb);
                    tmem_wait_ld();
                    #pragma unroll
                    for (int j = 0; j < 32; ++j) {
                        va[j] *= alpha;
                        vb[j] *= alpha;
                    }
                    tmem_st_32x32b_x32(base, va);
                    tmem_st_32x32b_x32(base + 32, vb);
                }
                tmem_wait_st();
            }

            __syncwarp();
            if (lane == 0) {
                mbarrier_arrive(&smem.p_ready);
            }

            // Rescale o_tail [16, 128] in SMEM while Warp 1 runs PV!
            if (iter > 0 && is_head && alpha < 0.999999f) {
                float4* ot = reinterpret_cast<float4*>(smem.o_tail[lane]);
                #pragma unroll
                for (int j = 0; j < 32; ++j) {
                    float4 cur = ot[j];
                    cur.x *= alpha; cur.y *= alpha; cur.z *= alpha; cur.w *= alpha;
                    ot[j] = cur;
                }
            }

            // 3) Wait for PV, batched 64-col read of tmem_pv_tail (2 waits instead of 4!)
            mbarrier_wait(&smem.pv_done, iter & 1);
            #pragma unroll
            for (int c64 = 0; c64 < 2; ++c64) {
                float pva[32], pvb[32];
                const uint32_t base = tmem_pv_tail + c64 * 64;
                tmem_ld_32x32b_x32(base, pva);
                tmem_ld_32x32b_x32(base + 32, pvb);
                tmem_wait_ld();
                if (is_head) {
                    float* dst = smem.o_tail[lane] + c64 * 64;
                    #pragma unroll
                    for (int j = 0; j < 32; ++j) dst[j] += pva[j];
                    #pragma unroll
                    for (int j = 0; j < 32; ++j) dst[j + 32] += pvb[j];
                }
            }
            __syncwarp();
            if (lane == 0) {
                mbarrier_arrive(&smem.tail_read);
            }
        }

        // Epilogue: Read O_tmem (384 cols) ONCE + o_tail (128 cols), normalize, store BF16!
        const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        __nv_bfloat16* out_row = out_ptr + (static_cast<int64_t>(pid_t) * kH + lane) * kD;

        #pragma unroll
        for (int c32 = 0; c32 < 12; ++c32) {
            float v[32];
            tmem_ld_32x32b_x32(tmem_o0 + c32 * 32, v);
            tmem_wait_ld();
            if (is_head) {
                #pragma unroll
                for (int j = 0; j < 32; j += 2) {
                    *reinterpret_cast<__nv_bfloat162*>(out_row + c32 * 32 + j) =
                        __floats2bfloat162_rn(v[j] * inv_l, v[j + 1] * inv_l);
                }
            }
        }
        if (is_head) {
            const float* ot = smem.o_tail[lane];
            #pragma unroll
            for (int j = 0; j < 128; j += 2) {
                *reinterpret_cast<__nv_bfloat162*>(out_row + 384 + j) =
                    __floats2bfloat162_rn(ot[j] * inv_l, ot[j + 1] * inv_l);
            }
        }
    }

    __syncthreads();
    if (warp_id == 0) {
        tmem_dealloc_1sm(tmem_base, 512);
    }
}

}  // namespace lightops::dsa

namespace lightops {

void dsa_sparse_mla_prefill_sm100_cuda(
    const torch::Tensor& q_absorbed,   // [T, 16, 512] bf16
    const torch::Tensor& kv_cache,     // [num_slots, 512] bf16
    const torch::Tensor& topk_indices, // [T, topk] int32
    torch::Tensor& out,                // [T, 16, 512] bf16
    double sm_scale
) {
    TORCH_CHECK(q_absorbed.is_cuda() && q_absorbed.dtype() == torch::kBFloat16);
    TORCH_CHECK(kv_cache.is_cuda() && kv_cache.dtype() == torch::kBFloat16);
    TORCH_CHECK(topk_indices.is_cuda() && topk_indices.dtype() == torch::kInt32);
    TORCH_CHECK(q_absorbed.size(1) == 16 && q_absorbed.size(2) == 512,
                "dsa_sparse_mla_prefill_sm100 requires H=16, D=512");

    const int64_t T = q_absorbed.size(0);
    const int32_t topk = static_cast<int32_t>(topk_indices.size(1));
    const float sm_scale_log2 = static_cast<float>(sm_scale * 1.4426950408889634);

    auto q_c = q_absorbed.contiguous();
    auto kv_c = kv_cache.reshape({-1, 512}).contiguous();
    auto idx_c = topk_indices.contiguous();

    constexpr size_t smem_bytes = sizeof(lightops::dsa::FlashMLAStyleSmem);
    static bool smem_configured = false;
    if (!smem_configured) {
        cudaFuncSetAttribute(
            lightops::dsa::dsa_sparse_mla_prefill_flashmla_kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(smem_bytes)
        );
        smem_configured = true;
    }

    auto stream = c10::cuda::getCurrentCUDAStream().stream();
    lightops::dsa::dsa_sparse_mla_prefill_flashmla_kernel<<<
        dim3(static_cast<unsigned int>(T)),
        dim3(320),
        smem_bytes,
        stream
    >>>(
        reinterpret_cast<const __nv_bfloat16*>(q_c.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(kv_c.data_ptr()),
        idx_c.data_ptr<int32_t>(),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
        topk,
        sm_scale_log2
    );
}

}  // namespace lightops
