/*
 * LightOps Native Blackwell (sm_103a/sm_100a) 12-Warp Warp-Specialized
 * 256-Thread Parallel `cp.async.cg` (SWIZZLE_128B) + `tcgen05.mma.cta_group::1.kind::f16`
 * + 4-Head/Warp Register-Resident Online Softmax Sparse MLA Prefill Kernel
 * (GLM-5.3-Flash DSA, H=16, D=512, zero CUTLASS/CuTe).
 *
 * Architecture (384 threads = 12 warps per CTA, grid = T, 2-stage 150 KB SMEM):
 *   - Warps 4..11 (256 threads, Producer Group): Continuously executes 16x `cp.async.cg`
 *     per thread into 2-stage SWIZZLE_128B SMEM ring buffer (~14 TB/s L2 bandwidth).
 *   - Warps 0..3  (128 threads, Consumer Group): Runs 100% overlapped with Producer:
 *       1) QK^T via `tcgen05.mma.cta_group::1.kind::f16` (M=64, N=16) -> TMEM [64, 16]
 *       2) 4-Head/Warp register-resident Online Softmax -> 1024B-aligned SWIZZLE_128B P [16, 64]
 *       3) Hardware-transposed PV via `tcgen05.mma.cta_group::1.kind::f16` (4x M=128, N=16)
 *       4) Register-resident O_reg[4][16] accumulate + coalesced BF16 epilogue.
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
constexpr int kD = 512;
constexpr int kBKV = 64;
constexpr int kNumDTiles64 = 8;
constexpr int kStages = 2;

__device__ __forceinline__ void bar_sync_consumer() {
    asm volatile("bar.sync 1, 128;\n" ::: "memory");
}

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

// Note: k_buf, q_buf, p_buf are all placed at 1024-byte aligned offsets for SWIZZLE_128B!
struct alignas(1024) WarpSpecPrefillSmem {
    __nv_bfloat16 k_buf[kStages][kNumDTiles64][kBKV * 64];  // 128 KB (offset 0)
    __nv_bfloat16 q_buf[kNumDTiles64][kH * 64];             //  16 KB (offset 128 KB)
    __nv_bfloat16 p_buf[kH * kBKV];                         //   2 KB (offset 144 KB, 1024B aligned!)
    float s_trans[kH][kBKV + 4];                            // 4.35 KB
    float alpha_smem[kH];                                   //  64 B
    float inv_l_smem[kH];                                   //  64 B
    int32_t slots_smem[kStages][kBKV];                      // 512 B
    uint8_t valid_smem[kStages][kBKV];                      // 128 B
    uint32_t tmem_base;
    alignas(8) uint64_t k_full[kStages];
    alignas(8) uint64_t k_empty[kStages];
    alignas(8) uint64_t qk_mbar;
    alignas(8) uint64_t pv_mbar;
};

__global__ void __launch_bounds__(384, 1)
dsa_sparse_mla_prefill_warpspec_kernel(
    const __nv_bfloat16* __restrict__ q_ptr,      // [T, 16, 512]
    const __nv_bfloat16* __restrict__ kv_ptr,     // [num_slots, 512]
    const int32_t* __restrict__ topk_ptr,         // [T, topk]
    __nv_bfloat16* __restrict__ out_ptr,          // [T, 16, 512]
    int32_t topk,
    float sm_scale_log2
) {
    extern __shared__ __align__(1024) char smem_raw[];
    WarpSpecPrefillSmem& smem = *reinterpret_cast<WarpSpecPrefillSmem*>(smem_raw);

    const int tid = threadIdx.x;  // 0..383
    const int warp_id = tid >> 5; // 0..11
    const int lane = tid & 31;
    const int pid_t = blockIdx.x;

    // 1. Allocate 128 TMEM cols (warp 0) + init mbarriers
    if (warp_id == 0) {
        tmem_alloc_1sm(&smem.tmem_base, 128);
        tmem_relinquish_alloc_permit_1sm();
    }
    if (tid == 0) {
        #pragma unroll
        for (int s = 0; s < kStages; ++s) {
            mbarrier_init(&smem.k_full[s], 1);
            mbarrier_init(&smem.k_empty[s], 1);
        }
        mbarrier_init(&smem.qk_mbar, 1);
        mbarrier_init(&smem.pv_mbar, 1);
        fence_proxy_async_shared();
    }

    // 2. Cooperatively load Q[pid_t, 0..15, 0..511] into SWIZZLE_128B smem.q_buf (16 KB)
    const __nv_bfloat16* q_tok = q_ptr + static_cast<int64_t>(pid_t) * kH * kD;
    for (int idx = tid; idx < kH * (kD / 8); idx += 384) {
        const int r = idx >> 6;
        const int c64 = idx & 63;
        const int dt = c64 >> 3;
        const int c = c64 & 7;
        const int sc = c ^ (r & 7);
        reinterpret_cast<uint4*>(smem.q_buf[dt])[r * 8 + sc] =
            reinterpret_cast<const uint4*>(q_tok + r * kD + dt * 64)[c];
    }
    __syncthreads();

    const uint32_t tmem_base = smem.tmem_base;
    const int num_iters = (topk + kBKV - 1) / kBKV;

    // =========================================================================
    // PRODUCER GROUP: Warps 4..11 (256 threads) - Parallel cp.async.cg Loader
    // =========================================================================
    if (warp_id >= 4) {
        warpgroup_reg_dealloc<40>();
        const int ptid = tid - 128;  // 0..255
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

            // 4096 uint4 / 256 threads = 16 cp.async.cg per thread!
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
    // CONSUMER GROUP: Warps 0..3 (128 threads) - Pipelined tcgen05 QK^T + Softmax + PV
    // =========================================================================
    else {
        warpgroup_reg_alloc<232>();

        const uint32_t tmem_s[2] = {tmem_base, tmem_base + 16};
        const uint32_t tmem_pvs[4] = {
            tmem_base + 32, tmem_base + 48, tmem_base + 64, tmem_base + 80
        };

        float o_reg[4][16];
        #pragma unroll
        for (int d128 = 0; d128 < 4; ++d128) {
            #pragma unroll
            for (int h = 0; h < 16; ++h) {
                o_reg[d128][h] = 0.0f;
            }
        }

        float m_i[4] = {-1e38f, -1e38f, -1e38f, -1e38f};
        float l_i[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        uint64_t q_desc[kNumDTiles64][4];
        uint64_t p_desc[4];
        if (tid == 0) {
            #pragma unroll
            for (int dt = 0; dt < kNumDTiles64; ++dt) {
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    q_desc[dt][ks] = make_umma_smem_desc(
                        smem.q_buf[dt] + ks * 16, 16, 1024, UmmaSwizzle::SWIZZLE_128B
                    );
                }
            }
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                p_desc[ks] = make_umma_smem_desc(
                    smem.p_buf + ks * 16, 16, 1024, UmmaSwizzle::SWIZZLE_128B
                );
            }
        }

        constexpr uint32_t idesc_qk = make_umma_idesc_bf16(64, 16, false, false);
        constexpr uint32_t idesc_pv = make_umma_idesc_bf16(128, 16, true, false);

        const int k_row_tmem = warp_id * 16 + lane;
        const bool is_row_active = (lane < 16);
        const int c0_chunk = lane >> 3;
        const int c1_chunk = (lane + 32) >> 3;
        const int c_elem = lane & 7;

        auto issue_qk = [&](int it) {
            const int st = it & 1;
            const int full_phase = (it >> 1) & 1;
            if (tid == 0) {
                mbarrier_wait(&smem.k_full[st], full_phase);
                #pragma unroll
                for (int dt = 0; dt < kNumDTiles64; ++dt) {
                    #pragma unroll
                    for (int ks = 0; ks < 4; ++ks) {
                        uint64_t da = make_umma_smem_desc(
                            smem.k_buf[st][dt] + ks * 16, 16, 1024, UmmaSwizzle::SWIZZLE_128B
                        );
                        tcgen05_mma_f16_1sm(tmem_s[st], da, q_desc[dt][ks], idesc_qk, (dt > 0 || ks > 0) ? 1u : 0u);
                    }
                }
                tcgen05_commit_1sm(&smem.qk_mbar);
            }
        };

        // Prime pipeline: issue QK^T(0)
        if (num_iters > 0) {
            issue_qk(0);
        }

        for (int iter = 0; iter < num_iters; ++iter) {
            const int st = iter & 1;

            // 1) Wait for QK^T(iter) in tmem_s[st] and read it into registers
            mbarrier_wait(&smem.qk_mbar, iter & 1);
            float s_val[16];
            tmem_ld_32x32b_x16(tmem_s[st], s_val);

            // Immediately issue QK^T(iter + 1) into tmem_s[st ^ 1] -> overlaps with Softmax(iter)!
            if (iter + 1 < num_iters) {
                issue_qk(iter + 1);
            }

            // 2) Fast 4-Head/Warp Register-Resident Online Softmax (hardware ex2.approx.f32!)
            if (is_row_active) {
                const bool v = (smem.valid_smem[st][k_row_tmem] != 0);
                #pragma unroll
                for (int h = 0; h < 16; ++h) {
                    smem.s_trans[h][k_row_tmem] = v ? (s_val[h] * sm_scale_log2) : -1e38f;
                }
            }
            bar_sync_consumer();

            const bool v0 = (smem.valid_smem[st][lane] != 0);
            const bool v1 = (smem.valid_smem[st][lane + 32] != 0);
            #pragma unroll
            for (int hi = 0; hi < 4; ++hi) {
                const int h = warp_id * 4 + hi;
                float x0 = smem.s_trans[h][lane];
                float x1 = smem.s_trans[h][lane + 32];
                float m_ij = fmaxf(x0, x1);
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    m_ij = fmaxf(m_ij, __shfl_xor_sync(0xffffffff, m_ij, off));
                }
                float m_new = fmaxf(m_i[hi], m_ij);
                float alpha = (l_i[hi] > 0.0f) ? fast_exp2f(m_i[hi] - m_new) : 0.0f;
                float p0 = v0 ? fast_exp2f(x0 - m_new) : 0.0f;
                float p1 = v1 ? fast_exp2f(x1 - m_new) : 0.0f;

                float sum_p = p0 + p1;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    sum_p += __shfl_xor_sync(0xffffffff, sum_p, off);
                }
                l_i[hi] = l_i[hi] * alpha + sum_p;
                m_i[hi] = m_new;

                const int sc0 = c0_chunk ^ (h & 7);
                const int sc1 = c1_chunk ^ (h & 7);
                smem.p_buf[h * 64 + sc0 * 8 + c_elem] = __float2bfloat16(p0);
                smem.p_buf[h * 64 + sc1 * 8 + c_elem] = __float2bfloat16(p1);
                if (lane == 0) {
                    smem.alpha_smem[h] = alpha;
                }
            }
            bar_sync_consumer();

            // 3) PV(iter) via tcgen05.mma.cta_group::1.kind::f16 (hardware-transposed A=K^T)
            if (tid == 0) {
                #pragma unroll
                for (int d128 = 0; d128 < 4; ++d128) {
                    const __nv_bfloat16* k_pair = smem.k_buf[st][d128 * 2];
                    #pragma unroll
                    for (int ks = 0; ks < 4; ++ks) {
                        uint64_t da = make_umma_smem_desc(
                            k_pair + ks * 16 * 64, 8192, 1024, UmmaSwizzle::SWIZZLE_128B
                        );
                        tcgen05_mma_f16_1sm(tmem_pvs[d128], da, p_desc[ks], idesc_pv, ks > 0 ? 1u : 0u);
                    }
                }
                tcgen05_commit_1sm(&smem.pv_mbar);
                tcgen05_commit_1sm(&smem.k_empty[st]);
            }

            // Rescale o_reg while tcgen05 computes PV!
            float alpha_r[16];
            #pragma unroll
            for (int h = 0; h < 16; ++h) alpha_r[h] = smem.alpha_smem[h];
            #pragma unroll
            for (int d128 = 0; d128 < 4; ++d128) {
                #pragma unroll
                for (int h = 0; h < 16; ++h) {
                    o_reg[d128][h] *= alpha_r[h];
                }
            }

            mbarrier_wait(&smem.pv_mbar, iter & 1);

            #pragma unroll
            for (int d128 = 0; d128 < 4; ++d128) {
                float pv[16];
                tmem_ld_32x32b_x16(tmem_pvs[d128], pv);
                #pragma unroll
                for (int h = 0; h < 16; ++h) {
                    o_reg[d128][h] += pv[h];
                }
            }
        }

        // Epilogue
        if (lane == 0) {
            #pragma unroll
            for (int hi = 0; hi < 4; ++hi) {
                const int h = warp_id * 4 + hi;
                const float l = l_i[hi];
                smem.inv_l_smem[h] = (l > 0.0f) ? (1.0f / l) : 0.0f;
            }
        }
        bar_sync_consumer();

        float inv_l[16];
        #pragma unroll
        for (int h = 0; h < 16; ++h) inv_l[h] = smem.inv_l_smem[h];

        __nv_bfloat16* out_tok = out_ptr + static_cast<int64_t>(pid_t) * kH * kD;
        #pragma unroll
        for (int h = 0; h < 16; ++h) {
            __nv_bfloat16* out_row = out_tok + h * kD;
            #pragma unroll
            for (int d128 = 0; d128 < 4; ++d128) {
                out_row[d128 * 128 + tid] = __float2bfloat16(o_reg[d128][h] * inv_l[h]);
            }
        }
    }

    __syncthreads();
    if (warp_id == 0) {
        tmem_dealloc_1sm(tmem_base, 128);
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

    constexpr size_t smem_bytes = sizeof(lightops::dsa::WarpSpecPrefillSmem);
    static bool smem_configured = false;
    if (!smem_configured) {
        cudaFuncSetAttribute(
            lightops::dsa::dsa_sparse_mla_prefill_warpspec_kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(smem_bytes)
        );
        smem_configured = true;
    }

    auto stream = c10::cuda::getCurrentCUDAStream().stream();
    lightops::dsa::dsa_sparse_mla_prefill_warpspec_kernel<<<
        dim3(static_cast<unsigned int>(T)),
        dim3(384),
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
