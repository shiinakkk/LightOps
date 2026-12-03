/*
 * LightOps Native Blackwell (sm_103a/sm_100a) 12-Warp Warp-Specialized
 * 3-Stage Pipelined `cp.async.wait_group 1` (256t Producer, ~14 TB/s L2)
 * + 128-Thread 4-Warp `mma.sync.m16n8k16` Consumer (Q & O 100% in registers)
 * + 4-Head/Warp `ex2.approx.f32` Online Softmax Sparse MLA Prefill Kernel
 * (GLM-5.3-Flash DSA, H=16, D=512, zero CUTLASS/CuTe).
 *
 * 12 Warps (384 threads/CTA), 213 KB SMEM (3 stages x 64 KB K + 17.4 KB S + 2.3 KB P):
 *   - Warps 4..11 (256t, Producer): Always keeps 2 `cp.async.cg` groups in flight
 *     (`cp.async.wait_group 1`) into 3-stage SWIZZLE_128B ring buffer.
 *   - Warps 0..3  (128t, Consumer): Runs 100% overlapped on stage `iter % 3`.
 */

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cstdint>
#include <cmath>

#include "lightops/blackwell/ptx_tma.cuh"

namespace lightops::dsa {

using namespace lightops::blackwell;

constexpr int kH = 16;
constexpr int kD = 512;
constexpr int kDPerWarp = 128;
constexpr int kBKV = 64;
constexpr int kNumDTiles64 = 8;
constexpr int kStages = 3;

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

__device__ __forceinline__ void ldmatrix_x2(uint32_t& r0, uint32_t& r1, const void* smem_ptr) {
    uint32_t addr = smem_ptr_to_u32(smem_ptr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared::cta.b16 {%0, %1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x2_trans(uint32_t& r0, uint32_t& r1, const void* smem_ptr) {
    uint32_t addr = smem_ptr_to_u32(smem_ptr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared::cta.b16 {%0, %1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr
) {
    uint32_t addr = smem_ptr_to_u32(smem_ptr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared::cta.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

struct alignas(128) WarpSpec3StageMmaSmem {
    __nv_bfloat16 k_buf[kStages][kNumDTiles64][kBKV * 64];  // 192 KB (3 stages, SWIZZLE_128B)
    float s_reduce[4][kH][kBKV + 4];                        // 17.4 KB (padded, 0 bank conflicts)
    __nv_bfloat16 p_smem[kH][kBKV + 8];                     // 2.3 KB (padded, 0 bank conflicts)
    float alpha_smem[kH];                                   // 64 B
    float inv_l_smem[kH];                                   // 64 B
    int32_t slots_smem[kStages][kBKV];                      // 768 B
    uint8_t valid_smem[kStages][kBKV];                      // 192 B
    alignas(8) uint64_t k_full[kStages];
    alignas(8) uint64_t k_empty[kStages];
};

__global__ void __launch_bounds__(384, 1)
dsa_sparse_mla_prefill_warpspec_mma_kernel(
    const __nv_bfloat16* __restrict__ q_ptr,      // [T, 16, 512]
    const __nv_bfloat16* __restrict__ kv_ptr,     // [num_slots, 512]
    const int32_t* __restrict__ topk_ptr,         // [T, topk]
    __nv_bfloat16* __restrict__ out_ptr,          // [T, 16, 512]
    int32_t topk,
    float sm_scale_log2
) {
    extern __shared__ __align__(128) char smem_raw[];
    WarpSpec3StageMmaSmem& smem = *reinterpret_cast<WarpSpec3StageMmaSmem*>(smem_raw);

    const int tid = threadIdx.x;  // 0..383
    const int warp_id = tid >> 5; // 0..11
    const int lane = tid & 31;
    const int pid_t = blockIdx.x;

    if (tid == 0) {
        #pragma unroll
        for (int s = 0; s < kStages; ++s) {
            mbarrier_init(&smem.k_full[s], 1);
            mbarrier_init(&smem.k_empty[s], 1);
        }
        fence_proxy_async_shared();
    }
    __syncthreads();

    const int num_iters = (topk + kBKV - 1) / kBKV;

    // =========================================================================
    // PRODUCER GROUP: Warps 4..11 (256t) - 2-in-flight cp.async.wait_group 1!
    // =========================================================================
    if (warp_id >= 4) {
        warpgroup_reg_dealloc<40>();
        const int ptid = tid - 128;  // 0..255
        const int32_t* row_topk = topk_ptr + static_cast<int64_t>(pid_t) * topk;

        auto issue_stage = [&](int it, int st) {
            if (it >= kStages) {
                const int empty_phase = ((it - kStages) / kStages) & 1;
                mbarrier_wait(&smem.k_empty[st], empty_phase);
            }
            if (ptid < kBKV) {
                const int j = it * kBKV + ptid;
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
        };

        if (num_iters > 0) {
            issue_stage(0, 0);
        }
        int st_cur = 0;
        for (int iter = 0; iter < num_iters; ++iter) {
            int st_next = (st_cur + 1 == kStages) ? 0 : (st_cur + 1);
            if (iter + 1 < num_iters) {
                issue_stage(iter + 1, st_next);
                asm volatile("cp.async.wait_group 1;\n" ::: "memory");
            } else {
                asm volatile("cp.async.wait_group 0;\n" ::: "memory");
            }
            bar_sync_producer();
            if (ptid == 0) {
                mbarrier_arrive(&smem.k_full[st_cur]);
            }
            st_cur = st_next;
        }
        return;
    }

    // =========================================================================
    // CONSUMER GROUP: Warps 0..3 (128 threads) - 4-Warp mma.sync (D=128/warp)
    // =========================================================================
    warpgroup_reg_alloc<232>();

    const int d_warp_base = warp_id * kDPerWarp;
    const int dt_base = warp_id * 2;
    const int group = lane >> 2;
    const int tid4 = lane & 3;

    uint32_t q_reg[8][4];
    const __nv_bfloat16* q_row0 = q_ptr + (static_cast<int64_t>(pid_t) * kH + group) * kD + d_warp_base;
    const __nv_bfloat16* q_row8 = q_ptr + (static_cast<int64_t>(pid_t) * kH + group + 8) * kD + d_warp_base;
    auto load_scaled_bf162 = [&](const __nv_bfloat16* p) -> uint32_t {
        __nv_bfloat162 v = *reinterpret_cast<const __nv_bfloat162*>(p);
        float2 f = __bfloat1622float2(v);
        __nv_bfloat162 out = __floats2bfloat162_rn(f.x * sm_scale_log2, f.y * sm_scale_log2);
        return *reinterpret_cast<const uint32_t*>(&out);
    };
    #pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        const int c0 = ks * 16 + tid4 * 2;
        const int c8 = c0 + 8;
        q_reg[ks][0] = load_scaled_bf162(q_row0 + c0);
        q_reg[ks][1] = load_scaled_bf162(q_row8 + c0);
        q_reg[ks][2] = load_scaled_bf162(q_row0 + c8);
        q_reg[ks][3] = load_scaled_bf162(q_row8 + c8);
    }

    float o_acc[16][4];
    #pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
        o_acc[nt][0] = 0.0f; o_acc[nt][1] = 0.0f; o_acc[nt][2] = 0.0f; o_acc[nt][3] = 0.0f;
    }

    float m_i[4] = {-1e38f, -1e38f, -1e38f, -1e38f};
    float l_i[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    int st = 0;
    uint32_t full_phase = 0;
    for (int iter = 0; iter < num_iters; ++iter) {
        mbarrier_wait(&smem.k_full[st], full_phase);

        // 1) QK^T: [16, 128] @ [128, 64] -> s_acc[8][4]
        float s_acc[8][4];
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            s_acc[nt][0] = 0.0f; s_acc[nt][1] = 0.0f; s_acc[nt][2] = 0.0f; s_acc[nt][3] = 0.0f;
        }

        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const int dt = dt_base + (ks >> 2);
            const __nv_bfloat16* k_tile = smem.k_buf[st][dt];
            const int c8 = ((ks & 3) << 1) + ((lane >> 3) & 1);
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const int n_row = nt * 8 + (lane & 7);
                const int sc = c8 ^ (n_row & 7);
                uint32_t b0, b1;
                ldmatrix_x2(b0, b1, k_tile + n_row * 64 + sc * 8);
                mma_m16n8k16_bf16(
                    s_acc[nt][0], s_acc[nt][1], s_acc[nt][2], s_acc[nt][3],
                    q_reg[ks][0], q_reg[ks][1], q_reg[ks][2], q_reg[ks][3],
                    b0, b1
                );
            }
        }

        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int c0 = nt * 8 + tid4 * 2;
            smem.s_reduce[warp_id][group][c0] = s_acc[nt][0];
            smem.s_reduce[warp_id][group][c0 + 1] = s_acc[nt][1];
            smem.s_reduce[warp_id][group + 8][c0] = s_acc[nt][2];
            smem.s_reduce[warp_id][group + 8][c0 + 1] = s_acc[nt][3];
        }
        bar_sync_consumer();

        // 2) 4-Head/Warp Register-Resident Online Softmax
        const bool v0 = (smem.valid_smem[st][lane] != 0);
        const bool v1 = (smem.valid_smem[st][lane + 32] != 0);
        #pragma unroll
        for (int hi = 0; hi < 4; ++hi) {
            const int h = warp_id * 4 + hi;
            float x0 = v0 ? (
                smem.s_reduce[0][h][lane] + smem.s_reduce[1][h][lane] +
                smem.s_reduce[2][h][lane] + smem.s_reduce[3][h][lane]
            ) : -1e38f;
            float x1 = v1 ? (
                smem.s_reduce[0][h][lane + 32] + smem.s_reduce[1][h][lane + 32] +
                smem.s_reduce[2][h][lane + 32] + smem.s_reduce[3][h][lane + 32]
            ) : -1e38f;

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

            smem.p_smem[h][lane] = __float2bfloat16(p0);
            smem.p_smem[h][lane + 32] = __float2bfloat16(p1);
            if (lane == 0) {
                smem.alpha_smem[h] = alpha;
            }
        }
        bar_sync_consumer();

        // 3) Rescale O_acc and compute PV: [16, 64] @ [64, 128]
        const float alpha_r0 = smem.alpha_smem[group];
        const float alpha_r8 = smem.alpha_smem[group + 8];
        #pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            o_acc[nt][0] *= alpha_r0;
            o_acc[nt][1] *= alpha_r0;
            o_acc[nt][2] *= alpha_r8;
            o_acc[nt][3] *= alpha_r8;
        }

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            uint32_t pa0, pa1, pa2, pa3;
            const int p_row = lane & 15;
            const int p_col = ks * 16 + (lane >> 4) * 8;
            ldmatrix_x4(pa0, pa1, pa2, pa3, &smem.p_smem[p_row][p_col]);

            const int v_row = ks * 16 + (lane & 15);
            const int v_row7 = v_row & 7;
            #pragma unroll
            for (int nt = 0; nt < 16; ++nt) {
                const int dt = dt_base + (nt >> 3);
                const int sc = (nt & 7) ^ v_row7;
                uint32_t b0, b1;
                ldmatrix_x2_trans(b0, b1, smem.k_buf[st][dt] + v_row * 64 + sc * 8);
                mma_m16n8k16_bf16(
                    o_acc[nt][0], o_acc[nt][1], o_acc[nt][2], o_acc[nt][3],
                    pa0, pa1, pa2, pa3,
                    b0, b1
                );
            }
        }

        bar_sync_consumer();
        if (tid == 0) {
            mbarrier_arrive(&smem.k_empty[st]);
        }

        if (++st == kStages) {
            st = 0;
            full_phase ^= 1u;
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

    const float inv_r0 = smem.inv_l_smem[group];
    const float inv_r8 = smem.inv_l_smem[group + 8];
    __nv_bfloat16* out_row0 = out_ptr + (static_cast<int64_t>(pid_t) * kH + group) * kD + d_warp_base;
    __nv_bfloat16* out_row8 = out_ptr + (static_cast<int64_t>(pid_t) * kH + group + 8) * kD + d_warp_base;

    #pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
        const int c = nt * 8 + tid4 * 2;
        *reinterpret_cast<__nv_bfloat162*>(out_row0 + c) =
            __floats2bfloat162_rn(o_acc[nt][0] * inv_r0, o_acc[nt][1] * inv_r0);
        *reinterpret_cast<__nv_bfloat162*>(out_row8 + c) =
            __floats2bfloat162_rn(o_acc[nt][2] * inv_r8, o_acc[nt][3] * inv_r8);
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

    constexpr size_t smem_bytes = sizeof(lightops::dsa::WarpSpec3StageMmaSmem);
    static bool smem_configured = false;
    if (!smem_configured) {
        cudaFuncSetAttribute(
            lightops::dsa::dsa_sparse_mla_prefill_warpspec_mma_kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(smem_bytes)
        );
        smem_configured = true;
    }

    auto stream = c10::cuda::getCurrentCUDAStream().stream();
    lightops::dsa::dsa_sparse_mla_prefill_warpspec_mma_kernel<<<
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
