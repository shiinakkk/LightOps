#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

#include "lightops/blackwell/ptx_tma.cuh"
#include "lightops/blackwell/ptx_tcgen05.cuh"

namespace lightops {
namespace {

using namespace lightops::blackwell;

constexpr int kH = 16;
constexpr int kD = 512;
constexpr int kBKV = 64;
constexpr int kNumStages = 3;
constexpr int kNumDTiles = 8;
constexpr int kThreads = 384; // Warp 0: TMEM+O_tail (32t) | Warps 1..2: Softmax (64t) | Warp 3: UMMA (32t) | Warps 4..11: Producer (256t)
constexpr float kLog2E = 1.44269504088896340736f;

__device__ __forceinline__ void bar_sync_producer() {
    asm volatile("bar.sync 2, 256;\n" ::: "memory");
}

__device__ __forceinline__ float fast_exp2f(float x) {
    float r;
    asm("ex2.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

struct alignas(1024) SmemPP384 {
    __nv_bfloat16 q_buf[kNumDTiles][kH * 64];               //  16 KB
    __nv_bfloat16 p_buf[2][kH * 64];                        //   4 KB
    __nv_bfloat16 k_buf[kNumStages][kNumDTiles][kBKV * 64]; // 192 KB (also epilogue BF16 staging)
    float o_tail[kH][132];                                  // 8.45 KB
    float s_smem[kH][68];                                   // 4.35 KB (float4-aligned, 68 % 32 == 4)
    float alpha_smem[2][kH];                                // 128 B
    float inv_l_smem[kH];                                   //  64 B
    int32_t slots_smem[kNumStages][kBKV];                   // 768 B
    uint32_t valid_mask[kNumStages][2];                     //  24 B
    uint32_t tmem_base;
    alignas(8) uint64_t q_ready;
    alignas(8) uint64_t k_full[kNumStages];
    alignas(8) uint64_t k_empty[kNumStages];
    alignas(8) uint64_t qk_done[2];
    alignas(8) uint64_t p_ready[2];
    alignas(8) uint64_t s_read[2];
    alignas(8) uint64_t pv01_done;
    alignas(8) uint64_t pv_tail_done;
    alignas(8) uint64_t tail_read;
    alignas(8) uint64_t sm_go;
    alignas(8) uint64_t sm_done;
};

__global__ void __launch_bounds__(kThreads, 1) dsa_sparse_mla_prefill_sm100_kernel(
    const __nv_bfloat16* __restrict__ q_ptr,
    const __nv_bfloat16* __restrict__ kv_ptr,
    const int32_t* __restrict__ topk_ptr,
    __nv_bfloat16* __restrict__ out_ptr,
    int64_t q_stride_t,
    int64_t kv_stride_s,
    int64_t topk_stride_t,
    int64_t out_stride_t,
    int32_t topk,
    float sm_scale_log2
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    extern __shared__ __align__(1024) char raw[];
    SmemPP384& smem = *reinterpret_cast<SmemPP384*>(raw);
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int pid_t = blockIdx.x;

    if (warp_id == 0) {
        tmem_alloc_1sm(&smem.tmem_base, 512);
        tmem_relinquish_alloc_permit_1sm();
    }
    if (tid == 0) {
        mbarrier_init(&smem.q_ready, 256);
        for (int s = 0; s < kNumStages; ++s) {
            mbarrier_init(&smem.k_full[s], 256);
            mbarrier_init(&smem.k_empty[s], 1);
        }
        for (int s = 0; s < 2; ++s) {
            mbarrier_init(&smem.qk_done[s], 1);
            mbarrier_init(&smem.p_ready[s], 1);
            mbarrier_init(&smem.s_read[s], 1);
        }
        mbarrier_init(&smem.pv01_done, 1);
        mbarrier_init(&smem.pv_tail_done, 1);
        mbarrier_init(&smem.tail_read, 1);
        mbarrier_init(&smem.sm_go, 1);
        mbarrier_init(&smem.sm_done, 64);
        fence_mbarrier_init_cluster();
    }
    __syncthreads();

    const uint32_t tmem_base = smem.tmem_base;
    const uint32_t tmem_o0 = tmem_base;
    const uint32_t tmem_o1 = tmem_base + 256;
    const uint32_t tmem_s0 = tmem_base + 384;
    const uint32_t tmem_s1 = tmem_base + 448;
    const uint32_t tmem_ptail = tmem_base + 384;
    const int num_iters = (topk + kBKV - 1) / kBKV;

    // =========================================================================
    // WARPS 4..11 (256t): 3-Stage Producer (overlaps with Warps 0..3 Q load)
    // =========================================================================
    if (warp_id >= 4) {
        const int ptid = tid - 128;
        // Preload Q into smem.q_buf asynchronously (4 cp.async.cg/thread = 16 KB) -> q_ready
        const __nv_bfloat16* q_tok = q_ptr + static_cast<int64_t>(pid_t) * q_stride_t;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int idx = i * 256 + ptid;
            const int r = idx >> 6;
            const int c64 = idx & 63;
            const int dt = c64 >> 3;
            const int c = c64 & 7;
            const int sc = c ^ (r & 7);
            const void* gsrc = reinterpret_cast<const uint4*>(q_tok + r * kD + dt * 64) + c;
            const uint32_t sdst = smem_ptr_to_u32(&reinterpret_cast<uint4*>(smem.q_buf[dt])[r * 8 + sc]);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(sdst), "l"(gsrc) : "memory");
        }
        cp_async_mbarrier_arrive_noinc(&smem.q_ready);

        const int32_t* row_topk = topk_ptr + static_cast<int64_t>(pid_t) * topk_stride_t;
        int32_t next_slot = (ptid < kBKV && ptid < topk) ? row_topk[ptid] : -1;
        int cur_s = 0;
        for (int iter = 0; iter < num_iters; ++iter) {
            if (iter >= kNumStages) {
                mbarrier_wait(&smem.k_empty[cur_s], ((iter / kNumStages) - 1) & 1);
            }
            if (ptid < kBKV) {
                smem.slots_smem[cur_s][ptid] = (next_slot >= 0) ? next_slot : 0;
                const uint32_t mask = __ballot_sync(0xffffffff, next_slot >= 0);
                if ((ptid & 31) == 0) {
                    smem.valid_mask[cur_s][ptid >> 5] = mask;
                }
                const int j_next = (iter + 1) * kBKV + ptid;
                next_slot = (j_next < topk) ? row_topk[j_next] : -1;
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
                const int64_t slot = smem.slots_smem[cur_s][r];
                const void* gsrc = reinterpret_cast<const uint4*>(kv_ptr + slot * kv_stride_s) + c64;
                const uint32_t sdst = smem_ptr_to_u32(&reinterpret_cast<uint4*>(smem.k_buf[cur_s][dt])[r * 8 + sc]);
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(sdst), "l"(gsrc) : "memory");
            }
            cp_async_mbarrier_arrive_noinc(&smem.k_full[cur_s]);
            if (++cur_s == kNumStages) cur_s = 0;
        }
    } else {
        // =====================================================================
        // WARP 3 (32t): Dedicated Ping-Pong Blackwell tcgen05.mma
        // =====================================================================
        if (warp_id == 3) {
            mbarrier_wait(&smem.q_ready, 0);
            constexpr uint32_t iq  = make_umma_idesc_bf16(64, 64,  false, false);
            constexpr uint32_t ip0 = make_umma_idesc_bf16(64, 256, false, true);
            constexpr uint32_t ip1 = make_umma_idesc_bf16(64, 128, false, true);
            const uint64_t qd = make_umma_smem_desc(smem.q_buf[0], 16, 1024, UmmaSwizzle::SWIZZLE_128B);
            const uint64_t pd[2] = {
                make_umma_smem_desc(smem.p_buf[0], 16, 1024, UmmaSwizzle::SWIZZLE_128B),
                make_umma_smem_desc(smem.p_buf[1], 16, 1024, UmmaSwizzle::SWIZZLE_128B)
            };
            const uint64_t kd[3] = {
                make_umma_smem_desc(smem.k_buf[0][0], 16, 1024, UmmaSwizzle::SWIZZLE_128B),
                make_umma_smem_desc(smem.k_buf[1][0], 16, 1024, UmmaSwizzle::SWIZZLE_128B),
                make_umma_smem_desc(smem.k_buf[2][0], 16, 1024, UmmaSwizzle::SWIZZLE_128B)
            };
            const uint64_t vd[3] = {
                make_umma_smem_desc(smem.k_buf[0][0], 8192, 1024, UmmaSwizzle::SWIZZLE_128B),
                make_umma_smem_desc(smem.k_buf[1][0], 8192, 1024, UmmaSwizzle::SWIZZLE_128B),
                make_umma_smem_desc(smem.k_buf[2][0], 8192, 1024, UmmaSwizzle::SWIZZLE_128B)
            };

            auto issue_qk = [&](int s3, int ph, int s2) {
                mbarrier_wait(&smem.k_full[s3], ph);
                if (elect_one_sync()) {
                    const uint32_t ts = s2 ? tmem_s1 : tmem_s0;
                    #pragma unroll
                    for (int dt = 0; dt < kNumDTiles; ++dt) {
                        const uint64_t qt = qd + static_cast<uint64_t>(dt * 128);
                        const uint64_t kt = kd[s3] + static_cast<uint64_t>(dt * 512);
                        #pragma unroll
                        for (int ks = 0; ks < 4; ++ks) {
                            tcgen05_mma_f16_1sm(ts, qt + ks * 2ULL, kt + ks * 2ULL, iq, (dt > 0 || ks > 0) ? 1u : 0u);
                        }
                    }
                    tcgen05_commit_1sm(&smem.qk_done[s2]);
                }
            };

            issue_qk(0, 0, 0);
            int cur_s = 0, nxt_s = 1, nxt_ph = 0;
            for (int iter = 0; iter < num_iters; ++iter) {
                const int cur = iter & 1, nxt = cur ^ 1;
                if (iter + 1 < num_iters) {
                    if (iter >= 1) {
                        mbarrier_wait(&smem.tail_read, (iter - 1) & 1);
                    }
                    issue_qk(nxt_s, nxt_ph, nxt);
                    if (++nxt_s == kNumStages) { nxt_s = 0; nxt_ph ^= 1; }
                }
                mbarrier_wait(&smem.p_ready[cur], (iter >> 1) & 1);
                if (elect_one_sync()) {
                    const uint32_t acc = (iter > 0) ? 1u : 0u;
                    const uint64_t pu = pd[cur];
                    const uint64_t vb = vd[cur_s];
                    #pragma unroll
                    for (int ks = 0; ks < 4; ++ks) {
                        tcgen05_mma_f16_1sm(tmem_o0, pu + ks * 2ULL, vb + ks * 128ULL, ip0, (acc || ks > 0) ? 1u : 0u);
                        tcgen05_mma_f16_1sm(tmem_o1, pu + ks * 2ULL, vb + 4ULL * 512ULL + ks * 128ULL, ip1, (acc || ks > 0) ? 1u : 0u);
                    }
                    tcgen05_commit_1sm(&smem.pv01_done);
                }
                if (iter + 1 < num_iters) {
                    mbarrier_wait(&smem.s_read[nxt], (iter >> 1) & 1);
                }
                if (elect_one_sync()) {
                    const uint64_t pu = pd[cur];
                    const uint64_t vb = vd[cur_s];
                    #pragma unroll
                    for (int ks = 0; ks < 4; ++ks) {
                        tcgen05_mma_f16_1sm(tmem_ptail, pu + ks * 2ULL, vb + 6ULL * 512ULL + ks * 128ULL, ip1, ks > 0 ? 1u : 0u);
                    }
                    tcgen05_commit_1sm(&smem.pv_tail_done);
                    tcgen05_commit_1sm(&smem.k_empty[cur_s]);
                }
                if (++cur_s == kNumStages) cur_s = 0;
            }
        }
        // =====================================================================
        // WARPS 1..2 (64t): Dedicated Softmax (4 threads/head x 16 heads)
        // =====================================================================
        else if (warp_id == 1 || warp_id == 2) {
            const int stid = tid - 32; // 0..63
            const int h = stid >> 2;   // 0..15
            const int q4 = stid & 3;   // 0..3 (16 cols/thread)
            const int sc0 = (q4 * 2)     ^ (h & 7);
            const int sc1 = (q4 * 2 + 1) ^ (h & 7);
            float m_i = -1e38f;
            float l_i = 0.0f;
            int cur_s = 0;

            for (int iter = 0; iter < num_iters; ++iter) {
                mbarrier_wait(&smem.sm_go, iter & 1);
                const int s2 = iter & 1;
                const uint32_t vm = smem.valid_mask[cur_s][q4 >> 1];
                const int bit0 = (q4 & 1) * 16;
                const uint32_t vbits = (vm >> bit0) & 0xFFFFu;

                float sv[16];
                const float4* ss4 = reinterpret_cast<const float4*>(&smem.s_smem[h][q4 * 16]);
                *reinterpret_cast<float4*>(sv)      = ss4[0];
                *reinterpret_cast<float4*>(sv + 4)  = ss4[1];
                *reinterpret_cast<float4*>(sv + 8)  = ss4[2];
                *reinterpret_cast<float4*>(sv + 12) = ss4[3];

                float th_max = -1e38f;
                #pragma unroll
                for (int k = 0; k < 16; ++k) {
                    const bool valid = (vbits >> k) & 1u;
                    sv[k] = valid ? (sv[k] * sm_scale_log2) : -1e38f;
                    th_max = fmaxf(th_max, sv[k]);
                }
                th_max = fmaxf(th_max, __shfl_xor_sync(0xffffffff, th_max, 2));
                th_max = fmaxf(th_max, __shfl_xor_sync(0xffffffff, th_max, 1));

                const bool prev_valid = (iter > 0) && (m_i > -1e30f);
                const bool r_need = prev_valid && ((th_max - m_i) > 8.0f);
                const float m_new = (!prev_valid) ? th_max : (r_need ? th_max : m_i);
                const float alpha = (!prev_valid) ? 0.0f   : (r_need ? fast_exp2f(m_i - m_new) : 1.0f);
                const bool cur_valid = (th_max > -1e30f);
                const float neg_m = -m_new;

                float th_sum = 0.0f;
                uint32_t p_packed[8];
                #pragma unroll
                for (int k = 0; k < 16; k += 2) {
                    const float p0 = cur_valid ? fast_exp2f(sv[k] + neg_m) : 0.0f;
                    const float p1 = cur_valid ? fast_exp2f(sv[k + 1] + neg_m) : 0.0f;
                    th_sum += p0 + p1;
                    const __nv_bfloat162 b2 = __floats2bfloat162_rn(p0, p1);
                    p_packed[k >> 1] = *reinterpret_cast<const uint32_t*>(&b2);
                }
                th_sum += __shfl_xor_sync(0xffffffff, th_sum, 2);
                th_sum += __shfl_xor_sync(0xffffffff, th_sum, 1);

                reinterpret_cast<uint4*>(smem.p_buf[s2])[h * 8 + sc0] =
                    make_uint4(p_packed[0], p_packed[1], p_packed[2], p_packed[3]);
                reinterpret_cast<uint4*>(smem.p_buf[s2])[h * 8 + sc1] =
                    make_uint4(p_packed[4], p_packed[5], p_packed[6], p_packed[7]);

                m_i = m_new;
                l_i = (prev_valid ? l_i * alpha : 0.0f) + th_sum;
                if (q4 == 0) {
                    smem.alpha_smem[s2][h] = alpha;
                }
                if (iter == num_iters - 1 && q4 == 0) {
                    smem.inv_l_smem[h] = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
                }
                mbarrier_arrive(&smem.sm_done);
                if (++cur_s == kNumStages) cur_s = 0;
            }
        }
        // =====================================================================
        // WARP 0 (32t): TMEM Reader / O_0+O_1 Rescaler / O_tail Accumulator
        // =====================================================================
        else {
            auto load_s_and_go = [&](int s2, int ph, bool fire_s_read, int s_read_idx) {
                mbarrier_wait(&smem.qk_done[s2], ph);
                tcgen05_fence_after_thread_sync();
                const uint32_t ts = s2 ? tmem_s1 : tmem_s0;
                float s0[32], s1[32];
                tmem_ld_32x32b_x32(ts, s0);
                tmem_ld_32x32b_x32(ts + 32, s1);
                tmem_wait_ld();
                if (lane < kH) {
                    float4* dst = reinterpret_cast<float4*>(smem.s_smem[lane]);
                    const float4* f0 = reinterpret_cast<const float4*>(s0);
                    const float4* f1 = reinterpret_cast<const float4*>(s1);
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        dst[j]     = f0[j];
                        dst[j + 8] = f1[j];
                    }
                }
                __syncwarp();
                if (lane == 0) {
                    if (fire_s_read) mbarrier_arrive(&smem.s_read[s_read_idx]);
                    mbarrier_arrive(&smem.sm_go);
                }
            };

            load_s_and_go(0, 0, false, 0);
            mbarrier_wait(&smem.sm_done, 0);
            if (lane == 0) mbarrier_arrive(&smem.p_ready[0]);

            for (int iter = 0; iter < num_iters; ++iter) {
                const int cur = iter & 1;
                const int nxt = cur ^ 1;
                if (iter + 1 < num_iters) {
                    load_s_and_go(nxt, ((iter + 1) >> 1) & 1, true, nxt);
                }

                mbarrier_wait(&smem.pv_tail_done, iter & 1);
                tcgen05_fence_after_thread_sync();

                float va[32], vb[32];
                tmem_ld_32x32b_x32(tmem_ptail + cur * 64, va);
                tmem_ld_32x32b_x32(tmem_ptail + cur * 64 + 32, vb);
                tmem_wait_ld();
                if (lane == 0) mbarrier_arrive(&smem.tail_read);

                if (iter + 1 < num_iters) {
                    mbarrier_wait(&smem.sm_done, (iter + 1) & 1);
                    const bool need = (lane < kH) && (smem.alpha_smem[nxt][lane] < 0.999999f);
                    const uint32_t rmask = __ballot_sync(0xffffffff, need);
                    if (rmask) {
                        const float a = (lane < kH) ? smem.alpha_smem[nxt][lane] : 1.0f;
                        #pragma unroll
                        for (int c32 = 0; c32 < 12; ++c32) {
                            float vo[32];
                            tmem_ld_32x32b_x32(tmem_base + c32 * 32, vo);
                            tmem_wait_ld();
                            #pragma unroll
                            for (int q = 0; q < 32; ++q) vo[q] *= a;
                            tmem_st_32x32b_x32(tmem_base + c32 * 32, vo);
                        }
                        tmem_wait_st();
                        tcgen05_fence_before_thread_sync();
                    }
                    if (lane == 0) mbarrier_arrive(&smem.p_ready[nxt]);
                }

                const float a_t = (lane < kH) ? smem.alpha_smem[cur][lane] : 1.0f;
                float4* ot = (lane < kH) ? reinterpret_cast<float4*>(smem.o_tail[lane]) : nullptr;
                if (lane < kH) {
                    const int off0 = cur * 16;
                    const float4* vfa = reinterpret_cast<const float4*>(va);
                    const float4* vfb = reinterpret_cast<const float4*>(vb);
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        float4 c0 = (iter > 0) ? ot[off0 + j]     : make_float4(0.f, 0.f, 0.f, 0.f);
                        float4 c1 = (iter > 0) ? ot[off0 + 8 + j] : make_float4(0.f, 0.f, 0.f, 0.f);
                        c0.x = c0.x * a_t + vfa[j].x; c0.y = c0.y * a_t + vfa[j].y;
                        c0.z = c0.z * a_t + vfa[j].z; c0.w = c0.w * a_t + vfa[j].w;
                        c1.x = c1.x * a_t + vfb[j].x; c1.y = c1.y * a_t + vfb[j].y;
                        c1.z = c1.z * a_t + vfb[j].z; c1.w = c1.w * a_t + vfb[j].w;
                        ot[off0 + j] = c0;
                        ot[off0 + 8 + j] = c1;
                    }
                }
                tmem_ld_32x32b_x32(tmem_ptail + nxt * 64, va);
                tmem_ld_32x32b_x32(tmem_ptail + nxt * 64 + 32, vb);
                tmem_wait_ld();
                if (lane < kH) {
                    const int off1 = nxt * 16;
                    const float4* vfa = reinterpret_cast<const float4*>(va);
                    const float4* vfb = reinterpret_cast<const float4*>(vb);
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        float4 c0 = (iter > 0) ? ot[off1 + j]     : make_float4(0.f, 0.f, 0.f, 0.f);
                        float4 c1 = (iter > 0) ? ot[off1 + 8 + j] : make_float4(0.f, 0.f, 0.f, 0.f);
                        c0.x = c0.x * a_t + vfa[j].x; c0.y = c0.y * a_t + vfa[j].y;
                        c0.z = c0.z * a_t + vfa[j].z; c0.w = c0.w * a_t + vfa[j].w;
                        c1.x = c1.x * a_t + vfb[j].x; c1.y = c1.y * a_t + vfb[j].y;
                        c1.z = c1.z * a_t + vfb[j].z; c1.w = c1.w * a_t + vfb[j].w;
                        ot[off1 + j] = c0;
                        ot[off1 + 8 + j] = c1;
                    }
                }
            }

            // Epilogue staging: wait final pv01_done, write D=0..383 BF16 into k_buf[0] (stride 520)
            mbarrier_wait(&smem.pv01_done, (num_iters - 1) & 1);
            tcgen05_fence_after_thread_sync();
            const float inv_l = (lane < kH) ? smem.inv_l_smem[lane] : 0.0f;
            __nv_bfloat16* ep_buf = reinterpret_cast<__nv_bfloat16*>(smem.k_buf[0][0]);
            #pragma unroll
            for (int c32 = 0; c32 < 12; c32 += 2) {
                float vo0[32], vo1[32];
                tmem_ld_32x32b_x32(tmem_base + c32 * 32, vo0);
                tmem_ld_32x32b_x32(tmem_base + (c32 + 1) * 32, vo1);
                tmem_wait_ld();
                if (lane < kH) {
                    uint4 pack0[4], pack1[4];
                    __nv_bfloat162* d0 = reinterpret_cast<__nv_bfloat162*>(pack0);
                    __nv_bfloat162* d1 = reinterpret_cast<__nv_bfloat162*>(pack1);
                    #pragma unroll
                    for (int q = 0; q < 16; ++q) {
                        d0[q] = __floats2bfloat162_rn(vo0[2 * q] * inv_l, vo0[2 * q + 1] * inv_l);
                        d1[q] = __floats2bfloat162_rn(vo1[2 * q] * inv_l, vo1[2 * q + 1] * inv_l);
                    }
                    uint4* dst4 = reinterpret_cast<uint4*>(ep_buf + lane * (kD + 8) + c32 * 32);
                    dst4[0] = pack0[0]; dst4[1] = pack0[1]; dst4[2] = pack0[2]; dst4[3] = pack0[3];
                    dst4[4] = pack1[0]; dst4[5] = pack1[1]; dst4[6] = pack1[2]; dst4[7] = pack1[3];
                }
            }
        }
    }

    __syncthreads();
    // All 384 threads coalesced global store: D=0..383 from k_buf[0], D=384..511 from o_tail
    {
        const __nv_bfloat16* ep_buf = reinterpret_cast<const __nv_bfloat16*>(smem.k_buf[0][0]);
        __nv_bfloat16* out_tok = out_ptr + static_cast<int64_t>(pid_t) * out_stride_t;
        for (int idx = tid; idx < kH * (kD / 8); idx += kThreads) {
            const int r = idx >> 6;
            const int c64 = idx & 63;
            if (c64 < 48) {
                reinterpret_cast<uint4*>(out_tok)[idx] =
                    reinterpret_cast<const uint4*>(ep_buf + r * (kD + 8))[c64];
            } else {
                const float inv_l = smem.inv_l_smem[r];
                const float* ot = &smem.o_tail[r][(c64 - 48) * 8];
                uint4 pk;
                __nv_bfloat162* p2 = reinterpret_cast<__nv_bfloat162*>(&pk);
                p2[0] = __floats2bfloat162_rn(ot[0] * inv_l, ot[1] * inv_l);
                p2[1] = __floats2bfloat162_rn(ot[2] * inv_l, ot[3] * inv_l);
                p2[2] = __floats2bfloat162_rn(ot[4] * inv_l, ot[5] * inv_l);
                p2[3] = __floats2bfloat162_rn(ot[6] * inv_l, ot[7] * inv_l);
                reinterpret_cast<uint4*>(out_tok)[idx] = pk;
            }
        }
    }
    __syncthreads();
    if (warp_id == 0) {
        tmem_dealloc_1sm(tmem_base, 512);
    }
#endif
}

} // namespace

void dsa_sparse_mla_prefill_sm100_cuda(
    const torch::Tensor& q_absorbed,   // [T, 16, 512] bf16
    const torch::Tensor& kv_cache,     // [num_slots, 512] bf16
    const torch::Tensor& topk_indices, // [T, topk] int32
    torch::Tensor& out,                // [T, 16, 512] bf16
    double sm_scale
) {
    TORCH_CHECK(q_absorbed.is_cuda() && kv_cache.is_cuda() && topk_indices.is_cuda() && out.is_cuda(),
                "All tensors must be CUDA tensors");
    TORCH_CHECK(q_absorbed.dtype() == torch::kBFloat16 && kv_cache.dtype() == torch::kBFloat16 && out.dtype() == torch::kBFloat16,
                "q_absorbed, kv_cache, out must be bfloat16");
    TORCH_CHECK(topk_indices.dtype() == torch::kInt32, "topk_indices must be int32");
    TORCH_CHECK(q_absorbed.dim() == 3 && q_absorbed.size(1) == kH && q_absorbed.size(2) == kD,
                "q_absorbed must have shape [T, 16, 512]");
    TORCH_CHECK(kv_cache.dim() == 2 && kv_cache.size(1) == kD,
                "kv_cache must have shape [num_slots, 512]");
    TORCH_CHECK(topk_indices.dim() == 2 && topk_indices.size(0) == q_absorbed.size(0),
                "topk_indices must have shape [T, topk]");
    TORCH_CHECK(out.sizes() == q_absorbed.sizes(), "out shape mismatch");
    TORCH_CHECK(q_absorbed.stride(2) == 1 && q_absorbed.stride(1) == kD, "q_absorbed inner dims must be contiguous");
    TORCH_CHECK(kv_cache.stride(1) == 1, "kv_cache inner dim must be contiguous");
    TORCH_CHECK(topk_indices.stride(1) == 1, "topk_indices inner dim must be contiguous");
    TORCH_CHECK(out.stride(2) == 1 && out.stride(1) == kD, "out inner dims must be contiguous");

    const int64_t T = q_absorbed.size(0);
    const int64_t topk = topk_indices.size(1);
    if (T == 0) return;
    if (topk == 0 || kv_cache.size(0) == 0) {
        out.zero_();
        return;
    }

    c10::cuda::CUDAGuard device_guard(q_absorbed.device());
    const int dev = q_absorbed.get_device();
    constexpr size_t kSmemBytes = sizeof(SmemPP384);

    static bool smem_configured[64] = {false};
    if (dev >= 0 && dev < 64 && !smem_configured[dev]) {
        C10_CUDA_CHECK(cudaFuncSetAttribute(
            dsa_sparse_mla_prefill_sm100_kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(kSmemBytes)));
        smem_configured[dev] = true;
    }

    const float sm_scale_log2 = static_cast<float>(sm_scale) * kLog2E;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    dsa_sparse_mla_prefill_sm100_kernel<<<static_cast<unsigned int>(T), kThreads, kSmemBytes, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(q_absorbed.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(kv_cache.data_ptr<at::BFloat16>()),
        topk_indices.data_ptr<int32_t>(),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
        q_absorbed.stride(0),
        kv_cache.stride(0),
        topk_indices.stride(0),
        out.stride(0),
        static_cast<int32_t>(topk),
        sm_scale_log2
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

} // namespace lightops
