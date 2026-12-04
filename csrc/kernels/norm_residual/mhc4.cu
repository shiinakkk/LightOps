#include "lightops/common.h"
#include "lightops/fp8_utils.cuh"
#include "lightops/sinkhorn.cuh"
#include "lightops/warp_reduce.cuh"

#include <cuda_bf16.h>
#include <cuda_fp8.h>

namespace lightops {

namespace {

constexpr int MHC_STREAMS = 4;
constexpr int MHC_MIX_DIM = MHC_STREAMS * (2 + MHC_STREAMS);  // 24
constexpr int MHC_SPLIT_K = 32;
constexpr int MHC_FUSED_SPLIT_K = 16;
constexpr int MHC_ROWS_PER_BLK = 4;
constexpr int MHC_ROW_GROUPS = MHC_MIX_DIM / MHC_ROWS_PER_BLK;  // 6

// Self-resetting per-token CTA arrival counter for single-kernel fused mHC4 decode (M <= 8).
__device__ uint32_t g_mhc4_arrive_cnt[16];

// ============================================================================
// 1. mhc4_post: 4-stream residual combination + branch output expansion
//    out[m, s_out, h] = post[m, s_out] * branch[m, h]
//                     + sum_{s_in=0..3} comb[m, s_in, s_out] * res[m, s_in, h]
//    Vectorized uint4 (8 x BF16 per thread).
// ============================================================================
__global__ void mhc4_post_kernel(
    const __nv_bfloat16* __restrict__ residual,    // [M, 4, H]
    const __nv_bfloat16* __restrict__ branch_out,  // [M, H]
    const float* __restrict__ post_mix,            // [M, 4]
    const float* __restrict__ comb_mix,            // [M, 4, 4]
    __nv_bfloat16* __restrict__ out_residual,      // [M, 4, H]
    int64_t H_vec                                  // H / 8
) {
    const int64_t m = blockIdx.y;
    const int64_t vec_idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (vec_idx >= H_vec) return;

    const float* pm = post_mix + m * 4;
    const float* cm = comb_mix + m * 16;

    float p0 = pm[0], p1 = pm[1], p2 = pm[2], p3 = pm[3];
    float c00 = cm[0],  c01 = cm[1],  c02 = cm[2],  c03 = cm[3];
    float c10 = cm[4],  c11 = cm[5],  c12 = cm[6],  c13 = cm[7];
    float c20 = cm[8],  c21 = cm[9],  c22 = cm[10], c23 = cm[11];
    float c30 = cm[12], c31 = cm[13], c32 = cm[14], c33 = cm[15];

    const uint4* b_ptr = reinterpret_cast<const uint4*>(branch_out + m * (H_vec * 8));
    const uint4* r_base = reinterpret_cast<const uint4*>(residual + m * (4 * H_vec * 8));
    uint4* o_base = reinterpret_cast<uint4*>(out_residual + m * (4 * H_vec * 8));

    uint4 bv = b_ptr[vec_idx];
    uint4 rv0 = r_base[0 * H_vec + vec_idx];
    uint4 rv1 = r_base[1 * H_vec + vec_idx];
    uint4 rv2 = r_base[2 * H_vec + vec_idx];
    uint4 rv3 = r_base[3 * H_vec + vec_idx];

    const __nv_bfloat16* b = reinterpret_cast<const __nv_bfloat16*>(&bv);
    const __nv_bfloat16* r0 = reinterpret_cast<const __nv_bfloat16*>(&rv0);
    const __nv_bfloat16* r1 = reinterpret_cast<const __nv_bfloat16*>(&rv1);
    const __nv_bfloat16* r2 = reinterpret_cast<const __nv_bfloat16*>(&rv2);
    const __nv_bfloat16* r3 = reinterpret_cast<const __nv_bfloat16*>(&rv3);

    uint4 ov0, ov1, ov2, ov3;
    __nv_bfloat16* o0 = reinterpret_cast<__nv_bfloat16*>(&ov0);
    __nv_bfloat16* o1 = reinterpret_cast<__nv_bfloat16*>(&ov1);
    __nv_bfloat16* o2 = reinterpret_cast<__nv_bfloat16*>(&ov2);
    __nv_bfloat16* o3 = reinterpret_cast<__nv_bfloat16*>(&ov3);

    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float bf = __bfloat162float(b[k]);
        float f0 = __bfloat162float(r0[k]);
        float f1 = __bfloat162float(r1[k]);
        float f2 = __bfloat162float(r2[k]);
        float f3 = __bfloat162float(r3[k]);

        o0[k] = __float2bfloat16(p0 * bf + c00 * f0 + c10 * f1 + c20 * f2 + c30 * f3);
        o1[k] = __float2bfloat16(p1 * bf + c01 * f0 + c11 * f1 + c21 * f2 + c31 * f3);
        o2[k] = __float2bfloat16(p2 * bf + c02 * f0 + c12 * f1 + c22 * f2 + c32 * f3);
        o3[k] = __float2bfloat16(p3 * bf + c03 * f0 + c13 * f1 + c23 * f2 + c33 * f3);
    }

    o_base[0 * H_vec + vec_idx] = ov0;
    o_base[1 * H_vec + vec_idx] = ov1;
    o_base[2 * H_vec + vec_idx] = ov2;
    o_base[3 * H_vec + vec_idx] = ov3;
}

// ============================================================================
// 2. mhc4_norm_fp8_quant Stage 1: 2D Split-(K=32, N=6x4rows) GEMM + sqrsum
//    Saturates B300 SMs even at M=1 (192 blocks, 4 accumulators/thread, 1 iter/thread for H=4096)
//    residual: [M, 4*H] BF16, hc_fn: [24, 4*H] BF16
//    scratch:  [N_SPLITS, M, 25] FP32 (0..23 = mixes partial, 24 = sqrsum partial)
// ============================================================================
__global__ void mhc4_gemm_sqrsum_splitk_kernel(
    const __nv_bfloat16* __restrict__ residual,  // [M, K] BF16 where K = 4*H
    const __nv_bfloat16* __restrict__ hc_fn,     // [24, K] BF16
    float* __restrict__ scratch,                 // [N_SPLITS, M, 25] FP32
    int64_t M,
    int64_t K_vec                                // K / 8
) {
    const int split = blockIdx.x;      // 0..31
    const int row_grp = blockIdx.y;    // 0..5 (each handles 4 rows of hc_fn)
    const int64_t m = blockIdx.z;
    const int tid = threadIdx.x;       // 0..63 (2 warps)
    const int row_base = row_grp * MHC_ROWS_PER_BLK;

    const int64_t vecs_per_split = K_vec / MHC_SPLIT_K;
    const int64_t start_vec = split * vecs_per_split;
    const int64_t end_vec = (split == MHC_SPLIT_K - 1) ? K_vec : (start_vec + vecs_per_split);

    const uint4* x_row = reinterpret_cast<const uint4*>(residual + m * (K_vec * 8));
    const uint4* fn0 = reinterpret_cast<const uint4*>(hc_fn) + (row_base + 0) * K_vec;
    const uint4* fn1 = reinterpret_cast<const uint4*>(hc_fn) + (row_base + 1) * K_vec;
    const uint4* fn2 = reinterpret_cast<const uint4*>(hc_fn) + (row_base + 2) * K_vec;
    const uint4* fn3 = reinterpret_cast<const uint4*>(hc_fn) + (row_base + 3) * K_vec;

    float sq_acc = 0.0f;
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

    for (int64_t v = start_vec + tid; v < end_vec; v += blockDim.x) {
        uint4 xv = x_row[v];
        const __nv_bfloat16* xb = reinterpret_cast<const __nv_bfloat16*>(&xv);
        float xf[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            xf[k] = __bfloat162float(xb[k]);
        }
        if (row_grp == 0) {
            #pragma unroll
            for (int k = 0; k < 8; ++k) sq_acc = fmaf(xf[k], xf[k], sq_acc);
        }

        uint4 wv0 = fn0[v], wv1 = fn1[v], wv2 = fn2[v], wv3 = fn3[v];
        const __nv_bfloat16* wb0 = reinterpret_cast<const __nv_bfloat16*>(&wv0);
        const __nv_bfloat16* wb1 = reinterpret_cast<const __nv_bfloat16*>(&wv1);
        const __nv_bfloat16* wb2 = reinterpret_cast<const __nv_bfloat16*>(&wv2);
        const __nv_bfloat16* wb3 = reinterpret_cast<const __nv_bfloat16*>(&wv3);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            d0 = fmaf(xf[k], __bfloat162float(wb0[k]), d0);
            d1 = fmaf(xf[k], __bfloat162float(wb1[k]), d1);
            d2 = fmaf(xf[k], __bfloat162float(wb2[k]), d2);
            d3 = fmaf(xf[k], __bfloat162float(wb3[k]), d3);
        }
    }

    // Reduce across 64 threads (2 warps)
    __shared__ float smem[2][5];
    const int lane = tid & 31;
    const int wid = tid >> 5;

    d0 = warp_reduce_sum(d0);
    d1 = warp_reduce_sum(d1);
    d2 = warp_reduce_sum(d2);
    d3 = warp_reduce_sum(d3);
    if (row_grp == 0) sq_acc = warp_reduce_sum(sq_acc);

    if (lane == 0) {
        smem[wid][0] = d0;
        smem[wid][1] = d1;
        smem[wid][2] = d2;
        smem[wid][3] = d3;
        smem[wid][4] = sq_acc;
    }
    __syncthreads();

    float* out_base = scratch + (split * M + m) * 25;
    if (tid < 4) {
        out_base[row_base + tid] = smem[0][tid] + smem[1][tid];
    } else if (tid == 4 && row_grp == 0) {
        out_base[24] = smem[0][4] + smem[1][4];
    }
}

// ============================================================================
// 3. mhc4_norm_fp8_quant Stage 2:
//    Reduce splits -> RMS + Sinkhorn-20 -> 4-stream weighted sum
//    -> RMSNorm(norm_weight, norm_eps) -> write y_bf16 + optional 1x128 y_fp8
//    Block: 512 threads (each thread processes H/512 = 8 elements for H=4096).
//    16 threads * 8 elements = 128 elements = exact 1x128 FP8 group in half-warp!
// ============================================================================
__global__ void mhc4_sinkhorn_norm_quant_kernel(
    const float* __restrict__ scratch,          // [N_SPLITS, M, 25]
    const float* __restrict__ hc_scale,         // [3]
    const float* __restrict__ hc_base,          // [24]
    const __nv_bfloat16* __restrict__ residual, // [M, 4, H]
    const __nv_bfloat16* __restrict__ norm_w,   // [H]
    __nv_bfloat16* __restrict__ y_bf16,         // [M, H]
    float* __restrict__ post_mix,               // [M, 4]
    float* __restrict__ comb_mix,               // [M, 4, 4]
    __nv_fp8_e4m3* __restrict__ y_fp8,          // optional [M, H] (nullptr if unused)
    float* __restrict__ y_scale,                // optional [M, H/128]
    int64_t M,
    int64_t H,
    float rms_eps,
    float hc_pre_eps,
    float hc_sinkhorn_eps,
    float post_mult,
    int sinkhorn_iters,
    float norm_eps
) {
    const int64_t m = blockIdx.x;
    const int tid = threadIdx.x;  // 0..543: warps 0..15 do norm+fp8, warp 16 (512..543) does Sinkhorn-20 in parallel!

    __shared__ float s_mixes[MHC_MIX_DIM];
    __shared__ float s_pre[MHC_STREAMS];
    __shared__ float s_rms_inv;
    __shared__ float s_norm_reduce[16];
    __shared__ float s_norm_inv;

    // Step A: First 25 threads reduce the 32 splits
    if (tid < 25) {
        float acc = 0.0f;
        #pragma unroll
        for (int s = 0; s < MHC_SPLIT_K; ++s) {
            acc += scratch[(s * M + m) * 25 + tid];
        }
        if (tid == 24) {
            s_rms_inv = rsqrtf(acc / static_cast<float>(MHC_STREAMS * H) + rms_eps);
        } else {
            s_mixes[tid] = acc;
        }
    }
    __syncthreads();

    // Step B: Warp 0 computes pre[4] & post[4] (0.1 us); Warp 16 (tid >= 512) starts Sinkhorn-20 immediately!
    if (tid < 4) {
        const float rms_inv = s_rms_inv;
        s_pre[tid] = sigmoid_f32(s_mixes[tid] * rms_inv * hc_scale[0] + hc_base[tid]) + hc_pre_eps;
        post_mix[m * 4 + tid] = sigmoid_f32(s_mixes[tid + 4] * rms_inv * hc_scale[1] + hc_base[tid + 4]) * post_mult;
    }

    // Warp 16 runs 20-iter Sinkhorn completely asynchronously from warps 0..15!
    if (tid >= 512) {
        const int lane = tid - 512;
        if (lane < 16) {
            float raw_c = s_mixes[8 + lane] * s_rms_inv * hc_scale[2] + hc_base[8 + lane];
            float c_val = sinkhorn4x4_lane16(raw_c, sinkhorn_iters, hc_sinkhorn_eps);
            comb_mix[m * 16 + lane] = c_val;
        }
        return;
    }

    // Named barrier 1 for ONLY warps 0..15 (512 threads) — does NOT wait for Warp 16 Sinkhorn!
    asm volatile("bar.sync 1, 512;");

    // Step C: Weighted 4-stream sum + RMSNorm + optional 1x128 FP8 quant (512 threads, warps 0..15)
    const float p0 = s_pre[0], p1 = s_pre[1], p2 = s_pre[2], p3 = s_pre[3];
    const int64_t H_vec = H / 8;
    const uint4* r_base = reinterpret_cast<const uint4*>(residual + m * (4 * H));
    const uint4* w_ptr = reinterpret_cast<const uint4*>(norm_w);
    uint4* y_bf16_ptr = reinterpret_cast<uint4*>(y_bf16 + m * H);

    // Fast path for H == 4096 (single pass in registers, zero reload!)
    if (H == 4096) {
        uint4 rv0 = r_base[0 * H_vec + tid];
        uint4 rv1 = r_base[1 * H_vec + tid];
        uint4 rv2 = r_base[2 * H_vec + tid];
        uint4 rv3 = r_base[3 * H_vec + tid];

        const __nv_bfloat16* r0 = reinterpret_cast<const __nv_bfloat16*>(&rv0);
        const __nv_bfloat16* r1 = reinterpret_cast<const __nv_bfloat16*>(&rv1);
        const __nv_bfloat16* r2 = reinterpret_cast<const __nv_bfloat16*>(&rv2);
        const __nv_bfloat16* r3 = reinterpret_cast<const __nv_bfloat16*>(&rv3);

        float v[8];
        float local_sq = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float val = p0 * __bfloat162float(r0[k]) +
                        p1 * __bfloat162float(r1[k]) +
                        p2 * __bfloat162float(r2[k]) +
                        p3 * __bfloat162float(r3[k]);
            v[k] = val;
            local_sq = fmaf(val, val, local_sq);
        }

        // 512-thread reduction using named barrier 1 (independent of Warp 16!)
        float w_sq = warp_reduce_sum(local_sq);
        if ((tid & 31) == 0) s_norm_reduce[tid >> 5] = w_sq;
        asm volatile("bar.sync 1, 512;");
        if (tid < 32) {
            float b_sq = (tid < 16) ? s_norm_reduce[tid] : 0.0f;
            b_sq = warp_reduce_sum(b_sq);
            if (tid == 0) s_norm_inv = rsqrtf(b_sq / static_cast<float>(H) + norm_eps);
        }
        asm volatile("bar.sync 1, 512;");
        const float norm_inv = s_norm_inv;

        uint4 wv = w_ptr[tid];
        const __nv_bfloat16* wb = reinterpret_cast<const __nv_bfloat16*>(&wv);

        uint4 out_bf16;
        __nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(&out_bf16);
        float y_f32[8];
        float local_amax = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float yf = v[k] * norm_inv * __bfloat162float(wb[k]);
            y_f32[k] = yf;
            ob[k] = __float2bfloat16(yf);
            local_amax = fmaxf(local_amax, fabsf(yf));
        }
        y_bf16_ptr[tid] = out_bf16;

        if (y_fp8 != nullptr) {
            // 16 consecutive threads * 8 elements = 128 elements = 1 FP8 group!
            float g_amax = local_amax;
            #pragma unroll
            for (int offset = 8; offset > 0; offset >>= 1) {
                g_amax = fmaxf(g_amax, __shfl_xor_sync(0xffffffff, g_amax, offset));
            }
            float scale = compute_fp8_e4m3_scale(g_amax);
            float inv_scale = 1.0f / scale;
            const int group_id = tid >> 4;  // 0..31 (4096 / 128 = 32 groups)
            if ((tid & 15) == 0) {
                y_scale[m * (H / 128) + group_id] = scale;
            }
            uint2 out_fp8_v;
            __nv_fp8_e4m3* of = reinterpret_cast<__nv_fp8_e4m3*>(&out_fp8_v);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                of[k] = float_to_fp8_e4m3_clamped(y_f32[k] * inv_scale);
            }
            reinterpret_cast<uint2*>(y_fp8 + m * H)[tid] = out_fp8_v;
        }
        return;
    }

    // Generic fallback for any H multiple of 128 (H != 4096)
    float local_sq = 0.0f;
    for (int64_t v_idx = tid; v_idx < H_vec; v_idx += 512) {
        uint4 rv0 = r_base[0 * H_vec + v_idx];
        uint4 rv1 = r_base[1 * H_vec + v_idx];
        uint4 rv2 = r_base[2 * H_vec + v_idx];
        uint4 rv3 = r_base[3 * H_vec + v_idx];
        const __nv_bfloat16* r0 = reinterpret_cast<const __nv_bfloat16*>(&rv0);
        const __nv_bfloat16* r1 = reinterpret_cast<const __nv_bfloat16*>(&rv1);
        const __nv_bfloat16* r2 = reinterpret_cast<const __nv_bfloat16*>(&rv2);
        const __nv_bfloat16* r3 = reinterpret_cast<const __nv_bfloat16*>(&rv3);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float val = p0 * __bfloat162float(r0[k]) + p1 * __bfloat162float(r1[k]) +
                        p2 * __bfloat162float(r2[k]) + p3 * __bfloat162float(r3[k]);
            local_sq += val * val;
        }
    }
    float w_sq = warp_reduce_sum(local_sq);
    if ((tid & 31) == 0) s_norm_reduce[tid >> 5] = w_sq;
    asm volatile("bar.sync 1, 512;");
    if (tid < 32) {
        float b_sq = (tid < 16) ? s_norm_reduce[tid] : 0.0f;
        b_sq = warp_reduce_sum(b_sq);
        if (tid == 0) s_norm_inv = rsqrtf(b_sq / static_cast<float>(H) + norm_eps);
    }
    asm volatile("bar.sync 1, 512;");
    const float norm_inv = s_norm_inv;

    for (int64_t v_idx = tid; v_idx < H_vec; v_idx += 512) {
        uint4 rv0 = r_base[0 * H_vec + v_idx];
        uint4 rv1 = r_base[1 * H_vec + v_idx];
        uint4 rv2 = r_base[2 * H_vec + v_idx];
        uint4 rv3 = r_base[3 * H_vec + v_idx];
        uint4 wv = w_ptr[v_idx];
        const __nv_bfloat16* r0 = reinterpret_cast<const __nv_bfloat16*>(&rv0);
        const __nv_bfloat16* r1 = reinterpret_cast<const __nv_bfloat16*>(&rv1);
        const __nv_bfloat16* r2 = reinterpret_cast<const __nv_bfloat16*>(&rv2);
        const __nv_bfloat16* r3 = reinterpret_cast<const __nv_bfloat16*>(&rv3);
        const __nv_bfloat16* wb = reinterpret_cast<const __nv_bfloat16*>(&wv);
        uint4 out_bf16;
        __nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(&out_bf16);
        float y_f32[8];
        float local_amax = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float val = p0 * __bfloat162float(r0[k]) + p1 * __bfloat162float(r1[k]) +
                        p2 * __bfloat162float(r2[k]) + p3 * __bfloat162float(r3[k]);
            float yf = val * norm_inv * __bfloat162float(wb[k]);
            y_f32[k] = yf;
            ob[k] = __float2bfloat16(yf);
            local_amax = fmaxf(local_amax, fabsf(yf));
        }
        y_bf16_ptr[v_idx] = out_bf16;

        if (y_fp8 != nullptr) {
            float g_amax = local_amax;
            #pragma unroll
            for (int offset = 8; offset > 0; offset >>= 1) {
                g_amax = fmaxf(g_amax, __shfl_xor_sync(0xffffffff, g_amax, offset));
            }
            float scale = compute_fp8_e4m3_scale(g_amax);
            float inv_scale = 1.0f / scale;
            const int64_t group_id = v_idx >> 4;
            if ((v_idx & 15) == 0) {
                y_scale[m * (H / 128) + group_id] = scale;
            }
            uint2 out_fp8_v;
            __nv_fp8_e4m3* of = reinterpret_cast<__nv_fp8_e4m3*>(&out_fp8_v);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                of[k] = float_to_fp8_e4m3_clamped(y_f32[k] * inv_scale);
            }
            reinterpret_cast<uint2*>(y_fp8 + m * H)[v_idx] = out_fp8_v;
        }
    }
}

// ============================================================================
// 4. Single-Kernel Fused mHC4 Pre-Mix + Sinkhorn-20 + RMSNorm + 1x128 FP8 Quant
//    (for M <= 8 decode, H % 128 == 0):
//    - Grid: (MHC_FUSED_SPLIT_K=16, MHC_ROW_GROUPS=6, M) = 96 CTAs/token, 256 threads/CTA
//    - Phase 1: all 96 CTAs saturate SMs computing Split-K GEMM + sqrsum -> scratch
//    - Phase 2: last arriving CTA resets counter & runs Sinkhorn + RMSNorm + FP8 quant
//    - Eliminates 2nd kernel launch & inter-kernel barrier (180 -> 90 launches/step)!
// ============================================================================
__global__ void mhc4_fused_norm_quant_kernel(
    const __nv_bfloat16* __restrict__ residual,  // [M, 4, H]
    const __nv_bfloat16* __restrict__ hc_fn,     // [24, 4*H]
    const float* __restrict__ hc_scale,          // [3]
    const float* __restrict__ hc_base,           // [24]
    const __nv_bfloat16* __restrict__ norm_w,    // [H]
    float* __restrict__ scratch,                 // [>=16, M, 25]
    __nv_bfloat16* __restrict__ y_bf16,          // [M, H]
    float* __restrict__ post_mix,                // [M, 4]
    float* __restrict__ comb_mix,                // [M, 4, 4]
    __nv_fp8_e4m3* __restrict__ y_fp8,           // optional [M, H]
    float* __restrict__ y_scale,                 // optional [M, H/128]
    int64_t M,
    int64_t H,
    float rms_eps,
    float hc_pre_eps,
    float hc_sinkhorn_eps,
    float post_mult,
    int sinkhorn_iters,
    float norm_eps
) {
    const int split = blockIdx.x;    // 0..15
    const int row_grp = blockIdx.y;  // 0..5
    const int64_t m = blockIdx.z;
    const int tid = threadIdx.x;     // 0..287 (warps 0..7 = compute, warp 8 = async Sinkhorn-20!)
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int row_base = row_grp * MHC_ROWS_PER_BLK;

    const int64_t K_vec = (4 * H) >> 3;
    const int64_t vecs_per_split = K_vec / MHC_FUSED_SPLIT_K;
    const int64_t start_vec = split * vecs_per_split;
    const int64_t end_vec = (split == MHC_FUSED_SPLIT_K - 1) ? K_vec : (start_vec + vecs_per_split);

    __shared__ float s_red[8][5];
    if (wid < 8) {
        const uint4* x_row = reinterpret_cast<const uint4*>(residual + m * (4 * H));
        const uint4* fn0 = reinterpret_cast<const uint4*>(hc_fn) + (row_base + 0) * K_vec;
        const uint4* fn1 = reinterpret_cast<const uint4*>(hc_fn) + (row_base + 1) * K_vec;
        const uint4* fn2 = reinterpret_cast<const uint4*>(hc_fn) + (row_base + 2) * K_vec;
        const uint4* fn3 = reinterpret_cast<const uint4*>(hc_fn) + (row_base + 3) * K_vec;

        float sq_acc = 0.0f;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        for (int64_t v = start_vec + tid; v < end_vec; v += 256) {
            uint4 xv = x_row[v];
            const __nv_bfloat16* xb = reinterpret_cast<const __nv_bfloat16*>(&xv);
            float xf[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) xf[k] = __bfloat162float(xb[k]);
            if (row_grp == 0) {
                #pragma unroll
                for (int k = 0; k < 8; ++k) sq_acc = fmaf(xf[k], xf[k], sq_acc);
            }
            uint4 wv0 = fn0[v], wv1 = fn1[v], wv2 = fn2[v], wv3 = fn3[v];
            const __nv_bfloat16* wb0 = reinterpret_cast<const __nv_bfloat16*>(&wv0);
            const __nv_bfloat16* wb1 = reinterpret_cast<const __nv_bfloat16*>(&wv1);
            const __nv_bfloat16* wb2 = reinterpret_cast<const __nv_bfloat16*>(&wv2);
            const __nv_bfloat16* wb3 = reinterpret_cast<const __nv_bfloat16*>(&wv3);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                d0 = fmaf(xf[k], __bfloat162float(wb0[k]), d0);
                d1 = fmaf(xf[k], __bfloat162float(wb1[k]), d1);
                d2 = fmaf(xf[k], __bfloat162float(wb2[k]), d2);
                d3 = fmaf(xf[k], __bfloat162float(wb3[k]), d3);
            }
        }

        d0 = warp_reduce_sum(d0);
        d1 = warp_reduce_sum(d1);
        d2 = warp_reduce_sum(d2);
        d3 = warp_reduce_sum(d3);
        if (row_grp == 0) sq_acc = warp_reduce_sum(sq_acc);
        if (lane == 0) {
            s_red[wid][0] = d0;
            s_red[wid][1] = d1;
            s_red[wid][2] = d2;
            s_red[wid][3] = d3;
            s_red[wid][4] = sq_acc;
        }
    }
    __syncthreads();

    float* out_base = scratch + (split * M + m) * 25;
    if (tid < 5) {
        float s = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) s += s_red[w][tid];
        if (tid < 4) {
            out_base[row_base + tid] = s;
        } else if (row_grp == 0) {
            out_base[24] = s;
        }
    }
    __syncthreads();

    __shared__ bool s_is_last;
    if (tid == 0) {
        __threadfence();
        uint32_t prev = atomicAdd(&g_mhc4_arrive_cnt[m], 1u);
        s_is_last = (prev == static_cast<uint32_t>(MHC_FUSED_SPLIT_K * MHC_ROW_GROUPS - 1));
        if (s_is_last) {
            g_mhc4_arrive_cnt[m] = 0u;
        }
    }
    __syncthreads();
    if (!s_is_last) return;

    // ---- Phase 2: Last arriving CTA computes Sinkhorn + 4-stream mix + RMSNorm + FP8 quant ----
    __shared__ float s_mixes[MHC_MIX_DIM];
    __shared__ float s_pre[MHC_STREAMS];
    __shared__ float s_rms_inv;
    __shared__ float s_norm_inv;

    if (tid < 25) {
        float acc = 0.0f;
        #pragma unroll
        for (int s = 0; s < MHC_FUSED_SPLIT_K; ++s) {
            acc += scratch[(s * M + m) * 25 + tid];
        }
        if (tid == 24) {
            s_rms_inv = rsqrtf(acc / static_cast<float>(MHC_STREAMS * H) + rms_eps);
        } else {
            s_mixes[tid] = acc;
        }
    }
    __syncthreads();

    if (tid < 4) {
        const float rms_inv = s_rms_inv;
        s_pre[tid] = sigmoid_f32(s_mixes[tid] * rms_inv * hc_scale[0] + hc_base[tid]) + hc_pre_eps;
        post_mix[m * 4 + tid] = sigmoid_f32(s_mixes[tid + 4] * rms_inv * hc_scale[1] + hc_base[tid + 4]) * post_mult;
    }
    // Warp 8 runs Sinkhorn-20 completely asynchronously from warps 0..7 (zero wait!)
    if (wid == 8) {
        if (lane < 16) {
            float raw_c = s_mixes[8 + lane] * s_rms_inv * hc_scale[2] + hc_base[8 + lane];
            comb_mix[m * 16 + lane] = sinkhorn4x4_lane16(raw_c, sinkhorn_iters, hc_sinkhorn_eps);
        }
        return;
    }
    // Named barrier 1 for ONLY warps 0..7 (256 threads) — does NOT wait for Warp 8 Sinkhorn!
    asm volatile("bar.sync 1, 256;");

    const float p0 = s_pre[0], p1 = s_pre[1], p2 = s_pre[2], p3 = s_pre[3];
    const int hw_id = tid >> 4;         // 0..15
    const int hw_lane = tid & 15;       // 0..15
    const int64_t H_vec = H >> 3;
    const int64_t num_groups = H >> 7;
    const uint4* r_base = reinterpret_cast<const uint4*>(residual + m * (4 * H));
    const uint4* w_ptr = reinterpret_cast<const uint4*>(norm_w);
    uint4* y_bf16_ptr = reinterpret_cast<uint4*>(y_bf16 + m * H);
    __nv_fp8_e4m3* y_fp8_row = y_fp8 ? (y_fp8 + m * H) : nullptr;
    float* y_sc_row = y_scale ? (y_scale + m * num_groups) : nullptr;

    // Register-cached path for H <= 4096 (up to 2 groups per half-warp, zero reload of residual!)
    if (num_groups <= 32) {
        float h_mix[2][8];
        float sum_sq = 0.0f;
        int c = 0;
        for (int64_t grp = hw_id; grp < num_groups; grp += 16) {
            const int64_t v_idx = grp * 16 + hw_lane;
            uint4 rv0 = r_base[0 * H_vec + v_idx];
            uint4 rv1 = r_base[1 * H_vec + v_idx];
            uint4 rv2 = r_base[2 * H_vec + v_idx];
            uint4 rv3 = r_base[3 * H_vec + v_idx];
            const __nv_bfloat16* r0 = reinterpret_cast<const __nv_bfloat16*>(&rv0);
            const __nv_bfloat16* r1 = reinterpret_cast<const __nv_bfloat16*>(&rv1);
            const __nv_bfloat16* r2 = reinterpret_cast<const __nv_bfloat16*>(&rv2);
            const __nv_bfloat16* r3 = reinterpret_cast<const __nv_bfloat16*>(&rv3);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                float v = p0 * __bfloat162float(r0[k]) + p1 * __bfloat162float(r1[k])
                        + p2 * __bfloat162float(r2[k]) + p3 * __bfloat162float(r3[k]);
                h_mix[c][k] = v;
                sum_sq = fmaf(v, v, sum_sq);
            }
            ++c;
        }
        float sum_w = warp_reduce_sum(sum_sq);
        __shared__ float s_wsum[8];
        if (lane == 0) s_wsum[wid] = sum_w;
        asm volatile("bar.sync 1, 256;");
        if (tid == 0) {
            float total_sq = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) total_sq += s_wsum[w];
            s_norm_inv = rsqrtf(total_sq / static_cast<float>(H) + norm_eps);
        }
        asm volatile("bar.sync 1, 256;");
        const float norm_inv = s_norm_inv;

        c = 0;
        for (int64_t grp = hw_id; grp < num_groups; grp += 16) {
            const int64_t v_idx = grp * 16 + hw_lane;
            uint4 wu = w_ptr[v_idx];
            const __nv_bfloat16* wp = reinterpret_cast<const __nv_bfloat16*>(&wu);
            uint4 bu;
            __nv_bfloat16* bp = reinterpret_cast<__nv_bfloat16*>(&bu);
            float yf[8];
            float local_amax = 0.0f;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                __nv_bfloat16 normed = __float2bfloat16(h_mix[c][k] * norm_inv);
                __nv_bfloat16 y_bf = __hmul(normed, wp[k]);
                bp[k] = y_bf;
                float f = __bfloat162float(y_bf);
                yf[k] = f;
                local_amax = fmaxf(local_amax, fabsf(f));
            }
            y_bf16_ptr[v_idx] = bu;

            if (y_fp8_row != nullptr) {
                #pragma unroll
                for (int offset = 8; offset > 0; offset >>= 1) {
                    local_amax = fmaxf(local_amax, __shfl_xor_sync(0xffffffffu, local_amax, offset, 16));
                }
                float scale = compute_fp8_e4m3_scale(local_amax);
                if (hw_lane == 0) y_sc_row[grp] = scale;
                float inv_scale = 1.0f / scale;
                uint2 fp8_pack;
                __nv_fp8_e4m3* fp = reinterpret_cast<__nv_fp8_e4m3*>(&fp8_pack);
                #pragma unroll
                for (int k = 0; k < 8; ++k) fp[k] = float_to_fp8_e4m3_clamped(yf[k] * inv_scale);
                reinterpret_cast<uint2*>(y_fp8_row)[v_idx] = fp8_pack;
            }
            ++c;
        }
    }
}

// ============================================================================
// 5. Cross-Layer Fused mHC4 Post (sublayer i) + Pre + Sinkhorn + RMSNorm + FP8 Quant (sublayer i+1)
//    Eliminates 89/90 mhc4_post_kernel launches and avoids re-reading out_residual!
//    - Grid: (MHC_FUSED_SPLIT_K=16, MHC_ROW_GROUPS=6, M) = 96 CTAs/token, 288 threads/CTA
//    - Phase 1 (Warps 0..7 = 256t):
//        Split along H_vec = H/8 into 16 splits (for H=4096: 32 uint4s/split).
//        Warp r_w (0..3) handles row (row_base + r_w), Warps 4..7 mirror streams 2..3:
//          row_off = wid & 3 (0..3), half_s = wid >> 2 (0: streams 0..1, 1: streams 2..3), lane = 0..31.
//        Each thread computes out_residual[m, s, h_v] in registers, writes out_residual ONCE (row_grp==0 && row_off==0),
//        and immediately dots against next_hc_fn[row_base + row_off, s * H_vec + h_v]!
//    - Phase 2 (Last arriving CTA): identical async Warp-8 Sinkhorn + Warps 0..7 RMSNorm + FP8 quant!
// ============================================================================
__global__ void mhc4_post_pre_norm_quant_kernel(
    const __nv_bfloat16* __restrict__ residual,       // [M, 4, H]
    const __nv_bfloat16* __restrict__ branch_out,     // [M, H]
    const float* __restrict__ prev_post_mix,          // [M, 4]
    const float* __restrict__ prev_comb_mix,          // [M, 4, 4]
    const __nv_bfloat16* __restrict__ hc_fn,          // [24, 4*H]
    const float* __restrict__ hc_scale,               // [3]
    const float* __restrict__ hc_base,                // [24]
    const __nv_bfloat16* __restrict__ norm_w,         // [H]
    float* __restrict__ scratch,                      // [>=16, M, 25]
    __nv_bfloat16* __restrict__ out_residual,         // [M, 4, H]
    __nv_bfloat16* __restrict__ y_bf16,               // [M, H]
    float* __restrict__ post_mix,                     // [M, 4]
    float* __restrict__ comb_mix,                     // [M, 4, 4]
    __nv_fp8_e4m3* __restrict__ y_fp8,                // optional [M, H]
    float* __restrict__ y_scale,                      // optional [M, H/128]
    int64_t M,
    int64_t H,
    float rms_eps,
    float hc_pre_eps,
    float hc_sinkhorn_eps,
    float post_mult,
    int sinkhorn_iters,
    float norm_eps
) {
    const int split = blockIdx.x;    // 0..15
    const int row_grp = blockIdx.y;  // 0..5
    const int64_t m = blockIdx.z;
    const int tid = threadIdx.x;     // 0..287
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int row_base = row_grp * MHC_ROWS_PER_BLK;

    const int64_t H_vec = H >> 3;
    const int64_t K_vec = 4 * H_vec;
    const int64_t hv_per_split = H_vec / MHC_FUSED_SPLIT_K;
    const int64_t start_hv = split * hv_per_split;
    const int64_t end_hv = (split == MHC_FUSED_SPLIT_K - 1) ? H_vec : (start_hv + hv_per_split);

    __shared__ float s_red[8][2];  // [wid][0]=dot, [wid][1]=sq_acc
    if (wid < 8) {
        const int row_off = wid & 3;   // 0..3 -> hc_fn row (row_base + row_off)
        const int half_s = wid >> 2;   // 0 -> streams {0,1}, 1 -> streams {2,3}
        const int s_a = half_s * 2;
        const int s_b = half_s * 2 + 1;

        const float* pm = prev_post_mix + m * 4;
        const float* cm = prev_comb_mix + m * 16;
        const float pa = pm[s_a], pb = pm[s_b];
        const float ca0 = cm[0 * 4 + s_a], ca1 = cm[1 * 4 + s_a], ca2 = cm[2 * 4 + s_a], ca3 = cm[3 * 4 + s_a];
        const float cb0 = cm[0 * 4 + s_b], cb1 = cm[1 * 4 + s_b], cb2 = cm[2 * 4 + s_b], cb3 = cm[3 * 4 + s_b];

        const uint4* b_ptr = reinterpret_cast<const uint4*>(branch_out + m * H);
        const uint4* r_base = reinterpret_cast<const uint4*>(residual + m * (4 * H));
        uint4* o_base = reinterpret_cast<uint4*>(out_residual + m * (4 * H));
        const uint4* fn_row = reinterpret_cast<const uint4*>(hc_fn) + (row_base + row_off) * K_vec;

        float dot_acc = 0.0f;
        float sq_acc = 0.0f;
        const bool do_write = (row_grp == 0 && row_off == 0);

        for (int64_t hv = start_hv + lane; hv < end_hv; hv += 32) {
            uint4 bv = __ldg(&b_ptr[hv]);
            uint4 rv0 = __ldg(&r_base[0 * H_vec + hv]);
            uint4 rv1 = __ldg(&r_base[1 * H_vec + hv]);
            uint4 rv2 = __ldg(&r_base[2 * H_vec + hv]);
            uint4 rv3 = __ldg(&r_base[3 * H_vec + hv]);
            const __nv_bfloat16* b = reinterpret_cast<const __nv_bfloat16*>(&bv);
            const __nv_bfloat16* r0 = reinterpret_cast<const __nv_bfloat16*>(&rv0);
            const __nv_bfloat16* r1 = reinterpret_cast<const __nv_bfloat16*>(&rv1);
            const __nv_bfloat16* r2 = reinterpret_cast<const __nv_bfloat16*>(&rv2);
            const __nv_bfloat16* r3 = reinterpret_cast<const __nv_bfloat16*>(&rv3);

            uint4 wva = __ldg(&fn_row[s_a * H_vec + hv]);
            uint4 wvb = __ldg(&fn_row[s_b * H_vec + hv]);
            const __nv_bfloat16* wa = reinterpret_cast<const __nv_bfloat16*>(&wva);
            const __nv_bfloat16* wb = reinterpret_cast<const __nv_bfloat16*>(&wvb);

            uint4 ova, ovb;
            __nv_bfloat16* oa = reinterpret_cast<__nv_bfloat16*>(&ova);
            __nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(&ovb);

            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                float bf = __bfloat162float(b[k]);
                float f0 = __bfloat162float(r0[k]);
                float f1 = __bfloat162float(r1[k]);
                float f2 = __bfloat162float(r2[k]);
                float f3 = __bfloat162float(r3[k]);

                __nv_bfloat16 na_bf = __float2bfloat16(pa * bf + ca0 * f0 + ca1 * f1 + ca2 * f2 + ca3 * f3);
                __nv_bfloat16 nb_bf = __float2bfloat16(pb * bf + cb0 * f0 + cb1 * f1 + cb2 * f2 + cb3 * f3);
                oa[k] = na_bf;
                ob[k] = nb_bf;

                float na = __bfloat162float(na_bf);
                float nb = __bfloat162float(nb_bf);
                dot_acc = fmaf(na, __bfloat162float(wa[k]), dot_acc);
                dot_acc = fmaf(nb, __bfloat162float(wb[k]), dot_acc);
                if (do_write) {
                    sq_acc = fmaf(na, na, sq_acc);
                    sq_acc = fmaf(nb, nb, sq_acc);
                }
            }
            if (do_write) {
                o_base[s_a * H_vec + hv] = ova;
                o_base[s_b * H_vec + hv] = ovb;
            }
        }

        dot_acc = warp_reduce_sum(dot_acc);
        if (do_write) sq_acc = warp_reduce_sum(sq_acc);
        if (lane == 0) {
            s_red[wid][0] = dot_acc;
            s_red[wid][1] = sq_acc;
        }
    }
    __syncthreads();

    float* out_base = scratch + (split * M + m) * 25;
    if (tid < 4) {
        out_base[row_base + tid] = s_red[tid][0] + s_red[tid + 4][0];
    } else if (tid == 4 && row_grp == 0) {
        out_base[24] = s_red[0][1] + s_red[4][1];
    }
    __syncthreads();

    __shared__ bool s_is_last;
    if (tid == 0) {
        __threadfence();
        uint32_t prev = atomicAdd(&g_mhc4_arrive_cnt[m], 1u);
        s_is_last = (prev == static_cast<uint32_t>(MHC_FUSED_SPLIT_K * MHC_ROW_GROUPS - 1));
        if (s_is_last) {
            g_mhc4_arrive_cnt[m] = 0u;
        }
    }
    __syncthreads();
    if (!s_is_last) return;

    // ---- Phase 2: Last arriving CTA runs async Warp-8 Sinkhorn + Warps 0..7 RMSNorm + FP8 quant ----
    __shared__ float s_mixes[MHC_MIX_DIM];
    __shared__ float s_pre[MHC_STREAMS];
    __shared__ float s_rms_inv;
    __shared__ float s_norm_inv;

    if (tid < 25) {
        float acc = 0.0f;
        #pragma unroll
        for (int s = 0; s < MHC_FUSED_SPLIT_K; ++s) {
            acc += scratch[(s * M + m) * 25 + tid];
        }
        if (tid == 24) {
            s_rms_inv = rsqrtf(acc / static_cast<float>(MHC_STREAMS * H) + rms_eps);
        } else {
            s_mixes[tid] = acc;
        }
    }
    __syncthreads();

    if (tid < 4) {
        const float rms_inv = s_rms_inv;
        s_pre[tid] = sigmoid_f32(s_mixes[tid] * rms_inv * hc_scale[0] + hc_base[tid]) + hc_pre_eps;
        post_mix[m * 4 + tid] = sigmoid_f32(s_mixes[tid + 4] * rms_inv * hc_scale[1] + hc_base[tid + 4]) * post_mult;
    }
    if (wid == 8) {
        if (lane < 16) {
            float raw_c = s_mixes[8 + lane] * s_rms_inv * hc_scale[2] + hc_base[8 + lane];
            comb_mix[m * 16 + lane] = sinkhorn4x4_lane16(raw_c, sinkhorn_iters, hc_sinkhorn_eps);
        }
        return;
    }
    asm volatile("bar.sync 1, 256;");

    const float p0 = s_pre[0], p1 = s_pre[1], p2 = s_pre[2], p3 = s_pre[3];
    const int hw_id = tid >> 4;
    const int hw_lane = tid & 15;
    const int64_t num_groups = H >> 7;
    const uint4* r_new = reinterpret_cast<const uint4*>(out_residual + m * (4 * H));
    const uint4* w_ptr = reinterpret_cast<const uint4*>(norm_w);
    uint4* y_bf16_ptr = reinterpret_cast<uint4*>(y_bf16 + m * H);
    __nv_fp8_e4m3* y_fp8_row = y_fp8 ? (y_fp8 + m * H) : nullptr;
    float* y_sc_row = y_scale ? (y_scale + m * num_groups) : nullptr;

    if (num_groups <= 32) {
        float h_mix[2][8];
        float sum_sq = 0.0f;
        int c = 0;
        for (int64_t grp = hw_id; grp < num_groups; grp += 16) {
            const int64_t v_idx = grp * 16 + hw_lane;
            uint4 rv0 = r_new[0 * H_vec + v_idx];
            uint4 rv1 = r_new[1 * H_vec + v_idx];
            uint4 rv2 = r_new[2 * H_vec + v_idx];
            uint4 rv3 = r_new[3 * H_vec + v_idx];
            const __nv_bfloat16* r0 = reinterpret_cast<const __nv_bfloat16*>(&rv0);
            const __nv_bfloat16* r1 = reinterpret_cast<const __nv_bfloat16*>(&rv1);
            const __nv_bfloat16* r2 = reinterpret_cast<const __nv_bfloat16*>(&rv2);
            const __nv_bfloat16* r3 = reinterpret_cast<const __nv_bfloat16*>(&rv3);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                float v = p0 * __bfloat162float(r0[k]) + p1 * __bfloat162float(r1[k])
                        + p2 * __bfloat162float(r2[k]) + p3 * __bfloat162float(r3[k]);
                h_mix[c][k] = v;
                sum_sq = fmaf(v, v, sum_sq);
            }
            ++c;
        }
        float sum_w = warp_reduce_sum(sum_sq);
        __shared__ float s_wsum[8];
        if (lane == 0) s_wsum[wid] = sum_w;
        asm volatile("bar.sync 1, 256;");
        if (tid == 0) {
            float total_sq = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) total_sq += s_wsum[w];
            s_norm_inv = rsqrtf(total_sq / static_cast<float>(H) + norm_eps);
        }
        asm volatile("bar.sync 1, 256;");
        const float norm_inv = s_norm_inv;

        c = 0;
        for (int64_t grp = hw_id; grp < num_groups; grp += 16) {
            const int64_t v_idx = grp * 16 + hw_lane;
            uint4 wu = w_ptr[v_idx];
            const __nv_bfloat16* wp = reinterpret_cast<const __nv_bfloat16*>(&wu);
            uint4 bu;
            __nv_bfloat16* bp = reinterpret_cast<__nv_bfloat16*>(&bu);
            float yf[8];
            float local_amax = 0.0f;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                __nv_bfloat16 normed = __float2bfloat16(h_mix[c][k] * norm_inv);
                __nv_bfloat16 y_bf = __hmul(normed, wp[k]);
                bp[k] = y_bf;
                float f = __bfloat162float(y_bf);
                yf[k] = f;
                local_amax = fmaxf(local_amax, fabsf(f));
            }
            y_bf16_ptr[v_idx] = bu;

            if (y_fp8_row != nullptr) {
                #pragma unroll
                for (int offset = 8; offset > 0; offset >>= 1) {
                    local_amax = fmaxf(local_amax, __shfl_xor_sync(0xffffffffu, local_amax, offset, 16));
                }
                float scale = compute_fp8_e4m3_scale(local_amax);
                if (hw_lane == 0) y_sc_row[grp] = scale;
                float inv_scale = 1.0f / scale;
                uint2 fp8_pack;
                __nv_fp8_e4m3* fp = reinterpret_cast<__nv_fp8_e4m3*>(&fp8_pack);
                #pragma unroll
                for (int k = 0; k < 8; ++k) fp[k] = float_to_fp8_e4m3_clamped(yf[k] * inv_scale);
                reinterpret_cast<uint2*>(y_fp8_row)[v_idx] = fp8_pack;
            }
            ++c;
        }
    }
}

}  // namespace

void mhc4_post_cuda(
    const torch::Tensor& residual,
    const torch::Tensor& branch_out,
    const torch::Tensor& post_mix,
    const torch::Tensor& comb_mix,
    torch::Tensor& out_residual
) {
    LIGHTOPS_CHECK_INPUT(residual);
    LIGHTOPS_CHECK_INPUT(branch_out);
    LIGHTOPS_CHECK_INPUT(post_mix);
    LIGHTOPS_CHECK_INPUT(comb_mix);
    LIGHTOPS_CHECK_INPUT(out_residual);

    const int64_t M = residual.size(0);
    const int64_t H = residual.size(2);
    TORCH_CHECK(residual.size(1) == 4 && H % 8 == 0, "residual must be [M, 4, H] with H % 8 == 0");
    if (M == 0) return;

    const int64_t H_vec = H / 8;
    constexpr int BLOCK = 128;
    dim3 grid(static_cast<unsigned int>((H_vec + BLOCK - 1) / BLOCK), static_cast<unsigned int>(M));
    dim3 block(BLOCK);

    mhc4_post_kernel<<<grid, block, 0, get_current_cuda_stream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(residual.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(branch_out.data_ptr<at::BFloat16>()),
        post_mix.data_ptr<float>(),
        comb_mix.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(out_residual.data_ptr<at::BFloat16>()),
        H_vec
    );
    LIGHTOPS_CUDA_CHECK(cudaGetLastError());
}

void mhc4_norm_fp8_quant_cuda(
    const torch::Tensor& residual,
    const torch::Tensor& hc_fn,
    const torch::Tensor& hc_scale,
    const torch::Tensor& hc_base,
    const torch::Tensor& norm_weight,
    torch::Tensor& scratch,
    torch::Tensor& y_bf16,
    torch::Tensor& post_mix,
    torch::Tensor& comb_mix,
    c10::optional<torch::Tensor> y_fp8,
    c10::optional<torch::Tensor> y_scale,
    double rms_eps,
    double hc_pre_eps,
    double hc_sinkhorn_eps,
    double post_mult,
    int64_t sinkhorn_iters,
    double norm_eps
) {
    LIGHTOPS_CHECK_INPUT(residual);
    LIGHTOPS_CHECK_INPUT(hc_fn);
    LIGHTOPS_CHECK_INPUT(hc_scale);
    LIGHTOPS_CHECK_INPUT(hc_base);
    LIGHTOPS_CHECK_INPUT(norm_weight);
    LIGHTOPS_CHECK_INPUT(scratch);
    LIGHTOPS_CHECK_INPUT(y_bf16);
    LIGHTOPS_CHECK_INPUT(post_mix);
    LIGHTOPS_CHECK_INPUT(comb_mix);

    const int64_t M = residual.size(0);
    const int64_t H = residual.size(2);
    TORCH_CHECK(residual.size(1) == 4 && H % 128 == 0, "residual must be [M, 4, H] with H % 128 == 0");
    if (M == 0) return;

    auto stream = get_current_cuda_stream();

    __nv_fp8_e4m3* fp8_ptr = nullptr;
    float* scale_ptr = nullptr;
    if (y_fp8.has_value() && y_scale.has_value()) {
        LIGHTOPS_CHECK_INPUT(*y_fp8);
        LIGHTOPS_CHECK_INPUT(*y_scale);
        fp8_ptr = reinterpret_cast<__nv_fp8_e4m3*>(y_fp8->data_ptr<at::Float8_e4m3fn>());
        scale_ptr = y_scale->data_ptr<float>();
    }

    // Single-kernel fused mHC4 + Sinkhorn + RMSNorm + FP8 quant path for decode (M <= 8, H <= 4096)
    if (M <= 8 && H <= 4096) {
        dim3 grid_f(MHC_FUSED_SPLIT_K, MHC_ROW_GROUPS, static_cast<unsigned int>(M));
        mhc4_fused_norm_quant_kernel<<<grid_f, 288, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(residual.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(hc_fn.data_ptr<at::BFloat16>()),
            hc_scale.data_ptr<float>(),
            hc_base.data_ptr<float>(),
            reinterpret_cast<const __nv_bfloat16*>(norm_weight.data_ptr<at::BFloat16>()),
            scratch.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(y_bf16.data_ptr<at::BFloat16>()),
            post_mix.data_ptr<float>(),
            comb_mix.data_ptr<float>(),
            fp8_ptr,
            scale_ptr,
            M,
            H,
            static_cast<float>(rms_eps),
            static_cast<float>(hc_pre_eps),
            static_cast<float>(hc_sinkhorn_eps),
            static_cast<float>(post_mult),
            static_cast<int>(sinkhorn_iters),
            static_cast<float>(norm_eps)
        );
        LIGHTOPS_CUDA_CHECK(cudaGetLastError());
        return;
    }

    const int64_t K_vec = (4 * H) / 8;

    dim3 grid1(MHC_SPLIT_K, MHC_ROW_GROUPS, static_cast<unsigned int>(M));
    dim3 block1(64);
    mhc4_gemm_sqrsum_splitk_kernel<<<grid1, block1, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(residual.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(hc_fn.data_ptr<at::BFloat16>()),
        scratch.data_ptr<float>(),
        M,
        K_vec
    );
    LIGHTOPS_CUDA_CHECK(cudaGetLastError());

    dim3 grid2(static_cast<unsigned int>(M));
    dim3 block2(544);  // 16 warps (512) for norm+fp8 + 1 warp (32) for concurrent Sinkhorn-20
    mhc4_sinkhorn_norm_quant_kernel<<<grid2, block2, 0, stream>>>(
        scratch.data_ptr<float>(),
        hc_scale.data_ptr<float>(),
        hc_base.data_ptr<float>(),
        reinterpret_cast<const __nv_bfloat16*>(residual.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(norm_weight.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(y_bf16.data_ptr<at::BFloat16>()),
        post_mix.data_ptr<float>(),
        comb_mix.data_ptr<float>(),
        fp8_ptr,
        scale_ptr,
        M,
        H,
        static_cast<float>(rms_eps),
        static_cast<float>(hc_pre_eps),
        static_cast<float>(hc_sinkhorn_eps),
        static_cast<float>(post_mult),
        static_cast<int>(sinkhorn_iters),
        static_cast<float>(norm_eps)
    );
    LIGHTOPS_CUDA_CHECK(cudaGetLastError());
}

void mhc4_post_pre_norm_fp8_quant_cuda(
    const torch::Tensor& residual,
    const torch::Tensor& branch_out,
    const torch::Tensor& prev_post_mix,
    const torch::Tensor& prev_comb_mix,
    const torch::Tensor& hc_fn,
    const torch::Tensor& hc_scale,
    const torch::Tensor& hc_base,
    const torch::Tensor& norm_weight,
    torch::Tensor& scratch,
    torch::Tensor& out_residual,
    torch::Tensor& y_bf16,
    torch::Tensor& post_mix,
    torch::Tensor& comb_mix,
    c10::optional<torch::Tensor> y_fp8,
    c10::optional<torch::Tensor> y_scale,
    double rms_eps,
    double hc_pre_eps,
    double hc_sinkhorn_eps,
    double post_mult,
    int64_t sinkhorn_iters,
    double norm_eps
) {
    const int64_t M = residual.size(0);
    const int64_t H = residual.size(2);
    if (M == 0) return;

    if (M <= 8 && H <= 4096 && (H % 128 == 0)) {
        LIGHTOPS_CHECK_INPUT(residual);
        LIGHTOPS_CHECK_INPUT(branch_out);
        LIGHTOPS_CHECK_INPUT(prev_post_mix);
        LIGHTOPS_CHECK_INPUT(prev_comb_mix);
        LIGHTOPS_CHECK_INPUT(hc_fn);
        LIGHTOPS_CHECK_INPUT(hc_scale);
        LIGHTOPS_CHECK_INPUT(hc_base);
        LIGHTOPS_CHECK_INPUT(norm_weight);
        LIGHTOPS_CHECK_INPUT(scratch);
        LIGHTOPS_CHECK_INPUT(out_residual);
        LIGHTOPS_CHECK_INPUT(y_bf16);
        LIGHTOPS_CHECK_INPUT(post_mix);
        LIGHTOPS_CHECK_INPUT(comb_mix);

        __nv_fp8_e4m3* fp8_ptr = nullptr;
        float* scale_ptr = nullptr;
        if (y_fp8.has_value() && y_scale.has_value()) {
            LIGHTOPS_CHECK_INPUT(*y_fp8);
            LIGHTOPS_CHECK_INPUT(*y_scale);
            fp8_ptr = reinterpret_cast<__nv_fp8_e4m3*>(y_fp8->data_ptr<at::Float8_e4m3fn>());
            scale_ptr = y_scale->data_ptr<float>();
        }

        dim3 grid_f(MHC_FUSED_SPLIT_K, MHC_ROW_GROUPS, static_cast<unsigned int>(M));
        mhc4_post_pre_norm_quant_kernel<<<grid_f, 288, 0, get_current_cuda_stream()>>>(
            reinterpret_cast<const __nv_bfloat16*>(residual.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(branch_out.data_ptr<at::BFloat16>()),
            prev_post_mix.data_ptr<float>(),
            prev_comb_mix.data_ptr<float>(),
            reinterpret_cast<const __nv_bfloat16*>(hc_fn.data_ptr<at::BFloat16>()),
            hc_scale.data_ptr<float>(),
            hc_base.data_ptr<float>(),
            reinterpret_cast<const __nv_bfloat16*>(norm_weight.data_ptr<at::BFloat16>()),
            scratch.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(out_residual.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(y_bf16.data_ptr<at::BFloat16>()),
            post_mix.data_ptr<float>(),
            comb_mix.data_ptr<float>(),
            fp8_ptr,
            scale_ptr,
            M,
            H,
            static_cast<float>(rms_eps),
            static_cast<float>(hc_pre_eps),
            static_cast<float>(hc_sinkhorn_eps),
            static_cast<float>(post_mult),
            static_cast<int>(sinkhorn_iters),
            static_cast<float>(norm_eps)
        );
        LIGHTOPS_CUDA_CHECK(cudaGetLastError());
        return;
    }

    // General fallback (prefill / large M): sequential post + pre
    mhc4_post_cuda(residual, branch_out, prev_post_mix, prev_comb_mix, out_residual);
    mhc4_norm_fp8_quant_cuda(
        out_residual, hc_fn, hc_scale, hc_base, norm_weight, scratch,
        y_bf16, post_mix, comb_mix, y_fp8, y_scale,
        rms_eps, hc_pre_eps, hc_sinkhorn_eps, post_mult, sinkhorn_iters, norm_eps
    );
}

}  // namespace lightops
