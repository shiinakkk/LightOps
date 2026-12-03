#include "lightops/common.h"
#include "lightops/topk.cuh"
#include "lightops/warp_reduce.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace lightops {

namespace {

constexpr int DSA_IDX_HEADS = 32;
constexpr int DSA_IDX_DIM = 128;
constexpr int DSA_MLA_DIM = 512;
constexpr int DSA_MLA_SPLITS = 16;

// ============================================================================
// 1. DSA Indexer MQA ReLU-Weighted Logits Kernel (Paged KV)
//    score[b, t] = sum_{h=0..31} w[b, h] * max(0.0, q[b, h, :] . k_cache[page, off, :])
//    - q_idx:       [B, 32, 128]               bfloat16
//    - k_cache:     [num_pages, page_size, 128] bfloat16
//    - weights:     [B, 32]                    float32
//    - block_table: [B, max_pages]             int32
//    - seq_lens:    [B]                        int32
//    - scores:      [B, max_seq_len]           float32 (-inf for t >= seq_lens[b])
//
//    Block: 256 threads (8 warps).
//    - Caches all 32 Q heads [32, 128] BF16 (8 KB) in SMEM once per CTA.
//    - Each warp computes 8 KV token positions (64 KV tokens per CTA).
//      Within a warp, 32 lanes each load 4 contiguous BF16s (uint2) of K[t],
//      then loop h = 0..31 doing warp_reduce_sum + ReLU + weighted sum!
// ============================================================================
__global__ void dsa_indexer_mqa_logits_kernel(
    const __nv_bfloat16* __restrict__ q_idx,
    const __nv_bfloat16* __restrict__ k_cache,
    const float* __restrict__ weights,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ seq_lens,
    float* __restrict__ scores,
    int64_t B,
    int64_t max_seq_len,
    int64_t max_pages,
    int64_t page_size
) {
    constexpr int TOKENS_PER_WARP = 8;
    constexpr int TOKENS_PER_BLK = 8 * TOKENS_PER_WARP;  // 64

    const int b = blockIdx.y;
    const int64_t t_base = static_cast<int64_t>(blockIdx.x) * TOKENS_PER_BLK;
    const int tid = threadIdx.x;  // 0..255
    const int wid = tid >> 5;     // 0..7
    const int lane = tid & 31;    // 0..31 (4 contiguous K elems per lane: 32 * 4 = 128)

    const int32_t seq_len = seq_lens[b];

    // Load Q[b, 0..31, 0..127] (8 KB) and weights[b, 0..31] into SMEM
    __shared__ __nv_bfloat16 s_q[DSA_IDX_HEADS][DSA_IDX_DIM];
    __shared__ float s_w[DSA_IDX_HEADS];

    const uint4* q_src = reinterpret_cast<const uint4*>(q_idx + static_cast<int64_t>(b) * (DSA_IDX_HEADS * DSA_IDX_DIM));
    uint4* q_dst = reinterpret_cast<uint4*>(&s_q[0][0]);
    // 32 * 128 BF16 = 512 uint4s -> 2 uint4s per thread (256 threads)
    q_dst[tid] = q_src[tid];
    q_dst[tid + 256] = q_src[tid + 256];
    if (tid < DSA_IDX_HEADS) {
        s_w[tid] = weights[b * DSA_IDX_HEADS + tid];
    }
    __syncthreads();

    const int32_t* bt = block_table + static_cast<int64_t>(b) * max_pages;
    float* out_row = scores + static_cast<int64_t>(b) * max_seq_len;

    const int64_t warp_t0 = t_base + wid * TOKENS_PER_WARP;
    #pragma unroll
    for (int i = 0; i < TOKENS_PER_WARP; ++i) {
        const int64_t t = warp_t0 + i;
        if (t >= max_seq_len) break;
        if (t >= seq_len) {
            if (lane == 0) out_row[t] = -1e38f;
            continue;
        }

        const int64_t page = bt[t / page_size];
        const int64_t off = t % page_size;
        const int64_t slot = page * page_size + off;
        const uint2 kv = reinterpret_cast<const uint2*>(k_cache + slot * DSA_IDX_DIM)[lane];
        const __nv_bfloat16* kb = reinterpret_cast<const __nv_bfloat16*>(&kv);
        float kf0 = __bfloat162float(kb[0]);
        float kf1 = __bfloat162float(kb[1]);
        float kf2 = __bfloat162float(kb[2]);
        float kf3 = __bfloat162float(kb[3]);

        float total_score = 0.0f;
        #pragma unroll 8
        for (int h = 0; h < DSA_IDX_HEADS; ++h) {
            uint2 qv = reinterpret_cast<const uint2*>(s_q[h])[lane];
            const __nv_bfloat16* qb = reinterpret_cast<const __nv_bfloat16*>(&qv);
            float dot = kf0 * __bfloat162float(qb[0]) +
                        kf1 * __bfloat162float(qb[1]) +
                        kf2 * __bfloat162float(qb[2]) +
                        kf3 * __bfloat162float(qb[3]);
            dot = warp_reduce_sum(dot);
            if (dot > 0.0f) {
                total_score = fmaf(s_w[h], dot, total_score);
            }
        }
        if (lane == 0) {
            out_row[t] = total_score;
        }
    }
}

// Fused Native CUDA Radix-Select Top-K + Physical Slot Mapping (replaces torch.topk!)
// Uses shared `block_radix_select_threshold_512` from lightops/topk.cuh.
// 1 block of 512 threads per sequence row; 0 global scratch, 100% CUDA Graph safe!
__global__ void dsa_radix_topk_to_slots_kernel(
    const float* __restrict__ scores,         // [B, max_seq_len]
    const int32_t* __restrict__ block_table,  // [B, max_pages]
    const int32_t* __restrict__ seq_lens,     // [B]
    int32_t* __restrict__ physical_slots,     // [B, topk]
    int64_t max_seq_len,
    int64_t topk,
    int64_t max_pages,
    int64_t page_size
) {
    const int b = blockIdx.x;
    const int tid = threadIdx.x;  // 0..511
    const int32_t seq_len = seq_lens[b];
    const int32_t* bt = block_table + static_cast<int64_t>(b) * max_pages;
    int32_t* out_row = physical_slots + static_cast<int64_t>(b) * topk;

    // Fast path: when seq_len <= topk, every token is selected directly (zero radix passes!)
    if (seq_len <= topk) {
        for (int64_t j = tid; j < topk; j += 512) {
            if (j < seq_len) {
                int32_t page = bt[j / page_size];
                out_row[j] = page * static_cast<int32_t>(page_size) + static_cast<int32_t>(j % page_size);
            } else {
                out_row[j] = -1;
            }
        }
        return;
    }

    __shared__ uint32_t s_hist[2048];
    __shared__ int s_out_cnt;
    __shared__ int s_tie_cnt;

    const float* score_row = scores + static_cast<int64_t>(b) * max_seq_len;
    uint32_t threshold_key = 0u;
    int tie_budget = 0;
    block_radix_select_threshold_512(score_row, seq_len, static_cast<int>(topk), s_hist, threshold_key, tie_budget);

    if (tid == 0) {
        s_out_cnt = 0;
        s_tie_cnt = 0;
    }
    __syncthreads();

    // Emit physical KV slots for all elements > threshold_key, plus up to tie_budget equal elements
    for (int t = tid; t < seq_len; t += 512) {
        uint32_t key = fp32_to_ordered_u32(score_row[t]);
        bool take = false;
        if (key > threshold_key) {
            take = true;
        } else if (key == threshold_key) {
            if (atomicAdd(&s_tie_cnt, 1) < tie_budget) {
                take = true;
            }
        }
        if (take) {
            int pos = atomicAdd(&s_out_cnt, 1);
            if (pos < topk) {
                int32_t page = bt[t / page_size];
                out_row[pos] = page * static_cast<int32_t>(page_size) + static_cast<int32_t>(t % page_size);
            }
        }
    }
}

// ============================================================================
// 2. DSA Sparse MLA Decode — Stage 1: Split-K Online Softmax FlashDecoding
//    (GLM-5.3-Flash: mla_nope=True, kv_lora_rank=512, H=16 at TP=4, topk<=2048)
//    - q_absorbed:   [B, H, 512]          bfloat16
//    - kv_cache:     [num_slots, 512]     bfloat16 (flattened paged latent c_kv)
//    - topk_indices: [B, topk]            int32    (physical slot, -1 = masked)
//    - o_partial:    [B, H, SPLITS, 512]  float32  (from pre-allocated Workspace)
//    - lse_partial:  [B, H, SPLITS]       float32  (from pre-allocated Workspace)
//
//    Grid:  (SPLITS=16, H, B) -> 256 CTAs at B=1, H=16 (saturates all 148 B300 SMs!)
//    Block: 128 threads -> each thread owns 4 contiguous elements of D=512 (uint2 = 8B coalesced!)
// ============================================================================
__global__ void dsa_sparse_mla_decode_splitk_kernel(
    const __nv_bfloat16* __restrict__ q_absorbed,
    const __nv_bfloat16* __restrict__ kv_cache,
    const int32_t* __restrict__ topk_indices,
    float* __restrict__ o_partial,
    float* __restrict__ lse_partial,
    int64_t B,
    int64_t H,
    int64_t topk,
    float sm_scale
) {
    const int split = blockIdx.x;  // 0..15
    const int h = blockIdx.y;      // 0..H-1
    const int b = blockIdx.z;      // 0..B-1
    const int tid = threadIdx.x;   // 0..127 (each owns 4 elems: tid*4 .. tid*4+3)

    const int64_t per_split = (topk + DSA_MLA_SPLITS - 1) / DSA_MLA_SPLITS;
    const int64_t start_j = split * per_split;
    const int64_t end_j = min(start_j + per_split, topk);

    const int64_t bh = static_cast<int64_t>(b) * H + h;
    const uint2 qv = reinterpret_cast<const uint2*>(q_absorbed + bh * DSA_MLA_DIM)[tid];
    const __nv_bfloat16* qb = reinterpret_cast<const __nv_bfloat16*>(&qv);
    const float q0 = __bfloat162float(qb[0]) * sm_scale;
    const float q1 = __bfloat162float(qb[1]) * sm_scale;
    const float q2 = __bfloat162float(qb[2]) * sm_scale;
    const float q3 = __bfloat162float(qb[3]) * sm_scale;

    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float m_max = -1e38f;
    float l_sum = 0.0f;

    const int32_t* idx_row = topk_indices + static_cast<int64_t>(b) * topk;
    __shared__ float s_dot;

    for (int64_t j = start_j; j < end_j; ++j) {
        const int32_t slot = idx_row[j];
        if (slot < 0) continue;

        const uint2 kv = reinterpret_cast<const uint2*>(kv_cache + static_cast<int64_t>(slot) * DSA_MLA_DIM)[tid];
        const __nv_bfloat16* kb = reinterpret_cast<const __nv_bfloat16*>(&kv);
        const float k0 = __bfloat162float(kb[0]);
        const float k1 = __bfloat162float(kb[1]);
        const float k2 = __bfloat162float(kb[2]);
        const float k3 = __bfloat162float(kb[3]);

        float local_dot = q0 * k0 + q1 * k1 + q2 * k2 + q3 * k3;
        float dot = block_reduce_sum(local_dot);
        if (tid == 0) s_dot = dot;
        __syncthreads();
        dot = s_dot;

        float m_new = fmaxf(m_max, dot);
        float alpha = (l_sum > 0.0f) ? __expf(m_max - m_new) : 0.0f;
        float p = __expf(dot - m_new);

        o0 = fmaf(p, k0, o0 * alpha);
        o1 = fmaf(p, k1, o1 * alpha);
        o2 = fmaf(p, k2, o2 * alpha);
        o3 = fmaf(p, k3, o3 * alpha);
        l_sum = l_sum * alpha + p;
        m_max = m_new;
    }

    const int64_t out_off = (bh * DSA_MLA_SPLITS + split) * DSA_MLA_DIM;
    if (l_sum > 0.0f) {
        float inv_l = 1.0f / l_sum;
        reinterpret_cast<float4*>(o_partial + out_off)[tid] = make_float4(
            o0 * inv_l, o1 * inv_l, o2 * inv_l, o3 * inv_l
        );
        if (tid == 0) {
            lse_partial[bh * DSA_MLA_SPLITS + split] = m_max + __logf(l_sum);
        }
    } else {
        reinterpret_cast<float4*>(o_partial + out_off)[tid] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (tid == 0) {
            lse_partial[bh * DSA_MLA_SPLITS + split] = -1e38f;
        }
    }
}

// ============================================================================
// 3. DSA Sparse MLA Decode — Stage 2: Exact LSE Split-K Reduction
// ============================================================================
__global__ void dsa_sparse_mla_reduce_kernel(
    const float* __restrict__ o_partial,    // [B, H, SPLITS, 512]
    const float* __restrict__ lse_partial,  // [B, H, SPLITS]
    __nv_bfloat16* __restrict__ out,        // [B, H, 512]
    int64_t H
) {
    const int h = blockIdx.x;
    const int b = blockIdx.y;
    const int tid = threadIdx.x;  // 0..127
    const int64_t bh = static_cast<int64_t>(b) * H + h;

    __shared__ float s_w[DSA_MLA_SPLITS];
    if (tid < DSA_MLA_SPLITS) {
        const float* lse_row = lse_partial + bh * DSA_MLA_SPLITS;
        float val = lse_row[tid];
        float max_lse = val;
        #pragma unroll
        for (int offset = 8; offset > 0; offset >>= 1) {
            max_lse = fmaxf(max_lse, __shfl_xor_sync(0x0000ffffu, max_lse, offset));
        }
        float w = (val > -1e30f) ? __expf(val - max_lse) : 0.0f;
        float sum_w = w;
        #pragma unroll
        for (int offset = 8; offset > 0; offset >>= 1) {
            sum_w += __shfl_xor_sync(0x0000ffffu, sum_w, offset);
        }
        s_w[tid] = (sum_w > 0.0f) ? (w / sum_w) : 0.0f;
    }
    __syncthreads();

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    #pragma unroll
    for (int s = 0; s < DSA_MLA_SPLITS; ++s) {
        float ws = s_w[s];
        if (ws == 0.0f) continue;
        const int64_t off = (bh * DSA_MLA_SPLITS + s) * DSA_MLA_DIM;
        float4 ov = reinterpret_cast<const float4*>(o_partial + off)[tid];
        a0 = fmaf(ws, ov.x, a0);
        a1 = fmaf(ws, ov.y, a1);
        a2 = fmaf(ws, ov.z, a2);
        a3 = fmaf(ws, ov.w, a3);
    }

    uint2 out_v;
    __nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(&out_v);
    ob[0] = __float2bfloat16_rn(a0);
    ob[1] = __float2bfloat16_rn(a1);
    ob[2] = __float2bfloat16_rn(a2);
    ob[3] = __float2bfloat16_rn(a3);
    reinterpret_cast<uint2*>(out + bh * DSA_MLA_DIM)[tid] = out_v;
}

}  // namespace

void dsa_indexer_mqa_logits_cuda(
    const torch::Tensor& q_idx,
    const torch::Tensor& k_cache,
    const torch::Tensor& weights,
    const torch::Tensor& block_table,
    const torch::Tensor& seq_lens,
    torch::Tensor& scores
) {
    LIGHTOPS_CHECK_INPUT(q_idx);
    LIGHTOPS_CHECK_INPUT(k_cache);
    LIGHTOPS_CHECK_INPUT(weights);
    LIGHTOPS_CHECK_INPUT(block_table);
    LIGHTOPS_CHECK_INPUT(seq_lens);
    LIGHTOPS_CHECK_INPUT(scores);

    const int64_t B = q_idx.size(0);
    const int64_t max_seq_len = scores.size(1);
    const int64_t max_pages = block_table.size(1);
    const int64_t page_size = k_cache.size(1);
    TORCH_CHECK(q_idx.size(1) == DSA_IDX_HEADS && q_idx.size(2) == DSA_IDX_DIM,
                "q_idx must be [B, 32, 128]");
    if (B == 0 || max_seq_len == 0) return;

    dim3 grid(static_cast<unsigned int>((max_seq_len + 63) / 64), static_cast<unsigned int>(B));
    dim3 block(256);
    dsa_indexer_mqa_logits_kernel<<<grid, block, 0, get_current_cuda_stream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(q_idx.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(k_cache.data_ptr<at::BFloat16>()),
        weights.data_ptr<float>(),
        block_table.data_ptr<int32_t>(),
        seq_lens.data_ptr<int32_t>(),
        scores.data_ptr<float>(),
        B, max_seq_len, max_pages, page_size
    );
    LIGHTOPS_CUDA_CHECK(cudaGetLastError());
}

void dsa_radix_topk_to_slots_cuda(
    const torch::Tensor& scores,
    const torch::Tensor& block_table,
    const torch::Tensor& seq_lens,
    torch::Tensor& physical_slots,
    int64_t page_size
) {
    LIGHTOPS_CHECK_INPUT(scores);
    LIGHTOPS_CHECK_INPUT(block_table);
    LIGHTOPS_CHECK_INPUT(seq_lens);
    LIGHTOPS_CHECK_INPUT(physical_slots);

    const int64_t B = scores.size(0);
    const int64_t max_seq_len = scores.size(1);
    const int64_t topk = physical_slots.size(1);
    const int64_t max_pages = block_table.size(1);
    if (B == 0 || topk == 0) return;

    dim3 grid(static_cast<unsigned int>(B));
    dim3 block(512);
    dsa_radix_topk_to_slots_kernel<<<grid, block, 0, get_current_cuda_stream()>>>(
        scores.data_ptr<float>(),
        block_table.data_ptr<int32_t>(),
        seq_lens.data_ptr<int32_t>(),
        physical_slots.data_ptr<int32_t>(),
        max_seq_len, topk, max_pages, page_size
    );
    LIGHTOPS_CUDA_CHECK(cudaGetLastError());
}

void dsa_sparse_mla_decode_cuda(
    const torch::Tensor& q_absorbed,
    const torch::Tensor& kv_cache,
    const torch::Tensor& topk_indices,
    torch::Tensor& o_partial,
    torch::Tensor& lse_partial,
    torch::Tensor& out,
    double sm_scale
) {
    LIGHTOPS_CHECK_INPUT(q_absorbed);
    LIGHTOPS_CHECK_INPUT(kv_cache);
    LIGHTOPS_CHECK_INPUT(topk_indices);
    LIGHTOPS_CHECK_INPUT(o_partial);
    LIGHTOPS_CHECK_INPUT(lse_partial);
    LIGHTOPS_CHECK_INPUT(out);

    const int64_t B = q_absorbed.size(0);
    const int64_t H = q_absorbed.size(1);
    const int64_t topk = topk_indices.size(1);
    TORCH_CHECK(q_absorbed.size(2) == DSA_MLA_DIM && kv_cache.size(-1) == DSA_MLA_DIM,
                "dsa_sparse_mla_decode requires kv_lora_rank == 512");
    if (B == 0) return;

    auto stream = get_current_cuda_stream();
    dim3 grid1(DSA_MLA_SPLITS, static_cast<unsigned int>(H), static_cast<unsigned int>(B));
    dim3 block(128);
    dsa_sparse_mla_decode_splitk_kernel<<<grid1, block, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(q_absorbed.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(kv_cache.data_ptr<at::BFloat16>()),
        topk_indices.data_ptr<int32_t>(),
        o_partial.data_ptr<float>(),
        lse_partial.data_ptr<float>(),
        B, H, topk, static_cast<float>(sm_scale)
    );
    LIGHTOPS_CUDA_CHECK(cudaGetLastError());

    dim3 grid2(static_cast<unsigned int>(H), static_cast<unsigned int>(B));
    dsa_sparse_mla_reduce_kernel<<<grid2, block, 0, stream>>>(
        o_partial.data_ptr<float>(),
        lse_partial.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
        H
    );
    LIGHTOPS_CUDA_CHECK(cudaGetLastError());
}

}  // namespace lightops
