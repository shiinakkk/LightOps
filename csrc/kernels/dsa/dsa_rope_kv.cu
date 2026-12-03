#include "lightops/common.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

namespace lightops {

namespace {

template <typename CacheT>
__device__ __forceinline__ CacheT cast_from_bf16(__nv_bfloat16 v);

template <>
__device__ __forceinline__ __nv_bfloat16 cast_from_bf16<__nv_bfloat16>(__nv_bfloat16 v) {
    return v;
}
template <>
__device__ __forceinline__ __nv_fp8_e4m3 cast_from_bf16<__nv_fp8_e4m3>(__nv_bfloat16 v) {
    return __nv_fp8_e4m3(__bfloat162float(v));
}

template <bool INTERLEAVED, typename KCacheT, typename KvCacheT, typename PosT, typename SlotT>
__global__ void indexer_rope_write_paged_kv_kernel(
    const __nv_bfloat16* __restrict__ q_idx,    // [T, H_idx, D_idx]
    const __nv_bfloat16* __restrict__ k_idx,    // [T, D_idx]
    const float* __restrict__ cos_tab,          // [max_pos, rope_half]
    const float* __restrict__ sin_tab,          // [max_pos, rope_half]
    const PosT* __restrict__ positions,         // [T]
    KCacheT* __restrict__ k_idx_cache,          // [num_slots, D_idx]
    const SlotT* __restrict__ slot_mapping,     // [T]
    const __nv_bfloat16* __restrict__ kv_lat,   // optional [T, D_lat]
    KvCacheT* __restrict__ kv_cache,            // optional [num_slots, D_lat]
    __nv_bfloat16* __restrict__ out_q,          // [T, H_idx, D_idx]
    int64_t H_idx,
    int64_t D_idx,
    int64_t rope_half,
    int64_t D_lat
) {
    const int64_t t = blockIdx.x;
    const int tid = threadIdx.x;
    const int64_t pos_raw = static_cast<int64_t>(positions[t]);
    const int64_t pos = pos_raw < 0 ? 0 : pos_raw;
    const int64_t slot = static_cast<int64_t>(slot_mapping[t]);

    const float* c_ptr = cos_tab + pos * rope_half;
    const float* s_ptr = sin_tab + pos * rope_half;
    const int64_t rope_dim = rope_half * 2;

    // 1. Rotate all Q heads [H_idx, D_idx]
    const int64_t total_q_pairs = H_idx * rope_half;
    for (int64_t p = tid; p < total_q_pairs; p += blockDim.x) {
        const int64_t h = p / rope_half;
        const int64_t r = p % rope_half;
        const int64_t i0 = INTERLEAVED ? (r * 2) : r;
        const int64_t i1 = INTERLEAVED ? (r * 2 + 1) : (r + rope_half);
        const int64_t q_off = (t * H_idx + h) * D_idx;
        const float x0 = __bfloat162float(q_idx[q_off + i0]);
        const float x1 = __bfloat162float(q_idx[q_off + i1]);
        const float c = c_ptr[r];
        const float s = s_ptr[r];
        out_q[q_off + i0] = __float2bfloat16_rn(x0 * c - x1 * s);
        out_q[q_off + i1] = __float2bfloat16_rn(x1 * c + x0 * s);
    }
    if (rope_dim < D_idx) {
        const int64_t tail_len = D_idx - rope_dim;
        for (int64_t p = tid; p < H_idx * tail_len; p += blockDim.x) {
            const int64_t h = p / tail_len;
            const int64_t d = rope_dim + (p % tail_len);
            const int64_t q_off = (t * H_idx + h) * D_idx + d;
            out_q[q_off] = q_idx[q_off];
        }
    }

    if (slot < 0) return;

    // 2. Rotate K_idx & write k_idx_cache[slot]
    for (int64_t r = tid; r < rope_half; r += blockDim.x) {
        const int64_t i0 = INTERLEAVED ? (r * 2) : r;
        const int64_t i1 = INTERLEAVED ? (r * 2 + 1) : (r + rope_half);
        const float x0 = __bfloat162float(k_idx[t * D_idx + i0]);
        const float x1 = __bfloat162float(k_idx[t * D_idx + i1]);
        const float c = c_ptr[r];
        const float s = s_ptr[r];
        k_idx_cache[slot * D_idx + i0] = cast_from_bf16<KCacheT>(__float2bfloat16_rn(x0 * c - x1 * s));
        k_idx_cache[slot * D_idx + i1] = cast_from_bf16<KCacheT>(__float2bfloat16_rn(x1 * c + x0 * s));
    }
    for (int64_t d = rope_dim + tid; d < D_idx; d += blockDim.x) {
        k_idx_cache[slot * D_idx + d] = cast_from_bf16<KCacheT>(k_idx[t * D_idx + d]);
    }

    // 3. Optional latent KV cache write (D_lat = 512)
    if (kv_lat != nullptr && kv_cache != nullptr) {
        const __nv_bfloat16* src = kv_lat + t * D_lat;
        KvCacheT* dst = kv_cache + slot * D_lat;
        for (int64_t d = tid; d < D_lat; d += blockDim.x) {
            dst[d] = cast_from_bf16<KvCacheT>(src[d]);
        }
    }
}

}  // namespace

void indexer_rope_write_paged_kv_cuda(
    const torch::Tensor& q_idx,
    const torch::Tensor& k_idx,
    const torch::Tensor& cos_f32,
    const torch::Tensor& sin_f32,
    const torch::Tensor& positions,
    torch::Tensor& k_idx_cache,
    const torch::Tensor& slot_mapping,
    c10::optional<torch::Tensor> kv_latent,
    c10::optional<torch::Tensor> kv_cache,
    torch::Tensor& out_q,
    bool interleaved
) {
    LIGHTOPS_CHECK_INPUT(q_idx);
    LIGHTOPS_CHECK_INPUT(k_idx);
    LIGHTOPS_CHECK_INPUT(cos_f32);
    LIGHTOPS_CHECK_INPUT(sin_f32);
    LIGHTOPS_CHECK_INPUT(positions);
    LIGHTOPS_CHECK_INPUT(k_idx_cache);
    LIGHTOPS_CHECK_INPUT(slot_mapping);
    LIGHTOPS_CHECK_INPUT(out_q);

    const int64_t T = q_idx.size(0);
    const int64_t H_idx = q_idx.size(1);
    const int64_t D_idx = q_idx.size(2);
    const int64_t rope_half = cos_f32.size(-1);
    if (T == 0) return;

    const __nv_bfloat16* lat_ptr = nullptr;
    int64_t D_lat = 0;
    bool kv_fp8 = false;
    void* kv_ptr = nullptr;
    if (kv_latent.has_value() && kv_cache.has_value()) {
        LIGHTOPS_CHECK_INPUT(*kv_latent);
        LIGHTOPS_CHECK_INPUT(*kv_cache);
        lat_ptr = reinterpret_cast<const __nv_bfloat16*>(kv_latent->data_ptr<at::BFloat16>());
        D_lat = kv_latent->size(-1);
        kv_fp8 = (kv_cache->scalar_type() == torch::kFloat8_e4m3fn);
        kv_ptr = kv_cache->data_ptr();
    }

    TORCH_CHECK(k_idx_cache.scalar_type() == torch::kBFloat16,
                "k_idx_cache must be bfloat16");
    TORCH_CHECK(positions.scalar_type() == torch::kInt32 && slot_mapping.scalar_type() == torch::kInt32,
                "positions and slot_mapping must be int32");

    dim3 grid(static_cast<unsigned int>(T));
    dim3 block(256);
    auto stream = get_current_cuda_stream();

    auto* qp = reinterpret_cast<const __nv_bfloat16*>(q_idx.data_ptr<at::BFloat16>());
    auto* kp = reinterpret_cast<const __nv_bfloat16*>(k_idx.data_ptr<at::BFloat16>());
    const float* cp = cos_f32.data_ptr<float>();
    const float* sp = sin_f32.data_ptr<float>();
    const int32_t* pp = positions.data_ptr<int32_t>();
    auto* kcp = reinterpret_cast<__nv_bfloat16*>(k_idx_cache.data_ptr<at::BFloat16>());
    const int32_t* slp = slot_mapping.data_ptr<int32_t>();
    auto* oqp = reinterpret_cast<__nv_bfloat16*>(out_q.data_ptr<at::BFloat16>());

    if (interleaved) {
        if (kv_fp8) {
            indexer_rope_write_paged_kv_kernel<true, __nv_bfloat16, __nv_fp8_e4m3, int32_t, int32_t>
                <<<grid, block, 0, stream>>>(
                    qp, kp, cp, sp, pp, kcp, slp, lat_ptr,
                    reinterpret_cast<__nv_fp8_e4m3*>(kv_ptr), oqp,
                    H_idx, D_idx, rope_half, D_lat
                );
        } else {
            indexer_rope_write_paged_kv_kernel<true, __nv_bfloat16, __nv_bfloat16, int32_t, int32_t>
                <<<grid, block, 0, stream>>>(
                    qp, kp, cp, sp, pp, kcp, slp, lat_ptr,
                    reinterpret_cast<__nv_bfloat16*>(kv_ptr), oqp,
                    H_idx, D_idx, rope_half, D_lat
                );
        }
    } else {
        if (kv_fp8) {
            indexer_rope_write_paged_kv_kernel<false, __nv_bfloat16, __nv_fp8_e4m3, int32_t, int32_t>
                <<<grid, block, 0, stream>>>(
                    qp, kp, cp, sp, pp, kcp, slp, lat_ptr,
                    reinterpret_cast<__nv_fp8_e4m3*>(kv_ptr), oqp,
                    H_idx, D_idx, rope_half, D_lat
                );
        } else {
            indexer_rope_write_paged_kv_kernel<false, __nv_bfloat16, __nv_bfloat16, int32_t, int32_t>
                <<<grid, block, 0, stream>>>(
                    qp, kp, cp, sp, pp, kcp, slp, lat_ptr,
                    reinterpret_cast<__nv_bfloat16*>(kv_ptr), oqp,
                    H_idx, D_idx, rope_half, D_lat
                );
        }
    }
    LIGHTOPS_CUDA_CHECK(cudaGetLastError());
}

}  // namespace lightops
