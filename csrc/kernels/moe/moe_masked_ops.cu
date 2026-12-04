#include "lightops/common.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

namespace lightops {

namespace {

// Zero-memset-free MoE Masked Scatter (100% Compute Engine — ZERO cudaMemsetAsync / Copy-Engine stalls!):
// Fast path (total_pairs <= 256, covers decode bs<=32 with K=8):
//   Single CTA (256 threads) zeros masked_m[0..G-1], __syncthreads(), then assigns slots via atomicAdd.
// Large-batch fallback (total_pairs > 256):
//   Pure compute-engine zero kernel + multi-CTA slot assignment (still zero Copy-Engine engine switch!).
__global__ void moe_masked_zero_and_assign_1cta_kernel(
    const int32_t* __restrict__ topk_ids,  // [M, K]
    int32_t* __restrict__ masked_m,        // [G]
    int32_t* __restrict__ slot_pos,        // [M, K]
    int64_t total_pairs,
    int64_t G
) {
    const int tid = threadIdx.x;
    for (int64_t g = tid; g < G; g += blockDim.x) {
        masked_m[g] = 0;
    }
    __syncthreads();
    if (tid < total_pairs) {
        const int32_t e = topk_ids[tid];
        if (e >= 0 && e < G) {
            slot_pos[tid] = atomicAdd(&masked_m[e], 1);
        } else {
            slot_pos[tid] = -1;
        }
    }
}

__global__ void moe_masked_zero_i32_kernel(int32_t* __restrict__ masked_m, int64_t G) {
    const int64_t g = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (g < G) masked_m[g] = 0;
}

__global__ void moe_masked_assign_slots_kernel(
    const int32_t* __restrict__ topk_ids,  // [M, K]
    int32_t* __restrict__ masked_m,        // [G]
    int32_t* __restrict__ slot_pos,        // [M, K]
    int64_t total_pairs,
    int64_t G
) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_pairs) return;
    const int32_t e = topk_ids[idx];
    if (e >= 0 && e < G) {
        slot_pos[idx] = atomicAdd(&masked_m[e], 1);
    } else {
        slot_pos[idx] = -1;
    }
}

__global__ void moe_masked_scatter_fp8_kernel(
    const __nv_fp8_e4m3* __restrict__ x_fp8,    // [M, H]
    const float* __restrict__ x_scale,          // [M, H/128]
    const int32_t* __restrict__ topk_ids,       // [M, K]
    const int32_t* __restrict__ slot_pos,       // [M, K]
    __nv_fp8_e4m3* __restrict__ out_fp8,        // [G, M_max, H]
    float* __restrict__ out_scale,              // [G, M_max, H/128]
    int64_t K_top,
    int64_t M_max,
    int64_t H,
    int64_t H_sc
) {
    const int64_t pair = blockIdx.x;
    const int64_t m = pair / K_top;
    const int32_t e = topk_ids[pair];
    const int32_t s = slot_pos[pair];
    if (e < 0 || s < 0 || s >= M_max) return;

    const int64_t dst_row = static_cast<int64_t>(e) * M_max + s;
    const uint4* src_v = reinterpret_cast<const uint4*>(x_fp8 + m * H);
    uint4* dst_v = reinterpret_cast<uint4*>(out_fp8 + dst_row * H);
    const int64_t n_vec = H >> 4;  // 16 FP8 bytes per uint4

    for (int64_t i = threadIdx.x; i < n_vec; i += blockDim.x) {
        dst_v[i] = src_v[i];
    }
    if (threadIdx.x < H_sc) {
        out_scale[dst_row * H_sc + threadIdx.x] = x_scale[m * H_sc + threadIdx.x];
    }
}

// Fused MoE Masked Weighted Combine (+ optional shared_out residual add):
// out[m, h] = shared_out[m, h] + sum_{k=0..K-1} w[m, k] * w2_out[topk_ids[m, k], slot_pos[m, k], h]
__global__ void moe_masked_combine_bf16_kernel(
    const __nv_bfloat16* __restrict__ w2_out,       // [G, M_max, H]
    const int32_t* __restrict__ topk_ids,           // [M, K]
    const float* __restrict__ topk_weights,         // [M, K]
    const int32_t* __restrict__ slot_pos,           // [M, K]
    const __nv_bfloat16* __restrict__ shared_out,   // optional [M, H]
    __nv_bfloat16* __restrict__ out,                // [M, H]
    int64_t K_top,
    int64_t M_max,
    int64_t H
) {
    const int64_t m = blockIdx.x;
    const int tid = threadIdx.x;
    const int64_t n_vec = H >> 3;  // 8 BF16s per uint4

    const int32_t* ids_m = topk_ids + m * K_top;
    const float* w_m = topk_weights + m * K_top;
    const int32_t* sp_m = slot_pos + m * K_top;

    for (int64_t vi = tid; vi < n_vec; vi += blockDim.x) {
        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        if (shared_out != nullptr) {
            uint4 sv = reinterpret_cast<const uint4*>(shared_out + m * H)[vi];
            const __nv_bfloat16* sb = reinterpret_cast<const __nv_bfloat16*>(&sv);
            #pragma unroll
            for (int j = 0; j < 8; ++j) acc[j] = __bfloat162float(sb[j]);
        }

        for (int64_t k = 0; k < K_top; ++k) {
            const int32_t e = ids_m[k];
            const int32_t s = sp_m[k];
            if (e < 0 || s < 0 || s >= M_max) continue;
            const float wk = w_m[k];
            const int64_t row = static_cast<int64_t>(e) * M_max + s;
            uint4 wv = reinterpret_cast<const uint4*>(w2_out + row * H)[vi];
            const __nv_bfloat16* wb = reinterpret_cast<const __nv_bfloat16*>(&wv);
            #pragma unroll
            for (int j = 0; j < 8; ++j) acc[j] = fmaf(__bfloat162float(wb[j]), wk, acc[j]);
        }

        uint4 ov;
        __nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(&ov);
        #pragma unroll
        for (int j = 0; j < 8; ++j) ob[j] = __float2bfloat16_rn(acc[j]);
        reinterpret_cast<uint4*>(out + m * H)[vi] = ov;
    }
}

}  // namespace

void moe_masked_scatter_fp8_cuda(
    const torch::Tensor& x_fp8,
    const torch::Tensor& x_scale,
    const torch::Tensor& topk_ids,
    torch::Tensor& out_fp8,
    torch::Tensor& out_scale,
    torch::Tensor& masked_m,
    torch::Tensor& slot_pos
) {
    LIGHTOPS_CHECK_INPUT(x_fp8);
    LIGHTOPS_CHECK_INPUT(x_scale);
    LIGHTOPS_CHECK_INPUT(topk_ids);
    LIGHTOPS_CHECK_INPUT(out_fp8);
    LIGHTOPS_CHECK_INPUT(out_scale);
    LIGHTOPS_CHECK_INPUT(masked_m);
    LIGHTOPS_CHECK_INPUT(slot_pos);

    const int64_t M = x_fp8.size(0);
    const int64_t H = x_fp8.size(1);
    const int64_t H_sc = x_scale.size(1);
    const int64_t K_top = topk_ids.size(1);
    const int64_t G = out_fp8.size(0);
    const int64_t M_max = out_fp8.size(1);
    const int64_t total_pairs = M * K_top;
    if (total_pairs == 0) return;

    auto stream = get_current_cuda_stream();
    if (total_pairs <= 256) {
        moe_masked_zero_and_assign_1cta_kernel<<<1, 256, 0, stream>>>(
            topk_ids.data_ptr<int32_t>(),
            masked_m.data_ptr<int32_t>(),
            slot_pos.data_ptr<int32_t>(),
            total_pairs,
            G
        );
    } else {
        const int z_grid = static_cast<int>((G + 255) / 256);
        moe_masked_zero_i32_kernel<<<z_grid, 256, 0, stream>>>(masked_m.data_ptr<int32_t>(), G);
        const int assign_blk = 128;
        const int assign_grid = static_cast<int>((total_pairs + assign_blk - 1) / assign_blk);
        moe_masked_assign_slots_kernel<<<assign_grid, assign_blk, 0, stream>>>(
            topk_ids.data_ptr<int32_t>(),
            masked_m.data_ptr<int32_t>(),
            slot_pos.data_ptr<int32_t>(),
            total_pairs,
            G
        );
    }

    moe_masked_scatter_fp8_kernel<<<static_cast<unsigned int>(total_pairs), 256, 0, stream>>>(
        reinterpret_cast<const __nv_fp8_e4m3*>(x_fp8.data_ptr<at::Float8_e4m3fn>()),
        x_scale.data_ptr<float>(),
        topk_ids.data_ptr<int32_t>(),
        slot_pos.data_ptr<int32_t>(),
        reinterpret_cast<__nv_fp8_e4m3*>(out_fp8.data_ptr<at::Float8_e4m3fn>()),
        out_scale.data_ptr<float>(),
        K_top, M_max, H, H_sc
    );
    LIGHTOPS_CUDA_CHECK(cudaGetLastError());
}

void moe_masked_combine_cuda(
    const torch::Tensor& w2_out,
    const torch::Tensor& topk_ids,
    const torch::Tensor& topk_weights,
    const torch::Tensor& slot_pos,
    c10::optional<torch::Tensor> shared_out,
    torch::Tensor& out
) {
    LIGHTOPS_CHECK_INPUT(w2_out);
    LIGHTOPS_CHECK_INPUT(topk_ids);
    LIGHTOPS_CHECK_INPUT(topk_weights);
    LIGHTOPS_CHECK_INPUT(slot_pos);
    LIGHTOPS_CHECK_INPUT(out);

    const int64_t M = topk_ids.size(0);
    const int64_t K_top = topk_ids.size(1);
    const int64_t M_max = w2_out.size(1);
    const int64_t H = w2_out.size(2);
    if (M == 0) return;

    const __nv_bfloat16* shared_ptr = nullptr;
    if (shared_out.has_value()) {
        LIGHTOPS_CHECK_INPUT(*shared_out);
        shared_ptr = reinterpret_cast<const __nv_bfloat16*>(shared_out->data_ptr<at::BFloat16>());
    }

    auto stream = get_current_cuda_stream();
    moe_masked_combine_bf16_kernel<<<static_cast<unsigned int>(M), 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(w2_out.data_ptr<at::BFloat16>()),
        topk_ids.data_ptr<int32_t>(),
        topk_weights.data_ptr<float>(),
        slot_pos.data_ptr<int32_t>(),
        shared_ptr,
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
        K_top, M_max, H
    );
    LIGHTOPS_CUDA_CHECK(cudaGetLastError());
}

}  // namespace lightops
