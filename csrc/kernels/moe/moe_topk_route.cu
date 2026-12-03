#include "lightops/activations.cuh"
#include "lightops/common.h"
#include "lightops/topk.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace lightops {

namespace {

// ============================================================================
// Native CUDA MoE Top-K Router (GLM-5.3-Flash: E=288 routed experts, topk=8,
// sigmoid scoring + e_score_correction_bias + routed_scaling_factor=2.5)
//   - router_logits: [M, E] bf16 or fp32
//   - bias:          optional [E] fp32 (e_score_correction_bias, noaux_tc)
//   - topk_weights:  [M, topk] fp32
//   - topk_ids:      [M, topk] int32
//
// 1 block of 128 threads (4 warps) per token:
//   - Loads all E logits + bias into SMEM (288 * 4B = 1.15 KB), computes sigmoid scores
//   - Runs `topk` (8) iterations of block argmax over choice_score = sigmoid + bias
//   - Normalizes raw sigmoid weights and multiplies by `routed_scaling_factor`
// ============================================================================
template <typename LogitT, int MAX_EXPERTS>
__global__ void moe_topk_route_kernel(
    const LogitT* __restrict__ router_logits,  // [M, E]
    const float* __restrict__ bias,            // optional [E]
    float* __restrict__ topk_weights,          // [M, topk]
    int32_t* __restrict__ topk_ids,            // [M, topk]
    int64_t M,
    int E,
    int topk,
    float routed_scaling_factor,
    bool renormalize
) {
    const int64_t m = blockIdx.x;
    const int tid = threadIdx.x;  // 0..127
    const int wid = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_prob[MAX_EXPERTS];
    __shared__ float s_choice[MAX_EXPERTS];
    __shared__ float s_warp_v[4];
    __shared__ int s_warp_i[4];
    __shared__ float s_sel_w[32];
    __shared__ int32_t s_sel_i[32];

    const LogitT* row = router_logits + m * E;
    for (int e = tid; e < E; e += 128) {
        float l;
        if constexpr (std::is_same_v<LogitT, float>) {
            l = row[e];
        } else {
            l = __bfloat162float(row[e]);
        }
        float p = sigmoid_f32(l);
        s_prob[e] = p;
        s_choice[e] = (bias != nullptr) ? (p + bias[e]) : p;
    }
    __syncthreads();

    for (int k = 0; k < topk; ++k) {
        float best_v = -1e38f;
        int best_i = E;
        for (int e = tid; e < E; e += 128) {
            float v = s_choice[e];
            if (v > best_v || (v == best_v && e < best_i)) {
                best_v = v;
                best_i = e;
            }
        }
        warp_argmax_f32(best_v, best_i);
        if (lane == 0) {
            s_warp_v[wid] = best_v;
            s_warp_i[wid] = best_i;
        }
        __syncthreads();

        if (tid == 0) {
            float g_v = s_warp_v[0];
            int g_i = s_warp_i[0];
            #pragma unroll
            for (int w = 1; w < 4; ++w) {
                if (s_warp_v[w] > g_v || (s_warp_v[w] == g_v && s_warp_i[w] < g_i)) {
                    g_v = s_warp_v[w];
                    g_i = s_warp_i[w];
                }
            }
            s_sel_i[k] = g_i;
            s_sel_w[k] = s_prob[g_i];
            s_choice[g_i] = -1e38f;  // mask out selected expert
        }
        __syncthreads();
    }

    if (tid < topk) {
        float w = s_sel_w[tid];
        if (renormalize) {
            float denom = 0.0f;
            for (int k = 0; k < topk; ++k) denom += s_sel_w[k];
            w = (denom > 0.0f) ? (w / (denom + 1e-20f)) : (1.0f / static_cast<float>(topk));
        }
        topk_weights[m * topk + tid] = w * routed_scaling_factor;
        topk_ids[m * topk + tid] = s_sel_i[tid];
    }
}

}  // namespace

void moe_topk_route_cuda(
    const torch::Tensor& router_logits,
    c10::optional<torch::Tensor> bias,
    torch::Tensor& topk_weights,
    torch::Tensor& topk_ids,
    int64_t topk,
    double routed_scaling_factor,
    bool renormalize
) {
    LIGHTOPS_CHECK_INPUT(router_logits);
    LIGHTOPS_CHECK_INPUT(topk_weights);
    LIGHTOPS_CHECK_INPUT(topk_ids);

    const int64_t M = router_logits.size(0);
    const int E = static_cast<int>(router_logits.size(1));
    TORCH_CHECK(E <= 512 && topk <= 32, "moe_topk_route_cuda supports E <= 512, topk <= 32");
    if (M == 0) return;

    const float* bias_ptr = nullptr;
    if (bias.has_value()) {
        LIGHTOPS_CHECK_INPUT(*bias);
        bias_ptr = bias->data_ptr<float>();
    }

    dim3 grid(static_cast<unsigned int>(M));
    dim3 block(128);
    auto stream = get_current_cuda_stream();

    if (router_logits.scalar_type() == torch::kFloat32) {
        moe_topk_route_kernel<float, 512><<<grid, block, 0, stream>>>(
            router_logits.data_ptr<float>(),
            bias_ptr,
            topk_weights.data_ptr<float>(),
            topk_ids.data_ptr<int32_t>(),
            M, E, static_cast<int>(topk), static_cast<float>(routed_scaling_factor), renormalize
        );
    } else if (router_logits.scalar_type() == torch::kBFloat16) {
        moe_topk_route_kernel<__nv_bfloat16, 512><<<grid, block, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(router_logits.data_ptr<at::BFloat16>()),
            bias_ptr,
            topk_weights.data_ptr<float>(),
            topk_ids.data_ptr<int32_t>(),
            M, E, static_cast<int>(topk), static_cast<float>(routed_scaling_factor), renormalize
        );
    } else {
        TORCH_CHECK(false, "router_logits must be float32 or bfloat16");
    }
    LIGHTOPS_CUDA_CHECK(cudaGetLastError());
}

}  // namespace lightops
