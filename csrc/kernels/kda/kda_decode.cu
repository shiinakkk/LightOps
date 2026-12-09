#include "lightops/activations.cuh"
#include "lightops/common.h"
#include "lightops/warp_reduce.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace lightops {

namespace {

// ============================================================================
// 1. Native CUDA KDA Recurrent Decode Kernel (GLM-5.3-Flash: K = V = 128)
//    - Grid:  (V / ROWS_PER_BLK, H, B)  -> e.g., B=1, H=16, V_TILES=8 => 128 CTAs on B300!
//    - Block: 128 threads (4 warps), each warp processes 4 rows of V (16 rows/block)
//    - Inner K=128 is contiguous in state[slot, h, v, k]:
//      each warp lane owns 4 contiguous K elements (1 float4 = 16B coalesced R/W!)
//    - Supports FP32 or BF16 ssm_state, safe_gate (bounded sigmoid), QK L2-norm,
//      and cache_indices[b] < 0 safe no-op for CUDA Graph padding.
// ============================================================================
template <typename StateT, bool SAFE_GATE, bool USE_QK_L2NORM>
__global__ void kda_recurrent_decode_k128_kernel(
    const __nv_bfloat16* __restrict__ q,          // [B, H, 128]
    const __nv_bfloat16* __restrict__ k,          // [B, H, 128]
    const __nv_bfloat16* __restrict__ v,          // [B, H, 128]
    const __nv_bfloat16* __restrict__ a,          // [B, H, 128]
    const __nv_bfloat16* __restrict__ b_gate,     // [B, H]
    const float* __restrict__ A_log,              // [H]
    const float* __restrict__ dt_bias,            // [H * 128]
    StateT* __restrict__ ssm_state,               // [num_slots, H, 128, 128] (V-major, K contiguous)
    const int32_t* __restrict__ cache_indices,    // [B]
    __nv_bfloat16* __restrict__ out,              // [B, H, 128]
    int64_t B,
    int64_t H,
    float scale,
    float safe_gate_lower_bound,
    float beta_scale
) {
    constexpr int K_DIM = 128;
    constexpr int V_DIM = 128;
    constexpr int WARPS_PER_BLK = 4;
    constexpr int ROWS_PER_WARP = 4;
    constexpr int ROWS_PER_BLK = WARPS_PER_BLK * ROWS_PER_WARP;  // 16

    const int v_blk = blockIdx.x;
    const int h = blockIdx.y;
    const int b = blockIdx.z;

    const int32_t slot = cache_indices[b];
    if (slot < 0) return;

    const int tid = threadIdx.x;  // 0..127
    const int wid = tid >> 5;     // 0..3
    const int lane = tid & 31;    // 0..31 (each lane handles 4 contiguous K elems: lane*4 .. lane*4+3)
    const int k_base = lane * 4;

    const int64_t bh = static_cast<int64_t>(b) * H + h;
    const __nv_bfloat16* q_ptr = q + bh * K_DIM;
    const __nv_bfloat16* k_ptr = k + bh * K_DIM;
    const __nv_bfloat16* v_ptr = v + bh * V_DIM;
    const __nv_bfloat16* a_ptr = a + bh * K_DIM;
    const float* dt_ptr = dt_bias + static_cast<int64_t>(h) * K_DIM;

    // Load 4 contiguous K elements per lane into registers (duplicated across the 4 warps -> zero SMEM sync!)
    uint2 q_raw = reinterpret_cast<const uint2*>(q_ptr)[lane];
    uint2 k_raw = reinterpret_cast<const uint2*>(k_ptr)[lane];
    uint2 a_raw = reinterpret_cast<const uint2*>(a_ptr)[lane];
    float4 dt_v = reinterpret_cast<const float4*>(dt_ptr)[lane];

    const __nv_bfloat16* qb = reinterpret_cast<const __nv_bfloat16*>(&q_raw);
    const __nv_bfloat16* kb = reinterpret_cast<const __nv_bfloat16*>(&k_raw);
    const __nv_bfloat16* ab = reinterpret_cast<const __nv_bfloat16*>(&a_raw);

    float qf[4], kf[4], af[4], dtf[4];
    dtf[0] = dt_v.x; dtf[1] = dt_v.y; dtf[2] = dt_v.z; dtf[3] = dt_v.w;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        qf[i] = __bfloat162float(qb[i]);
        kf[i] = __bfloat162float(kb[i]);
        af[i] = __bfloat162float(ab[i]);
    }

    // QK L2-normalization (warp-level reduction over K=128)
    if constexpr (USE_QK_L2NORM) {
        float q_sq = qf[0]*qf[0] + qf[1]*qf[1] + qf[2]*qf[2] + qf[3]*qf[3];
        float k_sq = kf[0]*kf[0] + kf[1]*kf[1] + kf[2]*kf[2] + kf[3]*kf[3];
        float q_inv = rsqrtf(warp_reduce_sum(q_sq) + 1e-6f) * scale;
        float k_inv = rsqrtf(warp_reduce_sum(k_sq) + 1e-6f);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            qf[i] *= q_inv;
            kf[i] *= k_inv;
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 4; ++i) qf[i] *= scale;
    }

    // Compute per-K decay = exp(g) and scalar beta
    const float exp_A = __expf(A_log[h]);
    const float beta = beta_scale * sigmoid_f32(__bfloat162float(b_gate[bh]));

    float decay[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float g = kda_gate_f32<SAFE_GATE>(af[i] + dtf[i], exp_A, safe_gate_lower_bound);
        decay[i] = __expf(g);
    }

    // Base pointer to this (slot, head) state [V=128, K=128]
    const int64_t state_head_off = (static_cast<int64_t>(slot) * H + h) * (V_DIM * K_DIM);
    StateT* state_base = ssm_state + state_head_off;

    const int v_start = v_blk * ROWS_PER_BLK + wid * ROWS_PER_WARP;
    __nv_bfloat16* out_ptr = out + bh * V_DIM;

    #pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
        const int v_idx = v_start + r;
        StateT* row_ptr = state_base + v_idx * K_DIM;

        float hf[4];
        if constexpr (std::is_same_v<StateT, float>) {
            float4 hv = reinterpret_cast<const float4*>(row_ptr)[lane];
            hf[0] = hv.x * decay[0];
            hf[1] = hv.y * decay[1];
            hf[2] = hv.z * decay[2];
            hf[3] = hv.w * decay[3];
        } else {
            uint2 hv = reinterpret_cast<const uint2*>(row_ptr)[lane];
            const __nv_bfloat16* hb = reinterpret_cast<const __nv_bfloat16*>(&hv);
            #pragma unroll
            for (int i = 0; i < 4; ++i) hf[i] = __bfloat162float(hb[i]) * decay[i];
        }

        // Delta rule: v_pred = sum_k(h * k)
        float partial_kv = hf[0]*kf[0] + hf[1]*kf[1] + hf[2]*kf[2] + hf[3]*kf[3];
        float v_pred = warp_reduce_sum(partial_kv);
        float v_val = __bfloat162float(v_ptr[v_idx]);
        float v_delta = (v_val - v_pred) * beta;

        // State update + output dot product in a single register pass!
        float partial_o = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            hf[i] = fmaf(kf[i], v_delta, hf[i]);
            partial_o = fmaf(hf[i], qf[i], partial_o);
        }

        if constexpr (std::is_same_v<StateT, float>) {
            reinterpret_cast<float4*>(row_ptr)[lane] = make_float4(hf[0], hf[1], hf[2], hf[3]);
        } else {
            uint2 hv_out;
            __nv_bfloat16* hb_out = reinterpret_cast<__nv_bfloat16*>(&hv_out);
            #pragma unroll
            for (int i = 0; i < 4; ++i) hb_out[i] = __float2bfloat16_rn(hf[i]);
            reinterpret_cast<uint2*>(row_ptr)[lane] = hv_out;
        }

        float o_val = warp_reduce_sum(partial_o);
        if (lane == 0) {
            out_ptr[v_idx] = __float2bfloat16_rn(o_val);
        }
    }
}

// ============================================================================
// 2. Native CUDA Causal Conv1D Decode Update (width = 4, fused SiLU + state shift)
//    - x:          [B, D]          bfloat16
//    - conv_state: [num_slots, D, 3] or [num_slots, D, 4] bfloat16 (updated in-place)
//    - weight:     [D, 4]          bfloat16
//    - bias:       optional [D]    bfloat16
//    - out:        [B, D]          bfloat16
// ============================================================================
template <bool APPLY_SILU>
__global__ void causal_conv1d_update_k4_kernel(
    const __nv_bfloat16* __restrict__ x,          // [B, D]
    __nv_bfloat16* __restrict__ conv_state,       // [num_slots, D, state_w]
    const __nv_bfloat16* __restrict__ weight,     // [D, 4]
    const __nv_bfloat16* __restrict__ bias,       // optional [D]
    const int32_t* __restrict__ cache_indices,    // [B]
    __nv_bfloat16* __restrict__ out,              // [B, D]
    int64_t B,
    int64_t D,
    int64_t state_w
) {
    const int64_t d = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t b = blockIdx.y;
    if (d >= D) return;

    const int32_t slot = cache_indices[b];
    if (slot < 0) return;

    const float x_cur = __bfloat162float(x[b * D + d]);
    __nv_bfloat16* st = conv_state + (static_cast<int64_t>(slot) * D + d) * state_w;
    const __nv_bfloat16* w = weight + d * 4;

    // Load previous 3 tokens from conv_state (last 3 entries if state_w == 4, else 0..2)
    const int off = (state_w == 4) ? 1 : 0;
    float s0 = __bfloat162float(st[off + 0]);
    float s1 = __bfloat162float(st[off + 1]);
    float s2 = __bfloat162float(st[off + 2]);

    // Shift state in-place
    if (state_w == 4) {
        st[0] = __float2bfloat16_rn(s0);
        st[1] = __float2bfloat16_rn(s1);
        st[2] = __float2bfloat16_rn(s2);
        st[3] = __float2bfloat16_rn(x_cur);
    } else {
        st[0] = __float2bfloat16_rn(s1);
        st[1] = __float2bfloat16_rn(s2);
        st[2] = __float2bfloat16_rn(x_cur);
    }

    float acc = s0 * __bfloat162float(w[0]) +
                s1 * __bfloat162float(w[1]) +
                s2 * __bfloat162float(w[2]) +
                x_cur * __bfloat162float(w[3]);
    if (bias != nullptr) {
        acc += __bfloat162float(bias[d]);
    }
    if constexpr (APPLY_SILU) {
        acc = silu_f32(acc);
    }
    out[b * D + d] = __float2bfloat16_rn(acc);
}

// ============================================================================
// 2b. Native CUDA Fused S-Step Causal Conv1D Verify (width = 4)
//     Replaces S*(causal_conv1d_update + index_select + copy) with ONE kernel!
//     - x:               [B * S, D] or [B, S, D] bfloat16
//     - conv_state:      [num_slots, D, state_w] bfloat16 (updated to step S-1)
//     - step_conv_state: optional [B, S, D, state_w] bfloat16 (per-step snapshots)
//     - weight:          [D, 4] bfloat16
//     - cache_indices:   [B] int32
//     - out:             [B * S, D] or [B, S, D] bfloat16
// ============================================================================
template <bool APPLY_SILU>
__global__ void causal_conv1d_verify_k4_kernel(
    const __nv_bfloat16* __restrict__ x,               // [B, S, D]
    __nv_bfloat16* __restrict__ conv_state,            // [num_slots, D, state_w]
    const __nv_bfloat16* __restrict__ weight,          // [D, 4]
    const __nv_bfloat16* __restrict__ bias,            // optional [D]
    const int32_t* __restrict__ cache_indices,         // [B]
    __nv_bfloat16* __restrict__ step_conv_state,       // optional [B, S, D, state_w]
    __nv_bfloat16* __restrict__ out,                   // [B, S, D]
    int64_t B,
    int64_t S,
    int64_t D,
    int64_t state_w,
    int64_t step_b_stride
) {
    const int64_t d = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t b = blockIdx.y;
    if (d >= D || b >= B) return;

    const int32_t slot = cache_indices[b];
    if (slot < 0) return;

    const __nv_bfloat16* w = weight + d * 4;
    const float w0 = __bfloat162float(w[0]);
    const float w1 = __bfloat162float(w[1]);
    const float w2 = __bfloat162float(w[2]);
    const float w3 = __bfloat162float(w[3]);
    const float bval = (bias != nullptr) ? __bfloat162float(bias[d]) : 0.0f;

    __nv_bfloat16* st = conv_state + (static_cast<int64_t>(slot) * D + d) * state_w;
    const int off = (state_w == 4) ? 1 : 0;
    __nv_bfloat16 s0_b = st[off + 0];
    __nv_bfloat16 s1_b = st[off + 1];
    __nv_bfloat16 s2_b = st[off + 2];
    float s0 = __bfloat162float(s0_b);
    float s1 = __bfloat162float(s1_b);
    float s2 = __bfloat162float(s2_b);

    __nv_bfloat16 last0 = s0_b, last1 = s1_b, last2 = s2_b, last3 = s2_b;

    for (int64_t t = 0; t < S; ++t) {
        const int64_t idx = (b * S + t) * D + d;
        const __nv_bfloat16 x_b = x[idx];
        const float x_cur = __bfloat162float(x_b);

        float acc = s0 * w0 + s1 * w1 + s2 * w2 + x_cur * w3 + bval;
        if constexpr (APPLY_SILU) {
            acc = silu_f32(acc);
        }
        out[idx] = __float2bfloat16_rn(acc);

        if (step_conv_state != nullptr) {
            __nv_bfloat16* step_st = step_conv_state + b * step_b_stride + ((t * D + d) * state_w);
            if (state_w == 4) {
                step_st[0] = s0_b;
                step_st[1] = s1_b;
                step_st[2] = s2_b;
                step_st[3] = x_b;
            } else {
                step_st[0] = s1_b;
                step_st[1] = s2_b;
                step_st[2] = x_b;
            }
        }

        last0 = s0_b;
        last1 = s1_b;
        last2 = s2_b;
        last3 = x_b;

        s0_b = s1_b; s1_b = s2_b; s2_b = x_b;
        s0 = s1; s1 = s2; s2 = x_cur;
    }

    if (S > 0) {
        if (state_w == 4) {
            st[0] = last0;
            st[1] = last1;
            st[2] = last2;
            st[3] = last3;
        } else {
            st[0] = last1;
            st[1] = last2;
            st[2] = last3;
        }
    }
}

}  // namespace

void kda_recurrent_decode_cuda(
    const torch::Tensor& q,
    const torch::Tensor& k,
    const torch::Tensor& v,
    const torch::Tensor& a,
    const torch::Tensor& b_gate,
    const torch::Tensor& A_log,
    const torch::Tensor& dt_bias,
    torch::Tensor& ssm_state,
    const torch::Tensor& cache_indices,
    torch::Tensor& out,
    double scale,
    bool safe_gate,
    double safe_gate_lower_bound,
    double beta_scale,
    bool use_qk_l2norm
) {
    LIGHTOPS_CHECK_INPUT(q);
    LIGHTOPS_CHECK_INPUT(k);
    LIGHTOPS_CHECK_INPUT(v);
    LIGHTOPS_CHECK_INPUT(a);
    LIGHTOPS_CHECK_INPUT(b_gate);
    LIGHTOPS_CHECK_INPUT(A_log);
    LIGHTOPS_CHECK_INPUT(dt_bias);
    LIGHTOPS_CHECK_INPUT(ssm_state);
    LIGHTOPS_CHECK_INPUT(cache_indices);
    LIGHTOPS_CHECK_INPUT(out);

    const int64_t B = q.size(0);
    const int64_t H = q.size(1);
    const int64_t K = q.size(2);
    TORCH_CHECK(K == 128 && v.size(2) == 128, "kda_recurrent_decode_cuda requires K == V == 128");
    if (B == 0) return;

    dim3 grid(8, static_cast<unsigned int>(H), static_cast<unsigned int>(B));  // 128 / 16 = 8 V-tiles
    dim3 block(128);
    auto stream = get_current_cuda_stream();

    const auto* qp = reinterpret_cast<const __nv_bfloat16*>(q.data_ptr<at::BFloat16>());
    const auto* kp = reinterpret_cast<const __nv_bfloat16*>(k.data_ptr<at::BFloat16>());
    const auto* vp = reinterpret_cast<const __nv_bfloat16*>(v.data_ptr<at::BFloat16>());
    const auto* ap = reinterpret_cast<const __nv_bfloat16*>(a.data_ptr<at::BFloat16>());
    const auto* bp = reinterpret_cast<const __nv_bfloat16*>(b_gate.data_ptr<at::BFloat16>());
    const float* alogp = A_log.data_ptr<float>();
    const float* dtp = dt_bias.data_ptr<float>();
    const int32_t* idxp = cache_indices.data_ptr<int32_t>();
    auto* op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>());

    auto launch = [&](auto state_tag) {
        using StateT = decltype(state_tag);
        StateT* sp = reinterpret_cast<StateT*>(ssm_state.data_ptr());
        if (safe_gate && use_qk_l2norm) {
            kda_recurrent_decode_k128_kernel<StateT, true, true><<<grid, block, 0, stream>>>(
                qp, kp, vp, ap, bp, alogp, dtp, sp, idxp, op, B, H,
                static_cast<float>(scale), static_cast<float>(safe_gate_lower_bound), static_cast<float>(beta_scale)
            );
        } else if (safe_gate && !use_qk_l2norm) {
            kda_recurrent_decode_k128_kernel<StateT, true, false><<<grid, block, 0, stream>>>(
                qp, kp, vp, ap, bp, alogp, dtp, sp, idxp, op, B, H,
                static_cast<float>(scale), static_cast<float>(safe_gate_lower_bound), static_cast<float>(beta_scale)
            );
        } else if (!safe_gate && use_qk_l2norm) {
            kda_recurrent_decode_k128_kernel<StateT, false, true><<<grid, block, 0, stream>>>(
                qp, kp, vp, ap, bp, alogp, dtp, sp, idxp, op, B, H,
                static_cast<float>(scale), static_cast<float>(safe_gate_lower_bound), static_cast<float>(beta_scale)
            );
        } else {
            kda_recurrent_decode_k128_kernel<StateT, false, false><<<grid, block, 0, stream>>>(
                qp, kp, vp, ap, bp, alogp, dtp, sp, idxp, op, B, H,
                static_cast<float>(scale), static_cast<float>(safe_gate_lower_bound), static_cast<float>(beta_scale)
            );
        }
    };

    if (ssm_state.scalar_type() == torch::kFloat32) {
        launch(float{});
    } else if (ssm_state.scalar_type() == torch::kBFloat16) {
        launch(__nv_bfloat16{});
    } else {
        TORCH_CHECK(false, "ssm_state must be float32 or bfloat16");
    }
    LIGHTOPS_CUDA_CHECK(cudaGetLastError());
}

void causal_conv1d_update_cuda(
    const torch::Tensor& x,
    torch::Tensor& conv_state,
    const torch::Tensor& weight,
    c10::optional<torch::Tensor> bias,
    const torch::Tensor& cache_indices,
    torch::Tensor& out,
    bool apply_silu
) {
    LIGHTOPS_CHECK_INPUT(x);
    LIGHTOPS_CHECK_INPUT(conv_state);
    LIGHTOPS_CHECK_INPUT(weight);
    LIGHTOPS_CHECK_INPUT(cache_indices);
    LIGHTOPS_CHECK_INPUT(out);

    const int64_t B = x.size(0);
    const int64_t D = x.size(1);
    const int64_t state_w = conv_state.size(2);
    TORCH_CHECK(weight.size(1) == 4 && (state_w == 3 || state_w == 4),
                "causal_conv1d_update_cuda supports kernel width=4 and state_w in {3, 4}");
    if (B == 0) return;

    const __nv_bfloat16* bias_ptr = nullptr;
    if (bias.has_value()) {
        LIGHTOPS_CHECK_INPUT(*bias);
        bias_ptr = reinterpret_cast<const __nv_bfloat16*>(bias->data_ptr<at::BFloat16>());
    }

    dim3 block(256);
    dim3 grid(static_cast<unsigned int>((D + 255) / 256), static_cast<unsigned int>(B));
    auto stream = get_current_cuda_stream();

    if (apply_silu) {
        causal_conv1d_update_k4_kernel<true><<<grid, block, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(conv_state.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(weight.data_ptr<at::BFloat16>()),
            bias_ptr,
            cache_indices.data_ptr<int32_t>(),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
            B, D, state_w
        );
    } else {
        causal_conv1d_update_k4_kernel<false><<<grid, block, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(conv_state.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(weight.data_ptr<at::BFloat16>()),
            bias_ptr,
            cache_indices.data_ptr<int32_t>(),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
            B, D, state_w
        );
    }
    LIGHTOPS_CUDA_CHECK(cudaGetLastError());
}

void causal_conv1d_verify_cuda(
    const torch::Tensor& x,
    torch::Tensor& conv_state,
    const torch::Tensor& weight,
    c10::optional<torch::Tensor> bias,
    const torch::Tensor& cache_indices,
    c10::optional<torch::Tensor> step_conv_state,
    torch::Tensor& out,
    bool apply_silu
) {
    LIGHTOPS_CHECK_INPUT(x);
    LIGHTOPS_CHECK_INPUT(conv_state);
    LIGHTOPS_CHECK_INPUT(weight);
    LIGHTOPS_CHECK_INPUT(cache_indices);
    LIGHTOPS_CHECK_INPUT(out);

    const int64_t B = cache_indices.size(0);
    const int64_t D = x.size(-1);
    const int64_t total_rows = x.numel() / std::max<int64_t>(1, D);
    const int64_t S = (B > 0) ? (total_rows / B) : 0;
    const int64_t state_w = conv_state.size(2);
    TORCH_CHECK(weight.size(1) == 4 && (state_w == 3 || state_w == 4),
                "causal_conv1d_verify_cuda supports kernel width=4 and state_w in {3, 4}");
    TORCH_CHECK(total_rows == B * S, "causal_conv1d_verify_cuda: x rows must be divisible by B");
    if (B == 0 || S == 0) return;

    const __nv_bfloat16* bias_ptr = nullptr;
    if (bias.has_value()) {
        LIGHTOPS_CHECK_INPUT(*bias);
        bias_ptr = reinterpret_cast<const __nv_bfloat16*>(bias->data_ptr<at::BFloat16>());
    }
    __nv_bfloat16* step_ptr = nullptr;
    int64_t step_b_stride = S * D * state_w;
    if (step_conv_state.has_value()) {
        TORCH_CHECK(step_conv_state->is_cuda() && step_conv_state->dim() == 4,
                    "step_conv_state must be a 4D CUDA tensor [B, S, D, state_w]");
        TORCH_CHECK(step_conv_state->stride(1) == D * state_w &&
                    step_conv_state->stride(2) == state_w &&
                    step_conv_state->stride(3) == 1,
                    "step_conv_state inner dims [S, D, state_w] must be contiguous");
        step_b_stride = step_conv_state->stride(0);
        step_ptr = reinterpret_cast<__nv_bfloat16*>(step_conv_state->data_ptr<at::BFloat16>());
    }

    dim3 block(256);
    dim3 grid(static_cast<unsigned int>((D + 255) / 256), static_cast<unsigned int>(B));
    auto stream = get_current_cuda_stream();

    if (apply_silu) {
        causal_conv1d_verify_k4_kernel<true><<<grid, block, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(conv_state.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(weight.data_ptr<at::BFloat16>()),
            bias_ptr,
            cache_indices.data_ptr<int32_t>(),
            step_ptr,
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
            B, S, D, state_w, step_b_stride
        );
    } else {
        causal_conv1d_verify_k4_kernel<false><<<grid, block, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(conv_state.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(weight.data_ptr<at::BFloat16>()),
            bias_ptr,
            cache_indices.data_ptr<int32_t>(),
            step_ptr,
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
            B, S, D, state_w, step_b_stride
        );
    }
    LIGHTOPS_CUDA_CHECK(cudaGetLastError());
}

}  // namespace lightops
