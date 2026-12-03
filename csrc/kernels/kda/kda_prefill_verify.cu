#include "lightops/activations.cuh"
#include "lightops/common.h"
#include "lightops/warp_reduce.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace lightops {

namespace {

// ============================================================================
// 1. Native CUDA Width-4 Causal Conv1D Prefill Kernel (varlen cu_seqlens)
//    - x:             [T_total, D] bfloat16
//    - weight:        [D, 4] bfloat16
//    - bias:          optional [D] bfloat16
//    - cu_seqlens:    optional [B + 1] int32 (when omitted, single seq [0, T_total])
//    - conv_state:    optional [num_slots, D, state_w] bfloat16 (tail written in-place)
//    - cache_indices: optional [B] int32
//    - out:           [T_total, D] bfloat16
// ============================================================================
template <bool APPLY_SILU>
__global__ void causal_conv1d_prefill_k4_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    const __nv_bfloat16* __restrict__ bias,
    const int32_t* __restrict__ cu_seqlens,
    __nv_bfloat16* __restrict__ conv_state,
    const int32_t* __restrict__ cache_indices,
    __nv_bfloat16* __restrict__ out,
    int64_t T_total,
    int64_t D,
    int64_t state_w
) {
    const int64_t d = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int b = blockIdx.y;
    if (d >= D) return;

    const int64_t t0 = cu_seqlens ? static_cast<int64_t>(cu_seqlens[b]) : 0;
    const int64_t t1 = cu_seqlens ? static_cast<int64_t>(cu_seqlens[b + 1]) : T_total;
    if (t1 <= t0) return;

    const __nv_bfloat16* w_ptr = weight + d * 4;
    const float w0 = __bfloat162float(w_ptr[0]);
    const float w1 = __bfloat162float(w_ptr[1]);
    const float w2 = __bfloat162float(w_ptr[2]);
    const float w3 = __bfloat162float(w_ptr[3]);
    const float b_val = bias ? __bfloat162float(bias[d]) : 0.0f;

    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
    for (int64_t t = t0; t < t1; ++t) {
        const float x_cur = __bfloat162float(x[t * D + d]);
        float acc = s0 * w0 + s1 * w1 + s2 * w2 + x_cur * w3 + b_val;
        if constexpr (APPLY_SILU) {
            acc = silu_f32(acc);
        }
        out[t * D + d] = __float2bfloat16_rn(acc);
        s0 = s1;
        s1 = s2;
        s2 = x_cur;
    }

    if (conv_state != nullptr) {
        const int32_t slot = cache_indices ? cache_indices[b] : b;
        if (slot >= 0) {
            __nv_bfloat16* st = conv_state + (static_cast<int64_t>(slot) * D + d) * state_w;
            if (state_w == 4) {
                const float oldest = (t1 - t0 >= 4) ? __bfloat162float(x[(t1 - 4) * D + d]) : 0.0f;
                st[0] = __float2bfloat16_rn(oldest);
                st[1] = __float2bfloat16_rn(s0);
                st[2] = __float2bfloat16_rn(s1);
                st[3] = __float2bfloat16_rn(s2);
            } else {
                st[0] = __float2bfloat16_rn(s0);
                st[1] = __float2bfloat16_rn(s1);
                st[2] = __float2bfloat16_rn(s2);
            }
        }
    }
}

// ============================================================================
// 2. Native CUDA KDA ReplaySSM Verify Kernel (GLM-5.3-Flash: K = V = 128)
//    Loads ssm_state[slot, h, v, k] once into registers, steps through S draft
//    tokens completely in registers, and writes back ONLY on accepted step!
// ============================================================================
template <typename StateT, bool SAFE_GATE, bool USE_QK_L2NORM>
__global__ void kda_replayssm_verify_k128_kernel(
    const __nv_bfloat16* __restrict__ q,          // [B, S, H, 128]
    const __nv_bfloat16* __restrict__ k,          // [B, S, H, 128]
    const __nv_bfloat16* __restrict__ v,          // [B, S, H, 128]
    const __nv_bfloat16* __restrict__ a,          // [B, S, H, 128]
    const __nv_bfloat16* __restrict__ b_gate,     // [B, S, H]
    const float* __restrict__ A_log,              // [H]
    const float* __restrict__ dt_bias,            // [H * 128]
    StateT* __restrict__ ssm_state,               // [num_slots, H, 128, 128]
    const int32_t* __restrict__ cache_indices,    // [B]
    const int32_t* __restrict__ accept_lens,      // optional [B]
    StateT* __restrict__ step_states,             // optional [B, S, H, 128, 128]
    __nv_bfloat16* __restrict__ out,              // [B, S, H, 128]
    int64_t S,
    int64_t H,
    float scale,
    float safe_gate_lower_bound,
    float beta_scale,
    bool commit_last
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

    const int32_t target_commit = accept_lens
        ? max(0, min(static_cast<int32_t>(S), accept_lens[b]))
        : (commit_last ? static_cast<int32_t>(S) : 0);

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    const float exp_A = __expf(A_log[h]);
    const float4 dt_v = reinterpret_cast<const float4*>(dt_bias + static_cast<int64_t>(h) * K_DIM)[lane];
    const float dtf[4] = {dt_v.x, dt_v.y, dt_v.z, dt_v.w};

    const int64_t state_head_off = (static_cast<int64_t>(slot) * H + h) * (V_DIM * K_DIM);
    StateT* state_base = ssm_state + state_head_off;
    const int v_start = v_blk * ROWS_PER_BLK + wid * ROWS_PER_WARP;

    float h_reg[ROWS_PER_WARP][4];
    #pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
        const StateT* row_ptr = state_base + (v_start + r) * K_DIM;
        if constexpr (std::is_same_v<StateT, float>) {
            float4 hv = reinterpret_cast<const float4*>(row_ptr)[lane];
            h_reg[r][0] = hv.x; h_reg[r][1] = hv.y; h_reg[r][2] = hv.z; h_reg[r][3] = hv.w;
        } else {
            uint2 hv = reinterpret_cast<const uint2*>(row_ptr)[lane];
            const __nv_bfloat16* hb = reinterpret_cast<const __nv_bfloat16*>(&hv);
            #pragma unroll
            for (int i = 0; i < 4; ++i) h_reg[r][i] = __bfloat162float(hb[i]);
        }
    }

    for (int64_t t = 0; t < S; ++t) {
        const int64_t bh = (static_cast<int64_t>(b) * S + t) * H + h;
        const uint2 q_raw = reinterpret_cast<const uint2*>(q + bh * K_DIM)[lane];
        const uint2 k_raw = reinterpret_cast<const uint2*>(k + bh * K_DIM)[lane];
        const uint2 a_raw = reinterpret_cast<const uint2*>(a + bh * K_DIM)[lane];
        const __nv_bfloat16* qb = reinterpret_cast<const __nv_bfloat16*>(&q_raw);
        const __nv_bfloat16* kb = reinterpret_cast<const __nv_bfloat16*>(&k_raw);
        const __nv_bfloat16* ab = reinterpret_cast<const __nv_bfloat16*>(&a_raw);

        float qf[4], kf[4], af[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            qf[i] = __bfloat162float(qb[i]);
            kf[i] = __bfloat162float(kb[i]);
            af[i] = __bfloat162float(ab[i]);
        }

        if constexpr (USE_QK_L2NORM) {
            float q_sq = qf[0]*qf[0] + qf[1]*qf[1] + qf[2]*qf[2] + qf[3]*qf[3];
            float k_sq = kf[0]*kf[0] + kf[1]*kf[1] + kf[2]*kf[2] + kf[3]*kf[3];
            float q_inv = rsqrtf(warp_reduce_sum(q_sq) + 1e-6f) * scale;
            float k_inv = rsqrtf(warp_reduce_sum(k_sq) + 1e-6f);
            #pragma unroll
            for (int i = 0; i < 4; ++i) { qf[i] *= q_inv; kf[i] *= k_inv; }
        } else {
            #pragma unroll
            for (int i = 0; i < 4; ++i) qf[i] *= scale;
        }

        const float beta = beta_scale * sigmoid_f32(__bfloat162float(b_gate[bh]));
        float decay[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            decay[i] = __expf(kda_gate_f32<SAFE_GATE>(af[i] + dtf[i], exp_A, safe_gate_lower_bound));
        }

        const __nv_bfloat16* v_ptr = v + bh * V_DIM;
        __nv_bfloat16* out_ptr = out + bh * V_DIM;
        StateT* step_base = step_states ? (step_states + bh * (V_DIM * K_DIM)) : nullptr;
        const bool do_commit = (t + 1) == target_commit;

        #pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; ++r) {
            const int v_idx = v_start + r;
            #pragma unroll
            for (int i = 0; i < 4; ++i) h_reg[r][i] *= decay[i];

            float partial_kv = h_reg[r][0]*kf[0] + h_reg[r][1]*kf[1] + h_reg[r][2]*kf[2] + h_reg[r][3]*kf[3];
            float v_pred = warp_reduce_sum(partial_kv);
            float v_delta = (__bfloat162float(v_ptr[v_idx]) - v_pred) * beta;

            float partial_o = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                h_reg[r][i] = fmaf(kf[i], v_delta, h_reg[r][i]);
                partial_o = fmaf(h_reg[r][i], qf[i], partial_o);
            }

            float o_val = warp_reduce_sum(partial_o);
            if (lane == 0) {
                out_ptr[v_idx] = __float2bfloat16_rn(o_val);
            }

            auto store_state_row = [&](StateT* row_dst) {
                if constexpr (std::is_same_v<StateT, float>) {
                    reinterpret_cast<float4*>(row_dst)[lane] = make_float4(
                        h_reg[r][0], h_reg[r][1], h_reg[r][2], h_reg[r][3]
                    );
                } else {
                    uint2 hv_out;
                    __nv_bfloat16* hb_out = reinterpret_cast<__nv_bfloat16*>(&hv_out);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) hb_out[i] = __float2bfloat16_rn(h_reg[r][i]);
                    reinterpret_cast<uint2*>(row_dst)[lane] = hv_out;
                }
            };

            if (step_base != nullptr) store_state_row(step_base + v_idx * K_DIM);
            if (do_commit) store_state_row(state_base + v_idx * K_DIM);
        }
    }
}

}  // namespace

void causal_conv1d_prefill_cuda(
    const torch::Tensor& x,
    const torch::Tensor& weight,
    c10::optional<torch::Tensor> bias,
    c10::optional<torch::Tensor> cu_seqlens,
    c10::optional<torch::Tensor> conv_state,
    c10::optional<torch::Tensor> cache_indices,
    torch::Tensor& out,
    bool apply_silu
) {
    LIGHTOPS_CHECK_INPUT(x);
    LIGHTOPS_CHECK_INPUT(weight);
    LIGHTOPS_CHECK_INPUT(out);
    const int64_t T_total = x.size(0);
    const int64_t D = x.size(1);
    TORCH_CHECK(weight.size(0) == D && weight.size(1) == 4,
                "causal_conv1d_prefill_cuda requires weight [D, 4]");
    if (T_total == 0) return;

    const __nv_bfloat16* bias_ptr = nullptr;
    if (bias.has_value()) {
        LIGHTOPS_CHECK_INPUT(*bias);
        bias_ptr = reinterpret_cast<const __nv_bfloat16*>(bias->data_ptr<at::BFloat16>());
    }
    const int32_t* cu_ptr = nullptr;
    int64_t B = 1;
    if (cu_seqlens.has_value()) {
        LIGHTOPS_CHECK_INPUT(*cu_seqlens);
        cu_ptr = cu_seqlens->data_ptr<int32_t>();
        B = cu_seqlens->numel() - 1;
    }
    __nv_bfloat16* state_ptr = nullptr;
    int64_t state_w = 0;
    if (conv_state.has_value()) {
        LIGHTOPS_CHECK_INPUT(*conv_state);
        state_w = conv_state->size(2);
        TORCH_CHECK(state_w == 3 || state_w == 4, "conv_state width must be 3 or 4");
        state_ptr = reinterpret_cast<__nv_bfloat16*>(conv_state->data_ptr<at::BFloat16>());
    }
    const int32_t* idx_ptr = nullptr;
    if (cache_indices.has_value()) {
        LIGHTOPS_CHECK_INPUT(*cache_indices);
        idx_ptr = cache_indices->data_ptr<int32_t>();
    }
    if (B <= 0) return;

    dim3 block(256);
    dim3 grid(static_cast<unsigned int>((D + 255) / 256), static_cast<unsigned int>(B));
    auto stream = get_current_cuda_stream();

    if (apply_silu) {
        causal_conv1d_prefill_k4_kernel<true><<<grid, block, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(weight.data_ptr<at::BFloat16>()),
            bias_ptr, cu_ptr, state_ptr, idx_ptr,
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
            T_total, D, state_w
        );
    } else {
        causal_conv1d_prefill_k4_kernel<false><<<grid, block, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(weight.data_ptr<at::BFloat16>()),
            bias_ptr, cu_ptr, state_ptr, idx_ptr,
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
            T_total, D, state_w
        );
    }
    LIGHTOPS_CUDA_CHECK(cudaGetLastError());
}

void kda_replayssm_verify_cuda(
    const torch::Tensor& q,
    const torch::Tensor& k,
    const torch::Tensor& v,
    const torch::Tensor& a,
    const torch::Tensor& b_gate,
    const torch::Tensor& A_log,
    const torch::Tensor& dt_bias,
    torch::Tensor& ssm_state,
    const torch::Tensor& cache_indices,
    c10::optional<torch::Tensor> accept_lens,
    c10::optional<torch::Tensor> step_states,
    torch::Tensor& out,
    double scale,
    bool safe_gate,
    double safe_gate_lower_bound,
    double beta_scale,
    bool use_qk_l2norm,
    bool commit_last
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
    const int64_t S = q.size(1);
    const int64_t H = q.size(2);
    const int64_t K = q.size(3);
    TORCH_CHECK(K == 128 && v.size(3) == 128, "kda_replayssm_verify_cuda requires K == V == 128");
    if (B == 0 || S == 0) return;

    const int32_t* acc_ptr = nullptr;
    if (accept_lens.has_value()) {
        LIGHTOPS_CHECK_INPUT(*accept_lens);
        acc_ptr = accept_lens->data_ptr<int32_t>();
    }

    dim3 grid(8, static_cast<unsigned int>(H), static_cast<unsigned int>(B));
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
        StateT* ssp = step_states.has_value() ? reinterpret_cast<StateT*>(step_states->data_ptr()) : nullptr;
        if (safe_gate && use_qk_l2norm) {
            kda_replayssm_verify_k128_kernel<StateT, true, true><<<grid, block, 0, stream>>>(
                qp, kp, vp, ap, bp, alogp, dtp, sp, idxp, acc_ptr, ssp, op, S, H,
                static_cast<float>(scale), static_cast<float>(safe_gate_lower_bound),
                static_cast<float>(beta_scale), commit_last
            );
        } else if (safe_gate && !use_qk_l2norm) {
            kda_replayssm_verify_k128_kernel<StateT, true, false><<<grid, block, 0, stream>>>(
                qp, kp, vp, ap, bp, alogp, dtp, sp, idxp, acc_ptr, ssp, op, S, H,
                static_cast<float>(scale), static_cast<float>(safe_gate_lower_bound),
                static_cast<float>(beta_scale), commit_last
            );
        } else if (!safe_gate && use_qk_l2norm) {
            kda_replayssm_verify_k128_kernel<StateT, false, true><<<grid, block, 0, stream>>>(
                qp, kp, vp, ap, bp, alogp, dtp, sp, idxp, acc_ptr, ssp, op, S, H,
                static_cast<float>(scale), static_cast<float>(safe_gate_lower_bound),
                static_cast<float>(beta_scale), commit_last
            );
        } else {
            kda_replayssm_verify_k128_kernel<StateT, false, false><<<grid, block, 0, stream>>>(
                qp, kp, vp, ap, bp, alogp, dtp, sp, idxp, acc_ptr, ssp, op, S, H,
                static_cast<float>(scale), static_cast<float>(safe_gate_lower_bound),
                static_cast<float>(beta_scale), commit_last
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

}  // namespace lightops
