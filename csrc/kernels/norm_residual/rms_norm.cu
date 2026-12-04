#include "lightops/activations.cuh"
#include "lightops/common.h"
#include "lightops/fp8_utils.cuh"
#include "lightops/warp_reduce.cuh"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace lightops {

namespace {

template <typename T>
__device__ __forceinline__ float to_float(T v);

template <>
__device__ __forceinline__ float to_float<__nv_bfloat16>(__nv_bfloat16 v) {
    return __bfloat162float(v);
}
template <>
__device__ __forceinline__ float to_float<__half>(__half v) {
    return __half2float(v);
}
template <>
__device__ __forceinline__ float to_float<float>(float v) {
    return v;
}

template <typename T>
__device__ __forceinline__ T from_float(float v);

template <>
__device__ __forceinline__ __nv_bfloat16 from_float<__nv_bfloat16>(float v) {
    return __float2bfloat16(v);
}
template <>
__device__ __forceinline__ __half from_float<__half>(float v) {
    return __float2half(v);
}
template <>
__device__ __forceinline__ float from_float<float>(float v) {
    return v;
}

template <typename T>
__device__ __forceinline__ T mul_weight(T norm_val, T w) {
    return from_float<T>(to_float<T>(norm_val) * to_float<T>(w));
}
template <>
__device__ __forceinline__ __nv_bfloat16 mul_weight<__nv_bfloat16>(__nv_bfloat16 a, __nv_bfloat16 b) {
    return __hmul(a, b);
}
template <>
__device__ __forceinline__ __half mul_weight<__half>(__half a, __half b) {
    return __hmul(a, b);
}

// Fast single-pass register-cached RMSNorm for vectorized D <= 8192 (up to 4 float4/uint4 per thread)
// Falls back cleanly to a two-pass loop for arbitrary D or unaligned sizes.
template <typename T, int BLOCK_THREADS = 256>
__global__ void rms_norm_kernel(
    const T* __restrict__ x,
    const T* __restrict__ weight,
    T* __restrict__ out,
    int64_t D,
    float eps
) {
    const int64_t row = blockIdx.x;
    const int tid = threadIdx.x;
    const T* x_row = x + row * D;
    T* out_row = out + row * D;

    constexpr int VEC = 16 / static_cast<int>(sizeof(T));  // 8 for bf16/fp16, 4 for fp32
    const bool can_vec = (D % VEC == 0) &&
                         ((reinterpret_cast<uintptr_t>(x_row) & 15) == 0) &&
                         ((reinterpret_cast<uintptr_t>(weight) & 15) == 0) &&
                         ((reinterpret_cast<uintptr_t>(out_row) & 15) == 0);

    __shared__ float s_inv_rms;

    if (can_vec && D <= BLOCK_THREADS * VEC * 4) {
        const int64_t n_vec = D / VEC;
        const uint4* xv = reinterpret_cast<const uint4*>(x_row);
        const uint4* wv = reinterpret_cast<const uint4*>(weight);
        uint4* ov = reinterpret_cast<uint4*>(out_row);

        uint4 reg_x[4];
        int count = 0;
        float sum_sq = 0.0f;

        for (int64_t idx = tid; idx < n_vec; idx += BLOCK_THREADS) {
            uint4 v = xv[idx];
            reg_x[count++] = v;
            const T* tp = reinterpret_cast<const T*>(&v);
            #pragma unroll
            for (int k = 0; k < VEC; ++k) {
                float f = to_float<T>(tp[k]);
                sum_sq += f * f;
            }
        }

        float total_sq = block_reduce_sum(sum_sq);
        if (tid == 0) {
            s_inv_rms = rsqrtf(total_sq / static_cast<float>(D) + eps);
        }
        __syncthreads();
        const float inv_rms = s_inv_rms;

        int c = 0;
        for (int64_t idx = tid; idx < n_vec; idx += BLOCK_THREADS) {
            uint4 x_u = reg_x[c++];
            uint4 w_u = wv[idx];
            uint4 o_u;
            const T* xp = reinterpret_cast<const T*>(&x_u);
            const T* wp = reinterpret_cast<const T*>(&w_u);
            T* op = reinterpret_cast<T*>(&o_u);
            #pragma unroll
            for (int k = 0; k < VEC; ++k) {
                T normed = from_float<T>(to_float<T>(xp[k]) * inv_rms);
                op[k] = mul_weight<T>(normed, wp[k]);
            }
            ov[idx] = o_u;
        }
        return;
    }

    float sum_sq = 0.0f;
    for (int64_t i = tid; i < D; i += BLOCK_THREADS) {
        float f = to_float<T>(x_row[i]);
        sum_sq += f * f;
    }
    float total_sq = block_reduce_sum(sum_sq);
    if (tid == 0) {
        s_inv_rms = rsqrtf(total_sq / static_cast<float>(D) + eps);
    }
    __syncthreads();
    const float inv_rms = s_inv_rms;

    for (int64_t i = tid; i < D; i += BLOCK_THREADS) {
        T normed = from_float<T>(to_float<T>(x_row[i]) * inv_rms);
        out_row[i] = mul_weight<T>(normed, weight[i]);
    }
}

// ============================================================================
// Fused RMSNorm + 1x128 Dynamic FP8 E4M3 Quantization (single-kernel!)
//   - x:        [M, D] bf16 (D % 128 == 0)
//   - weight:   [D] bf16
//   - out_bf16: optional [M, D] bf16 (nullptr if only FP8 needed)
//   - out_fp8:  [M, D] float8_e4m3fn
//   - out_scale:[M, D/128] float32
// 256 threads/CTA = 16 half-warps; each half-warp (16 lanes x 8 elems = 128 elems)
// computes one exact 1x128 FP8 block with zero extra SMEM!
// ============================================================================
__global__ void fused_rms_norm_fp8_quant_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ out_bf16,
    __nv_fp8_e4m3* __restrict__ out_fp8,
    float* __restrict__ out_scale,
    int64_t D,
    float eps
) {
    const int64_t row = blockIdx.x;
    const int tid = threadIdx.x;        // 0..255
    const int hw_id = tid >> 4;         // 0..15 (half-warp index)
    const int hw_lane = tid & 15;       // 0..15 (lane within half-warp)
    const int64_t num_groups = D >> 7;  // D / 128

    const uint4* xv = reinterpret_cast<const uint4*>(x + row * D);
    const uint4* wv = reinterpret_cast<const uint4*>(weight);
    uint4* ov_bf16 = out_bf16 ? reinterpret_cast<uint4*>(out_bf16 + row * D) : nullptr;
    __nv_fp8_e4m3* o_fp8_row = out_fp8 + row * D;
    float* o_sc_row = out_scale + row * num_groups;

    float sum_sq = 0.0f;
    for (int64_t grp = hw_id; grp < num_groups; grp += 16) {
        const int64_t v_idx = grp * 16 + hw_lane;
        uint4 u = xv[v_idx];
        const __nv_bfloat16* p = reinterpret_cast<const __nv_bfloat16*>(&u);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float f = __bfloat162float(p[k]);
            sum_sq = fmaf(f, f, sum_sq);
        }
    }

    float total_sq = block_reduce_sum(sum_sq);
    __shared__ float s_inv_rms;
    if (tid == 0) {
        s_inv_rms = rsqrtf(total_sq / static_cast<float>(D) + eps);
    }
    __syncthreads();
    const float inv_rms = s_inv_rms;

    for (int64_t grp = hw_id; grp < num_groups; grp += 16) {
        const int64_t v_idx = grp * 16 + hw_lane;
        uint4 xu = xv[v_idx];
        uint4 wu = wv[v_idx];
        const __nv_bfloat16* xp = reinterpret_cast<const __nv_bfloat16*>(&xu);
        const __nv_bfloat16* wp = reinterpret_cast<const __nv_bfloat16*>(&wu);

        float yf[8];
        float local_amax = 0.0f;
        uint4 bu;
        __nv_bfloat16* bp = reinterpret_cast<__nv_bfloat16*>(&bu);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            __nv_bfloat16 normed = __float2bfloat16(__bfloat162float(xp[k]) * inv_rms);
            __nv_bfloat16 y_bf = __hmul(normed, wp[k]);
            bp[k] = y_bf;
            float f = __bfloat162float(y_bf);
            yf[k] = f;
            local_amax = fmaxf(local_amax, fabsf(f));
        }
        if (ov_bf16 != nullptr) {
            ov_bf16[v_idx] = bu;
        }

        // Half-warp (16-lane) max reduction over exact 128-element group
        #pragma unroll
        for (int offset = 8; offset > 0; offset >>= 1) {
            local_amax = fmaxf(local_amax, __shfl_xor_sync(0xffffffffu, local_amax, offset, 16));
        }
        float scale = compute_fp8_e4m3_scale(local_amax);
        if (hw_lane == 0) {
            o_sc_row[grp] = scale;
        }
        float inv_scale = 1.0f / scale;

        uint2 fp8_pack;
        __nv_fp8_e4m3* fp = reinterpret_cast<__nv_fp8_e4m3*>(&fp8_pack);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            fp[k] = float_to_fp8_e4m3_clamped(yf[k] * inv_scale);
        }
        reinterpret_cast<uint2*>(o_fp8_row)[v_idx] = fp8_pack;
    }
}

// ============================================================================
// Fused RMSNorm + Sigmoid Gate Mul: out = rms_norm(x, weight, eps) * sigmoid(gate)
// Collapses 5 kernels in KDA (rms_norm + fp32 copy + sigmoid + bf16 copy + mul) -> 1!
// ============================================================================
__global__ void rms_norm_gated_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,       // [M, D]
    const __nv_bfloat16* __restrict__ weight,  // [D]
    const __nv_bfloat16* __restrict__ gate,    // [M, D]
    __nv_bfloat16* __restrict__ out,           // [M, D]
    int64_t D,
    float eps
) {
    const int64_t row = blockIdx.x;
    const int tid = threadIdx.x;
    const __nv_bfloat16* x_row = x + row * D;
    const __nv_bfloat16* g_row = gate + row * D;
    __nv_bfloat16* o_row = out + row * D;

    float sum_sq = 0.0f;
    for (int64_t i = tid; i < D; i += blockDim.x) {
        float f = __bfloat162float(x_row[i]);
        sum_sq = fmaf(f, f, sum_sq);
    }
    float total_sq = block_reduce_sum(sum_sq);
    __shared__ float s_inv_rms;
    if (tid == 0) {
        s_inv_rms = rsqrtf(total_sq / static_cast<float>(D) + eps);
    }
    __syncthreads();
    const float inv_rms = s_inv_rms;

    for (int64_t i = tid; i < D; i += blockDim.x) {
        __nv_bfloat16 normed = __float2bfloat16(__bfloat162float(x_row[i]) * inv_rms);
        float y = __bfloat162float(__hmul(normed, weight[i]));
        float g = sigmoid_f32(__bfloat162float(g_row[i]));
        o_row[i] = __float2bfloat16_rn(y * g);
    }
}

// ============================================================================
// Native LightOps LayerNorm (BF16) — eliminates at::native::vectorized_layer_norm
// ============================================================================
__global__ void layer_norm_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,       // [M, D]
    const __nv_bfloat16* __restrict__ weight,  // [D]
    const __nv_bfloat16* __restrict__ bias,    // optional [D]
    __nv_bfloat16* __restrict__ out,           // [M, D]
    int64_t D,
    float eps
) {
    const int64_t row = blockIdx.x;
    const int tid = threadIdx.x;
    const __nv_bfloat16* x_row = x + row * D;
    __nv_bfloat16* o_row = out + row * D;

    float sum = 0.0f;
    float sum_sq = 0.0f;
    for (int64_t i = tid; i < D; i += blockDim.x) {
        float f = __bfloat162float(x_row[i]);
        sum += f;
        sum_sq = fmaf(f, f, sum_sq);
    }
    float total_sum = block_reduce_sum(sum);
    float total_sq = block_reduce_sum(sum_sq);
    __shared__ float s_mean;
    __shared__ float s_inv_std;
    if (tid == 0) {
        float mean = total_sum / static_cast<float>(D);
        float var = fmaxf(total_sq / static_cast<float>(D) - mean * mean, 0.0f);
        s_mean = mean;
        s_inv_std = rsqrtf(var + eps);
    }
    __syncthreads();
    const float mean = s_mean;
    const float inv_std = s_inv_std;

    for (int64_t i = tid; i < D; i += blockDim.x) {
        float v = (__bfloat162float(x_row[i]) - mean) * inv_std;
        float w = __bfloat162float(weight[i]);
        float b = (bias != nullptr) ? __bfloat162float(bias[i]) : 0.0f;
        o_row[i] = __float2bfloat16_rn(fmaf(v, w, b));
    }
}

}  // namespace

void rms_norm_cuda(
    const torch::Tensor& x,
    const torch::Tensor& weight,
    torch::Tensor& out,
    double eps
) {
    LIGHTOPS_CHECK_INPUT(x);
    LIGHTOPS_CHECK_INPUT(weight);
    LIGHTOPS_CHECK_INPUT(out);
    TORCH_CHECK(x.scalar_type() == weight.scalar_type() && x.scalar_type() == out.scalar_type(),
                "rms_norm_cuda requires matching dtypes for x, weight, out");

    const int64_t D = x.size(-1);
    TORCH_CHECK(D > 0 && weight.numel() == D && out.sizes() == x.sizes(),
                "rms_norm_cuda shape mismatch");
    const int64_t M = x.numel() / D;
    if (M == 0) return;

    constexpr int BLOCK_THREADS = 256;
    dim3 grid(static_cast<unsigned int>(M));
    dim3 block(BLOCK_THREADS);
    auto stream = get_current_cuda_stream();
    const float eps_f = static_cast<float>(eps);

    if (x.scalar_type() == torch::kBFloat16) {
        rms_norm_kernel<__nv_bfloat16, BLOCK_THREADS><<<grid, block, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(weight.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
            D, eps_f
        );
    } else if (x.scalar_type() == torch::kFloat16) {
        rms_norm_kernel<__half, BLOCK_THREADS><<<grid, block, 0, stream>>>(
            reinterpret_cast<const __half*>(x.data_ptr<at::Half>()),
            reinterpret_cast<const __half*>(weight.data_ptr<at::Half>()),
            reinterpret_cast<__half*>(out.data_ptr<at::Half>()),
            D, eps_f
        );
    } else if (x.scalar_type() == torch::kFloat32) {
        rms_norm_kernel<float, BLOCK_THREADS><<<grid, block, 0, stream>>>(
            x.data_ptr<float>(),
            weight.data_ptr<float>(),
            out.data_ptr<float>(),
            D, eps_f
        );
    } else {
        TORCH_CHECK(false, "rms_norm_cuda supports bfloat16, float16, float32");
    }
    LIGHTOPS_CUDA_CHECK(cudaGetLastError());
}

void fused_rms_norm_fp8_quant_cuda(
    const torch::Tensor& x,
    const torch::Tensor& weight,
    c10::optional<torch::Tensor> out_bf16,
    torch::Tensor& out_fp8,
    torch::Tensor& out_scale,
    double eps
) {
    LIGHTOPS_CHECK_INPUT(x);
    LIGHTOPS_CHECK_INPUT(weight);
    LIGHTOPS_CHECK_INPUT(out_fp8);
    LIGHTOPS_CHECK_INPUT(out_scale);
    TORCH_CHECK(x.scalar_type() == torch::kBFloat16 && weight.scalar_type() == torch::kBFloat16,
                "fused_rms_norm_fp8_quant_cuda requires bfloat16");
    const int64_t D = x.size(-1);
    TORCH_CHECK(D > 0 && (D % 128 == 0) && weight.numel() == D,
                "fused_rms_norm_fp8_quant_cuda requires D % 128 == 0");
    const int64_t M = x.numel() / D;
    if (M == 0) return;

    __nv_bfloat16* bf16_ptr = nullptr;
    if (out_bf16.has_value()) {
        LIGHTOPS_CHECK_INPUT(*out_bf16);
        bf16_ptr = reinterpret_cast<__nv_bfloat16*>(out_bf16->data_ptr<at::BFloat16>());
    }

    fused_rms_norm_fp8_quant_kernel<<<static_cast<unsigned int>(M), 256, 0, get_current_cuda_stream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(weight.data_ptr<at::BFloat16>()),
        bf16_ptr,
        reinterpret_cast<__nv_fp8_e4m3*>(out_fp8.data_ptr<at::Float8_e4m3fn>()),
        out_scale.data_ptr<float>(),
        D,
        static_cast<float>(eps)
    );
    LIGHTOPS_CUDA_CHECK(cudaGetLastError());
}

void rms_norm_gated_cuda(
    const torch::Tensor& x,
    const torch::Tensor& weight,
    const torch::Tensor& gate,
    torch::Tensor& out,
    double eps
) {
    LIGHTOPS_CHECK_INPUT(x);
    LIGHTOPS_CHECK_INPUT(weight);
    LIGHTOPS_CHECK_INPUT(gate);
    LIGHTOPS_CHECK_INPUT(out);
    TORCH_CHECK(x.scalar_type() == torch::kBFloat16, "rms_norm_gated_cuda requires bfloat16");
    const int64_t D = x.size(-1);
    const int64_t M = x.numel() / D;
    if (M == 0) return;

    const int threads = (D <= 128) ? 128 : 256;
    rms_norm_gated_bf16_kernel<<<static_cast<unsigned int>(M), threads, 0, get_current_cuda_stream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(weight.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(gate.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
        D,
        static_cast<float>(eps)
    );
    LIGHTOPS_CUDA_CHECK(cudaGetLastError());
}

void layer_norm_cuda(
    const torch::Tensor& x,
    const torch::Tensor& weight,
    c10::optional<torch::Tensor> bias,
    torch::Tensor& out,
    double eps
) {
    LIGHTOPS_CHECK_INPUT(x);
    LIGHTOPS_CHECK_INPUT(weight);
    LIGHTOPS_CHECK_INPUT(out);
    TORCH_CHECK(x.scalar_type() == torch::kBFloat16, "layer_norm_cuda requires bfloat16");
    const int64_t D = x.size(-1);
    const int64_t M = x.numel() / D;
    if (M == 0) return;

    const __nv_bfloat16* bias_ptr = nullptr;
    if (bias.has_value()) {
        LIGHTOPS_CHECK_INPUT(*bias);
        bias_ptr = reinterpret_cast<const __nv_bfloat16*>(bias->data_ptr<at::BFloat16>());
    }
    const int threads = (D <= 128) ? 128 : 256;
    layer_norm_bf16_kernel<<<static_cast<unsigned int>(M), threads, 0, get_current_cuda_stream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(weight.data_ptr<at::BFloat16>()),
        bias_ptr,
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
        D,
        static_cast<float>(eps)
    );
    LIGHTOPS_CUDA_CHECK(cudaGetLastError());
}

}  // namespace lightops
