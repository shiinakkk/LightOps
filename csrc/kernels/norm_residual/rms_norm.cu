#include "lightops/common.h"
#include "lightops/warp_reduce.cuh"

#include <cuda_bf16.h>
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

}  // namespace lightops
