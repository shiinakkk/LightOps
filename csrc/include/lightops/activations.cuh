#pragma once

#include <cuda_runtime.h>

namespace lightops {

__device__ __forceinline__ float sigmoid_f32(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float silu_f32(float x) {
    return x * sigmoid_f32(x);
}

__device__ __forceinline__ float softplus_f32(float x, float threshold = 20.0f) {
    return (x <= threshold) ? __logf(1.0f + __expf(x)) : x;
}

template <bool SAFE_GATE>
__device__ __forceinline__ float kda_gate_f32(float x, float exp_A, float lower_bound = -5.0f) {
    if constexpr (SAFE_GATE) {
        return lower_bound * sigmoid_f32(exp_A * x);
    } else {
        return -exp_A * softplus_f32(x);
    }
}

}  // namespace lightops
