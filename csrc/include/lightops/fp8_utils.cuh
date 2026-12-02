#pragma once

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstdint>

namespace lightops {

constexpr float FP8_E4M3_MAX = 448.0f;
constexpr int FP8_BLOCK_SIZE = 128;

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ __nv_fp8_e4m3 float_to_fp8_e4m3_clamped(float val) {
    float clamped = fminf(fmaxf(val, -FP8_E4M3_MAX), FP8_E4M3_MAX);
    return __nv_fp8_e4m3(clamped);
}

__device__ __forceinline__ float compute_fp8_e4m3_scale(float amax, float eps = 1e-12f) {
    return fmaxf(amax, eps) / FP8_E4M3_MAX;
}

}  // namespace lightops
