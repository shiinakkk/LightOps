#pragma once

#include "lightops/activations.cuh"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstdint>

namespace lightops {

constexpr float FP8_E4M3_MAX = 448.0f;
constexpr int FP8_BLOCK_SIZE = 128;

__device__ __forceinline__ __nv_fp8_e4m3 float_to_fp8_e4m3_clamped(float val) {
    float clamped = fminf(fmaxf(val, -FP8_E4M3_MAX), FP8_E4M3_MAX);
    return __nv_fp8_e4m3(clamped);
}

__device__ __forceinline__ float compute_fp8_e4m3_scale(float amax, float eps = 1e-12f) {
    return fmaxf(amax, eps) / FP8_E4M3_MAX;
}

// Unpack 4 contiguous FP8 E4M3 bytes (packed in uint32_t) into float4 via hardware half2 cvt.
__device__ __forceinline__ float4 fp8x4_e4m3_to_float4(uint32_t packed) {
    __half2 h0 = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(packed & 0xffffu), __NV_E4M3);
    __half2 h1 = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(packed >> 16), __NV_E4M3);
    float2 f0 = __half22float2(h0);
    float2 f1 = __half22float2(h1);
    return make_float4(f0.x, f0.y, f1.x, f1.y);
}

// Unpack 16 contiguous FP8 E4M3 bytes (uint4) into 16 FP32 registers.
__device__ __forceinline__ void fp8x16_e4m3_unpack(uint4 vec, float (&out)[16]) {
    const uint32_t* w32 = reinterpret_cast<const uint32_t*>(&vec);
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        float4 f = fp8x4_e4m3_to_float4(w32[w]);
        out[w * 4 + 0] = f.x;
        out[w * 4 + 1] = f.y;
        out[w * 4 + 2] = f.z;
        out[w * 4 + 3] = f.w;
    }
}

// Dot product of two 16-element FP8 E4M3 vectors (uint4) accumulated in FP32.
__device__ __forceinline__ float fp8x16_e4m3_dot_f32(uint4 a, uint4 b) {
    const uint32_t* a32 = reinterpret_cast<const uint32_t*>(&a);
    const uint32_t* b32 = reinterpret_cast<const uint32_t*>(&b);
    float dot = 0.0f;
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        float4 af = fp8x4_e4m3_to_float4(a32[w]);
        float4 bf = fp8x4_e4m3_to_float4(b32[w]);
        dot = fmaf(af.x, bf.x, dot);
        dot = fmaf(af.y, bf.y, dot);
        dot = fmaf(af.z, bf.z, dot);
        dot = fmaf(af.w, bf.w, dot);
    }
    return dot;
}

}  // namespace lightops
