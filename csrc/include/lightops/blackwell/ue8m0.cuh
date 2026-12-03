#pragma once

#include <cstdint>
#include <cuda_runtime.h>

namespace lightops::blackwell {

// Convert positive FP32 scale to Blackwell UE8M0 exponent byte (power-of-two ceiling).
// Value represented by UE8M0 byte e is 2^(e - 127).
__device__ __host__ __forceinline__ uint8_t fp32_to_ue8m0_ceil(float s) {
    if (s <= 0.0f) return 0u;
    uint32_t bits;
    memcpy(&bits, &s, sizeof(bits));
    uint32_t exp = (bits >> 23) & 0xffu;
    uint32_t mant = bits & 0x7fffffu;
    if (mant != 0u && exp < 254u) {
        exp += 1u;
    }
    return static_cast<uint8_t>(exp);
}

// Convert UE8M0 byte back to exact FP32 power-of-two scale.
__device__ __host__ __forceinline__ float ue8m0_to_fp32(uint8_t e) {
    uint32_t bits = static_cast<uint32_t>(e) << 23;
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

// Pack 4 consecutive K-block UE8M0 bytes into one uint32_t for tcgen05.cp (UTCCP).
__device__ __host__ __forceinline__ uint32_t pack_ue8m0x4(uint8_t e0, uint8_t e1, uint8_t e2, uint8_t e3) {
    return static_cast<uint32_t>(e0) |
           (static_cast<uint32_t>(e1) << 8) |
           (static_cast<uint32_t>(e2) << 16) |
           (static_cast<uint32_t>(e3) << 24);
}

}  // namespace lightops::blackwell
