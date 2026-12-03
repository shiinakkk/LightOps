#pragma once

#include <cuda_runtime.h>

namespace lightops {

// Warp-level 4x4 Sinkhorn-Knopp doubly-stochastic projection in registers.
// Uses the first 16 lanes of a warp: lane = r * 4 + c (r in 0..3, c in 0..3).
// Matches GLM-5.3-Flash / DeepSeek-V4 mHC exact numerical convention:
//   Step 0: row softmax (+ eps), then col normalize (/ (col_sum + eps))
//   Steps 1..iters-1: row normalize (/ (row_sum + eps)), then col normalize (/ (col_sum + eps))
__device__ __forceinline__ float sinkhorn4x4_lane16(float val, int iters, float eps) {
    constexpr unsigned MASK16 = 0x0000ffffu;

    // Row max across c=0..3 (lanes differ by bit 0 and bit 1)
    float rmax = val;
    rmax = fmaxf(rmax, __shfl_xor_sync(MASK16, rmax, 1));
    rmax = fmaxf(rmax, __shfl_xor_sync(MASK16, rmax, 2));

    float v = __expf(val - rmax);

    // Row sum across c=0..3
    float rsum = v;
    rsum += __shfl_xor_sync(MASK16, rsum, 1);
    rsum += __shfl_xor_sync(MASK16, rsum, 2);
    v = __fdividef(v, rsum) + eps;

    // Col sum across r=0..3 (lanes differ by bit 2 and bit 3)
    float csum = v;
    csum += __shfl_xor_sync(MASK16, csum, 4);
    csum += __shfl_xor_sync(MASK16, csum, 8);
    v = __fdividef(v, csum + eps);

    #pragma unroll 4
    for (int it = 1; it < iters; ++it) {
        rsum = v;
        rsum += __shfl_xor_sync(MASK16, rsum, 1);
        rsum += __shfl_xor_sync(MASK16, rsum, 2);
        v = __fdividef(v, rsum + eps);

        csum = v;
        csum += __shfl_xor_sync(MASK16, csum, 4);
        csum += __shfl_xor_sync(MASK16, csum, 8);
        v = __fdividef(v, csum + eps);
    }
    return v;
}

}  // namespace lightops
