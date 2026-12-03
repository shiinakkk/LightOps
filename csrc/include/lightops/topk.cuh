#pragma once

#include <cstdint>
#include <cuda_runtime.h>

namespace lightops {

// Order-preserving IEEE-754 float -> uint32_t bijection (higher float => higher uint32_t).
__device__ __forceinline__ uint32_t fp32_to_ordered_u32(float x) {
    uint32_t bits = __float_as_uint(x);
    uint32_t mask = (bits & 0x80000000u) ? 0xffffffffu : 0x80000000u;
    return bits ^ mask;
}

// Warp-level argmax returning (max_val, max_idx) across 32 lanes (tie-break: smaller index wins).
__device__ __forceinline__ void warp_argmax_f32(float& val, int& idx) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        float other_v = __shfl_xor_sync(0xffffffffu, val, offset);
        int other_i = __shfl_xor_sync(0xffffffffu, idx, offset);
        if (other_v > val || (other_v == val && other_i < idx)) {
            val = other_v;
            idx = other_i;
        }
    }
}

// Block-level 3-pass (11 + 11 + 10 bits) exact FP32 Radix-Select threshold finder.
// Finds the exact `threshold_key` (ordered uint32_t) and `tie_budget` such that:
//   |{i < n : key(scores[i]) > threshold_key}| + tie_budget == k
// Requires `blockDim.x == 512` and shared memory `hist[2048]`.
__device__ __forceinline__ void block_radix_select_threshold_512(
    const float* __restrict__ scores,
    int n,
    int k,
    uint32_t* s_hist,         // [2048] uint32_t in shared memory
    uint32_t& out_threshold,
    int& out_tie_budget
) {
    const int tid = threadIdx.x;  // 0..511
    __shared__ uint32_t s_prefix;
    __shared__ int s_rem;
    __shared__ uint32_t s_pivot_bin;
    __shared__ int s_greater_before;

    if (tid == 0) {
        s_prefix = 0u;
        s_rem = k;
    }
    __syncthreads();

    // 3 radix passes: (shift=21, bins=2048, mask=0x7ff), (shift=10, bins=2048, mask=0x7ff), (shift=0, bins=1024, mask=0x3ff)
    const int shifts[3] = {21, 10, 0};
    const int num_bins[3] = {2048, 2048, 1024};
    const uint32_t bin_masks[3] = {0x7ffu, 0x7ffu, 0x3ffu};
    const uint32_t prefix_masks[3] = {0x00000000u, 0xffe00000u, 0xfffffc00u};

    #pragma unroll
    for (int pass = 0; pass < 3; ++pass) {
        const int shift = shifts[pass];
        const int bins = num_bins[pass];
        const uint32_t bmask = bin_masks[pass];
        const uint32_t pmask = prefix_masks[pass];
        const uint32_t cur_prefix = s_prefix;
        const int cur_rem = s_rem;

        // Clear histogram
        for (int b = tid; b < bins; b += 512) {
            s_hist[b] = 0u;
        }
        __syncthreads();

        // Build histogram with vectorized float4 loads (4 floats per 128-bit transaction)
        const int n_vec4 = n >> 2;
        const float4* scores_v4 = reinterpret_cast<const float4*>(scores);
        for (int vi = tid; vi < n_vec4; vi += 512) {
            float4 fv = scores_v4[vi];
            uint32_t k0 = fp32_to_ordered_u32(fv.x);
            uint32_t k1 = fp32_to_ordered_u32(fv.y);
            uint32_t k2 = fp32_to_ordered_u32(fv.z);
            uint32_t k3 = fp32_to_ordered_u32(fv.w);
            if (pass == 0) {
                atomicAdd(&s_hist[(k0 >> shift) & bmask], 1u);
                atomicAdd(&s_hist[(k1 >> shift) & bmask], 1u);
                atomicAdd(&s_hist[(k2 >> shift) & bmask], 1u);
                atomicAdd(&s_hist[(k3 >> shift) & bmask], 1u);
            } else {
                if ((k0 & pmask) == cur_prefix) atomicAdd(&s_hist[(k0 >> shift) & bmask], 1u);
                if ((k1 & pmask) == cur_prefix) atomicAdd(&s_hist[(k1 >> shift) & bmask], 1u);
                if ((k2 & pmask) == cur_prefix) atomicAdd(&s_hist[(k2 >> shift) & bmask], 1u);
                if ((k3 & pmask) == cur_prefix) atomicAdd(&s_hist[(k3 >> shift) & bmask], 1u);
            }
        }
        for (int i = (n_vec4 << 2) + tid; i < n; i += 512) {
            uint32_t key = fp32_to_ordered_u32(scores[i]);
            if (pass == 0 || ((key & pmask) == cur_prefix)) {
                atomicAdd(&s_hist[(key >> shift) & bmask], 1u);
            }
        }
        __syncthreads();

        // Descending scan across `bins` (<= 2048): 1 warp per 64 bins (or thread 0 scans 16-bin chunks?
        // Even faster: 512 threads sum 4 bins each -> 16 warps -> warp 0 finds exact pivot in ~0.3 us!)
        __shared__ uint32_t s_warp_sum[16];
        const int wid = tid >> 5;
        const int lane = tid & 31;
        const int bins_per_thr = bins >> 9;  // 4 for 2048, 2 for 1024

        // Reverse index so thread 0 holds the highest bins!
        uint32_t t_sum = 0u;
        const int rev_base = bins - 1 - tid * bins_per_thr;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            if (r < bins_per_thr) {
                t_sum += s_hist[rev_base - r];
            }
        }
        // Warp inclusive scan (Kogge-Stone)
        uint32_t w_inc = t_sum;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            uint32_t prev = __shfl_up_sync(0xffffffffu, w_inc, off);
            if (lane >= off) w_inc += prev;
        }
        if (lane == 31) s_warp_sum[wid] = w_inc;
        __syncthreads();

        // Warp 0 scans the 16 warp totals
        if (tid < 16) {
            uint32_t ws = s_warp_sum[tid];
            #pragma unroll
            for (int off = 1; off < 16; off <<= 1) {
                uint32_t prev = __shfl_up_sync(0x0000ffffu, ws, off);
                if (tid >= off) ws += prev;
            }
            s_warp_sum[tid] = ws;
        }
        __syncthreads();

        const uint32_t before_warp = (wid > 0) ? s_warp_sum[wid - 1] : 0u;
        const uint32_t my_end = before_warp + w_inc;
        const uint32_t my_start = my_end - t_sum;

        // Exactly one thread straddles `cur_rem` (my_start < cur_rem <= my_end)
        if (my_start < static_cast<uint32_t>(cur_rem) && static_cast<uint32_t>(cur_rem) <= my_end) {
            uint32_t acc = my_start;
            for (int r = 0; r < bins_per_thr; ++r) {
                int bin = rev_base - r;
                uint32_t cnt = s_hist[bin];
                if (acc + cnt >= static_cast<uint32_t>(cur_rem)) {
                    s_pivot_bin = static_cast<uint32_t>(bin);
                    s_greater_before = static_cast<int>(acc);
                    break;
                }
                acc += cnt;
            }
        }
        __syncthreads();

        if (tid == 0) {
            s_prefix = cur_prefix | (s_pivot_bin << shift);
            s_rem = cur_rem - s_greater_before;
        }
        __syncthreads();
    }

    out_threshold = s_prefix;
    out_tie_budget = s_rem;
}

}  // namespace lightops
