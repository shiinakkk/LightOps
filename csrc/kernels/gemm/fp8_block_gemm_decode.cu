#include "lightops/common.h"
#include "lightops/warp_reduce.cuh"

#include <cuda_bf16.h>
#include <cuda_fp8.h>

namespace lightops {

namespace {

// Decode-specialized FP8 E4M3 1x128 / 128x128 block-scaled GEMM (NT layout: C = A @ B^T)
//   A:   [M, K]       float8_e4m3fn (row-major, K % 128 == 0)
//   A_s: [M, K/128]   float32       (1x128 per-token block scale)
//   B:   [N, K]       float8_e4m3fn (row-major, N % 128 == 0, K % 128 == 0)
//   B_s: [N/128, K/128] float32     (128x128 per-block weight scale)
//   C:   [M, N]       bfloat16
//
// Thread mapping:
//   - 4 warps/block (128 threads), each warp computes 4 output rows (16 rows/block).
//   - Within each warp (32 lanes):
//       lane_in_blk = lane & 7  (0..7): 8 lanes x 16 FP8 bytes (uint4) = 128 FP8 elements = 1 exact scale block!
//       k_grp       = lane >> 3 (0..3): 4 consecutive 128-element K-blocks (512 K-elements) processed in parallel!
//   - Exact FP32 block-scale multiplication per 128-element K-block (zero UE8M0 rounding loss).
template <int M_TILE>
__global__ void fp8_block_gemm_decode_kernel(
    const __nv_fp8_e4m3* __restrict__ A,
    const float* __restrict__ A_s,
    const __nv_fp8_e4m3* __restrict__ B,
    const float* __restrict__ B_s,
    __nv_bfloat16* __restrict__ C,
    int64_t M,
    int64_t N,
    int64_t K
) {
    constexpr int WARPS_PER_BLK = 4;
    constexpr int ROWS_PER_WARP = 4;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int lane_in_blk = lane & 7;   // 0..7 (16 bytes each = 128 FP8 elems)
    const int k_grp = lane >> 3;        // 0..3 (4 K-blocks per warp step)

    const int64_t n_base = (static_cast<int64_t>(blockIdx.x) * WARPS_PER_BLK + wid) * ROWS_PER_WARP;
    if (n_base >= N) return;

    const int64_t m_base = static_cast<int64_t>(blockIdx.y) * M_TILE;
    const int64_t K_blocks = K >> 7;    // K / 128
    const int64_t K_vec = K >> 4;       // K / 16 (uint4 stride)
    const int64_t n_block = n_base >> 7;

    const uint4* B_u4 = reinterpret_cast<const uint4*>(B);
    const uint4* A_u4 = reinterpret_cast<const uint4*>(A);

    float acc[M_TILE][ROWS_PER_WARP];
    #pragma unroll
    for (int mi = 0; mi < M_TILE; ++mi) {
        #pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; ++r) {
            acc[mi][r] = 0.0f;
        }
    }

    // Main K loop: each warp step covers 4 K-blocks (512 FP8 elements)
    for (int64_t kb = k_grp; kb < K_blocks; kb += 4) {
        const int64_t vec_off = (kb << 3) + lane_in_blk;  // kb * 8 + lane_in_blk
        const float sb = B_s[n_block * K_blocks + kb];

        // Load 4 rows of B (16 FP8 elements each)
        uint4 bv[ROWS_PER_WARP];
        #pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; ++r) {
            bv[r] = B_u4[(n_base + r) * K_vec + vec_off];
        }

        // Convert B once to FP32 registers (16 floats x 4 rows)
        float bf[ROWS_PER_WARP][16];
        #pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; ++r) {
            const uint32_t* w32 = reinterpret_cast<const uint32_t*>(&bv[r]);
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                uint32_t packed = w32[w];
                __half2 h0 = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(packed & 0xffffu), __NV_E4M3);
                __half2 h1 = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(packed >> 16), __NV_E4M3);
                float2 f0 = __half22float2(h0);
                float2 f1 = __half22float2(h1);
                bf[r][w * 4 + 0] = f0.x;
                bf[r][w * 4 + 1] = f0.y;
                bf[r][w * 4 + 2] = f1.x;
                bf[r][w * 4 + 3] = f1.y;
            }
        }

        // Accumulate across M_TILE tokens reusing B in registers
        #pragma unroll
        for (int mi = 0; mi < M_TILE; ++mi) {
            const int64_t m = m_base + mi;
            if (m >= M) continue;
            const float scale = A_s[m * K_blocks + kb] * sb;
            uint4 av = A_u4[m * K_vec + vec_off];
            const uint32_t* a32 = reinterpret_cast<const uint32_t*>(&av);

            float af[16];
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                uint32_t packed = a32[w];
                __half2 h0 = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(packed & 0xffffu), __NV_E4M3);
                __half2 h1 = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(packed >> 16), __NV_E4M3);
                float2 f0 = __half22float2(h0);
                float2 f1 = __half22float2(h1);
                af[w * 4 + 0] = f0.x;
                af[w * 4 + 1] = f0.y;
                af[w * 4 + 2] = f1.x;
                af[w * 4 + 3] = f1.y;
            }

            #pragma unroll
            for (int r = 0; r < ROWS_PER_WARP; ++r) {
                float dot = 0.0f;
                #pragma unroll
                for (int k = 0; k < 16; ++k) {
                    dot = fmaf(af[k], bf[r][k], dot);
                }
                acc[mi][r] = fmaf(dot, scale, acc[mi][r]);
            }
        }
    }

    // Full warp reduction across all 32 lanes (8 lanes/blk x 4 k_grps)
    #pragma unroll
    for (int mi = 0; mi < M_TILE; ++mi) {
        const int64_t m = m_base + mi;
        if (m >= M) continue;
        #pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; ++r) {
            float sum = warp_reduce_sum(acc[mi][r]);
            if (lane == 0) {
                C[m * N + n_base + r] = __float2bfloat16(sum);
            }
        }
    }
}

}  // namespace

void fp8_block_gemm_decode_cuda(
    const torch::Tensor& a,
    const torch::Tensor& a_scale,
    const torch::Tensor& b,
    const torch::Tensor& b_scale,
    torch::Tensor& out
) {
    LIGHTOPS_CHECK_INPUT(a);
    LIGHTOPS_CHECK_INPUT(a_scale);
    LIGHTOPS_CHECK_INPUT(b);
    LIGHTOPS_CHECK_INPUT(b_scale);
    LIGHTOPS_CHECK_INPUT(out);

    const int64_t M = a.size(0);
    const int64_t K = a.size(1);
    const int64_t N = b.size(0);
    TORCH_CHECK(b.size(1) == K && K % 128 == 0 && N % 128 == 0,
                "fp8_block_gemm_decode requires K % 128 == 0 and N % 128 == 0");
    if (M == 0) return;

    auto stream = get_current_cuda_stream();
    const auto* a_ptr = reinterpret_cast<const __nv_fp8_e4m3*>(a.data_ptr<at::Float8_e4m3fn>());
    const auto* b_ptr = reinterpret_cast<const __nv_fp8_e4m3*>(b.data_ptr<at::Float8_e4m3fn>());
    const float* as_ptr = a_scale.data_ptr<float>();
    const float* bs_ptr = b_scale.data_ptr<float>();
    auto* c_ptr = reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>());

    const unsigned int grid_n = static_cast<unsigned int>((N + 15) / 16);
    dim3 block(128);

    if (M == 1) {
        dim3 grid(grid_n, 1);
        fp8_block_gemm_decode_kernel<1><<<grid, block, 0, stream>>>(a_ptr, as_ptr, b_ptr, bs_ptr, c_ptr, M, N, K);
    } else if (M <= 4) {
        dim3 grid(grid_n, 1);
        fp8_block_gemm_decode_kernel<4><<<grid, block, 0, stream>>>(a_ptr, as_ptr, b_ptr, bs_ptr, c_ptr, M, N, K);
    } else {
        dim3 grid(grid_n, static_cast<unsigned int>((M + 7) / 8));
        fp8_block_gemm_decode_kernel<8><<<grid, block, 0, stream>>>(a_ptr, as_ptr, b_ptr, bs_ptr, c_ptr, M, N, K);
    }
    LIGHTOPS_CUDA_CHECK(cudaGetLastError());
}

}  // namespace lightops
