#include "lightops/common.h"
#include "lightops/fp8_utils.cuh"
#include "lightops/gemm_dispatch.cuh"
#include "lightops/warp_reduce.cuh"

#include <cuda_bf16.h>
#include <cuda_fp8.h>

namespace lightops {

// Decode-specialized FP8 E4M3 1x128 / 128x128 block-scaled GEMM (NT layout: C = A @ B^T)
// Unified kernel name: lightops::light_gemm<LightGemmKind::Fp8BlockDecode, M_TILE>
// Zero-spill streaming 4-byte FP8 unpack + 2x K-unroll for M=1 + exact M=1/2/4/6/8 specialization!
template <LightGemmKind KIND, int M_TILE>
__global__ __launch_bounds__(128, 8) void light_gemm(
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
    constexpr int ROWS_PER_WARP = (M_TILE <= 4) ? 4 : 2;
    constexpr int ROWS_PER_BLK = WARPS_PER_BLK * ROWS_PER_WARP;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int lane_in_blk = lane & 7;   // 0..7 (16 bytes each = 128 FP8 elems)
    const int k_grp = lane >> 3;        // 0..3 (4 K-blocks per warp step)

    const int64_t n_base = static_cast<int64_t>(blockIdx.x) * ROWS_PER_BLK + wid * ROWS_PER_WARP;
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

    int64_t kb = k_grp;
    // 2x K-block software-pipelined unroll for all M_TILE (overlaps HBM loads with minimal registers!)
    for (; kb + 4 < K_blocks; kb += 8) {
        const int64_t kb0 = kb;
        const int64_t kb1 = kb + 4;
        const int64_t vec0 = (kb0 << 3) + lane_in_blk;
        const int64_t vec1 = (kb1 << 3) + lane_in_blk;

        const float sb0 = __ldg(&B_s[n_block * K_blocks + kb0]);
        const float sb1 = __ldg(&B_s[n_block * K_blocks + kb1]);
        uint4 bv0[ROWS_PER_WARP], bv1[ROWS_PER_WARP];
        #pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; ++r) {
            bv0[r] = __ldg(&B_u4[(n_base + r) * K_vec + vec0]);
            bv1[r] = __ldg(&B_u4[(n_base + r) * K_vec + vec1]);
        }

        #pragma unroll
        for (int mi = 0; mi < M_TILE; ++mi) {
            const int64_t m = m_base + mi;
            if (m >= M) continue;
            const uint4 av0 = __ldg(&A_u4[m * K_vec + vec0]);
            const uint4 av1 = __ldg(&A_u4[m * K_vec + vec1]);
            const float sc0 = __ldg(&A_s[m * K_blocks + kb0]) * sb0;
            const float sc1 = __ldg(&A_s[m * K_blocks + kb1]) * sb1;

            const uint32_t* a32_0 = reinterpret_cast<const uint32_t*>(&av0);
            const uint32_t* a32_1 = reinterpret_cast<const uint32_t*>(&av1);
            float d0[ROWS_PER_WARP], d1[ROWS_PER_WARP];
            #pragma unroll
            for (int r = 0; r < ROWS_PER_WARP; ++r) { d0[r] = 0.0f; d1[r] = 0.0f; }

            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                const float4 af0 = fp8x4_e4m3_to_float4(a32_0[w]);
                const float4 af1 = fp8x4_e4m3_to_float4(a32_1[w]);
                #pragma unroll
                for (int r = 0; r < ROWS_PER_WARP; ++r) {
                    const uint32_t* b32_0 = reinterpret_cast<const uint32_t*>(&bv0[r]);
                    const uint32_t* b32_1 = reinterpret_cast<const uint32_t*>(&bv1[r]);
                    const float4 bf0 = fp8x4_e4m3_to_float4(b32_0[w]);
                    const float4 bf1 = fp8x4_e4m3_to_float4(b32_1[w]);
                    d0[r] = fmaf(af0.x, bf0.x, d0[r]);
                    d0[r] = fmaf(af0.y, bf0.y, d0[r]);
                    d0[r] = fmaf(af0.z, bf0.z, d0[r]);
                    d0[r] = fmaf(af0.w, bf0.w, d0[r]);
                    d1[r] = fmaf(af1.x, bf1.x, d1[r]);
                    d1[r] = fmaf(af1.y, bf1.y, d1[r]);
                    d1[r] = fmaf(af1.z, bf1.z, d1[r]);
                    d1[r] = fmaf(af1.w, bf1.w, d1[r]);
                }
            }
            #pragma unroll
            for (int r = 0; r < ROWS_PER_WARP; ++r) {
                acc[mi][r] = fmaf(d0[r], sc0, acc[mi][r]);
                acc[mi][r] = fmaf(d1[r], sc1, acc[mi][r]);
            }
        }
    }

    // Main / tail K loop: streaming 4-byte FP8 unpack (low registers, zero spill!)
    for (; kb < K_blocks; kb += 4) {
        const int64_t vec_off = (kb << 3) + lane_in_blk;
        const float sb = __ldg(&B_s[n_block * K_blocks + kb]);

        uint4 bv[ROWS_PER_WARP];
        #pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; ++r) {
            bv[r] = __ldg(&B_u4[(n_base + r) * K_vec + vec_off]);
        }

        uint4 av[M_TILE];
        float sc[M_TILE];
        #pragma unroll
        for (int mi = 0; mi < M_TILE; ++mi) {
            const int64_t m = m_base + mi;
            if (m < M) {
                av[mi] = __ldg(&A_u4[m * K_vec + vec_off]);
                sc[mi] = __ldg(&A_s[m * K_blocks + kb]) * sb;
            } else {
                av[mi] = make_uint4(0u, 0u, 0u, 0u);
                sc[mi] = 0.0f;
            }
        }

        float dot[M_TILE][ROWS_PER_WARP];
        #pragma unroll
        for (int mi = 0; mi < M_TILE; ++mi) {
            #pragma unroll
            for (int r = 0; r < ROWS_PER_WARP; ++r) {
                dot[mi][r] = 0.0f;
            }
        }

        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            float4 bf[ROWS_PER_WARP];
            #pragma unroll
            for (int r = 0; r < ROWS_PER_WARP; ++r) {
                bf[r] = fp8x4_e4m3_to_float4(reinterpret_cast<const uint32_t*>(&bv[r])[w]);
            }
            #pragma unroll
            for (int mi = 0; mi < M_TILE; ++mi) {
                const float4 af = fp8x4_e4m3_to_float4(reinterpret_cast<const uint32_t*>(&av[mi])[w]);
                #pragma unroll
                for (int r = 0; r < ROWS_PER_WARP; ++r) {
                    dot[mi][r] = fmaf(af.x, bf[r].x, dot[mi][r]);
                    dot[mi][r] = fmaf(af.y, bf[r].y, dot[mi][r]);
                    dot[mi][r] = fmaf(af.z, bf[r].z, dot[mi][r]);
                    dot[mi][r] = fmaf(af.w, bf[r].w, dot[mi][r]);
                }
            }
        }

        #pragma unroll
        for (int mi = 0; mi < M_TILE; ++mi) {
            #pragma unroll
            for (int r = 0; r < ROWS_PER_WARP; ++r) {
                acc[mi][r] = fmaf(dot[mi][r], sc[mi], acc[mi][r]);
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
                C[m * N + n_base + r] = __float2bfloat16_rn(sum);
            }
        }
    }
}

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

    const unsigned int grid_n16 = static_cast<unsigned int>((N + 15) / 16);
    const unsigned int grid_n8 = static_cast<unsigned int>((N + 7) / 8);
    dim3 block(128);

    if (M == 1) {
        light_gemm<LightGemmKind::Fp8BlockDecode, 1><<<dim3(grid_n16, 1), block, 0, stream>>>(a_ptr, as_ptr, b_ptr, bs_ptr, c_ptr, M, N, K);
    } else if (M == 2) {
        light_gemm<LightGemmKind::Fp8BlockDecode, 2><<<dim3(grid_n16, 1), block, 0, stream>>>(a_ptr, as_ptr, b_ptr, bs_ptr, c_ptr, M, N, K);
    } else if (M <= 4) {
        light_gemm<LightGemmKind::Fp8BlockDecode, 4><<<dim3(grid_n16, 1), block, 0, stream>>>(a_ptr, as_ptr, b_ptr, bs_ptr, c_ptr, M, N, K);
    } else if (M == 6) {
        light_gemm<LightGemmKind::Fp8BlockDecode, 6><<<dim3(grid_n8, 1), block, 0, stream>>>(a_ptr, as_ptr, b_ptr, bs_ptr, c_ptr, M, N, K);
    } else {
        light_gemm<LightGemmKind::Fp8BlockDecode, 8><<<dim3(grid_n8, static_cast<unsigned int>((M + 7) / 8)), block, 0, stream>>>(a_ptr, as_ptr, b_ptr, bs_ptr, c_ptr, M, N, K);
    }
    LIGHTOPS_CUDA_CHECK(cudaGetLastError());
}

}  // namespace lightops
