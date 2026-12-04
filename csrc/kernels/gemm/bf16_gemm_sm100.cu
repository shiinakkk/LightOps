#include "lightops/common.h"
#include "lightops/gemm_dispatch.cuh"
#include "lightops/warp_reduce.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace lightops {

__device__ __forceinline__ float bf16x8_dot_f32(uint4 a, uint4 b) {
    const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(&a);
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&b);
    float sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 af = __bfloat1622float2(a2[i]);
        float2 bf = __bfloat1622float2(b2[i]);
        sum = fmaf(af.x, bf.x, sum);
        sum = fmaf(af.y, bf.y, sum);
    }
    return sum;
}

// ============================================================================
// Unified Decode BF16 GEMM: lightops::light_gemm<KIND, M_FIXED>
//   - Bf16Wide   (N > 512, K > 128): 4 warps x 2 rows = 8 rows/CTA, 2x unrolled uint4
//   - Bf16Narrow (N <= 512, K >= 512): 1 CTA/row (256t/128t) for full SM saturation
//   - Bf16ShortK (K <= 128, N >= 64): 8 half-warps x 2 rows = 16 rows/CTA, 0 idle lanes
// ============================================================================
template <LightGemmKind KIND, int M_FIXED>
__global__ void light_gemm(
    const __nv_bfloat16* __restrict__ A,  // [M, K]
    const __nv_bfloat16* __restrict__ B,  // [N, K]
    __nv_bfloat16* __restrict__ C,        // [M, N]
    int64_t N,
    int64_t K
) {
    if constexpr (KIND == LightGemmKind::Bf16Wide) {
        constexpr int WARPS_PER_BLK = 4;
        constexpr int ROWS_PER_WARP = 2;
        constexpr int ROWS_PER_BLK = WARPS_PER_BLK * ROWS_PER_WARP;

        const int tid = threadIdx.x;
        const int wid = tid >> 5;
        const int lane = tid & 31;
        const int64_t n_base = static_cast<int64_t>(blockIdx.x) * ROWS_PER_BLK + wid * ROWS_PER_WARP;
        if (n_base >= N) return;
        const bool has_r1 = (n_base + 1) < N;

        const int64_t K_vec = K >> 3;
        const uint4* A_v = reinterpret_cast<const uint4*>(A);
        const uint4* B_v0 = reinterpret_cast<const uint4*>(B + n_base * K);
        const uint4* B_v1 = has_r1 ? reinterpret_cast<const uint4*>(B + (n_base + 1) * K) : B_v0;

        float acc0[M_FIXED];
        float acc1[M_FIXED];
        #pragma unroll
        for (int m = 0; m < M_FIXED; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }

        int64_t kv = lane;
        for (; kv + 32 < K_vec; kv += 64) {
            uint4 b0_a = __ldg(&B_v0[kv]);
            uint4 b0_b = __ldg(&B_v0[kv + 32]);
            uint4 b1_a = has_r1 ? __ldg(&B_v1[kv]) : b0_a;
            uint4 b1_b = has_r1 ? __ldg(&B_v1[kv + 32]) : b0_b;
            #pragma unroll
            for (int m = 0; m < M_FIXED; ++m) {
                uint4 av_a = __ldg(&A_v[m * K_vec + kv]);
                uint4 av_b = __ldg(&A_v[m * K_vec + kv + 32]);
                acc0[m] += bf16x8_dot_f32(av_a, b0_a) + bf16x8_dot_f32(av_b, b0_b);
                if (has_r1) acc1[m] += bf16x8_dot_f32(av_a, b1_a) + bf16x8_dot_f32(av_b, b1_b);
            }
        }
        for (; kv < K_vec; kv += 32) {
            uint4 b0 = __ldg(&B_v0[kv]);
            uint4 b1 = has_r1 ? __ldg(&B_v1[kv]) : b0;
            #pragma unroll
            for (int m = 0; m < M_FIXED; ++m) {
                uint4 av = __ldg(&A_v[m * K_vec + kv]);
                acc0[m] += bf16x8_dot_f32(av, b0);
                if (has_r1) acc1[m] += bf16x8_dot_f32(av, b1);
            }
        }

        #pragma unroll
        for (int m = 0; m < M_FIXED; ++m) {
            float s0 = warp_reduce_sum(acc0[m]);
            float s1 = has_r1 ? warp_reduce_sum(acc1[m]) : 0.0f;
            if (lane == 0) {
                C[m * N + n_base] = __float2bfloat16_rn(s0);
                if (has_r1) C[m * N + n_base + 1] = __float2bfloat16_rn(s1);
            }
        }
    } else if constexpr (KIND == LightGemmKind::Bf16Narrow) {
        const int64_t n = blockIdx.x;
        if (n >= N) return;
        const int tid = threadIdx.x;
        const int64_t K_vec = K >> 3;
        const uint4* A_v = reinterpret_cast<const uint4*>(A);
        const uint4* B_v = reinterpret_cast<const uint4*>(B + n * K);

        float acc[M_FIXED];
        #pragma unroll
        for (int m = 0; m < M_FIXED; ++m) acc[m] = 0.0f;

        for (int64_t kv = tid; kv < K_vec; kv += blockDim.x) {
            uint4 bv = __ldg(&B_v[kv]);
            #pragma unroll
            for (int m = 0; m < M_FIXED; ++m) {
                acc[m] += bf16x8_dot_f32(__ldg(&A_v[m * K_vec + kv]), bv);
            }
        }
        #pragma unroll
        for (int m = 0; m < M_FIXED; ++m) {
            float s = block_reduce_sum(acc[m]);
            if (tid == 0) C[m * N + n] = __float2bfloat16_rn(s);
        }
    } else {
        // LightGemmKind::Bf16ShortK (K <= 128)
        constexpr int HW_PER_BLK = 8;
        constexpr int ROWS_PER_HW = 2;
        constexpr int ROWS_PER_BLK = HW_PER_BLK * ROWS_PER_HW;

        const int tid = threadIdx.x;
        const int hw_id = tid >> 4;
        const int lane = tid & 15;
        const int64_t n_base = static_cast<int64_t>(blockIdx.x) * ROWS_PER_BLK + hw_id * ROWS_PER_HW;
        if (n_base >= N) return;
        const bool has_r1 = (n_base + 1) < N;

        const int64_t K_vec = K >> 3;
        const uint4* A_v = reinterpret_cast<const uint4*>(A);
        const uint4* B_v0 = reinterpret_cast<const uint4*>(B + n_base * K);
        const uint4* B_v1 = has_r1 ? reinterpret_cast<const uint4*>(B + (n_base + 1) * K) : B_v0;

        float acc0[M_FIXED];
        float acc1[M_FIXED];
        #pragma unroll
        for (int m = 0; m < M_FIXED; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }

        if (lane < K_vec) {
            uint4 b0 = __ldg(&B_v0[lane]);
            uint4 b1 = has_r1 ? __ldg(&B_v1[lane]) : b0;
            #pragma unroll
            for (int m = 0; m < M_FIXED; ++m) {
                uint4 av = __ldg(&A_v[m * K_vec + lane]);
                acc0[m] = bf16x8_dot_f32(av, b0);
                if (has_r1) acc1[m] = bf16x8_dot_f32(av, b1);
            }
        }

        #pragma unroll
        for (int m = 0; m < M_FIXED; ++m) {
            float s0 = acc0[m];
            float s1 = acc1[m];
            #pragma unroll
            for (int offset = 8; offset > 0; offset >>= 1) {
                s0 += __shfl_xor_sync(0xffffffffu, s0, offset, 16);
                if (has_r1) s1 += __shfl_xor_sync(0xffffffffu, s1, offset, 16);
            }
            if (lane == 0) {
                C[m * N + n_base] = __float2bfloat16_rn(s0);
                if (has_r1) C[m * N + n_base + 1] = __float2bfloat16_rn(s1);
            }
        }
    }
}

// Unified Tiled & Batched Head-wise BF16 GEMM: lightops::light_gemm<KIND>
template <LightGemmKind KIND>
__global__ void light_gemm(
    const __nv_bfloat16* __restrict__ A,
    const __nv_bfloat16* __restrict__ B,
    __nv_bfloat16* __restrict__ C,
    int64_t D0,  // M for Bf16Tiled, H for Bf16HeadNT
    int64_t N,
    int64_t K
) {
    if constexpr (KIND == LightGemmKind::Bf16Tiled) {
        const int64_t M = D0;
        constexpr int BM = 32, BN = 32, BK = 32;
        __shared__ __nv_bfloat16 sA[BM][BK + 1];
        __shared__ __nv_bfloat16 sB[BN][BK + 1];

        const int tx = threadIdx.x;
        const int ty = threadIdx.y;
        const int64_t m_base = static_cast<int64_t>(blockIdx.y) * BM;
        const int64_t n_col = static_cast<int64_t>(blockIdx.x) * BN + tx;
        float acc[4] = {0.f, 0.f, 0.f, 0.f};

        for (int64_t k0 = 0; k0 < K; k0 += BK) {
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                int row_a = ty * 4 + r;
                int64_t gm = m_base + row_a;
                int64_t gk = k0 + tx;
                sA[row_a][tx] = (gm < M && gk < K) ? A[gm * K + gk] : __float2bfloat16(0.0f);
                int64_t gn = static_cast<int64_t>(blockIdx.x) * BN + row_a;
                sB[row_a][tx] = (gn < N && gk < K) ? B[gn * K + gk] : __float2bfloat16(0.0f);
            }
            __syncthreads();
            #pragma unroll
            for (int k = 0; k < BK; ++k) {
                float bv = __bfloat162float(sB[tx][k]);
                #pragma unroll
                for (int r = 0; r < 4; ++r) acc[r] = fmaf(__bfloat162float(sA[ty * 4 + r][k]), bv, acc[r]);
            }
            __syncthreads();
        }
        if (n_col < N) {
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                int64_t gm = m_base + ty * 4 + r;
                if (gm < M) C[gm * N + n_col] = __float2bfloat16_rn(acc[r]);
            }
        }
    } else {
        // LightGemmKind::Bf16HeadNT: X[T, H, K] @ W[H, N, K]^T -> O[T, H, N]
        const int64_t H = D0;
        constexpr int ROWS_PER_WARP = 2;
        constexpr int ROWS_PER_BLK = 4 * ROWS_PER_WARP;
        const int tid = threadIdx.x;
        const int wid = tid >> 5;
        const int lane = tid & 31;
        const int64_t n_base = static_cast<int64_t>(blockIdx.x) * ROWS_PER_BLK + wid * ROWS_PER_WARP;
        const int64_t h = blockIdx.y;
        const int64_t t = blockIdx.z;
        if (n_base >= N) return;
        const bool has_r1 = (n_base + 1) < N;

        const int64_t K_vec = K >> 3;
        const uint4* xv = reinterpret_cast<const uint4*>(A + (t * H + h) * K);
        const uint4* wv0 = reinterpret_cast<const uint4*>(B + (h * N + n_base) * K);
        const uint4* wv1 = has_r1 ? reinterpret_cast<const uint4*>(B + (h * N + n_base + 1) * K) : wv0;

        float a0 = 0.0f, a1 = 0.0f;
        for (int64_t kv = lane; kv < K_vec; kv += 32) {
            uint4 xq = __ldg(&xv[kv]);
            a0 += bf16x8_dot_f32(xq, __ldg(&wv0[kv]));
            if (has_r1) a1 += bf16x8_dot_f32(xq, __ldg(&wv1[kv]));
        }
        float s0 = warp_reduce_sum(a0);
        float s1 = has_r1 ? warp_reduce_sum(a1) : 0.0f;
        if (lane == 0) {
            __nv_bfloat16* o_ptr = C + (t * H + h) * N + n_base;
            o_ptr[0] = __float2bfloat16_rn(s0);
            if (has_r1) o_ptr[1] = __float2bfloat16_rn(s1);
        }
    }
}

namespace {

template <int M_FIXED>
void dispatch_bf16_decode(
    const __nv_bfloat16* A,
    const __nv_bfloat16* B,
    __nv_bfloat16* C,
    int64_t N,
    int64_t K,
    cudaStream_t stream
) {
    if (K <= 128 && N >= 64) {
        dim3 grid(static_cast<unsigned int>((N + 15) / 16));
        light_gemm<LightGemmKind::Bf16ShortK, M_FIXED><<<grid, 128, 0, stream>>>(A, B, C, N, K);
    } else if (N <= 512 && K >= 512) {
        int threads = (K >= 2048) ? 256 : 128;
        light_gemm<LightGemmKind::Bf16Narrow, M_FIXED><<<static_cast<unsigned int>(N), threads, 0, stream>>>(A, B, C, N, K);
    } else {
        dim3 grid(static_cast<unsigned int>((N + 7) / 8));
        light_gemm<LightGemmKind::Bf16Wide, M_FIXED><<<grid, 128, 0, stream>>>(A, B, C, N, K);
    }
}

}  // namespace

void bf16_gemm_cuda(
    const torch::Tensor& a,
    const torch::Tensor& b,
    torch::Tensor& out
) {
    LIGHTOPS_CHECK_INPUT(a);
    LIGHTOPS_CHECK_INPUT(b);
    LIGHTOPS_CHECK_INPUT(out);
    TORCH_CHECK(a.scalar_type() == torch::kBFloat16 && b.scalar_type() == torch::kBFloat16,
                "bf16_gemm_cuda requires bfloat16");

    const int64_t M = a.size(0);
    const int64_t K = a.size(1);
    const int64_t N = b.size(0);
    TORCH_CHECK(b.size(1) == K && out.size(0) == M && out.size(1) == N,
                "bf16_gemm_cuda shape mismatch");
    if (M == 0 || N == 0) return;

    auto stream = get_current_cuda_stream();
    const auto* ap = reinterpret_cast<const __nv_bfloat16*>(a.data_ptr<at::BFloat16>());
    const auto* bp = reinterpret_cast<const __nv_bfloat16*>(b.data_ptr<at::BFloat16>());
    auto* cp = reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>());

    if ((K & 7) == 0 && M <= 8) {
        switch (M) {
            case 1: dispatch_bf16_decode<1>(ap, bp, cp, N, K, stream); break;
            case 2: dispatch_bf16_decode<2>(ap, bp, cp, N, K, stream); break;
            case 3: dispatch_bf16_decode<3>(ap, bp, cp, N, K, stream); break;
            case 4: dispatch_bf16_decode<4>(ap, bp, cp, N, K, stream); break;
            case 5: dispatch_bf16_decode<5>(ap, bp, cp, N, K, stream); break;
            case 6: dispatch_bf16_decode<6>(ap, bp, cp, N, K, stream); break;
            case 7: dispatch_bf16_decode<7>(ap, bp, cp, N, K, stream); break;
            case 8: dispatch_bf16_decode<8>(ap, bp, cp, N, K, stream); break;
        }
    } else {
        dim3 block(32, 8);
        dim3 grid(static_cast<unsigned int>((N + 31) / 32), static_cast<unsigned int>((M + 31) / 32));
        light_gemm<LightGemmKind::Bf16Tiled><<<grid, block, 0, stream>>>(ap, bp, cp, M, N, K);
    }
    LIGHTOPS_CUDA_CHECK(cudaGetLastError());
}

void bf16_head_gemm_nt_cuda(
    const torch::Tensor& x,
    const torch::Tensor& w,
    torch::Tensor& out
) {
    LIGHTOPS_CHECK_INPUT(x);
    LIGHTOPS_CHECK_INPUT(w);
    LIGHTOPS_CHECK_INPUT(out);
    const int64_t T = x.size(0);
    const int64_t H = x.size(1);
    const int64_t K = x.size(2);
    const int64_t N = w.size(1);
    TORCH_CHECK((K & 7) == 0, "bf16_head_gemm_nt_cuda requires K % 8 == 0");
    if (T == 0 || H == 0 || N == 0) return;

    dim3 grid(static_cast<unsigned int>((N + 7) / 8), static_cast<unsigned int>(H), static_cast<unsigned int>(T));
    light_gemm<LightGemmKind::Bf16HeadNT><<<grid, 128, 0, get_current_cuda_stream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(w.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
        H, N, K
    );
    LIGHTOPS_CUDA_CHECK(cudaGetLastError());
}

}  // namespace lightops
