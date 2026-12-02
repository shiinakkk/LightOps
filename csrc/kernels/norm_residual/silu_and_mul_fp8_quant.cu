#include "lightops/common.h"
#include "lightops/fp8_utils.cuh"
#include "lightops/warp_reduce.cuh"

#include <cuda_bf16.h>
#include <cuda_fp8.h>

namespace lightops {

namespace {

// One block processes one 1x128 group along the hidden dimension D for a single token row.
// Input:  gate_up [M, 2 * D] in bf16
// Output: out_fp8 [M, D] in float8_e4m3fn, out_scale [M, D / 128] in float32
__global__ void silu_and_mul_fp8_quant_kernel(
    const __nv_bfloat16* __restrict__ gate_up,
    __nv_fp8_e4m3* __restrict__ out_fp8,
    float* __restrict__ out_scale,
    int64_t D,
    int64_t num_groups
) {
    const int64_t row = blockIdx.y;
    const int64_t group = blockIdx.x;
    const int tid = threadIdx.x;  // 0..127

    const int64_t col = group * FP8_BLOCK_SIZE + tid;
    const __nv_bfloat16* row_ptr = gate_up + row * (2 * D);

    float g = __bfloat162float(row_ptr[col]);
    float u = __bfloat162float(row_ptr[D + col]);
    float y = silu_f32(g) * u;

    float amax = block_reduce_max(fabsf(y));
    __shared__ float s_scale;
    if (tid == 0) {
        s_scale = compute_fp8_e4m3_scale(amax);
        out_scale[row * num_groups + group] = s_scale;
    }
    __syncthreads();

    float inv_scale = 1.0f / s_scale;
    out_fp8[row * D + col] = float_to_fp8_e4m3_clamped(y * inv_scale);
}

}  // namespace

void silu_and_mul_fp8_quant_cuda(
    const torch::Tensor& gate_up,
    torch::Tensor& out_fp8,
    torch::Tensor& out_scale
) {
    LIGHTOPS_CHECK_INPUT(gate_up);
    LIGHTOPS_CHECK_INPUT(out_fp8);
    LIGHTOPS_CHECK_INPUT(out_scale);
    TORCH_CHECK(gate_up.scalar_type() == torch::kBFloat16, "gate_up must be bfloat16");
    TORCH_CHECK(gate_up.dim() == 2, "gate_up must be 2D [M, 2*D]");

    const int64_t M = gate_up.size(0);
    const int64_t D = gate_up.size(1) / 2;
    TORCH_CHECK(gate_up.size(1) == 2 * D && D % FP8_BLOCK_SIZE == 0,
                "D must be a multiple of 128");

    const int64_t num_groups = D / FP8_BLOCK_SIZE;
    if (M == 0) return;

    dim3 grid(static_cast<unsigned int>(num_groups), static_cast<unsigned int>(M));
    dim3 block(FP8_BLOCK_SIZE);

    silu_and_mul_fp8_quant_kernel<<<grid, block, 0, get_current_cuda_stream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(gate_up.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_fp8_e4m3*>(out_fp8.data_ptr<at::Float8_e4m3fn>()),
        out_scale.data_ptr<float>(),
        D,
        num_groups
    );
    LIGHTOPS_CUDA_CHECK(cudaGetLastError());
}

}  // namespace lightops
