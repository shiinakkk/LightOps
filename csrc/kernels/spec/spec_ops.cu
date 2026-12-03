#include "lightops/common.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cfloat>

namespace lightops {

namespace {

template <typename T>
__device__ __forceinline__ float spec_to_float(T v);

template <>
__device__ __forceinline__ float spec_to_float<__nv_bfloat16>(__nv_bfloat16 v) {
    return __bfloat162float(v);
}
template <>
__device__ __forceinline__ float spec_to_float<__half>(__half v) {
    return __half2float(v);
}
template <>
__device__ __forceinline__ float spec_to_float<float>(float v) {
    return v;
}

__device__ __forceinline__ void warp_argmax(float& val, int32_t& idx) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        float ov = __shfl_xor_sync(0xffffffff, val, offset);
        int32_t oi = __shfl_xor_sync(0xffffffff, idx, offset);
        if (ov > val || (ov == val && oi < idx)) {
            val = ov;
            idx = oi;
        }
    }
}

template <int BLOCK_THREADS = 256>
__device__ __forceinline__ void block_argmax(float& val, int32_t& idx) {
    __shared__ float s_val[BLOCK_THREADS / 32];
    __shared__ int32_t s_idx[BLOCK_THREADS / 32];
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    warp_argmax(val, idx);
    if (lane == 0) {
        s_val[wid] = val;
        s_idx[wid] = idx;
    }
    __syncthreads();
    if (wid == 0) {
        constexpr int NW = BLOCK_THREADS / 32;
        val = (lane < NW) ? s_val[lane] : -FLT_MAX;
        idx = (lane < NW) ? s_idx[lane] : INT32_MAX;
        warp_argmax(val, idx);
    }
}

// Stage 1: Split-V argmax across SMs so B=1, V=154880 saturates GB300 memory BW
template <typename T, int NUM_SPLITS = 32, int BLOCK_THREADS = 256>
__global__ void argmax_split_v_stage1_kernel(
    const T* __restrict__ logits,     // [M, V]
    float* __restrict__ partial_val,  // [M, NUM_SPLITS]
    int32_t* __restrict__ partial_idx,// [M, NUM_SPLITS]
    int64_t V
) {
    const int64_t row = blockIdx.x;
    const int split = blockIdx.y;
    const int64_t chunk = (V + NUM_SPLITS - 1) / NUM_SPLITS;
    const int64_t start = static_cast<int64_t>(split) * chunk;
    const int64_t end = min(V, start + chunk);

    const T* row_ptr = logits + row * V;
    float best_v = -FLT_MAX;
    int32_t best_i = INT32_MAX;

    for (int64_t i = start + threadIdx.x; i < end; i += BLOCK_THREADS) {
        float fv = spec_to_float<T>(row_ptr[i]);
        int32_t idx_i = static_cast<int32_t>(i);
        if (fv > best_v || (fv == best_v && idx_i < best_i)) {
            best_v = fv;
            best_i = idx_i;
        }
    }

    block_argmax<BLOCK_THREADS>(best_v, best_i);
    if (threadIdx.x == 0) {
        partial_val[row * NUM_SPLITS + split] = best_v;
        partial_idx[row * NUM_SPLITS + split] = best_i;
    }
}

template <int NUM_SPLITS = 32>
__global__ void argmax_split_v_stage2_kernel(
    const float* __restrict__ partial_val,
    const int32_t* __restrict__ partial_idx,
    int32_t* __restrict__ out
) {
    const int64_t row = blockIdx.x;
    const int lane = threadIdx.x;
    float v = (lane < NUM_SPLITS) ? partial_val[row * NUM_SPLITS + lane] : -FLT_MAX;
    int32_t idx = (lane < NUM_SPLITS) ? partial_idx[row * NUM_SPLITS + lane] : INT32_MAX;
    warp_argmax(v, idx);
    if (lane == 0) {
        out[row] = idx;
    }
}

__global__ void mtp_greedy_accept_grid_kernel(
    const int32_t* __restrict__ draft_ids,
    const int32_t* __restrict__ target_toks,
    int32_t* __restrict__ out_tokens,
    int32_t* __restrict__ out_accept_lens,
    int32_t* __restrict__ out_bonus_tokens,
    int64_t B,
    int64_t K_draft
) {
    const int64_t b = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (b >= B) return;
    int32_t matched = 0;
    bool still_ok = true;
    const int32_t* d_row = draft_ids + b * K_draft;
    const int32_t* t_row = target_toks + b * (K_draft + 1);
    int32_t* o_row = out_tokens + b * (K_draft + 1);

    for (int64_t i = 0; i < K_draft; ++i) {
        const int32_t d = d_row[i];
        if (still_ok && d == t_row[i]) {
            o_row[i] = d;
            matched += 1;
        } else {
            still_ok = false;
            o_row[i] = -1;
        }
    }
    o_row[K_draft] = -1;

    const int32_t bonus = t_row[matched];
    o_row[matched] = bonus;
    out_accept_lens[b] = matched + 1;
    out_bonus_tokens[b] = bonus;
}

template <typename T>
void launch_argmax_2d(
    const T* logits_ptr,
    int64_t M,
    int64_t V,
    float* tmp_val,
    int32_t* tmp_idx,
    int32_t* out_idx,
    cudaStream_t stream
) {
    constexpr int NUM_SPLITS = 32;
    dim3 g1(static_cast<unsigned int>(M), NUM_SPLITS);
    argmax_split_v_stage1_kernel<T, NUM_SPLITS, 256><<<g1, 256, 0, stream>>>(
        logits_ptr, tmp_val, tmp_idx, V
    );
    argmax_split_v_stage2_kernel<NUM_SPLITS><<<static_cast<unsigned int>(M), 32, 0, stream>>>(
        tmp_val, tmp_idx, out_idx
    );
}

}  // namespace

void sample_argmax_cuda(
    const torch::Tensor& logits,
    torch::Tensor& scratch_val,
    torch::Tensor& scratch_idx,
    torch::Tensor& out
) {
    LIGHTOPS_CHECK_INPUT(logits);
    LIGHTOPS_CHECK_INPUT(scratch_val);
    LIGHTOPS_CHECK_INPUT(scratch_idx);
    LIGHTOPS_CHECK_INPUT(out);
    const int64_t M = logits.size(0);
    const int64_t V = logits.size(1);
    if (M == 0) return;

    auto stream = get_current_cuda_stream();
    float* tv = scratch_val.data_ptr<float>();
    int32_t* ti = scratch_idx.data_ptr<int32_t>();
    int32_t* op = out.data_ptr<int32_t>();

    if (logits.scalar_type() == torch::kBFloat16) {
        launch_argmax_2d(
            reinterpret_cast<const __nv_bfloat16*>(logits.data_ptr<at::BFloat16>()),
            M, V, tv, ti, op, stream
        );
    } else if (logits.scalar_type() == torch::kFloat16) {
        launch_argmax_2d(
            reinterpret_cast<const __half*>(logits.data_ptr<at::Half>()),
            M, V, tv, ti, op, stream
        );
    } else if (logits.scalar_type() == torch::kFloat32) {
        launch_argmax_2d(logits.data_ptr<float>(), M, V, tv, ti, op, stream);
    } else {
        TORCH_CHECK(false, "sample_argmax_cuda supports bf16, fp16, fp32");
    }
    LIGHTOPS_CUDA_CHECK(cudaGetLastError());
}

void mtp_verify_greedy_cuda(
    const torch::Tensor& draft_ids,
    const torch::Tensor& target_logits,
    torch::Tensor& scratch_val,
    torch::Tensor& scratch_idx,
    torch::Tensor& scratch_tok,
    torch::Tensor& out_tokens,
    torch::Tensor& out_accept_lens,
    torch::Tensor& out_bonus_tokens
) {
    LIGHTOPS_CHECK_INPUT(draft_ids);
    LIGHTOPS_CHECK_INPUT(target_logits);
    LIGHTOPS_CHECK_INPUT(out_tokens);
    LIGHTOPS_CHECK_INPUT(out_accept_lens);
    LIGHTOPS_CHECK_INPUT(out_bonus_tokens);

    const int64_t B = draft_ids.size(0);
    const int64_t K_draft = draft_ids.size(1);
    const int64_t V = target_logits.size(2);
    if (B == 0) return;

    auto flat_logits = target_logits.view({B * (K_draft + 1), V});
    sample_argmax_cuda(flat_logits, scratch_val, scratch_idx, scratch_tok);

    auto stream = get_current_cuda_stream();
    dim3 block(64);
    dim3 grid(static_cast<unsigned int>((B + 63) / 64));
    mtp_greedy_accept_grid_kernel<<<grid, block, 0, stream>>>(
        draft_ids.data_ptr<int32_t>(),
        scratch_tok.data_ptr<int32_t>(),
        out_tokens.data_ptr<int32_t>(),
        out_accept_lens.data_ptr<int32_t>(),
        out_bonus_tokens.data_ptr<int32_t>(),
        B,
        K_draft
    );
    LIGHTOPS_CUDA_CHECK(cudaGetLastError());
}

}  // namespace lightops
