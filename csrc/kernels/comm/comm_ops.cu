#include "lightops/common.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace lightops {

struct SymmPtrTable {
    uint64_t buf_ptrs[8];
    uint64_t sig_ptrs[8];
    uint64_t mcast_ptr;
};

__device__ __forceinline__ void symm_barrier_sys(
    const SymmPtrTable& tbl,
    int rank,
    int world_size,
    uint32_t slot_base
) {
    const int tid = threadIdx.x;
    if (tid < world_size) {
        uint32_t* remote_sig = reinterpret_cast<uint32_t*>(tbl.sig_ptrs[tid]) + slot_base + rank;
        uint32_t* local_sig = reinterpret_cast<uint32_t*>(tbl.sig_ptrs[rank]) + slot_base + tid;
        uint32_t dummy;
        asm volatile(
            "atom.release.sys.global.add.u32 %0, [%1], 1;"
            : "=r"(dummy)
            : "l"(remote_sig)
            : "memory"
        );
        uint32_t got = 0u;
        do {
            asm volatile(
                "atom.acquire.sys.global.cas.b32 %0, [%1], 1, 0;"
                : "=r"(got)
                : "l"(local_sig)
                : "memory"
            );
        } while (got != 1u);
    }
    __syncthreads();
}

// ============================================================================
// Native LightOps NVLink SymmMem / Blackwell NVLS Multicast 1-Shot AllReduce
// Appears cleanly as `lightops::light_allreduce_kernel` in Perfetto / Nsight!
// ============================================================================
template <bool USE_MULTIMEM>
__global__ void light_allreduce_kernel(
    SymmPtrTable tbl,
    __nv_bfloat16* __restrict__ out,
    int64_t n_vec,
    int rank,
    int world_size
) {
    const uint32_t pre_slot = static_cast<uint32_t>(blockIdx.x * world_size);
    const uint32_t post_slot = static_cast<uint32_t>((gridDim.x + blockIdx.x) * world_size);

    // 1. Pre-barrier: wait for all peers to finish writing their symm_buf
    symm_barrier_sys(tbl, rank, world_size, pre_slot);

    // 2. Vectorized 16B (8x BF16) reduction
    uint4* out_v = reinterpret_cast<uint4*>(out);
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < n_vec; idx += stride) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
        if constexpr (USE_MULTIMEM) {
            uint4 v;
            const uint64_t addr = tbl.mcast_ptr + static_cast<uint64_t>(idx) * 16ull;
            asm volatile(
                "multimem.ld_reduce.relaxed.sys.global.add.v4.bf16x2 {%0, %1, %2, %3}, [%4];"
                : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                : "l"(addr)
            );
            out_v[idx] = v;
            continue;
        }
#endif
        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        for (int p = 0; p < world_size; ++p) {
            uint4 pv = reinterpret_cast<const uint4*>(tbl.buf_ptrs[p])[idx];
            const __nv_bfloat16* bp = reinterpret_cast<const __nv_bfloat16*>(&pv);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                acc[k] += __bfloat162float(bp[k]);
            }
        }
        uint4 ov;
        __nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(&ov);
        #pragma unroll
        for (int k = 0; k < 8; ++k) ob[k] = __float2bfloat16_rn(acc[k]);
        out_v[idx] = ov;
    }

    // 3. Post-barrier: ensure all peers finished reading before symm_buf is reused
    __syncthreads();
    symm_barrier_sys(tbl, rank, world_size, post_slot);
}

namespace {

// Vectorized NVLink / P2P One-Shot BF16 AllReduce across up to 8 peer buffers.
// Each thread processes 8 BF16 elements (uint4 = 16 bytes) across W peers with FP32 accumulation.
struct PeerPtrTable {
    const void* ptrs[8];
};

template <typename T>
__global__ void p2p_allreduce_vec8_kernel(
    PeerPtrTable table,
    T* __restrict__ out,
    int64_t n_vec,
    int n_peers
) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n_vec) return;

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int p = 0; p < n_peers; ++p) {
        uint4 v = reinterpret_cast<const uint4*>(table.ptrs[p])[idx];
        const T* tp = reinterpret_cast<const T*>(&v);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            if constexpr (std::is_same_v<T, __nv_bfloat16>) {
                acc[k] += __bfloat162float(tp[k]);
            } else {
                acc[k] += __half2float(tp[k]);
            }
        }
    }
    uint4 res_v;
    T* rp = reinterpret_cast<T*>(&res_v);
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        if constexpr (std::is_same_v<T, __nv_bfloat16>) {
            rp[k] = __float2bfloat16_rn(acc[k]);
        } else {
            rp[k] = __float2half_rn(acc[k]);
        }
    }
    reinterpret_cast<uint4*>(out)[idx] = res_v;
}

template <typename T>
__global__ void p2p_allreduce_scalar_kernel(
    PeerPtrTable table,
    T* __restrict__ out,
    int64_t numel,
    int n_peers
) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= numel) return;

    float acc = 0.0f;
    for (int p = 0; p < n_peers; ++p) {
        const T* ptr = reinterpret_cast<const T*>(table.ptrs[p]);
        if constexpr (std::is_same_v<T, __nv_bfloat16>) {
            acc += __bfloat162float(ptr[idx]);
        } else if constexpr (std::is_same_v<T, __half>) {
            acc += __half2float(ptr[idx]);
        } else {
            acc += ptr[idx];
        }
    }
    if constexpr (std::is_same_v<T, __nv_bfloat16>) {
        out[idx] = __float2bfloat16_rn(acc);
    } else if constexpr (std::is_same_v<T, __half>) {
        out[idx] = __float2half_rn(acc);
    } else {
        out[idx] = acc;
    }
}

__global__ void ep_dispatch_scatter_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,          // [M, H]
    const int32_t* __restrict__ token_ids,        // [N_routed]
    __nv_bfloat16* __restrict__ out,              // [N_routed, H]
    int64_t N_routed,
    int64_t H
) {
    const int64_t r = blockIdx.x;
    if (r >= N_routed) return;
    const int32_t tok = token_ids[r];
    const __nv_bfloat16* src = x + static_cast<int64_t>(tok) * H;
    __nv_bfloat16* dst = out + r * H;

    if ((H & 7) == 0 && ((reinterpret_cast<uintptr_t>(src) & 15) == 0) &&
        ((reinterpret_cast<uintptr_t>(dst) & 15) == 0)) {
        const int64_t n_vec = H >> 3;
        const uint4* sv = reinterpret_cast<const uint4*>(src);
        uint4* dv = reinterpret_cast<uint4*>(dst);
        for (int64_t i = threadIdx.x; i < n_vec; i += blockDim.x) {
            dv[i] = sv[i];
        }
    } else {
        for (int64_t i = threadIdx.x; i < H; i += blockDim.x) {
            dst[i] = src[i];
        }
    }
}

__global__ void ep_combine_accum_bf16_kernel(
    const __nv_bfloat16* __restrict__ expert_out, // [N_routed, H]
    const int32_t* __restrict__ token_ids,        // [N_routed]
    const float* __restrict__ weights,            // [N_routed]
    float* __restrict__ acc_f32,                  // [M, H] (zero-initialized)
    int64_t N_routed,
    int64_t H
) {
    const int64_t r = blockIdx.x;
    if (r >= N_routed) return;
    const int32_t tok = token_ids[r];
    const float w = weights[r];
    const __nv_bfloat16* src = expert_out + r * H;
    float* dst = acc_f32 + static_cast<int64_t>(tok) * H;
    for (int64_t i = threadIdx.x; i < H; i += blockDim.x) {
        atomicAdd(dst + i, __bfloat162float(src[i]) * w);
    }
}

__global__ void f32_to_bf16_kernel(
    const float* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    int64_t numel
) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < numel) {
        dst[idx] = __float2bfloat16_rn(src[idx]);
    }
}

}  // namespace

void p2p_allreduce_cuda(
    const torch::Tensor& p0,
    const torch::Tensor& p1,
    c10::optional<torch::Tensor> p2,
    c10::optional<torch::Tensor> p3,
    c10::optional<torch::Tensor> p4,
    c10::optional<torch::Tensor> p5,
    c10::optional<torch::Tensor> p6,
    c10::optional<torch::Tensor> p7,
    torch::Tensor& out
) {
    LIGHTOPS_CHECK_INPUT(p0);
    LIGHTOPS_CHECK_INPUT(p1);
    LIGHTOPS_CHECK_INPUT(out);
    const int64_t numel = out.numel();
    if (numel == 0) return;

    PeerPtrTable table{};
    int n_peers = 0;
    auto push = [&](const torch::Tensor& t) {
        LIGHTOPS_CHECK_CUDA(t);
        LIGHTOPS_CHECK_CONTIGUOUS(t);
        TORCH_CHECK(t.numel() == numel && t.scalar_type() == out.scalar_type(),
                    "peer tensor dtype/numel mismatch");
        table.ptrs[n_peers++] = t.data_ptr();
    };
    push(p0);
    push(p1);
    if (p2.has_value()) push(*p2);
    if (p3.has_value()) push(*p3);
    if (p4.has_value()) push(*p4);
    if (p5.has_value()) push(*p5);
    if (p6.has_value()) push(*p6);
    if (p7.has_value()) push(*p7);

    auto stream = get_current_cuda_stream();
    constexpr int BLOCK = 256;

    if (out.scalar_type() == torch::kBFloat16 && (numel % 8 == 0)) {
        const int64_t n_vec = numel / 8;
        dim3 grid(static_cast<unsigned int>((n_vec + BLOCK - 1) / BLOCK));
        p2p_allreduce_vec8_kernel<__nv_bfloat16><<<grid, BLOCK, 0, stream>>>(
            table, reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()), n_vec, n_peers
        );
    } else if (out.scalar_type() == torch::kFloat16 && (numel % 8 == 0)) {
        const int64_t n_vec = numel / 8;
        dim3 grid(static_cast<unsigned int>((n_vec + BLOCK - 1) / BLOCK));
        p2p_allreduce_vec8_kernel<__half><<<grid, BLOCK, 0, stream>>>(
            table, reinterpret_cast<__half*>(out.data_ptr<at::Half>()), n_vec, n_peers
        );
    } else {
        dim3 grid(static_cast<unsigned int>((numel + BLOCK - 1) / BLOCK));
        if (out.scalar_type() == torch::kBFloat16) {
            p2p_allreduce_scalar_kernel<__nv_bfloat16><<<grid, BLOCK, 0, stream>>>(
                table, reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()), numel, n_peers
            );
        } else if (out.scalar_type() == torch::kFloat16) {
            p2p_allreduce_scalar_kernel<__half><<<grid, BLOCK, 0, stream>>>(
                table, reinterpret_cast<__half*>(out.data_ptr<at::Half>()), numel, n_peers
            );
        } else if (out.scalar_type() == torch::kFloat32) {
            p2p_allreduce_scalar_kernel<float><<<grid, BLOCK, 0, stream>>>(
                table, out.data_ptr<float>(), numel, n_peers
            );
        } else {
            TORCH_CHECK(false, "p2p_allreduce_cuda supports bf16, fp16, fp32");
        }
    }
    LIGHTOPS_CUDA_CHECK(cudaGetLastError());
}

void ep_dispatch_scatter_cuda(
    const torch::Tensor& x,
    const torch::Tensor& token_ids,
    torch::Tensor& out
) {
    LIGHTOPS_CHECK_INPUT(x);
    LIGHTOPS_CHECK_INPUT(token_ids);
    LIGHTOPS_CHECK_INPUT(out);
    const int64_t N = token_ids.numel();
    const int64_t H = x.size(1);
    if (N == 0) return;

    auto stream = get_current_cuda_stream();
    ep_dispatch_scatter_bf16_kernel<<<static_cast<unsigned int>(N), 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()),
        token_ids.data_ptr<int32_t>(),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
        N, H
    );
    LIGHTOPS_CUDA_CHECK(cudaGetLastError());
}

void ep_combine_reduce_cuda(
    const torch::Tensor& expert_out,
    const torch::Tensor& token_ids,
    const torch::Tensor& weights,
    torch::Tensor& scratch_f32,
    torch::Tensor& out
) {
    LIGHTOPS_CHECK_INPUT(expert_out);
    LIGHTOPS_CHECK_INPUT(token_ids);
    LIGHTOPS_CHECK_INPUT(weights);
    LIGHTOPS_CHECK_INPUT(scratch_f32);
    LIGHTOPS_CHECK_INPUT(out);

    scratch_f32.zero_();
    const int64_t N = token_ids.numel();
    const int64_t H = out.size(1);
    const int64_t numel = out.numel();
    auto stream = get_current_cuda_stream();

    if (N > 0) {
        ep_combine_accum_bf16_kernel<<<static_cast<unsigned int>(N), 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(expert_out.data_ptr<at::BFloat16>()),
            token_ids.data_ptr<int32_t>(),
            weights.data_ptr<float>(),
            scratch_f32.data_ptr<float>(),
            N, H
        );
    }
    if (numel > 0) {
        dim3 grid(static_cast<unsigned int>((numel + 255) / 256));
        f32_to_bf16_kernel<<<grid, 256, 0, stream>>>(
            scratch_f32.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
            numel
        );
    }
    LIGHTOPS_CUDA_CHECK(cudaGetLastError());
}

void light_allreduce_cuda(
    const std::vector<int64_t>& buf_ptrs,
    const std::vector<int64_t>& sig_ptrs,
    int64_t mcast_ptr,
    int64_t rank,
    int64_t world_size,
    torch::Tensor& out
) {
    LIGHTOPS_CHECK_INPUT(out);
    TORCH_CHECK(out.scalar_type() == torch::kBFloat16, "light_allreduce_cuda requires bfloat16");
    TORCH_CHECK(world_size >= 2 && world_size <= 8, "light_allreduce_cuda supports world_size in [2, 8]");
    const int64_t numel = out.numel();
    TORCH_CHECK((numel & 7) == 0, "light_allreduce_cuda requires numel % 8 == 0");
    if (numel == 0) return;

    SymmPtrTable tbl{};
    for (int64_t i = 0; i < world_size; ++i) {
        tbl.buf_ptrs[i] = static_cast<uint64_t>(buf_ptrs[i]);
        tbl.sig_ptrs[i] = static_cast<uint64_t>(sig_ptrs[i]);
    }
    tbl.mcast_ptr = static_cast<uint64_t>(mcast_ptr);

    const int64_t n_vec = numel >> 3;
    constexpr int BLOCK = 128;
    const int grid = static_cast<int>(std::min<int64_t>(32, std::max<int64_t>(1, (n_vec + BLOCK - 1) / BLOCK)));
    auto stream = get_current_cuda_stream();

    if (tbl.mcast_ptr != 0ull) {
        light_allreduce_kernel<true><<<grid, BLOCK, 0, stream>>>(
            tbl, reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
            n_vec, static_cast<int>(rank), static_cast<int>(world_size)
        );
    } else {
        light_allreduce_kernel<false><<<grid, BLOCK, 0, stream>>>(
            tbl, reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
            n_vec, static_cast<int>(rank), static_cast<int>(world_size)
        );
    }
    LIGHTOPS_CUDA_CHECK(cudaGetLastError());
}

}  // namespace lightops
