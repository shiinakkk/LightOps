#include "lightops/common.h"

#include <cuda_runtime.h>
#include <cstdint>

namespace lightops {

namespace {

__global__ void hicache_d2d_copy_pages_kernel(
    const uint8_t* __restrict__ src_pool,
    uint8_t* __restrict__ dst_pool,
    const int64_t* __restrict__ src_ids,
    const int64_t* __restrict__ dst_ids,
    int64_t num_pages,
    int64_t page_bytes
) {
    const int64_t p = blockIdx.x;
    if (p >= num_pages) return;

    const int64_t sid = src_ids[p];
    const int64_t did = dst_ids[p];
    if (sid < 0 || did < 0) return;

    const uint8_t* src = src_pool + sid * page_bytes;
    uint8_t* dst = dst_pool + did * page_bytes;

    if ((page_bytes & 15) == 0 && ((reinterpret_cast<uintptr_t>(src) & 15) == 0) &&
        ((reinterpret_cast<uintptr_t>(dst) & 15) == 0)) {
        const int64_t n_vec = page_bytes >> 4;
        const uint4* sv = reinterpret_cast<const uint4*>(src);
        uint4* dv = reinterpret_cast<uint4*>(dst);
        for (int64_t i = threadIdx.x; i < n_vec; i += blockDim.x) {
            dv[i] = sv[i];
        }
    } else {
        for (int64_t i = threadIdx.x; i < page_bytes; i += blockDim.x) {
            dst[i] = src[i];
        }
    }
}

}  // namespace

void hicache_dma_transfer_cuda(
    const torch::Tensor& src_pool,
    torch::Tensor& dst_pool,
    const torch::Tensor& src_page_ids,
    const torch::Tensor& dst_page_ids
) {
    LIGHTOPS_CHECK_CONTIGUOUS(src_pool);
    LIGHTOPS_CHECK_CONTIGUOUS(dst_pool);
    TORCH_CHECK(src_pool.dim() >= 1 && dst_pool.dim() >= 1, "Pools must have at least 1 dim");
    const int64_t page_bytes = src_pool.stride(0) * src_pool.element_size();
    TORCH_CHECK(dst_pool.stride(0) * dst_pool.element_size() == page_bytes,
                "src_pool and dst_pool must have identical bytes per page");
    const int64_t num_pages = src_page_ids.numel();
    TORCH_CHECK(dst_page_ids.numel() == num_pages, "page id lengths must match");
    if (num_pages == 0) return;

    auto stream = get_current_cuda_stream();

    // Fast path: D2D graph-safe coalesced GPU gather-scatter kernel
    if (src_pool.is_cuda() && dst_pool.is_cuda()) {
        auto s_ids = src_page_ids.to(src_pool.device(), torch::kInt64).contiguous();
        auto d_ids = dst_page_ids.to(src_pool.device(), torch::kInt64).contiguous();
        hicache_d2d_copy_pages_kernel<<<static_cast<unsigned int>(num_pages), 256, 0, stream>>>(
            reinterpret_cast<const uint8_t*>(src_pool.data_ptr()),
            reinterpret_cast<uint8_t*>(dst_pool.data_ptr()),
            s_ids.data_ptr<int64_t>(),
            d_ids.data_ptr<int64_t>(),
            num_pages,
            page_bytes
        );
        LIGHTOPS_CUDA_CHECK(cudaGetLastError());
        return;
    }

    // Tiered Host <-> Device DMA path: coalesce consecutive page runs into fewer cudaMemcpyAsync calls
    auto s_cpu = src_page_ids.to(torch::kCPU, torch::kInt64).contiguous();
    auto d_cpu = dst_page_ids.to(torch::kCPU, torch::kInt64).contiguous();
    const int64_t* sp = s_cpu.data_ptr<int64_t>();
    const int64_t* dp = d_cpu.data_ptr<int64_t>();

    const uint8_t* src_base = reinterpret_cast<const uint8_t*>(src_pool.data_ptr());
    uint8_t* dst_base = reinterpret_cast<uint8_t*>(dst_pool.data_ptr());

    int64_t i = 0;
    while (i < num_pages) {
        if (sp[i] < 0 || dp[i] < 0) {
            ++i;
            continue;
        }
        int64_t run = 1;
        while (i + run < num_pages && sp[i + run] == sp[i] + run && dp[i + run] == dp[i] + run) {
            ++run;
        }
        LIGHTOPS_CUDA_CHECK(cudaMemcpyAsync(
            dst_base + dp[i] * page_bytes,
            src_base + sp[i] * page_bytes,
            static_cast<size_t>(run * page_bytes),
            cudaMemcpyDefault,
            stream
        ));
        i += run;
    }
}

}  // namespace lightops
