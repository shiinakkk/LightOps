#pragma once

#include <cstdint>
#include <cuda.h>
#include <cuda_runtime.h>

namespace lightops::blackwell {

__device__ __forceinline__ uint32_t smem_ptr_to_u32(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void prefetch_tma_desc(const CUtensorMap* desc) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("prefetch.tensormap [%0];\n" :: "l"(desc) : "memory");
#endif
}

__device__ __forceinline__ void mbarrier_init(uint64_t* bar, uint32_t arrive_count) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint32_t addr = smem_ptr_to_u32(bar);
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(addr), "r"(arrive_count) : "memory");
#endif
}

__device__ __forceinline__ void mbarrier_arrive_expect_tx(uint64_t* bar, uint32_t tx_bytes) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint32_t addr = smem_ptr_to_u32(bar);
    asm volatile(
        "mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;\n"
        :: "r"(addr), "r"(tx_bytes) : "memory"
    );
#endif
}

__device__ __forceinline__ void mbarrier_arrive(uint64_t* bar) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint32_t addr = smem_ptr_to_u32(bar);
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(addr) : "memory");
#endif
}

__device__ __forceinline__ void mbarrier_wait(uint64_t* bar, uint32_t phase) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint32_t addr = smem_ptr_to_u32(bar);
    asm volatile(
        "{\n"
        ".reg .pred P1;\n"
        "LAB_WAIT:\n"
        "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 P1, [%0], %1;\n"
        "@P1 bra.uni DONE;\n"
        "bra.uni LAB_WAIT;\n"
        "DONE:\n"
        "}\n"
        :: "r"(addr), "r"(phase) : "memory"
    );
#endif
}

__device__ __forceinline__ void tma_load_2d(
    void* smem_dst,
    const CUtensorMap* desc,
    uint64_t* bar,
    int32_t coord_x,
    int32_t coord_y
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint32_t dst = smem_ptr_to_u32(smem_dst);
    uint32_t mbar = smem_ptr_to_u32(bar);
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes"
        " [%0], [%1, {%3, %4}], [%2];\n"
        :: "r"(dst), "l"(desc), "r"(mbar), "r"(coord_x), "r"(coord_y)
        : "memory"
    );
#endif
}

__device__ __forceinline__ void tma_store_2d(
    const CUtensorMap* desc,
    const void* smem_src,
    int32_t coord_x,
    int32_t coord_y
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint32_t src = smem_ptr_to_u32(smem_src);
    asm volatile(
        "cp.async.bulk.tensor.2d.global.shared::cta.bulk_group"
        " [%0, {%2, %3}], [%1];\n"
        :: "l"(desc), "r"(src), "r"(coord_x), "r"(coord_y)
        : "memory"
    );
#endif
}

__device__ __forceinline__ void tma_store_commit_group() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
#endif
}

template <int N>
__device__ __forceinline__ void tma_store_wait_group() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("cp.async.bulk.wait_group.read %0;\n" :: "n"(N) : "memory");
#endif
}

__device__ __forceinline__ void fence_proxy_async_shared() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
#endif
}

}  // namespace lightops::blackwell
