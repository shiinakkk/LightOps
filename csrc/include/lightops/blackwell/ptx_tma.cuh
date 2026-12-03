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

__device__ __forceinline__ void fence_mbarrier_init_cluster() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void cp_async_mbarrier_arrive_noinc(uint64_t* bar) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint32_t addr = smem_ptr_to_u32(bar);
    asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" :: "r"(addr) : "memory");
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

__device__ __forceinline__ void tma_load_1d(
    void* smem_dst,
    const void* gmem_src,
    uint32_t bytes,
    uint64_t* bar
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint32_t dst = smem_ptr_to_u32(smem_dst);
    uint32_t mbar = smem_ptr_to_u32(bar);
    asm volatile(
        "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes"
        " [%0], [%1], %2, [%3];\n"
        :: "r"(dst), "l"(gmem_src), "r"(bytes), "r"(mbar)
        : "memory"
    );
#endif
}

// Blackwell (sm_100a/sm_103a) Hardware TMA 2D Gather4: loads 4 arbitrary rows x box_x
// directly from GMEM/L2 into SMEM with full hardware swizzling (e.g., SWIZZLE_128B).
__device__ __forceinline__ void tma_gather4_2d(
    void* smem_dst,
    const CUtensorMap* desc,
    uint64_t* bar,
    int32_t col_x,
    int32_t y0,
    int32_t y1,
    int32_t y2,
    int32_t y3
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    uint32_t dst = smem_ptr_to_u32(smem_dst);
    uint32_t mbar = smem_ptr_to_u32(bar);
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4.mbarrier::complete_tx::bytes"
        " [%0], [%1, {%3, %4, %5, %6, %7}], [%2];\n"
        :: "r"(dst), "l"(desc), "r"(mbar),
           "r"(col_x), "r"(y0), "r"(y1), "r"(y2), "r"(y3)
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

// SM90 / SM100 / SM103 Cluster & Distributed Shared Memory (DSMEM) primitives
__device__ __forceinline__ uint32_t cluster_cta_rank() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint32_t r;
    asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(r));
    return r;
#else
    return 0;
#endif
}

__device__ __forceinline__ void cluster_sync() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("barrier.cluster.arrive.aligned;\n"
                 "barrier.cluster.wait.aligned;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void* dsmem_map_ptr(void* local_smem_ptr, uint32_t peer_rank) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    void* peer_ptr;
    asm volatile("mapa.u64 %0, %1, %2;\n"
                 : "=l"(peer_ptr) : "l"(local_smem_ptr), "r"(peer_rank));
    return peer_ptr;
#else
    return local_smem_ptr;
#endif
}

__device__ __forceinline__ void mbarrier_arrive_remote(uint64_t* local_bar, uint32_t peer_rank) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint32_t local_addr = smem_ptr_to_u32(local_bar);
    uint32_t remote_addr;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n"
                 : "=r"(remote_addr) : "r"(local_addr), "r"(peer_rank));
    asm volatile("mbarrier.arrive.shared::cluster.b64 _, [%0];\n"
                 :: "r"(remote_addr) : "memory");
#endif
}

// Host TMA 2D Descriptor builders (reusable across FP8 GEMM, Grouped MoE, DSA Sparse MLA, KDA)
inline CUtensorMap make_tma_2d_fp8_swizzle128(
    const void* gmem_ptr, uint64_t dim_x_inner, uint64_t dim_y_outer, uint32_t box_x, uint32_t box_y
) {
    CUtensorMap map{};
    cuuint64_t global_dim[2] = {dim_x_inner, dim_y_outer};
    cuuint64_t global_stride[1] = {dim_x_inner};
    cuuint32_t box_dim[2] = {box_x, box_y};
    cuuint32_t elem_stride[2] = {1, 1};
    CUresult res = cuTensorMapEncodeTiled(
        &map, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<void*>(gmem_ptr),
        global_dim, global_stride, box_dim, elem_stride,
        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
        CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE
    );
    TORCH_CHECK(res == CUDA_SUCCESS, "cuTensorMapEncodeTiled (FP8) failed: ", static_cast<int>(res));
    return map;
}

inline CUtensorMap make_tma_2d_sf_u32(
    const void* gmem_ptr, uint64_t dim_mn_inner, uint64_t dim_ks_outer, uint32_t box_mn
) {
    CUtensorMap map{};
    cuuint64_t global_dim[2] = {dim_mn_inner, dim_ks_outer};
    cuuint64_t global_stride[1] = {dim_mn_inner * sizeof(uint32_t)};
    cuuint32_t box_dim[2] = {box_mn, 1};
    cuuint32_t elem_stride[2] = {1, 1};
    CUresult res = cuTensorMapEncodeTiled(
        &map, CU_TENSOR_MAP_DATA_TYPE_UINT32, 2, const_cast<void*>(gmem_ptr),
        global_dim, global_stride, box_dim, elem_stride,
        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
        CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE
    );
    TORCH_CHECK(res == CUDA_SUCCESS, "cuTensorMapEncodeTiled (SF) failed: ", static_cast<int>(res));
    return map;
}

inline CUtensorMap make_tma_2d_bf16_store(
    void* gmem_ptr, uint64_t N_inner, uint64_t M_outer, uint32_t box_n, uint32_t box_m
) {
    CUtensorMap map{};
    cuuint64_t global_dim[2] = {N_inner, M_outer};
    cuuint64_t global_stride[1] = {N_inner * sizeof(uint16_t)};
    cuuint32_t box_dim[2] = {box_n, box_m};
    cuuint32_t elem_stride[2] = {1, 1};
    CUresult res = cuTensorMapEncodeTiled(
        &map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, gmem_ptr,
        global_dim, global_stride, box_dim, elem_stride,
        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
        CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE
    );
    TORCH_CHECK(res == CUDA_SUCCESS, "cuTensorMapEncodeTiled (BF16 C) failed: ", static_cast<int>(res));
    return map;
}

inline CUtensorMap make_tma_2d_bf16_gather4_swizzle128(
    const void* gmem_ptr, uint64_t dim_x_inner, uint64_t dim_y_outer, uint32_t box_x = 64
) {
    CUtensorMap map{};
    cuuint64_t global_dim[2] = {dim_x_inner, dim_y_outer};
    cuuint64_t global_stride[1] = {dim_x_inner * 2ULL};
    cuuint32_t box_dim[2] = {box_x, 1};
    cuuint32_t elem_stride[2] = {1, 1};
    CUresult res = cuTensorMapEncodeTiled(
        &map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(gmem_ptr),
        global_dim, global_stride, box_dim, elem_stride,
        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
        CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE
    );
    TORCH_CHECK(res == CUDA_SUCCESS, "cuTensorMapEncodeTiled (BF16 gather4) failed: ", static_cast<int>(res));
    return map;
}

}  // namespace lightops::blackwell
