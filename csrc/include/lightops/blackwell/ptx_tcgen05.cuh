#pragma once

#include <cstdint>
#include "lightops/blackwell/ptx_tma.cuh"

namespace lightops::blackwell {

// SM100 / SM103 (Blackwell) UMMA Shared Memory Descriptor (64-bit)
// Layout type encoding (PTX ISA 8.7+):
//   0 = SWIZZLE_NONE, 1 = SWIZZLE_128B_ATOM_32B, 2 = SWIZZLE_128B, 4 = SWIZZLE_64B, 6 = SWIZZLE_32B
enum class UmmaSwizzle : uint8_t {
    NONE = 0,
    SWIZZLE_128B_BASE32B = 1,
    SWIZZLE_128B = 2,
    SWIZZLE_64B = 4,
    SWIZZLE_32B = 6,
};

__device__ __forceinline__ uint64_t make_umma_smem_desc(
    const void* smem_ptr,
    uint32_t lbo_bytes,
    uint32_t sbo_bytes,
    UmmaSwizzle swizzle = UmmaSwizzle::SWIZZLE_128B
) {
    uint64_t addr = static_cast<uint64_t>(smem_ptr_to_u32(smem_ptr) >> 4) & 0x3fffULL;
    uint64_t lbo = static_cast<uint64_t>(lbo_bytes >> 4) & 0x3fffULL;
    uint64_t sbo = static_cast<uint64_t>(sbo_bytes >> 4) & 0x3fffULL;
    uint64_t version = 1ULL;  // SM100+ descriptor version
    uint64_t layout = static_cast<uint64_t>(swizzle) & 0x7ULL;
    return addr | (lbo << 16) | (sbo << 32) | (version << 46) | (layout << 61);
}

// SM100 / SM103 Block-Scaled MXF8 Instruction Descriptor (32-bit)
// A=E4M3 (0), B=E4M3 (0), K-major A & B (0,0), Scale=UE8M0 (1 << 23), K=32 (0)
__device__ __host__ __forceinline__ constexpr uint32_t make_umma_idesc_mxf8(
    uint32_t M,
    uint32_t N,
    uint32_t a_sf_id,
    uint32_t b_sf_id
) {
    return ((b_sf_id & 3u) << 4)
         | (((N >> 3) & 0x3fu) << 17)
         | (1u << 23)
         | (((M >> 4) & 0x1fu) << 24)
         | ((a_sf_id & 3u) << 29);
}

__device__ __forceinline__ bool elect_one_sync() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint32_t pred = 0;
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "elect.sync _|p, 0xffffffff;\n"
        "selp.b32 %0, 1, 0, p;\n"
        "}\n"
        : "=r"(pred)
    );
    return pred != 0;
#else
    return (threadIdx.x & 31) == 0;
#endif
}

// SMEM descriptor for tcgen05.cp (UTCCP): SWIZZLE_NONE, SBO = 8 * 16 = 128B, LBO = 0
__device__ __forceinline__ uint64_t make_utccp_sf_desc(const void* smem_ptr) {
    return make_umma_smem_desc(smem_ptr, 0, 128, UmmaSwizzle::NONE);
}

// Warp-level 128-element u32 SMEM transpose required before tcgen05.cp.32x128b.warpx4
__device__ __forceinline__ void utccp_warp_transpose(uint32_t* smem_ptr, int lane) {
    uint32_t v0 = smem_ptr[0 * 32 + lane];
    uint32_t v1 = smem_ptr[1 * 32 + lane];
    uint32_t v2 = smem_ptr[2 * 32 + lane];
    uint32_t v3 = smem_ptr[3 * 32 + lane];
    __syncwarp();
    reinterpret_cast<uint4*>(smem_ptr)[lane] = make_uint4(v0, v1, v2, v3);
}

// Allocate / deallocate Tensor Memory (TMEM) columns for 1-SM CTA group (Blackwell tcgen05)
__device__ __forceinline__ void tmem_alloc_1sm(uint32_t* smem_tmem_addr, uint32_t num_cols) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    uint32_t dst = smem_ptr_to_u32(smem_tmem_addr);
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;\n"
                 :: "r"(dst), "r"(num_cols) : "memory");
#endif
}

__device__ __forceinline__ void tmem_dealloc_1sm(uint32_t tmem_addr, uint32_t num_cols) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;\n"
                 :: "r"(tmem_addr), "r"(num_cols) : "memory");
#endif
}

__device__ __forceinline__ void tmem_relinquish_alloc_permit_1sm() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;\n" ::: "memory");
#endif
}

// Copy scale factors from SMEM into TMEM (UTCCP: 32x128b x 4 warps = 128 x 32b = 4 UE8M0 bytes/row)
__device__ __forceinline__ void tcgen05_cp_sf_1sm(uint32_t tmem_col, uint64_t smem_sf_desc) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;\n"
                 :: "r"(tmem_col), "l"(smem_sf_desc) : "memory");
#endif
}

// SM100 / SM103 BF16/FP16 UMMA Instruction Descriptor (32-bit, kind::f16 -> FP32 accum)
__device__ __host__ __forceinline__ constexpr uint32_t make_umma_idesc_bf16(
    uint32_t M,
    uint32_t N,
    bool a_trans = false,
    bool b_trans = false
) {
    return (1u << 4)                     // D = FP32
         | (1u << 7)                     // A = BF16
         | (1u << 10)                    // B = BF16
         | (a_trans ? (1u << 15) : 0u)   // A M-major (transposed)
         | (b_trans ? (1u << 16) : 0u)   // B N-major (transposed)
         | (((N >> 3) & 0x3fu) << 17)
         | (((M >> 4) & 0x1fu) << 24);
}

// BF16/FP16 UMMA (1-SM CTA group, kind::f16)
__device__ __forceinline__ void tcgen05_mma_f16_1sm(
    uint32_t tmem_c,
    uint64_t desc_a,
    uint64_t desc_b,
    uint32_t idesc,
    uint32_t accum_enable
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    asm volatile(
        "{\n\t"
        ".reg .pred p;\n\t"
        "setp.ne.b32 p, %4, 0;\n\t"
        "tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p;\n\t"
        "}\n"
        :: "r"(tmem_c), "l"(desc_a), "l"(desc_b), "r"(idesc), "r"(accum_enable)
        : "memory"
    );
#endif
}

// BF16/FP16 UMMA (1-SM CTA group, kind::f16, A in TMEM, B in SMEM)
__device__ __forceinline__ void tcgen05_mma_f16_1sm_ts(
    uint32_t tmem_c,
    uint32_t tmem_a,
    uint64_t desc_b,
    uint32_t idesc,
    uint32_t accum_enable
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    asm volatile(
        "{\n\t"
        ".reg .pred p;\n\t"
        "setp.ne.b32 p, %4, 0;\n\t"
        "tcgen05.mma.cta_group::1.kind::f16 [%0], [%1], %2, %3, p;\n\t"
        "}\n"
        :: "r"(tmem_c), "r"(tmem_a), "l"(desc_b), "r"(idesc), "r"(accum_enable)
        : "memory"
    );
#endif
}

// Weight-Stationary BF16/FP16 UMMA (1-SM CTA group, kind::f16 -> FP32 accum, N/2 TMEM cols across DP 0..31 & 64..95)
__device__ __forceinline__ void tcgen05_mma_ws_f16_1sm(
    uint32_t tmem_c,
    uint64_t desc_a,
    uint64_t desc_b,
    uint32_t idesc,
    uint32_t accum_enable
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    asm volatile(
        "{\n\t"
        ".reg .pred p;\n\t"
        "setp.ne.b32 p, %4, 0;\n\t"
        "tcgen05.mma.ws.cta_group::1.kind::f16 [%0], %1, %2, %3, p;\n\t"
        "}\n"
        :: "r"(tmem_c), "l"(desc_a), "l"(desc_b), "r"(idesc), "r"(accum_enable)
        : "memory"
    );
#endif
}

// SM100 / SM103 Unscaled FP8 E4M3 UMMA Instruction Descriptor (kind::f8f6f4 -> FP32 accum)
__device__ __host__ __forceinline__ constexpr uint32_t make_umma_idesc_f8e4m3(
    uint32_t M,
    uint32_t N
) {
    return (1u << 4)                     // D = FP32
         | (((N >> 3) & 0x3fu) << 17)
         | (((M >> 4) & 0x1fu) << 24);
}

// Unscaled FP8/FP6/FP4 UMMA (1-SM CTA group, exact FP32 accumulation per K-block)
__device__ __forceinline__ void tcgen05_mma_f8_1sm(
    uint32_t tmem_c,
    uint64_t desc_a,
    uint64_t desc_b,
    uint32_t idesc,
    uint32_t accum_enable
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    asm volatile(
        "{\n\t"
        ".reg .pred p;\n\t"
        "setp.ne.b32 p, %4, 0;\n\t"
        "tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], %1, %2, %3, p;\n\t"
        "}\n"
        :: "r"(tmem_c), "l"(desc_a), "l"(desc_b), "r"(idesc), "r"(accum_enable)
        : "memory"
    );
#endif
}

// Block-scaled FP8/FP6/FP4 UMMA (1-SM CTA group)
__device__ __forceinline__ void tcgen05_mma_mxf8_1sm(
    uint32_t tmem_c,
    uint64_t desc_a,
    uint64_t desc_b,
    uint32_t idesc,
    uint32_t tmem_sfa,
    uint32_t tmem_sfb,
    uint32_t accum_enable
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    asm volatile(
        "{\n\t"
        ".reg .pred p;\n\t"
        "setp.ne.b32 p, %6, 0;\n\t"
        "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0], %1, %2, %3, [%4], [%5], p;\n\t"
        "}\n"
        :: "r"(tmem_c), "l"(desc_a), "l"(desc_b), "r"(idesc),
           "r"(tmem_sfa), "r"(tmem_sfb), "r"(accum_enable)
        : "memory"
    );
#endif
}

// Commit pending tcgen05 operations to an mbarrier
__device__ __forceinline__ void tcgen05_commit_1sm(uint64_t* bar) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    uint32_t addr = smem_ptr_to_u32(bar);
    asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];\n"
                 :: "r"(addr) : "memory");
#endif
}

__device__ __forceinline__ void tcgen05_wait_ld() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void tcgen05_fence_after_thread_sync() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void tcgen05_fence_before_thread_sync() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");
#endif
}

// Load 8 FP32 accumulator registers from TMEM (32dp32b x8)
__device__ __forceinline__ void tmem_ld_32x32b_x8(
    uint32_t tmem_addr,
    float& r0, float& r1, float& r2, float& r3,
    float& r4, float& r5, float& r6, float& r7
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    asm volatile(
        "tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];\n"
        : "=f"(r0), "=f"(r1), "=f"(r2), "=f"(r3),
          "=f"(r4), "=f"(r5), "=f"(r6), "=f"(r7)
        : "r"(tmem_addr)
    );
#endif
}

// Load 16 FP32 accumulator registers from TMEM (32dp32b x16)
__device__ __forceinline__ void tmem_ld_32x32b_x16(
    uint32_t tmem_addr,
    float (&r)[16]
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    asm volatile(
        "tcgen05.ld.sync.aligned.32x32b.x16.b32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];\n"
        : "=f"(r[0]), "=f"(r[1]), "=f"(r[2]), "=f"(r[3]),
          "=f"(r[4]), "=f"(r[5]), "=f"(r[6]), "=f"(r[7]),
          "=f"(r[8]), "=f"(r[9]), "=f"(r[10]), "=f"(r[11]),
          "=f"(r[12]), "=f"(r[13]), "=f"(r[14]), "=f"(r[15])
        : "r"(tmem_addr)
    );
#endif
}

// Load 32 FP32 accumulator registers from TMEM (32dp32b x32)
__device__ __forceinline__ void tmem_ld_32x32b_x32(
    uint32_t tmem_addr,
    float (&r)[32]
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    asm volatile(
        "tcgen05.ld.sync.aligned.32x32b.x32.b32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, [%32];\n"
        : "=f"(r[0]), "=f"(r[1]), "=f"(r[2]), "=f"(r[3]),
          "=f"(r[4]), "=f"(r[5]), "=f"(r[6]), "=f"(r[7]),
          "=f"(r[8]), "=f"(r[9]), "=f"(r[10]), "=f"(r[11]),
          "=f"(r[12]), "=f"(r[13]), "=f"(r[14]), "=f"(r[15]),
          "=f"(r[16]), "=f"(r[17]), "=f"(r[18]), "=f"(r[19]),
          "=f"(r[20]), "=f"(r[21]), "=f"(r[22]), "=f"(r[23]),
          "=f"(r[24]), "=f"(r[25]), "=f"(r[26]), "=f"(r[27]),
          "=f"(r[28]), "=f"(r[29]), "=f"(r[30]), "=f"(r[31])
        : "r"(tmem_addr)
    );
#endif
}

// Wait for pending tcgen05.ld / tcgen05.st operations
__device__ __forceinline__ void tmem_wait_ld() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void tmem_wait_st() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    asm volatile("tcgen05.wait::st.sync.aligned;\n" ::: "memory");
#endif
}

// Store 32 FP32 accumulator registers to TMEM (32dp32b x32)
__device__ __forceinline__ void tmem_st_32x32b_x32(
    uint32_t tmem_addr,
    const float (&r)[32]
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    asm volatile(
        "tcgen05.st.sync.aligned.32x32b.x32.b32 [%0], "
        "{%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,"
        "%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32};\n"
        :: "r"(tmem_addr),
           "f"(r[0]), "f"(r[1]), "f"(r[2]), "f"(r[3]),
           "f"(r[4]), "f"(r[5]), "f"(r[6]), "f"(r[7]),
           "f"(r[8]), "f"(r[9]), "f"(r[10]), "f"(r[11]),
           "f"(r[12]), "f"(r[13]), "f"(r[14]), "f"(r[15]),
           "f"(r[16]), "f"(r[17]), "f"(r[18]), "f"(r[19]),
           "f"(r[20]), "f"(r[21]), "f"(r[22]), "f"(r[23]),
           "f"(r[24]), "f"(r[25]), "f"(r[26]), "f"(r[27]),
           "f"(r[28]), "f"(r[29]), "f"(r[30]), "f"(r[31])
        : "memory"
    );
#endif
}

// Load 8 FP32 registers from TMEM using 16x256b.x2 layout (supports row_off = 0 or 16!).
// Covers 16 datapaths x 16 columns (2 chunks of 8 cols).
__device__ __forceinline__ void tmem_ld_16x256b_x2(
    uint32_t tmem_addr,
    float (&r)[8]
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    asm volatile(
        "tcgen05.ld.sync.aligned.16x256b.x2.b32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7}, [%8];\n"
        : "=f"(r[0]), "=f"(r[1]), "=f"(r[2]), "=f"(r[3]),
          "=f"(r[4]), "=f"(r[5]), "=f"(r[6]), "=f"(r[7])
        : "r"(tmem_addr)
    );
#endif
}

// Load 16 FP32 registers from TMEM using 16x256b.x4 layout (supports row_off = 0 or 16!).
// Covers 16 datapaths x 32 columns:
//   group = lane >> 2 (0..7 -> rows group and group + 8)
//   tid4  = lane & 3  (0..3 -> 2 cols per tid4 per 8-col chunk)
//   For chunk k in 0..3: r[k*4+0..1] = row group, cols k*8+tid4*2..+1
//                        r[k*4+2..3] = row group+8, cols k*8+tid4*2..+1
__device__ __forceinline__ void tmem_ld_16x256b_x4(
    uint32_t tmem_addr,
    float (&r)[16]
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    asm volatile(
        "tcgen05.ld.sync.aligned.16x256b.x4.b32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];\n"
        : "=f"(r[0]), "=f"(r[1]), "=f"(r[2]), "=f"(r[3]),
          "=f"(r[4]), "=f"(r[5]), "=f"(r[6]), "=f"(r[7]),
          "=f"(r[8]), "=f"(r[9]), "=f"(r[10]), "=f"(r[11]),
          "=f"(r[12]), "=f"(r[13]), "=f"(r[14]), "=f"(r[15])
        : "r"(tmem_addr)
    );
#endif
}

}  // namespace lightops::blackwell
