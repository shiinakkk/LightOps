#pragma once

namespace lightops {

// Unified GEMM kernel family tag: every LightOps GEMM __global__ kernel is named
// `lightops::light_gemm<LightGemmKind::..., ...>` so traces show a single unified
// `light_gemm` identity while dynamically dispatching optimal kernels per matrix shape.
enum class LightGemmKind {
    Bf16Wide,
    Bf16Narrow,
    Bf16ShortK,
    Bf16Tiled,
    Bf16HeadNT,
    Fp8BlockDecode,
    Fp8Sm100,
    Fp8GroupedMaskedSwapAB,
    Fp8GroupedMaskedDecode,
    MoeFp8W2Combine,
    Fp8BlockPrefillExact,
};

}  // namespace lightops
