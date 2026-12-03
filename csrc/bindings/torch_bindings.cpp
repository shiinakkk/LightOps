#include <torch/extension.h>

namespace lightops {

#ifdef LIGHTOPS_HAS_norm_residual
void silu_and_mul_fp8_quant_cuda(
    const torch::Tensor& gate_up,
    torch::Tensor& out_fp8,
    torch::Tensor& out_scale
);
void mhc4_post_cuda(
    const torch::Tensor& residual,
    const torch::Tensor& branch_out,
    const torch::Tensor& post_mix,
    const torch::Tensor& comb_mix,
    torch::Tensor& out_residual
);
void mhc4_norm_fp8_quant_cuda(
    const torch::Tensor& residual,
    const torch::Tensor& hc_fn,
    const torch::Tensor& hc_scale,
    const torch::Tensor& hc_base,
    const torch::Tensor& norm_weight,
    torch::Tensor& scratch,
    torch::Tensor& y_bf16,
    torch::Tensor& post_mix,
    torch::Tensor& comb_mix,
    c10::optional<torch::Tensor> y_fp8,
    c10::optional<torch::Tensor> y_scale,
    double rms_eps,
    double hc_pre_eps,
    double hc_sinkhorn_eps,
    double post_mult,
    int64_t sinkhorn_iters,
    double norm_eps
);
#endif

#ifdef LIGHTOPS_HAS_gemm
void fp8_block_gemm_decode_cuda(
    const torch::Tensor& a,
    const torch::Tensor& a_scale,
    const torch::Tensor& b,
    const torch::Tensor& b_scale,
    torch::Tensor& out
);
void pack_sf_ue8m0_cuda(
    const torch::Tensor& scale,
    torch::Tensor& out_packed,
    bool is_b_128x128
);
void fp8_block_gemm_sm100_cuda(
    const torch::Tensor& a,
    const torch::Tensor& sfa_packed,
    const torch::Tensor& b,
    const torch::Tensor& sfb_packed,
    torch::Tensor& out
);
void fp8_grouped_gemm_contiguous_sm100_cuda(
    const torch::Tensor& a,
    const torch::Tensor& sfa_packed,
    const torch::Tensor& b,
    const torch::Tensor& sfb_packed,
    const torch::Tensor& m_indices,
    torch::Tensor& out
);
void fp8_grouped_gemm_masked_sm100_cuda(
    const torch::Tensor& a,
    const torch::Tensor& sfa_packed,
    const torch::Tensor& b,
    const torch::Tensor& sfb_packed,
    const torch::Tensor& masked_m,
    torch::Tensor& out,
    int64_t expected_m
);
#endif

}  // namespace lightops

TORCH_LIBRARY(_lightops_C, m) {
#ifdef LIGHTOPS_HAS_norm_residual
    m.def("silu_and_mul_fp8_quant(Tensor gate_up, Tensor(a!) out_fp8, Tensor(b!) out_scale) -> ()");
    m.def("mhc4_post_expand(Tensor residual, Tensor branch_out, Tensor post_mix, Tensor comb_mix, Tensor(a!) out_residual) -> ()");
    m.def("mhc4_pre_norm_fp8_quant(Tensor residual, Tensor hc_fn, Tensor hc_scale, Tensor hc_base, Tensor norm_weight, Tensor(a!) scratch, Tensor(b!) y_bf16, Tensor(c!) post_mix, Tensor(d!) comb_mix, Tensor? y_fp8, Tensor? y_scale, float rms_eps, float hc_pre_eps, float hc_sinkhorn_eps, float post_mult, int sinkhorn_iters, float norm_eps) -> ()");
#endif
#ifdef LIGHTOPS_HAS_gemm
    m.def("fp8_block_gemm_decode(Tensor a, Tensor a_scale, Tensor b, Tensor b_scale, Tensor(a!) out) -> ()");
    m.def("pack_sf_ue8m0(Tensor scale, Tensor(a!) out_packed, bool is_b_128x128) -> ()");
    m.def("fp8_block_gemm_sm100(Tensor a, Tensor sfa_packed, Tensor b, Tensor sfb_packed, Tensor(a!) out) -> ()");
    m.def("fp8_grouped_gemm_contiguous_sm100(Tensor a, Tensor sfa_packed, Tensor b, Tensor sfb_packed, Tensor m_indices, Tensor(a!) out) -> ()");
    m.def("fp8_grouped_gemm_masked_sm100(Tensor a, Tensor sfa_packed, Tensor b, Tensor sfb_packed, Tensor masked_m, Tensor(a!) out, int expected_m) -> ()");
#endif
}

TORCH_LIBRARY_IMPL(_lightops_C, CUDA, m) {
#ifdef LIGHTOPS_HAS_norm_residual
    m.impl("silu_and_mul_fp8_quant", &lightops::silu_and_mul_fp8_quant_cuda);
    m.impl("mhc4_post_expand", &lightops::mhc4_post_cuda);
    m.impl("mhc4_pre_norm_fp8_quant", &lightops::mhc4_norm_fp8_quant_cuda);
#endif
#ifdef LIGHTOPS_HAS_gemm
    m.impl("fp8_block_gemm_decode", &lightops::fp8_block_gemm_decode_cuda);
    m.impl("pack_sf_ue8m0", &lightops::pack_sf_ue8m0_cuda);
    m.impl("fp8_block_gemm_sm100", &lightops::fp8_block_gemm_sm100_cuda);
    m.impl("fp8_grouped_gemm_contiguous_sm100", &lightops::fp8_grouped_gemm_contiguous_sm100_cuda);
    m.impl("fp8_grouped_gemm_masked_sm100", &lightops::fp8_grouped_gemm_masked_sm100_cuda);
#endif
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "LightOps native C++/CUDA kernels";
}
