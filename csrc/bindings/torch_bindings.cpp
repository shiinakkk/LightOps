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

#ifdef LIGHTOPS_HAS_kda
void kda_recurrent_decode_cuda(
    const torch::Tensor& q,
    const torch::Tensor& k,
    const torch::Tensor& v,
    const torch::Tensor& a,
    const torch::Tensor& b_gate,
    const torch::Tensor& A_log,
    const torch::Tensor& dt_bias,
    torch::Tensor& ssm_state,
    const torch::Tensor& cache_indices,
    torch::Tensor& out,
    double scale,
    bool safe_gate,
    double safe_gate_lower_bound,
    double beta_scale,
    bool use_qk_l2norm
);
void causal_conv1d_update_cuda(
    const torch::Tensor& x,
    torch::Tensor& conv_state,
    const torch::Tensor& weight,
    c10::optional<torch::Tensor> bias,
    const torch::Tensor& cache_indices,
    torch::Tensor& out,
    bool apply_silu
);
#endif

#ifdef LIGHTOPS_HAS_dsa
void dsa_indexer_mqa_logits_cuda(
    const torch::Tensor& q_idx,
    const torch::Tensor& k_cache,
    const torch::Tensor& weights,
    const torch::Tensor& block_table,
    const torch::Tensor& seq_lens,
    torch::Tensor& scores
);
void dsa_radix_topk_to_slots_cuda(
    const torch::Tensor& scores,
    const torch::Tensor& block_table,
    const torch::Tensor& seq_lens,
    torch::Tensor& physical_slots,
    int64_t page_size
);
void dsa_sparse_mla_decode_cuda(
    const torch::Tensor& q_absorbed,
    const torch::Tensor& kv_cache,
    const torch::Tensor& topk_indices,
    torch::Tensor& o_partial,
    torch::Tensor& lse_partial,
    torch::Tensor& out,
    double sm_scale
);
void dsa_sparse_mla_prefill_sm100_cuda(
    const torch::Tensor& q_absorbed,
    const torch::Tensor& kv_cache,
    const torch::Tensor& topk_indices,
    torch::Tensor& out,
    double sm_scale
);
#endif
#ifdef LIGHTOPS_HAS_moe
void moe_topk_route_cuda(
    const torch::Tensor& router_logits,
    c10::optional<torch::Tensor> bias,
    torch::Tensor& topk_weights,
    torch::Tensor& topk_ids,
    int64_t topk,
    double routed_scaling_factor,
    bool renormalize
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
#ifdef LIGHTOPS_HAS_kda
    m.def("kda_recurrent_decode(Tensor q, Tensor k, Tensor v, Tensor a, Tensor b_gate, Tensor A_log, Tensor dt_bias, Tensor(a!) ssm_state, Tensor cache_indices, Tensor(b!) out, float scale, bool safe_gate, float safe_gate_lower_bound, float beta_scale, bool use_qk_l2norm) -> ()");
    m.def("causal_conv1d_update(Tensor x, Tensor(a!) conv_state, Tensor weight, Tensor? bias, Tensor cache_indices, Tensor(b!) out, bool apply_silu) -> ()");
#endif
#ifdef LIGHTOPS_HAS_dsa
    m.def("dsa_indexer_mqa_logits(Tensor q_idx, Tensor k_cache, Tensor weights, Tensor block_table, Tensor seq_lens, Tensor(a!) scores) -> ()");
    m.def("dsa_radix_topk_to_slots(Tensor scores, Tensor block_table, Tensor seq_lens, Tensor(a!) physical_slots, int page_size) -> ()");
    m.def("dsa_sparse_mla_decode(Tensor q_absorbed, Tensor kv_cache, Tensor topk_indices, Tensor(a!) o_partial, Tensor(b!) lse_partial, Tensor(c!) out, float sm_scale) -> ()");
    m.def("dsa_sparse_mla_prefill_sm100(Tensor q_absorbed, Tensor kv_cache, Tensor topk_indices, Tensor(a!) out, float sm_scale) -> ()");
#endif
#ifdef LIGHTOPS_HAS_moe
    m.def("moe_topk_route(Tensor router_logits, Tensor? bias, Tensor(a!) topk_weights, Tensor(b!) topk_ids, int topk, float routed_scaling_factor, bool renormalize) -> ()");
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
#ifdef LIGHTOPS_HAS_kda
    m.impl("kda_recurrent_decode", &lightops::kda_recurrent_decode_cuda);
    m.impl("causal_conv1d_update", &lightops::causal_conv1d_update_cuda);
#endif
#ifdef LIGHTOPS_HAS_dsa
    m.impl("dsa_indexer_mqa_logits", &lightops::dsa_indexer_mqa_logits_cuda);
    m.impl("dsa_radix_topk_to_slots", &lightops::dsa_radix_topk_to_slots_cuda);
    m.impl("dsa_sparse_mla_decode", &lightops::dsa_sparse_mla_decode_cuda);
    m.impl("dsa_sparse_mla_prefill_sm100", &lightops::dsa_sparse_mla_prefill_sm100_cuda);
#endif
#ifdef LIGHTOPS_HAS_moe
    m.impl("moe_topk_route", &lightops::moe_topk_route_cuda);
#endif
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "LightOps native C++/CUDA kernels";
}
