#include <torch/extension.h>

namespace lightops {

#ifdef LIGHTOPS_HAS_norm_residual
void silu_and_mul_fp8_quant_cuda(
    const torch::Tensor& gate_up,
    torch::Tensor& out_fp8,
    torch::Tensor& out_scale
);
void silu_and_mul_fp8_quant_masked_cuda(
    const torch::Tensor& gate_up,
    const torch::Tensor& masked_m,
    torch::Tensor& out_fp8,
    torch::Tensor& out_scale
);
void fp8_dynamic_quant_cuda(
    const torch::Tensor& x,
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
void mhc4_post_pre_norm_fp8_quant_cuda(
    const torch::Tensor& residual,
    const torch::Tensor& branch_out,
    const torch::Tensor& prev_post_mix,
    const torch::Tensor& prev_comb_mix,
    const torch::Tensor& hc_fn,
    const torch::Tensor& hc_scale,
    const torch::Tensor& hc_base,
    const torch::Tensor& norm_weight,
    torch::Tensor& scratch,
    torch::Tensor& out_residual,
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
void rms_norm_cuda(
    const torch::Tensor& x,
    const torch::Tensor& weight,
    torch::Tensor& out,
    double eps
);
void fused_rms_norm_fp8_quant_cuda(
    const torch::Tensor& x,
    const torch::Tensor& weight,
    c10::optional<torch::Tensor> out_bf16,
    torch::Tensor& out_fp8,
    torch::Tensor& out_scale,
    double eps
);
void rms_norm_gated_cuda(
    const torch::Tensor& x,
    const torch::Tensor& weight,
    const torch::Tensor& gate,
    torch::Tensor& out,
    double eps
);
void layer_norm_cuda(
    const torch::Tensor& x,
    const torch::Tensor& weight,
    c10::optional<torch::Tensor> bias,
    torch::Tensor& out,
    double eps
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
void fp8_block_gemm_fp32scale_sm100_cuda(
    const torch::Tensor& a,
    const torch::Tensor& a_scale,
    const torch::Tensor& b,
    const torch::Tensor& b_scale,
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
void fp8_grouped_gemm_contiguous_fp32scale_sm100_cuda(
    const torch::Tensor& a,
    const torch::Tensor& a_scale,
    const torch::Tensor& b,
    const torch::Tensor& b_scale,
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
void moe_fp8_w2_combine_decode_cuda(
    const torch::Tensor& a,
    const torch::Tensor& a_scale,
    const torch::Tensor& b,
    const torch::Tensor& b_scale,
    const torch::Tensor& topk_ids,
    const torch::Tensor& topk_weights,
    const torch::Tensor& slot_pos,
    c10::optional<torch::Tensor> shared_out,
    torch::Tensor& out
);
void bf16_gemm_cuda(
    const torch::Tensor& a,
    const torch::Tensor& b,
    torch::Tensor& out
);
void bf16_head_gemm_nt_cuda(
    const torch::Tensor& x,
    const torch::Tensor& w,
    torch::Tensor& out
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
void causal_conv1d_verify_cuda(
    const torch::Tensor& x,
    torch::Tensor& conv_state,
    const torch::Tensor& weight,
    c10::optional<torch::Tensor> bias,
    const torch::Tensor& cache_indices,
    c10::optional<torch::Tensor> step_conv_state,
    torch::Tensor& out,
    bool apply_silu
);
void causal_conv1d_prefill_cuda(
    const torch::Tensor& x,
    const torch::Tensor& weight,
    c10::optional<torch::Tensor> bias,
    c10::optional<torch::Tensor> cu_seqlens,
    c10::optional<torch::Tensor> conv_state,
    c10::optional<torch::Tensor> cache_indices,
    torch::Tensor& out,
    bool apply_silu
);
void kda_replayssm_verify_cuda(
    const torch::Tensor& q,
    const torch::Tensor& k,
    const torch::Tensor& v,
    const torch::Tensor& a,
    const torch::Tensor& b_gate,
    const torch::Tensor& A_log,
    const torch::Tensor& dt_bias,
    torch::Tensor& ssm_state,
    const torch::Tensor& cache_indices,
    c10::optional<torch::Tensor> accept_lens,
    c10::optional<torch::Tensor> step_states,
    torch::Tensor& out,
    double scale,
    bool safe_gate,
    double safe_gate_lower_bound,
    double beta_scale,
    bool use_qk_l2norm,
    bool commit_last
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
void indexer_rope_write_paged_kv_cuda(
    const torch::Tensor& q_idx,
    const torch::Tensor& k_idx,
    const torch::Tensor& cos_f32,
    const torch::Tensor& sin_f32,
    const torch::Tensor& positions,
    torch::Tensor& k_idx_cache,
    const torch::Tensor& slot_mapping,
    c10::optional<torch::Tensor> kv_latent,
    c10::optional<torch::Tensor> kv_cache,
    torch::Tensor& out_q,
    bool interleaved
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
void moe_masked_scatter_fp8_cuda(
    const torch::Tensor& x_fp8,
    const torch::Tensor& x_scale,
    const torch::Tensor& topk_ids,
    torch::Tensor& out_fp8,
    torch::Tensor& out_scale,
    torch::Tensor& masked_m,
    torch::Tensor& slot_pos
);
void moe_masked_combine_cuda(
    const torch::Tensor& w2_out,
    const torch::Tensor& topk_ids,
    const torch::Tensor& topk_weights,
    const torch::Tensor& slot_pos,
    c10::optional<torch::Tensor> shared_out,
    torch::Tensor& out
);
#endif
#ifdef LIGHTOPS_HAS_spec
void sample_argmax_cuda(
    const torch::Tensor& logits,
    torch::Tensor& scratch_val,
    torch::Tensor& scratch_idx,
    torch::Tensor& out
);
void mtp_verify_greedy_cuda(
    const torch::Tensor& draft_ids,
    const torch::Tensor& target_logits,
    torch::Tensor& scratch_val,
    torch::Tensor& scratch_idx,
    torch::Tensor& scratch_tok,
    torch::Tensor& out_tokens,
    torch::Tensor& out_accept_lens,
    torch::Tensor& out_bonus_tokens
);
#endif
#ifdef LIGHTOPS_HAS_comm
void light_allreduce_cuda(
    const std::vector<int64_t>& buf_ptrs,
    const std::vector<int64_t>& sig_ptrs,
    int64_t mcast_ptr,
    int64_t rank,
    int64_t world_size,
    torch::Tensor& out
);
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
);
void ep_dispatch_scatter_cuda(
    const torch::Tensor& x,
    const torch::Tensor& token_ids,
    torch::Tensor& out
);
void ep_combine_reduce_cuda(
    const torch::Tensor& expert_out,
    const torch::Tensor& token_ids,
    const torch::Tensor& weights,
    torch::Tensor& scratch_f32,
    torch::Tensor& out
);
#endif
#ifdef LIGHTOPS_HAS_memory
void hicache_dma_transfer_cuda(
    const torch::Tensor& src_pool,
    torch::Tensor& dst_pool,
    const torch::Tensor& src_page_ids,
    const torch::Tensor& dst_page_ids
);
#endif

}  // namespace lightops

TORCH_LIBRARY(_lightops_C, m) {
#ifdef LIGHTOPS_HAS_norm_residual
    m.def("silu_and_mul_fp8_quant(Tensor gate_up, Tensor(a!) out_fp8, Tensor(b!) out_scale) -> ()");
    m.def("silu_and_mul_fp8_quant_masked(Tensor gate_up, Tensor masked_m, Tensor(a!) out_fp8, Tensor(b!) out_scale) -> ()");
    m.def("fp8_dynamic_quant(Tensor x, Tensor(a!) out_fp8, Tensor(b!) out_scale) -> ()");
    m.def("mhc4_post_expand(Tensor residual, Tensor branch_out, Tensor post_mix, Tensor comb_mix, Tensor(a!) out_residual) -> ()");
    m.def("mhc4_pre_norm_fp8_quant(Tensor residual, Tensor hc_fn, Tensor hc_scale, Tensor hc_base, Tensor norm_weight, Tensor(a!) scratch, Tensor(b!) y_bf16, Tensor(c!) post_mix, Tensor(d!) comb_mix, Tensor? y_fp8, Tensor? y_scale, float rms_eps, float hc_pre_eps, float hc_sinkhorn_eps, float post_mult, int sinkhorn_iters, float norm_eps) -> ()");
    m.def("mhc4_post_pre_norm_fp8_quant(Tensor residual, Tensor branch_out, Tensor prev_post_mix, Tensor prev_comb_mix, Tensor hc_fn, Tensor hc_scale, Tensor hc_base, Tensor norm_weight, Tensor(a!) scratch, Tensor(b!) out_residual, Tensor(c!) y_bf16, Tensor(d!) post_mix, Tensor(e!) comb_mix, Tensor? y_fp8, Tensor? y_scale, float rms_eps, float hc_pre_eps, float hc_sinkhorn_eps, float post_mult, int sinkhorn_iters, float norm_eps) -> ()");
    m.def("rms_norm(Tensor x, Tensor weight, Tensor(a!) out, float eps) -> ()");
    m.def("fused_rms_norm_fp8_quant(Tensor x, Tensor weight, Tensor(a!)? out_bf16, Tensor(b!) out_fp8, Tensor(c!) out_scale, float eps) -> ()");
    m.def("rms_norm_gated(Tensor x, Tensor weight, Tensor gate, Tensor(a!) out, float eps) -> ()");
    m.def("layer_norm(Tensor x, Tensor weight, Tensor? bias, Tensor(a!) out, float eps) -> ()");
#endif
#ifdef LIGHTOPS_HAS_gemm
    m.def("fp8_block_gemm_decode(Tensor a, Tensor a_scale, Tensor b, Tensor b_scale, Tensor(a!) out) -> ()");
    m.def("pack_sf_ue8m0(Tensor scale, Tensor(a!) out_packed, bool is_b_128x128) -> ()");
    m.def("fp8_block_gemm_sm100(Tensor a, Tensor sfa_packed, Tensor b, Tensor sfb_packed, Tensor(a!) out) -> ()");
    m.def("fp8_block_gemm_fp32scale_sm100(Tensor a, Tensor a_scale, Tensor b, Tensor b_scale, Tensor(a!) out) -> ()");
    m.def("fp8_grouped_gemm_contiguous_sm100(Tensor a, Tensor sfa_packed, Tensor b, Tensor sfb_packed, Tensor m_indices, Tensor(a!) out) -> ()");
    m.def("fp8_grouped_gemm_contiguous_fp32scale_sm100(Tensor a, Tensor a_scale, Tensor b, Tensor b_scale, Tensor m_indices, Tensor(a!) out) -> ()");
    m.def("fp8_grouped_gemm_masked_sm100(Tensor a, Tensor sfa_packed, Tensor b, Tensor sfb_packed, Tensor masked_m, Tensor(a!) out, int expected_m) -> ()");
    m.def("moe_fp8_w2_combine_decode(Tensor a, Tensor a_scale, Tensor b, Tensor b_scale, Tensor topk_ids, Tensor topk_weights, Tensor slot_pos, Tensor? shared_out, Tensor(a!) out) -> ()");
    m.def("bf16_gemm(Tensor a, Tensor b, Tensor(a!) out) -> ()");
    m.def("bf16_head_gemm_nt(Tensor x, Tensor w, Tensor(a!) out) -> ()");
#endif
#ifdef LIGHTOPS_HAS_kda
    m.def("kda_recurrent_decode(Tensor q, Tensor k, Tensor v, Tensor a, Tensor b_gate, Tensor A_log, Tensor dt_bias, Tensor(a!) ssm_state, Tensor cache_indices, Tensor(b!) out, float scale, bool safe_gate, float safe_gate_lower_bound, float beta_scale, bool use_qk_l2norm) -> ()");
    m.def("causal_conv1d_update(Tensor x, Tensor(a!) conv_state, Tensor weight, Tensor? bias, Tensor cache_indices, Tensor(b!) out, bool apply_silu) -> ()");
    m.def("causal_conv1d_verify(Tensor x, Tensor(a!) conv_state, Tensor weight, Tensor? bias, Tensor cache_indices, Tensor(b!)? step_conv_state, Tensor(c!) out, bool apply_silu) -> ()");
    m.def("causal_conv1d_prefill(Tensor x, Tensor weight, Tensor? bias, Tensor? cu_seqlens, Tensor(a!)? conv_state, Tensor? cache_indices, Tensor(b!) out, bool apply_silu) -> ()");
    m.def("kda_replayssm_verify(Tensor q, Tensor k, Tensor v, Tensor a, Tensor b_gate, Tensor A_log, Tensor dt_bias, Tensor(a!) ssm_state, Tensor cache_indices, Tensor? accept_lens, Tensor(b!)? step_states, Tensor(c!) out, float scale, bool safe_gate, float safe_gate_lower_bound, float beta_scale, bool use_qk_l2norm, bool commit_last) -> ()");
#endif
#ifdef LIGHTOPS_HAS_dsa
    m.def("dsa_indexer_mqa_logits(Tensor q_idx, Tensor k_cache, Tensor weights, Tensor block_table, Tensor seq_lens, Tensor(a!) scores) -> ()");
    m.def("dsa_radix_topk_to_slots(Tensor scores, Tensor block_table, Tensor seq_lens, Tensor(a!) physical_slots, int page_size) -> ()");
    m.def("dsa_sparse_mla_decode(Tensor q_absorbed, Tensor kv_cache, Tensor topk_indices, Tensor(a!) o_partial, Tensor(b!) lse_partial, Tensor(c!) out, float sm_scale) -> ()");
    m.def("dsa_sparse_mla_prefill_sm100(Tensor q_absorbed, Tensor kv_cache, Tensor topk_indices, Tensor(a!) out, float sm_scale) -> ()");
    m.def("indexer_rope_write_paged_kv(Tensor q_idx, Tensor k_idx, Tensor cos_f32, Tensor sin_f32, Tensor positions, Tensor(a!) k_idx_cache, Tensor slot_mapping, Tensor? kv_latent, Tensor(b!)? kv_cache, Tensor(c!) out_q, bool interleaved) -> ()");
#endif
#ifdef LIGHTOPS_HAS_moe
    m.def("moe_topk_route(Tensor router_logits, Tensor? bias, Tensor(a!) topk_weights, Tensor(b!) topk_ids, int topk, float routed_scaling_factor, bool renormalize) -> ()");
    m.def("moe_masked_scatter_fp8(Tensor x_fp8, Tensor x_scale, Tensor topk_ids, Tensor(a!) out_fp8, Tensor(b!) out_scale, Tensor(c!) masked_m, Tensor(d!) slot_pos) -> ()");
    m.def("moe_masked_combine(Tensor w2_out, Tensor topk_ids, Tensor topk_weights, Tensor slot_pos, Tensor? shared_out, Tensor(a!) out) -> ()");
#endif
#ifdef LIGHTOPS_HAS_spec
    m.def("sample_argmax(Tensor logits, Tensor(a!) scratch_val, Tensor(b!) scratch_idx, Tensor(c!) out) -> ()");
    m.def("mtp_verify_greedy(Tensor draft_ids, Tensor target_logits, Tensor(a!) scratch_val, Tensor(b!) scratch_idx, Tensor(c!) scratch_tok, Tensor(d!) out_tokens, Tensor(e!) out_accept_lens, Tensor(f!) out_bonus_tokens) -> ()");
#endif
#ifdef LIGHTOPS_HAS_comm
    m.def("p2p_allreduce(Tensor p0, Tensor p1, Tensor? p2, Tensor? p3, Tensor? p4, Tensor? p5, Tensor? p6, Tensor? p7, Tensor(a!) out) -> ()");
    m.def("light_allreduce(int[] buf_ptrs, int[] sig_ptrs, int mcast_ptr, int rank, int world_size, Tensor(a!) out) -> ()");
    m.def("ep_dispatch_scatter(Tensor x, Tensor token_ids, Tensor(a!) out) -> ()");
    m.def("ep_combine_reduce(Tensor expert_out, Tensor token_ids, Tensor weights, Tensor(a!) scratch_f32, Tensor(b!) out) -> ()");
#endif
#ifdef LIGHTOPS_HAS_memory
    m.def("hicache_dma_transfer(Tensor src_pool, Tensor(a!) dst_pool, Tensor src_page_ids, Tensor dst_page_ids) -> ()");
#endif
}

TORCH_LIBRARY_IMPL(_lightops_C, CUDA, m) {
#ifdef LIGHTOPS_HAS_norm_residual
    m.impl("silu_and_mul_fp8_quant", &lightops::silu_and_mul_fp8_quant_cuda);
    m.impl("silu_and_mul_fp8_quant_masked", &lightops::silu_and_mul_fp8_quant_masked_cuda);
    m.impl("fp8_dynamic_quant", &lightops::fp8_dynamic_quant_cuda);
    m.impl("mhc4_post_expand", &lightops::mhc4_post_cuda);
    m.impl("mhc4_pre_norm_fp8_quant", &lightops::mhc4_norm_fp8_quant_cuda);
    m.impl("mhc4_post_pre_norm_fp8_quant", &lightops::mhc4_post_pre_norm_fp8_quant_cuda);
    m.impl("rms_norm", &lightops::rms_norm_cuda);
    m.impl("fused_rms_norm_fp8_quant", &lightops::fused_rms_norm_fp8_quant_cuda);
    m.impl("rms_norm_gated", &lightops::rms_norm_gated_cuda);
    m.impl("layer_norm", &lightops::layer_norm_cuda);
#endif
#ifdef LIGHTOPS_HAS_gemm
    m.impl("fp8_block_gemm_decode", &lightops::fp8_block_gemm_decode_cuda);
    m.impl("pack_sf_ue8m0", &lightops::pack_sf_ue8m0_cuda);
    m.impl("fp8_block_gemm_sm100", &lightops::fp8_block_gemm_sm100_cuda);
    m.impl("fp8_block_gemm_fp32scale_sm100", &lightops::fp8_block_gemm_fp32scale_sm100_cuda);
    m.impl("fp8_grouped_gemm_contiguous_sm100", &lightops::fp8_grouped_gemm_contiguous_sm100_cuda);
    m.impl("fp8_grouped_gemm_contiguous_fp32scale_sm100", &lightops::fp8_grouped_gemm_contiguous_fp32scale_sm100_cuda);
    m.impl("fp8_grouped_gemm_masked_sm100", &lightops::fp8_grouped_gemm_masked_sm100_cuda);
    m.impl("moe_fp8_w2_combine_decode", &lightops::moe_fp8_w2_combine_decode_cuda);
    m.impl("bf16_gemm", &lightops::bf16_gemm_cuda);
    m.impl("bf16_head_gemm_nt", &lightops::bf16_head_gemm_nt_cuda);
#endif
#ifdef LIGHTOPS_HAS_kda
    m.impl("kda_recurrent_decode", &lightops::kda_recurrent_decode_cuda);
    m.impl("causal_conv1d_update", &lightops::causal_conv1d_update_cuda);
    m.impl("causal_conv1d_verify", &lightops::causal_conv1d_verify_cuda);
    m.impl("causal_conv1d_prefill", &lightops::causal_conv1d_prefill_cuda);
    m.impl("kda_replayssm_verify", &lightops::kda_replayssm_verify_cuda);
#endif
#ifdef LIGHTOPS_HAS_dsa
    m.impl("dsa_indexer_mqa_logits", &lightops::dsa_indexer_mqa_logits_cuda);
    m.impl("dsa_radix_topk_to_slots", &lightops::dsa_radix_topk_to_slots_cuda);
    m.impl("dsa_sparse_mla_decode", &lightops::dsa_sparse_mla_decode_cuda);
    m.impl("dsa_sparse_mla_prefill_sm100", &lightops::dsa_sparse_mla_prefill_sm100_cuda);
    m.impl("indexer_rope_write_paged_kv", &lightops::indexer_rope_write_paged_kv_cuda);
#endif
#ifdef LIGHTOPS_HAS_moe
    m.impl("moe_topk_route", &lightops::moe_topk_route_cuda);
    m.impl("moe_masked_scatter_fp8", &lightops::moe_masked_scatter_fp8_cuda);
    m.impl("moe_masked_combine", &lightops::moe_masked_combine_cuda);
#endif
#ifdef LIGHTOPS_HAS_spec
    m.impl("sample_argmax", &lightops::sample_argmax_cuda);
    m.impl("mtp_verify_greedy", &lightops::mtp_verify_greedy_cuda);
#endif
#ifdef LIGHTOPS_HAS_comm
    m.impl("p2p_allreduce", &lightops::p2p_allreduce_cuda);
    m.impl("light_allreduce", &lightops::light_allreduce_cuda);
    m.impl("ep_dispatch_scatter", &lightops::ep_dispatch_scatter_cuda);
    m.impl("ep_combine_reduce", &lightops::ep_combine_reduce_cuda);
#endif
}

#ifdef LIGHTOPS_HAS_memory
TORCH_LIBRARY_IMPL(_lightops_C, CompositeExplicitAutograd, m) {
    m.impl("hicache_dma_transfer", &lightops::hicache_dma_transfer_cuda);
}
#endif

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "LightOps native C++/CUDA kernels";
}
