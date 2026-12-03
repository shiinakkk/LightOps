add_library(lightops_dsa STATIC
    dsa_ops.cu
    dsa_sparse_mla_prefill_sm100.cu
    dsa_rope_kv.cu
)
target_link_libraries(lightops_dsa PRIVATE
    lightops_primitives
    "${TORCH_LIBRARIES}"
)
