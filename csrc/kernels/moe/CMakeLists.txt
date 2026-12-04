add_library(lightops_moe STATIC
    moe_topk_route.cu
    moe_masked_ops.cu
)
target_link_libraries(lightops_moe PRIVATE
    lightops_primitives
    "${TORCH_LIBRARIES}"
)
