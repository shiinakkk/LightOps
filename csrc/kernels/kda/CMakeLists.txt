add_library(lightops_kda STATIC
    kda_decode.cu
    kda_prefill_verify.cu
)
target_link_libraries(lightops_kda PRIVATE
    lightops_primitives
    "${TORCH_LIBRARIES}"
)
