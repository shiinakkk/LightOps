add_library(lightops_norm_residual STATIC
    silu_and_mul_fp8_quant.cu
    mhc4.cu
    rms_norm.cu
)
target_link_libraries(lightops_norm_residual PRIVATE
    lightops_primitives
    "${TORCH_LIBRARIES}"
)
