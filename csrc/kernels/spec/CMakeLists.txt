add_library(lightops_spec STATIC
    spec_ops.cu
)
target_link_libraries(lightops_spec PRIVATE
    lightops_primitives
    "${TORCH_LIBRARIES}"
)
