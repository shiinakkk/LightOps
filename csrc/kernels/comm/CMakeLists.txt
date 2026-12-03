add_library(lightops_comm STATIC
    comm_ops.cu
)
target_link_libraries(lightops_comm PRIVATE
    lightops_primitives
    "${TORCH_LIBRARIES}"
)
