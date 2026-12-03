add_library(lightops_memory STATIC
    hicache_dma.cu
)
target_link_libraries(lightops_memory PRIVATE
    lightops_primitives
    "${TORCH_LIBRARIES}"
)
