find_package(CUDAToolkit REQUIRED)
add_library(lightops_gemm STATIC
    bf16_gemm_sm100.cu
    fp8_block_gemm_decode.cu
    fp8_block_gemm_sm100.cu
)
target_link_libraries(lightops_gemm PRIVATE
    lightops_primitives
    Python3::Module
    CUDA::cuda_driver
    "${TORCH_LIBRARIES}"
)
