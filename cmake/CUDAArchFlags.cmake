# Target NVIDIA Blackwell (SM100 / B300) by default; override via -DLIGHTOPS_CUDA_ARCHS="100a;90a"
set(LIGHTOPS_CUDA_ARCHS "100a" CACHE STRING "CUDA SM architectures to target")
set(CMAKE_CUDA_ARCHITECTURES ${LIGHTOPS_CUDA_ARCHS})

set(LIGHTOPS_CUDA_FLAGS
    -O3
    --use_fast_math
    --expt-relaxed-constexpr
    --expt-extended-lambda
    -Xcompiler=-fPIC
    -Xptxas=-v
)

add_compile_options($<$<COMPILE_LANGUAGE:CUDA>:${LIGHTOPS_CUDA_FLAGS}>)
