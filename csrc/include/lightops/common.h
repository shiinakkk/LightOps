#pragma once

#include <cuda_runtime.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

#define LIGHTOPS_CHECK_CUDA(x) \
    TORCH_CHECK((x).is_cuda(), #x " must be a CUDA tensor")

#define LIGHTOPS_CHECK_CONTIGUOUS(x) \
    TORCH_CHECK((x).is_contiguous(), #x " must be contiguous")

#define LIGHTOPS_CHECK_INPUT(x) \
    LIGHTOPS_CHECK_CUDA(x);     \
    LIGHTOPS_CHECK_CONTIGUOUS(x)

#define LIGHTOPS_CUDA_CHECK(call)                                             \
    do {                                                                      \
        cudaError_t err__ = (call);                                           \
        TORCH_CHECK(err__ == cudaSuccess,                                     \
                    "CUDA error: ", cudaGetErrorString(err__),                \
                    " at ", __FILE__, ":", __LINE__);                         \
    } while (0)

namespace lightops {

inline cudaStream_t get_current_cuda_stream() {
    return at::cuda::getCurrentCUDAStream().stream();
}

}  // namespace lightops
