#include <torch/extension.h>

namespace lightops {

#ifdef LIGHTOPS_HAS_norm_residual
void silu_and_mul_fp8_quant_cuda(
    const torch::Tensor& gate_up,
    torch::Tensor& out_fp8,
    torch::Tensor& out_scale
);
#endif

}  // namespace lightops

TORCH_LIBRARY(_lightops_C, m) {
#ifdef LIGHTOPS_HAS_norm_residual
    m.def("silu_and_mul_fp8_quant(Tensor gate_up, Tensor(a!) out_fp8, Tensor(b!) out_scale) -> ()");
#endif
}

TORCH_LIBRARY_IMPL(_lightops_C, CUDA, m) {
#ifdef LIGHTOPS_HAS_norm_residual
    m.impl("silu_and_mul_fp8_quant", &lightops::silu_and_mul_fp8_quant_cuda);
#endif
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "LightOps native C++/CUDA kernels";
}
