#include <torch/extension.h>

at::Tensor activation_score_cuda(
    const at::Tensor& activations,
    const at::Tensor& weight,
    const at::Tensor& bias);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.def("activation_score", &activation_score_cuda,
             "Opaque external CUDA activation scoring kernel");
}
