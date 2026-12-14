#include <ATen/ATen.h>
#include <ATen/Dispatch.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

#include <cuda_runtime.h>

namespace {
constexpr int kThreads = 256;

template <typename scalar_t>
__global__ void activation_score_kernel(
    const scalar_t* __restrict__ activations,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int64_t sequence,
    int64_t hidden,
    int64_t batch_stride,
    int64_t sequence_stride,
    int64_t hidden_stride) {
  const int64_t batch = blockIdx.x;
  const int64_t base = batch * batch_stride + (sequence - 1) * sequence_stride;
  float sum = 0.0f;
  for (int64_t i = threadIdx.x; i < hidden; i += blockDim.x) {
    sum += static_cast<float>(activations[base + i * hidden_stride]) * weight[i];
  }
  __shared__ float partial[kThreads];
  partial[threadIdx.x] = sum;
  __syncthreads();
  for (int stride = kThreads / 2; stride > 0; stride /= 2) {
    if (threadIdx.x < stride) {
      partial[threadIdx.x] += partial[threadIdx.x + stride];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    const float logit = partial[0] + bias[0];
    output[batch] = 1.0f / (1.0f + expf(-logit));
  }
}
}  // namespace

at::Tensor activation_score_cuda(
    const at::Tensor& activations,
    const at::Tensor& weight,
    const at::Tensor& bias) {
  TORCH_CHECK(activations.is_cuda() && weight.is_cuda() && bias.is_cuda(),
              "external CUDA scorer requires CUDA tensors");
  TORCH_CHECK(activations.device() == weight.device() &&
                  activations.device() == bias.device(),
              "all scorer inputs must use the same CUDA device");
  TORCH_CHECK(activations.dim() == 3 && activations.size(1) > 0,
              "activations must be [batch, nonempty sequence, hidden]");
  TORCH_CHECK(weight.dim() == 1 && weight.size(0) == activations.size(2),
              "weight must match the activation hidden size");
  TORCH_CHECK(bias.dim() == 0, "bias must be scalar");
  TORCH_CHECK(at::isFloatingType(activations.scalar_type()) &&
                  at::isFloatingType(weight.scalar_type()) &&
                  at::isFloatingType(bias.scalar_type()),
              "external CUDA scorer requires floating-point inputs");
  const auto supported = [](at::ScalarType t) {
    return t == at::kHalf || t == at::kBFloat16 || t == at::kFloat || t == at::kDouble;
  };
  TORCH_CHECK(supported(activations.scalar_type()) && supported(weight.scalar_type()) &&
                  supported(bias.scalar_type()), "unsupported scorer input dtype");

  const c10::cuda::CUDAGuard device_guard(activations.device());
  // Read the final token using its original strides, avoiding a copy of the
  // complete [batch, sequence, hidden] activation. Weight/bias conversions,
  // when required, remain part of the measured operator.
  const auto& x = activations;
  const auto w = weight.to(at::kFloat).contiguous();
  const auto b = bias.to(at::kFloat).contiguous();
  auto output = at::empty({x.size(0)}, x.options().dtype(at::kFloat));
  if (x.size(0) == 0) {
    return output;
  }

  const auto stream = at::cuda::getCurrentCUDAStream(x.get_device());
  AT_DISPATCH_FLOATING_TYPES_AND2(
      at::ScalarType::Half, at::ScalarType::BFloat16, x.scalar_type(),
      "guardrails_strided_cuda_activation_score", [&] {
        activation_score_kernel<scalar_t><<<x.size(0), kThreads, 0, stream.stream()>>>(
            x.data_ptr<scalar_t>(), w.data_ptr<float>(), b.data_ptr<float>(),
            output.data_ptr<float>(), x.size(1), x.size(2), x.stride(0),
            x.stride(1), x.stride(2));
      });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return output;
}
