#include <ATen/core/Tensor.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include "acoustic_filter_dispatch.hpp"

namespace {
using snap::AcousticFilter;

template <typename Real>
__global__ void acoustic_kernel(AcousticFilter<Real> op,
                                typename AcousticFilter<Real>::Pass pass) {
  int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k < op.owned_count()) op.apply_owned(k, pass);
}

// Keep the peer-index array and its register cost out of the owned-cell
// kernel, including on the original four-round path.
template <typename Real>
__global__ void acoustic_halo_kernel(AcousticFilter<Real> op) {
  int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k < op.count()) op.smooth_halo(k);
}

template <typename Real>
void acoustic_cuda(const at::Tensor& state, AcousticFilter<Real> op,
                   typename AcousticFilter<Real>::Pass pass) {
  c10::cuda::CUDAGuard guard(state.device());
  int blocks = (op.count() + 127) / 128;
  auto stream = at::cuda::getCurrentCUDAStream();
  if (op.region == AcousticFilter<Real>::halo)
    acoustic_halo_kernel<<<blocks, 128, 0, stream>>>(op);
  else
    acoustic_kernel<<<blocks, 128, 0, stream>>>(op, pass);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
}  // namespace

namespace at::native {
REGISTER_CUDA_DISPATCH(call_acoustic_filter_float, &acoustic_cuda<float>);
REGISTER_CUDA_DISPATCH(call_acoustic_filter_double, &acoustic_cuda<double>);
}  // namespace at::native
