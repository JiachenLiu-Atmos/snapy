#include <ATen/TensorIterator.h>
#include <ATen/core/Tensor.h>
#include <c10/cuda/CUDAGuard.h>

#include <ATen/native/cuda/Loops.cuh>

#include "rk_stage.hpp"

namespace {

struct WeightedStage {
  double w0, w1, w2;

  __device__ double operator()(double a, double b, double du) const {
    // Pyharp rounds each weighted term before adding it to the state.
    return (__dmul_rn(w0, a) + __dmul_rn(w1, b)) + __dmul_rn(w2, du);
  }
};

void rk_stage_cuda(const at::Tensor& initial, at::Tensor& state,
                   const at::Tensor& tendency, double w0, double w1,
                   double w2) {
  c10::cuda::CUDAGuard guard(state.device());
  auto iter = at::TensorIteratorConfig()
                  .add_output(state)
                  .add_const_input(initial)
                  .add_const_input(state)
                  .add_const_input(tendency)
                  .build();
  at::native::gpu_kernel(iter, WeightedStage{w0, w1, w2});
}

}  // namespace

namespace at::native {

REGISTER_CUDA_DISPATCH(call_rk_stage, &rk_stage_cuda);

}  // namespace at::native
