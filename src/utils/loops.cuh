#pragma once

// torch
#include <ATen/TensorIterator.h>

#include <ATen/native/cuda/Loops.cuh>
#include <array>

namespace snap {
namespace native {

// NT: threads per block. launch_legacy_kernel bounds a kernel to 4 blocks of
// NT threads per SM, so NT also sets the per-thread register budget
template <int Arity, int NT = 128, typename func_t>
void gpu_kernel(at::TensorIterator& iter, const func_t& f) {
  TORCH_CHECK(iter.ninputs() + iter.noutputs() == Arity);

  std::array<char*, Arity> data;
  for (int i = 0; i < Arity; i++) {
    data[i] = (char*)iter.data_ptr(i);
  }

  auto offset_calc = ::make_offset_calculator<Arity>(iter);
  int64_t numel = iter.numel();

  at::native::launch_legacy_kernel<NT, 1>(numel, [=] __device__(int idx) {
    auto offsets = offset_calc.get(idx);
    f(data.data(), offsets.data());
  });
}

}  // namespace native
}  // namespace snap
