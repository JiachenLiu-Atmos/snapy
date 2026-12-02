// C/C++
#include <atomic>

// torch
#include <ATen/Dispatch.h>
#include <ATen/TensorIterator.h>
#include <ATen/native/ReduceOpsUtils.h>
#include <ATen/native/cpu/Loops.h>
#include <torch/torch.h>

// snap
#include <snap/utils/on_host.hpp>

#include "eos_dispatch.hpp"
#include "fix_vapor_impl.h"
#include "ideal_gas_impl.h"

namespace snap {

void ideal_gas_cons2prim_cpu(at::TensorIterator& iter, double gammad) {
  int grain_size = iter.numel() / at::get_num_threads();

  AT_DISPATCH_FLOATING_TYPES(iter.dtype(), "ideal_gas_cons2prim_cpu", [&] {
    auto stride = at::native::ensure_nonempty_stride(iter.output(), 0);

    iter.for_each(
        [&](char** data, const int64_t* strides, int64_t n) {
          for (int i = 0; i < n; i++) {
            auto prim = reinterpret_cast<scalar_t*>(data[0] + i * strides[0]);
            auto cons = reinterpret_cast<scalar_t*>(data[1] + i * strides[1]);
            auto cos_theta =
                reinterpret_cast<scalar_t*>(data[2] + i * strides[2]);
            ideal_gas_cons2prim(prim, cons, cos_theta, gammad, stride);
          }
        },
        grain_size);
  });
}

int call_fix_vapor_cpu(at::TensorIterator& iter, bool /*count*/,
                       at::Tensor const& /*sink*/) {
  int grain_size = iter.numel() / at::get_num_threads();
  // for_each is parallel
  std::atomic<int> all_err{0};

  AT_DISPATCH_FLOATING_TYPES(iter.dtype(), "call_fix_vapor_cpu", [&] {
    auto nx1 = at::native::ensure_nonempty_size(iter.output(), -1);

    iter.for_each(
        [&](char** data, const int64_t* strides, int64_t n) {
          for (int i = 0; i < n; i++) {
            auto vapor = reinterpret_cast<scalar_t*>(data[0] + i * strides[0]);
            auto major = reinterpret_cast<scalar_t*>(data[1] + i * strides[1]);
            auto vol = reinterpret_cast<scalar_t*>(data[2] + i * strides[2]);
            auto face =
                iter.ntensors() == 4
                    ? reinterpret_cast<scalar_t*>(data[3] + i * strides[3])
                    : nullptr;
            int err = face ? fix_vapor_impl(vapor, major, vol, nx1, face)
                           : fix_vapor_segment(vapor, major, vol, nx1);
            if (err) all_err.fetch_add(err, std::memory_order_relaxed);
          }
        },
        grain_size);
  });

  return all_err.load();
}

// CPU and MPS keep the per-species loop (species_sum.hpp): never reached
void species_sum_cpu(at::TensorIterator&, int, int64_t, int64_t, int64_t) {
  TORCH_CHECK(false, "species_sum_stub is CUDA only");
}

}  // namespace snap

namespace at::native {

DEFINE_DISPATCH(ideal_gas_cons2prim);
DEFINE_DISPATCH(call_fix_vapor);
DEFINE_DISPATCH(species_sum_stub);

REGISTER_ALL_CPU_DISPATCH(ideal_gas_cons2prim, &snap::ideal_gas_cons2prim_cpu);
REGISTER_ALL_CPU_DISPATCH(call_fix_vapor, &snap::call_fix_vapor_cpu);
REGISTER_ALL_CPU_DISPATCH(species_sum_stub, &snap::species_sum_cpu);

REGISTER_MPS_DISPATCH(ideal_gas_cons2prim,
                      &snap::OnHost<&snap::ideal_gas_cons2prim_cpu>::run);
REGISTER_MPS_DISPATCH(call_fix_vapor,
                      &snap::OnHost<&snap::call_fix_vapor_cpu>::run);

}  // namespace at::native
