#pragma once

// torch
#include <ATen/TensorIterator.h>
#include <ATen/native/DispatchStub.h>

namespace at::native {

using ideal_gas_fn = void (*)(at::TensorIterator &iter, double gammad);
// count: the caller reads the failure count (on CUDA a device-to-host read).
// sink: if defined (0-d int32, CUDA), the failures are added to it instead and
// 0 is returned, with no read; the CPU always returns its count.
using fix_vapor_fn = int (*)(at::TensorIterator &iter, bool count,
                             at::Tensor const &sink);

DECLARE_DISPATCH(ideal_gas_fn, ideal_gas_cons2prim);
DECLARE_DISPATCH(fix_vapor_fn, call_fix_vapor);
// species_sum.hpp's sums on CUDA: form 0 dot, 1 total, 2 complement; ny
// species at element strides sy (y) and sc (c) from each cell's species 0
using species_sum_fn = void (*)(at::TensorIterator &iter, int form, int64_t ny,
                                int64_t sy, int64_t sc);
DECLARE_DISPATCH(species_sum_fn, species_sum_stub);

}  // namespace at::native
