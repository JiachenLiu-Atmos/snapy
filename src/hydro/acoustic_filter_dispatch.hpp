#pragma once

#include <ATen/native/DispatchStub.h>

#include "acoustic_filter.h"

namespace at::native {
template <typename Real>
using acoustic_fn = void (*)(const at::Tensor&, snap::AcousticFilter<Real>,
                             typename snap::AcousticFilter<Real>::Pass);
DECLARE_DISPATCH(acoustic_fn<float>, call_acoustic_filter_float);
DECLARE_DISPATCH(acoustic_fn<double>, call_acoustic_filter_double);
}  // namespace at::native
