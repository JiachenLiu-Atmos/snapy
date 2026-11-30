#pragma once

// torch
#include <ATen/TensorIterator.h>
#include <ATen/native/DispatchStub.h>

namespace at::native {

// One stub for every stencil scheme (snap::Scheme cp3, weno3, cp5, weno5).
// rows is the scheme's uniform table (row_stride 0), or a per-face x1 table
// of row_stride coefficients per face (cp5, weno5); then the CPU iterator
// carries the row view as its second input (snap::x1_nu_iterator).
using recon_fn = void (*)(at::TensorIterator &iter, at::Tensor rows, int dim,
                          int scheme, bool scale, int64_t row_stride);

DECLARE_DISPATCH(recon_fn, call_recon);

// CUDA stencils write a complete face line, including its ghost slots.
using padded_recon_fn = void (*)(at::TensorIterator &, at::Tensor, int dim,
                                 int scheme, bool scale, int face_offset,
                                 bool per_face);
DECLARE_DISPATCH(padded_recon_fn, call_padded_recon);

// FP32 radial pressure and density with their FP64 references. The two bool
// outputs record the same nonpositive-total fallbacks as the face update.
using restore_face_fn = void (*)(at::TensorIterator &);
DECLARE_DISPATCH(restore_face_fn, call_restore_split_face);

}  // namespace at::native
