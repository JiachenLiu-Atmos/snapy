#pragma once

#include <array>

// torch
#include <ATen/TensorIterator.h>
#include <ATen/native/DispatchStub.h>

namespace at::native {

using divergence_fn = void (*)(at::Tensor &out,
                               const std::array<at::Tensor, 3> &flux,
                               const std::array<at::Tensor, 3> &area,
                               const at::Tensor &volume,
                               const std::array<int, 3> &first,
                               const std::array<int, 3> &end);
DECLARE_DISPATCH(divergence_fn, call_flux_divergence);

using coord_vec_fn = void (*)(at::TensorIterator &iter);
using cs_matrix_vec_fn = void (*)(at::TensorIterator &iter);

using cs_face_rotate_fn = void (*)(at::TensorIterator &iter, bool lower);
DECLARE_DISPATCH(cs_face_rotate_fn, call_cs_face_rotate);
DECLARE_DISPATCH(cs_face_rotate_fn, call_cs_radial_rotate);

DECLARE_DISPATCH(coord_vec_fn, call_cs_traditional_force);
DECLARE_DISPATCH(coord_vec_fn, call_coord_vec_lower);
DECLARE_DISPATCH(coord_vec_fn, call_coord_vec_raise);
DECLARE_DISPATCH(cs_matrix_vec_fn, call_cs_matrix_vec);

}  // namespace at::native
