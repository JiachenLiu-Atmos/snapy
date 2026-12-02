#pragma once

// torch
#include <ATen/TensorIterator.h>
#include <ATen/native/DispatchStub.h>

namespace at::native {

// Reconstruct both faces of each cell into compact or ghost-padded output.
using recon_faces_fn = void (*)(const at::Tensor &w, at::Tensor &faces, int dim,
                                int scheme, bool scale, const at::Tensor &cm,
                                const at::Tensor &cp, bool per_face,
                                bool compact, bool nonnegative);
DECLARE_DISPATCH(recon_faces_fn, call_recon_faces);

// Apply enabled hydro face floors and record one boolean per face and active
// floor.
using face_floors_fn = void (*)(at::Tensor &faces, at::Tensor &masks,
                                bool floor_thermo, double density,
                                double pressure);
DECLARE_DISPATCH(face_floors_fn, call_face_floors);

// FP32 radial pressure and density with their FP64 references. The two bool
// outputs record the same nonpositive-total fallbacks as the face update.
using restore_face_fn = void (*)(at::TensorIterator &);
DECLARE_DISPATCH(restore_face_fn, call_restore_split_face);

}  // namespace at::native
