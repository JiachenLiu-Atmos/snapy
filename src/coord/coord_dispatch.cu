// torch
#include <ATen/Dispatch.h>
#include <ATen/TensorIterator.h>
#include <ATen/native/ReduceOpsUtils.h>
#include <c10/cuda/CUDAGuard.h>

// snap
#include <snap/utils/loops.cuh>
#include "coord_dispatch.hpp"
#include "coord_utils_impl.h"

namespace snap {

void call_coord_vec_lower_cuda(at::TensorIterator& iter) {
  at::cuda::CUDAGuard device_guard(iter.device());

  AT_DISPATCH_FLOATING_TYPES(iter.common_dtype(), "call_coord_vec_lower_cuda", [&]() {
    native::gpu_kernel<3>(
        iter, [=] GPU_LAMBDA(char* const data[3], unsigned int strides[3]) {
          auto v2 = reinterpret_cast<scalar_t*>(data[0] + strides[0]);
          auto v3 = reinterpret_cast<scalar_t*>(data[1] + strides[1]);
          auto cth = reinterpret_cast<scalar_t*>(data[2] + strides[2]);
          coord_vec_lower_impl(v2, v3, *cth);
        });
  });
}

void call_coord_vec_raise_cuda(at::TensorIterator& iter) {
  at::cuda::CUDAGuard device_guard(iter.device());

  AT_DISPATCH_FLOATING_TYPES(iter.common_dtype(), "call_coord_vec_raise_cuda", [&]() {
    native::gpu_kernel<3>(
        iter, [=] GPU_LAMBDA(char* const data[3], unsigned int strides[3]) {
          auto v2 = reinterpret_cast<scalar_t*>(data[0] + strides[0]);
          auto v3 = reinterpret_cast<scalar_t*>(data[1] + strides[1]);
          auto cth = reinterpret_cast<scalar_t*>(data[2] + strides[2]);
          coord_vec_raise_impl(v2, v3, *cth);
        });
  });
}

void call_cs_face_rotate_cuda(at::TensorIterator& iter, bool lower) {
  at::cuda::CUDAGuard guard(iter.device());
  if (!iter.can_use_32bit_indexing()) {
    for (auto& sub : iter.with_32bit_indexing()) call_cs_face_rotate_cuda(sub, lower);
    return;
  }
  if (!iter.numel()) return;
  native::gpu_kernel<6>(iter, [=] GPU_LAMBDA(char* const data[6],
                                             unsigned int offsets[6]) {
    auto metric = [&](int k) {
      return *reinterpret_cast<const double*>(data[k] + offsets[k]);
    };
    auto& n = *reinterpret_cast<float*>(data[0] + offsets[0]);
    auto& t = *reinterpret_cast<float*>(data[1] + offsets[1]);
    rotate_face_components(n, t, metric(2), metric(3), metric(4),
                           metric(5), lower);
  });
}

void cs_radial_rotate_cuda(at::TensorIterator& iter, bool inverse) {
  at::cuda::CUDAGuard guard(iter.device());
  if (!iter.can_use_32bit_indexing()) {
    for (auto& sub : iter.with_32bit_indexing())
      cs_radial_rotate_cuda(sub, inverse);
    return;
  }
  if (!iter.numel()) return;
  native::gpu_kernel<4>(
      iter, [=] GPU_LAMBDA(char* const data[4], unsigned int offsets[4]) {
        auto ptr = [&](int k) { return data[k] + offsets[k]; };
        rotate_radial_components(*reinterpret_cast<float*>(ptr(0)),
                                 *reinterpret_cast<float*>(ptr(1)),
                                 *reinterpret_cast<double*>(ptr(2)),
                                 *reinterpret_cast<double*>(ptr(3)), inverse);
      });
}

void cs_traditional_force_cuda(at::TensorIterator& iter) {
  at::cuda::CUDAGuard guard(iter.device());
  if (!iter.can_use_32bit_indexing()) {
    for (auto& sub : iter.with_32bit_indexing()) cs_traditional_force_cuda(sub);
    return;
  }
  if (!iter.numel()) return;
  native::gpu_kernel<17>(
      iter, [] GPU_LAMBDA(char* const data[17], unsigned int offsets[17]) {
        auto at = [&](int k) -> double& {
          return *reinterpret_cast<double*>(data[k] + offsets[k]);
        };
        cs_traditional_force(at(0), at(1), [&](int k) { return float(at(k)); });
      });
}

void call_cs_matrix_vec_cuda(at::TensorIterator& iter) {
  at::cuda::CUDAGuard device_guard(iter.device());

  AT_DISPATCH_FLOATING_TYPES(iter.common_dtype(), "call_cs_matrix_vec_cuda",
                             [&]() {
    native::gpu_kernel<12>(
        iter, [=] GPU_LAMBDA(char* const data[12],
                             unsigned int strides[12]) {
          auto load = [&](int operand) {
            return *reinterpret_cast<scalar_t*>(data[operand] +
                                                strides[operand]);
          };
          auto out0 = reinterpret_cast<scalar_t*>(data[0] + strides[0]);
          auto out1 = reinterpret_cast<scalar_t*>(data[1] + strides[1]);
          auto out2 = reinterpret_cast<scalar_t*>(data[2] + strides[2]);
          scalar_t v0 = *out0;
          scalar_t v1 = *out1;
          scalar_t v2 = *out2;
          *out0 = load(3) * v0 + load(4) * v1 + load(5) * v2;
          *out1 = load(6) * v0 + load(7) * v1 + load(8) * v2;
          *out2 = load(9) * v0 + load(10) * v1 + load(11) * v2;
        });
  });
}

} // namespace snap

namespace at::native {

REGISTER_CUDA_DISPATCH(call_coord_vec_lower,
                       &snap::call_coord_vec_lower_cuda);
REGISTER_CUDA_DISPATCH(call_coord_vec_raise,
                       &snap::call_coord_vec_raise_cuda);
REGISTER_CUDA_DISPATCH(call_cs_radial_rotate, &snap::cs_radial_rotate_cuda);
REGISTER_CUDA_DISPATCH(call_cs_face_rotate, &snap::call_cs_face_rotate_cuda);
REGISTER_CUDA_DISPATCH(call_cs_traditional_force,
                       &snap::cs_traditional_force_cuda);
REGISTER_CUDA_DISPATCH(call_cs_matrix_vec,
                       &snap::call_cs_matrix_vec_cuda);

}  // namespace at::native
