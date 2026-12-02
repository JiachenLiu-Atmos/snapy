#pragma once

// torch
#include <ATen/TensorIterator.h>
#include <torch/torch.h>

#include "eos_dispatch.hpp"

namespace snap {

namespace detail {
// CUDA, ny > 0, one floating dtype, no autograd: one kernel (species_sum.cu)
// with the loop's order and rounding; anything else takes the loop
inline bool species_kernel_ok(torch::Tensor const& y, torch::Tensor const& c) {
  auto t = y.scalar_type();
  return y.is_cuda() && y.dim() > 1 && y.size(0) > 0 &&
         c.device() == y.device() && c.scalar_type() == t &&
         (t == torch::kFloat64 || t == torch::kFloat32) &&
         !(torch::GradMode::is_enabled() &&
           (y.requires_grad() || c.requires_grad()));
}

// reads y (and c, form 0) in place; each cell starts at its species 0
inline torch::Tensor species_kernel(int form, torch::Tensor const& y,
                                    torch::Tensor c) {
  auto out = torch::empty_like(y[0]);
  auto out_view = out.unsqueeze(0).expand(y.sizes());
  at::TensorIteratorConfig cfg;
  cfg.resize_outputs(false)
      .check_all_same_dtype(true)
      .set_check_mem_overlap(false)
      .declare_static_shape(y.sizes(), /*squash_dims=*/0)
      .add_output(out_view)
      .add_input(y);
  int64_t sc = c.stride(0);
  if (form == 0) {
    while (c.dim() < y.dim()) c = c.unsqueeze(-1);
    cfg.add_owned_input(c.expand(y.sizes()));
  }
  auto iter = cfg.build();
  at::native::species_sum_stub(y.device().type(), iter, form, y.size(0),
                               y.stride(0), sc);
  return out;
}
}  // namespace detail

// Internal to the EOS sources: sums over the leading (species) axis that do
// not depend on where the element sits in memory.

// sum_k y[k] * c[k] over the leading (species) axis, accumulated one species
// at a time with elementwise ops. A sum(0) or matmul over that axis of a
// block's strided (nvar, nc3, nc2, nc1) view rounds by memory position, so
// identical states in different columns could come out 1 ulp apart.
inline torch::Tensor species_dot(torch::Tensor const& y,
                                 torch::Tensor const& c) {
  if (detail::species_kernel_ok(y, c)) return detail::species_kernel(0, y, c);
  auto acc = y[0] * c[0];
  for (int64_t k = 1; k < y.size(0); ++k) acc = acc + y[k] * c[k];
  return acc;
}

// sum_k y[k] over the leading (species) axis, accumulated the same way
inline torch::Tensor species_total(torch::Tensor const& y) {
  if (y.size(0) > 1 && detail::species_kernel_ok(y, y))
    return detail::species_kernel(1, y, y);
  auto acc = y[0];
  for (int64_t k = 1; k < y.size(0); ++k) acc = acc + y[k];
  return acc;
}

// 1 - sum_k y[k] over the leading (species) axis, subtracted one species at a
// time like the kernels' dry_fraction (ideal_moist_impl.h); `like` sets the
// shape and dtype of the 1. Not 1 - species_total(y): that associates
// differently.
inline torch::Tensor species_complement(torch::Tensor const& like,
                                        torch::Tensor const& y) {
  if (detail::species_kernel_ok(y, like) && like.sizes() == y[0].sizes())
    return detail::species_kernel(2, y, like);
  auto rd = torch::ones_like(like);
  for (int64_t k = 0; k < y.size(0); ++k) rd = rd - y[k];
  return rd;
}

}  // namespace snap
