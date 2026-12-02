#pragma once

// torch
#include <ATen/native/DispatchStub.h>
#include <torch/torch.h>

namespace snap {

enum X1RefGrid : int {
  kX1RefNonUniform = 0,
  kX1RefUniform = 1,
  kX1RefStretched = 2
};

//! The CPU kernel, which MPS runs through OnHost; also callable from tests.
void hydro_pressure_scan_x1_cpu(torch::Tensor const& rho,
                                torch::Tensor const& dx1f,
                                torch::Tensor const& anchor,
                                torch::Tensor const& lo,
                                torch::Tensor const& hi, int iu, double grav);

}  // namespace snap

namespace at::native {

// Dry horizontal covariance: FP32 face/enthalpy rows and FP64 pressure
// geometry.
using dry_covariance_fn = void (*)(
    const at::Tensor& state, const at::Tensor& enth, const at::Tensor& pressure,
    const at::Tensor& x1v, const at::Tensor& moment, const at::Tensor& shift,
    at::Tensor& out, int normal, int il, int iu);
DECLARE_DISPATCH(dry_covariance_fn, call_dry_covariance);

using count_mask_fn = void (*)(at::Tensor const& mask, at::Tensor slot);
DECLARE_DISPATCH(count_mask_fn, call_count_mask);

using hydro_ref_x1_fn =
    void (*)(torch::Tensor const& w, torch::Tensor const& dx1f,
             torch::Tensor const& anchor, torch::Tensor const& psf_lo,
             torch::Tensor const& psf_hi, torch::Tensor const& pref,
             torch::Tensor const& dsf, torch::Tensor const& dref, int iu,
             double grav, int x1_grid, bool phys_in, bool phys_out,
             bool wall_clamp, torch::Tensor const& rows);

DECLARE_DISPATCH(hydro_ref_x1_fn, call_hydro_ref_x1);

using uniform_split_fn = void (*)(const torch::Tensor&, const torch::Tensor&,
                                  const torch::Tensor&, const torch::Tensor&,
                                  const torch::Tensor&, const torch::Tensor&,
                                  int, double, bool, bool, bool);
DECLARE_DISPATCH(uniform_split_fn, call_uniform_split);

using hydro_pressure_scan_x1_fn = void (*)(torch::Tensor const& rho,
                                           torch::Tensor const& dx1f,
                                           torch::Tensor const& anchor,
                                           torch::Tensor const& lo,
                                           torch::Tensor const& hi, int iu,
                                           double grav);
DECLARE_DISPATCH(hydro_pressure_scan_x1_fn, call_hydro_pressure_scan_x1);

}  // namespace at::native
