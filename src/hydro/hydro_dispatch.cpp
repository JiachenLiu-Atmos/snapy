// torch
#include <ATen/Dispatch.h>
#include <ATen/Parallel.h>
#include <torch/torch.h>

// snap
#include <snap/utils/on_host.hpp>

#include "hydro_dispatch.hpp"
#include "hydro_ref_x1_impl.h"

namespace snap {

void hydro_pressure_scan_x1_cpu(torch::Tensor const& rho,
                                torch::Tensor const& dx1f,
                                torch::Tensor const& anchor,
                                torch::Tensor const& lo,
                                torch::Tensor const& hi, int iu, double grav) {
  int nc1 = rho.size(-1), columns = rho.numel() / nc1;
  AT_DISPATCH_FLOATING_TYPES(
      rho.scalar_type(), "hydro_pressure_scan_x1_cpu", [&] {
        at::parallel_for(0, columns, 0, [&](int64_t begin, int64_t end) {
          for (int64_t c = begin; c < end; ++c)
            hydro_ref_x1_pressure_scan_impl<scalar_t, false>(
                rho.data_ptr<scalar_t>(), dx1f.data_ptr<scalar_t>(),
                anchor.data_ptr<scalar_t>()[c], lo.data_ptr<scalar_t>(),
                hi.data_ptr<scalar_t>(), c, nc1, iu, scalar_t(grav));
        });
      });
}

void uniform_split_cpu(const torch::Tensor& rho, const torch::Tensor& p,
                       const torch::Tensor& dr, const torch::Tensor& dp,
                       const torch::Tensor& dx, const torch::Tensor& result,
                       int iu, double g, bool inner, bool outer, bool clamp) {
  int n = dx.numel();
  auto count = dr.numel();
  auto r = rho.data_ptr<double>(), pressure = p.data_ptr<double>();
  auto widths = dx.data_ptr<double>(), out = result.data_ptr<double>();
  AT_DISPATCH_FLOATING_TYPES(dr.scalar_type(), "uniform_split_cpu", [&] {
    auto rd = dr.data_ptr<scalar_t>(), pd = dp.data_ptr<scalar_t>();
    at::parallel_for(0, count / n, 0, [&](int64_t first, int64_t end) {
      std::vector<SRS> scratch((IPR + 7) * n);
      UniformSplitColumn col(scratch.data(), n);
      for (int i = 0; i < n; ++i) col.dx[i] = widths[i];
      for (auto c = first; c < end; ++c) {
        auto k = c * n;
        for (int i = 0; i < n; ++i) {
          col.w[IDN * n + i] = {r[(rho.numel() == n ? 0 : k) + i], rd[k + i]};
          col.w[IPR * n + i] = {pressure[(p.numel() == n ? 0 : k) + i],
                                pd[k + i]};
        }
        for (int i = 0; i < n; ++i)
          col.pref[i] = SRS(g) * col.w[IDN * n + i] * col.dx[i];
        for (int j = -2; j < n + 2; ++j) col.ratio(j, iu, inner, outer, clamp);
        col.scan(iu, g);
        for (int i = 0; i < n; ++i) col.smooth(i, iu, inner, outer, clamp);
        for (int i = 0; i < n; ++i)
          col.cell(i, iu, g, inner, outer, clamp, out + k, count);
      }
    });
  });
}

void hydro_ref_x1_cpu(torch::Tensor const& w, torch::Tensor const& dx1f,
                      torch::Tensor const& anchor, torch::Tensor const& psf_lo,
                      torch::Tensor const& psf_hi, torch::Tensor const& pref,
                      torch::Tensor const& dsf, torch::Tensor const& dref,
                      int iu, double grav, int x1_grid, bool phys_in,
                      bool phys_out, bool wall_clamp,
                      torch::Tensor const& rows) {
  TORCH_CHECK(x1_grid != kX1RefStretched || rows.defined(),
              "hydro_ref_x1: a stretched x1 needs its six-face rows");
  int ncolumns = w.size(1) * w.size(2);
  int nc1 = w.size(3);
  // A trailing pair dimension selects finite-increment reference arithmetic.
  if (w.dim() == 5) {
    TORCH_CHECK(w.scalar_type() == torch::kFloat64 && w.size(4) == 2,
                "split reference requires packed FP64 pairs");
    auto ptr = [](torch::Tensor const& t) -> SRS* {
      return t.defined() ? reinterpret_cast<SRS*>(t.data_ptr<double>())
                         : nullptr;
    };
    at::parallel_for(0, ncolumns, 0, [&](int64_t begin, int64_t end) {
      for (int column = begin; column < end; ++column)
        hydro_ref_x1_impl(ptr(w), ptr(dx1f), ptr(anchor), ptr(psf_lo),
                          ptr(psf_hi), ptr(pref), ptr(dsf), ptr(dref), column,
                          ncolumns, nc1, iu, SRS(grav), x1_grid, phys_in,
                          phys_out, wall_clamp, ptr(rows));
    });
    return;
  }
  AT_DISPATCH_FLOATING_TYPES(w.scalar_type(), "hydro_ref_x1_cpu", [&] {
    auto anchor_ptr = anchor.defined() ? anchor.data_ptr<scalar_t>() : nullptr;
    auto rows_ptr = rows.defined() ? rows.data_ptr<scalar_t>() : nullptr;
    at::parallel_for(0, ncolumns, 0, [&](int64_t begin, int64_t end) {
      for (int64_t column = begin; column < end; ++column) {
        hydro_ref_x1_impl(w.data_ptr<scalar_t>(), dx1f.data_ptr<scalar_t>(),
                          anchor_ptr, psf_lo.data_ptr<scalar_t>(),
                          psf_hi.data_ptr<scalar_t>(),
                          pref.data_ptr<scalar_t>(), dsf.data_ptr<scalar_t>(),
                          dref.data_ptr<scalar_t>(), static_cast<int>(column),
                          ncolumns, nc1, iu, scalar_t(grav), x1_grid, phys_in,
                          phys_out, wall_clamp, rows_ptr);
      }
    });
  });
}

}  // namespace snap

namespace at::native {

DEFINE_DISPATCH(call_hydro_pressure_scan_x1);
REGISTER_ALL_CPU_DISPATCH(call_hydro_pressure_scan_x1,
                          &snap::hydro_pressure_scan_x1_cpu);
REGISTER_MPS_DISPATCH(call_hydro_pressure_scan_x1,
                      &snap::OnHost<&snap::hydro_pressure_scan_x1_cpu>::run);
DEFINE_DISPATCH(call_dry_covariance);
REGISTER_NO_CPU_DISPATCH(call_dry_covariance);
DEFINE_DISPATCH(call_count_mask);
REGISTER_NO_CPU_DISPATCH(call_count_mask);
DEFINE_DISPATCH(call_uniform_split);
REGISTER_ALL_CPU_DISPATCH(call_uniform_split, &snap::uniform_split_cpu);
DEFINE_DISPATCH(call_hydro_ref_x1);
REGISTER_ALL_CPU_DISPATCH(call_hydro_ref_x1, &snap::hydro_ref_x1_cpu);
REGISTER_MPS_DISPATCH(call_hydro_ref_x1,
                      &snap::OnHost<&snap::hydro_ref_x1_cpu>::run);

}  // namespace at::native
