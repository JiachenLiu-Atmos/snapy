// eigen
#include <Eigen/Dense>

// C/C++
#include <array>

// torch
#include <ATen/TensorIterator.h>
#include <c10/cuda/CUDAGuard.h>

// snap
#include <snap/utils/loops.cuh>

#include "implicit_dispatch.hpp"
#include "vic_kernels.h"

namespace snap {

//! vic_stage's launcher on CUDA: one thread per column, or per (column,
//! layer) for the cell-parallel parts (the assembly and the redistribution)
struct CudaColumns {
  template <int NOPS, int NT = 128, typename F>
  static void columns(at::TensorIterator& iter, F const& f) {
    at::cuda::CUDAGuard device_guard(iter.device());
    std::array<char*, NOPS> data;
    for (int k = 0; k < NOPS; ++k) data[k] = (char*)iter.data_ptr(k);
    auto offset_calc = ::make_offset_calculator<NOPS>(iter);
    at::native::launch_legacy_kernel<NT, 1>(
        iter.numel(), [=] __device__(int col) {
          auto offsets = offset_calc.get(col);
          char* p[NOPS];
          for (int k = 0; k < NOPS; ++k) p[k] = data[k] + offsets[k];
          f(p);
        });
  }

  template <int NOPS, typename F>
  static void cells(at::TensorIterator& iter, int nlayer, F const& f) {
    at::cuda::CUDAGuard device_guard(iter.device());
    std::array<char*, NOPS> data;
    for (int k = 0; k < NOPS; ++k) data[k] = (char*)iter.data_ptr(k);
    auto offset_calc = ::make_offset_calculator<NOPS>(iter);
    int64_t total = iter.numel() * (int64_t)nlayer;
    at::native::launch_legacy_kernel<128, 1>(total, [=] __device__(int idx) {
      int col = idx / nlayer;
      int i = idx % nlayer;
      auto offsets = offset_calc.get(col);
      char* p[NOPS];
      for (int k = 0; k < NOPS; ++k) p[k] = data[k] + offsets[k];
      f(p, i);
    });
  }

  //! the serial column pass of every column, then every cell in parallel:
  //! the column pass writes only mass_fix and, for the partial matrix, the
  //! m_t rows of du, which the cell pass does not touch
  template <int NOPS, typename F, typename G>
  static void redistribute(at::TensorIterator& iter, int nlayer,
                           F const& column, G const& cell) {
    columns<NOPS>(iter, column);
    cells<NOPS>(iter, nlayer, cell);
  }
};

template void vic_stage<CudaColumns>(at::TensorIterator&, VicParams const&);

// the donor sweep of MeshBlock's implicit tracer transfer, one thread per
// column, so no host read decides whether it binds
void donor_cap_cuda(at::Tensor& P, at::Tensor const& held, int is, int ie) {
  at::cuda::CUDAGuard device_guard(P.device());
  TORCH_CHECK(P.is_contiguous() && P.sizes() == held.sizes());
  auto h = held.contiguous();
  int64_t nc1 = P.size(-1), ncol = P.numel() / nc1;

  AT_DISPATCH_FLOATING_TYPES(P.scalar_type(), "donor_cap_cuda", [&]() {
    auto q = P.data_ptr<scalar_t>();
    auto hd = h.data_ptr<scalar_t>();
    at::native::launch_legacy_kernel<128, 1>(ncol, [=] __device__(int col) {
      auto qc = q + col * nc1, hc = hd + col * nc1;
      // downward sends top-down, capped at held + delivered inflow (#484);
      // the need of a short cell is passed on through the relaying cells in
      // both directions, the upper side is served first, the rest is shared
      // by request (the CPU sweep in implicit_dispatch.cpp states the rule)
      scalar_t inflow = 0, rem_up = 0;
      for (int i = ie; i >= is + 1; --i) {
        scalar_t q = qc[i];
        scalar_t room = ::max(hc[i] + inflow, scalar_t(0));
        scalar_t up_req = i < ie ? ::max(qc[i + 1], scalar_t(0)) : scalar_t(0);
        scalar_t want_up =
            i < ie ? ::min(up_req, ::max(-rem_up, scalar_t(0))) : scalar_t(0);
        if (q < 0) {
          // what must go down through this face: the cells below, after
          // their own content, within their requests (bottom-up, recomputed
          // here from the faces below, which the sweep has not touched yet)
          scalar_t need_dn = 0;
          for (int j = is + 1; j <= i; ++j)
            need_dn = ::min(::max(-qc[j], scalar_t(0)),
                            ::max(need_dn - hc[j - 1], scalar_t(0)));
          scalar_t down_req = -q;
          scalar_t give_up = ::min(want_up, room);
          scalar_t give_dn = ::min(need_dn, room - give_up);
          scalar_t rest = ::max(room - give_up - give_dn, scalar_t(0));
          scalar_t d2 = down_req - give_dn;
          scalar_t need = d2 + (up_req - give_up);
          scalar_t share_dn = need > rest ? rest * (d2 / need) : d2;
          q = ::max(q, -(give_dn + share_dn));
          qc[i] = q;
          rem_up = hc[i] + inflow + q - want_up;
          inflow = -q;
        } else {
          rem_up = hc[i] + inflow - want_up;
          inflow = 0;
        }
      }
      scalar_t avail = ::max(hc[is], scalar_t(0));
      for (int i = is + 1; i <= ie; ++i) {
        if (qc[i] > 0) qc[i] = ::min(qc[i], avail);
        avail = ::max(hc[i] + qc[i], scalar_t(0));
      }
    });
  });
}

}  // namespace snap

namespace at::native {

REGISTER_CUDA_DISPATCH(vic_stage, &snap::vic_stage<snap::CudaColumns>);
REGISTER_CUDA_DISPATCH(donor_cap, &snap::donor_cap_cuda);

}  // namespace at::native
