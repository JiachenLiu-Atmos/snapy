// eigen
#include <Eigen/Dense>

// torch
#include <ATen/TensorIterator.h>
#include <torch/torch.h>

// snap
#include <snap/utils/on_host.hpp>

#include "implicit_dispatch.hpp"
#include "vic_kernels.h"

namespace snap {

//! vic_stage's launcher on a CPU (and MPS, through OnHost): the columns in
//! parallel, each one serially, its cells in order
struct CpuColumns {
  template <int NOPS, int NT = 0, typename F>
  static void columns(at::TensorIterator& iter, F const& f) {
    int grain_size = iter.numel() / at::get_num_threads();
    iter.for_each(
        [&](char** data, const int64_t* strides, int64_t n) {
          char* p[NOPS];
          for (int64_t col = 0; col < n; ++col) {
            for (int k = 0; k < NOPS; ++k) p[k] = data[k] + col * strides[k];
            f(p);
          }
        },
        grain_size);
  }

  template <int NOPS, typename F>
  static void cells(at::TensorIterator& iter, int nlayer, F const& f) {
    columns<NOPS>(iter, [&](char* const* p) {
      for (int i = 0; i < nlayer; ++i) f(p, i);
    });
  }

  template <int NOPS, typename F, typename G>
  static void redistribute(at::TensorIterator& iter, int nlayer,
                           F const& column, G const& cell) {
    columns<NOPS>(iter, [&](char* const* p) {
      column(p);
      for (int i = 0; i < nlayer; ++i) cell(p, i);
    });
  }
};

template void vic_stage<CpuColumns>(at::TensorIterator&, VicParams const&);

// the donor sweep of MeshBlock's implicit tracer transfer, skipped when no
// donor can overdraw
void donor_cap_cpu(at::Tensor& P, at::Tensor const& held, int is, int ie) {
  int nf = ie - is;
  if (nf <= 0) return;
  auto qf = P.narrow(-1, is + 1, nf);
  auto cap = held.narrow(-1, is, nf).clone();
  cap.narrow(-1, 1, nf - 1) += P.narrow(-1, is + 1, nf - 1);
  auto binds = (qf > cap) | (qf < -held.narrow(-1, is + 1, nf));
  if (binds.any().item<bool>()) {
    // downward sends top-down. A cell's room is its SIGNED content plus the
    // inflow delivered from above, cut at zero (#484), so a short cell fills
    // its own shortfall first. The need of a short cell is passed on through
    // the cells that relay to it, in both directions: need_dn[i] is what must
    // go down through face i so that the cells below it, after their own
    // content, end at zero (bottom-up, within the requests); a cell's unmet
    // upward need is carried in rem_up, the cell after the sends it wants.
    // The upper side is served first, since its other source has already
    // acted while the lower cell can still be repaid from below; what is
    // left is shared between the two requests in proportion to what each
    // still asks. The downward cap is the repayment plus the share; the
    // upward send is capped by the bottom-up sweep from what remains.
    auto zero = torch::zeros_like(held.select(-1, ie));
    std::vector<torch::Tensor> need_dn(ie + 1);
    need_dn[is] = zero;
    for (int i = is + 1; i <= ie; ++i) {
      auto down_req = (-P.select(-1, i)).clamp_min(0.);
      need_dn[i] = torch::minimum(
          down_req, (need_dn[i - 1] - held.select(-1, i - 1)).clamp_min(0.));
    }
    auto inflow = zero;
    auto rem_up = zero;                   // the upper cell after its own sends
    for (int i = ie; i >= is + 1; --i) {  // q: the face between i-1 and i
      auto q = P.select(-1, i);
      auto down = q < 0.;
      auto held_i = held.select(-1, i);
      auto room = (held_i + inflow).clamp_min(0.);
      auto down_req = (-q).clamp_min(0.);
      auto up_req =
          i < ie ? P.select(-1, i + 1).clamp_min(0.) : torch::zeros_like(q);
      auto want_up = i < ie ? torch::minimum(up_req, (-rem_up).clamp_min(0.))
                            : torch::zeros_like(q);
      auto give_up = torch::minimum(want_up, room);
      auto give_dn = torch::minimum(need_dn[i], room - give_up);
      auto rest = (room - give_up - give_dn).clamp_min(0.);
      auto d2 = down_req - give_dn;
      auto need = d2 + (up_req - give_up);
      auto share_dn =
          torch::where(need > rest, rest * (d2 / need.clamp_min(1e-300)), d2);
      auto cap_dn = give_dn + share_dn;
      q.copy_(torch::where(down, torch::maximum(q, -cap_dn), q));
      rem_up = held_i + inflow + torch::where(down, q, torch::zeros_like(q)) -
               want_up;
      inflow = torch::where(down, -q, torch::zeros_like(q));
    }
    auto avail = held.select(-1, is).clamp_min(0.);
    for (int i = is + 1; i <= ie; ++i) {
      auto q = P.select(-1, i);
      q.copy_(torch::where(q > 0., torch::minimum(q, avail), q));
      avail = (held.select(-1, i) + q).clamp_min(0.);
    }
  }
}

}  // namespace snap

namespace at::native {

DEFINE_DISPATCH(vic_stage);
DEFINE_DISPATCH(donor_cap);

REGISTER_ALL_CPU_DISPATCH(vic_stage, &snap::vic_stage<snap::CpuColumns>);
REGISTER_ALL_CPU_DISPATCH(donor_cap, &snap::donor_cap_cpu);

REGISTER_MPS_DISPATCH(vic_stage,
                      &snap::OnHost<&snap::vic_stage<snap::CpuColumns>>::run);
REGISTER_MPS_DISPATCH(donor_cap, &snap::donor_cap_cpu);  // plain torch ops

}  // namespace at::native
