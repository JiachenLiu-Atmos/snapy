#include <limits>
#include <memory>
#include <snap/coord/coord_rotation.hpp>
#include <snap/coord/spherical_utils.hpp>
#include <snap/eos/ideal_moist.hpp>
#include <snap/layout/exchange.hpp>
#include <snap/mesh/exchange_cut.hpp>
#include <snap/mesh/meshblock.hpp>
#include <type_traits>

#include "acoustic_filter_dispatch.hpp"
#include "gravity_work.hpp"
#include "hydro.hpp"

namespace {
using snap::AcousticFilter;
using torch::Tensor;

template <typename Real>
void acoustic_cpu(const at::Tensor &, AcousticFilter<Real> op,
                  typename AcousticFilter<Real>::Pass pass) {
  for (int k = 0; k < op.count(); ++k) op(k, pass);
}

// A physical boundary mirrors the partner index, including for velocity,
// so both ends use the same pair data. A local periodic boundary wraps.
void physical_halo(Tensor f, int dim, int ng, int n, int depth, int side,
                   bool periodic) {
  int dst = side ? ng + n : ng - depth;
  int src = (side != periodic) ? ng + n - depth : ng;
  auto inside = f.narrow(dim, src, depth);
  f.narrow(dim, dst, depth)
      .copy_(periodic || depth == 1 ? inside : inside.flip(dim));
}

void fill_radial(const snap::MeshBlockImpl *block, Tensor f, int depth) {
  using namespace snap;
  auto co = block->pcoord->options;
  Exchange ex(block);
  // Transport peers include a periodic wrap across split columns. The
  // gravity-work neighbours intentionally exclude every periodic column.
  auto [below, above] = ex.x1_seam_peers(false);
  int ng = co->nghost(), n = co->nx1();
  if (below >= 0 || above >= 0) {
    auto [lo, hi] =
        ex.x1_seam_slab(f.narrow(3, ng, depth).contiguous(),
                        f.narrow(3, ng + n - depth, depth).contiguous(),
                        kTagAcousticColumn, false);
    if (below >= 0) f.narrow(3, ng - depth, depth).copy_(lo);
    if (above >= 0) f.narrow(3, ng + n, depth).copy_(hi);
  }
  for (int side : {0, 1}) {
    if ((side ? above : below) < 0)
      physical_halo(f, 3, ng, n, depth, side,
                    ex.kind(side) == FaceKind::periodic);
  }
}

// Pack depth into the channel index, nearest cell first. The seam exchange
// orders the along-edge index even when one panel's x2 joins another's x3.
// Exchange x1 first so a 2-D diagonal crossing two block faces is available.
void fill_halos(const snap::MeshBlockImpl *block, Tensor f, int depth,
                bool horizontal_only) {
  using namespace snap;
  auto co = block->pcoord->options;
  int ng = co->nghost();
  Exchange ex(block);
  if (!horizontal_only) fill_radial(block, f, depth);
  // An x2 edge can meet an x3 edge. Post all horizontal faces before
  // waiting for any peer, including when a panel spans several ranks.
  auto layout = block->get_layout();
  bool compact = depth == 1;
  auto edge_view = [&](int axis) {
    auto slab = axis == 2 ? f.transpose(1, 2) : f;
    // The box stencil never offsets two axes at once. Only the owned
    // along-edge columns and radial levels have a neighbour on this face.
    if (compact)
      return slab.narrow(2, ng, axis == 2 ? co->nx3() : co->nx2())
          .narrow(3, ng, co->nx1());
    return slab;
  };
  auto sides = std::make_shared<std::vector<Exchange::SeamSide>>();
  sides->reserve(4);
  for (int axis : {2, 3}) {
    int n = axis == 2 ? co->nx2() : co->nx3();
    if (n == 1) continue;
    auto slab = edge_view(axis);
    auto pack = [&](int start, bool upper) {
      auto rows = slab.narrow(1, start, depth);
      if (compact) return rows.squeeze(1).contiguous();
      if (upper) rows = rows.flip(1);
      return rows.flatten(0, 1).clone();
    };
    bool split =
        layout &&
        (layout->options->is_cubed_sphere() ||
         (axis == 2 ? layout->options->px() : layout->options->py()) > 1);
    for (int side : {0, 1}) {
      int edge = 2 * (axis - 2) + side;
      Exchange::SeamSide s{axis, edge, {}, {}};
      if (split && ex.resolve_seam(s, false)) {
        s.send = pack(side ? ng + n - depth : ng, side).contiguous();
        sides->push_back(std::move(s));
      } else {
        physical_halo(slab, 1, ng, n, depth, side,
                      ex.kind(edge + 2) == FaceKind::periodic);
      }
    }
  }
  if (sides->empty()) return;
  // Capture the pack and unpack on device. The host rendezvous replays
  // between them. Its closure retains this pass's distinct send buffers
  // and the local peers' matching tensors for the lifetime of the graph.
  exchange_cut([ex, sides]() { ex.seam_exchange(*sides, kTagAcousticSides); });
  for (auto const &s : *sides) {
    auto slab = edge_view(s.dim);
    int n = s.dim == 2 ? co->nx2() : co->nx3();
    bool upper = s.side % 2;
    auto dst = slab.narrow(1, upper ? ng + n : ng - depth, depth);
    auto rows = (s.reversed ? s.recv.flip(1) : s.recv).view(dst.sizes());
    dst.copy_(upper || compact ? rows : rows.flip(1));
  }
}
}  // namespace

namespace at::native {
DEFINE_DISPATCH(call_acoustic_filter_float);
DEFINE_DISPATCH(call_acoustic_filter_double);
REGISTER_ALL_CPU_DISPATCH(call_acoustic_filter_float, &acoustic_cpu<float>);
REGISTER_ALL_CPU_DISPATCH(call_acoustic_filter_double, &acoustic_cpu<double>);
}  // namespace at::native

namespace snap {

std::function<void(MeshBlockImpl const *, Tensor const &, Tensor const &)> &
acoustic_filter_capture() {
  static std::function<void(MeshBlockImpl const *, Tensor const &,
                            Tensor const &)>
      sink;
  return sink;
}

void HydroImpl::filter_acoustic_increment(const Tensor &w_in, Tensor &du,
                                          Variables const &vars, Tensor ds) {
  auto coord = pmb->pcoord;
  auto co = coord->options;
  int nz = co->nx1(), nx = co->nx2(), ny = co->nx3(), ng = co->nghost();
  bool box = nx > 1 && ny > 1;
  bool sphere = co->type() == "gnomonic-equiangle";
  double cfl = pmb->pintg->options->cfl();
  double start = box ? .7 : .9;
  bool horizontal_only = static_cast<bool>(picorr);
  bool polar = co->type() == "spherical-polar";
  auto *moist = dynamic_cast<IdealMoistImpl *>(peos.get());
  TORCH_CHECK(moist, "acoustic-filter requires the ideal-moist EOS");
  TORCH_CHECK(
      (!sphere && !polar) || options->conserve_axial_momentum() == "off",
      "acoustic-filter requires conserve-axial-momentum off");
  TORCH_CHECK(options->grav() && options->grav()->grav1() < 0. &&
                  options->grav()->grav2() == 0. &&
                  options->grav()->grav3() == 0. &&
                  options->grav()->non_hydrostatic() == 1. &&
                  !options->disable_flux_x1() &&
                  (nx == 1 || !options->disable_flux_x2()) &&
                  (ny == 1 || !options->disable_flux_x3()),
              "acoustic-filter needs full negative "
              "vertical gravity and all active flux directions");
  TORCH_CHECK(!pmb->eb_geometry(),
              "acoustic-filter does not support embedded boundaries");
  TORCH_CHECK(
      ng >= 3 && nz >= 3 && (nx == 1 || nx >= 3) && (ny == 1 || ny >= 3),
      "acoustic-filter requires three halo cells and at least three "
      "owned cells per active direction");
  TORCH_CHECK(cfl > 0. && cfl <= 1.8 && pmb->options->intg()->type() == "rk3",
              "acoustic-filter requires RK3 and a configured CFL in (0, 1.8]");
  if (cfl <= start || (horizontal_only && nx == 1 && ny == 1)) return;

  auto w = w_in.contiguous();
  auto delta = du.contiguous();
  int nv = w.size(0);
  int nt = pmb->pscalar->nvar();
  TORCH_CHECK(
      (w.is_cpu() || w.is_cuda()) && delta.device() == w.device() &&
          (w.scalar_type() == torch::kFloat32 ||
           w.scalar_type() == torch::kFloat64) &&
          delta.dtype() == w.dtype() && w.dim() == 4 &&
          w.sizes() == delta.sizes() && w.size(1) == co->nc3() &&
          w.size(2) == co->nc2() && w.size(3) == co->nc1() &&
          w[IDN].numel() <= std::numeric_limits<int>::max() / (nv + 3 + nt),
      "acoustic-filter requires matching FP32 or FP64 CPU/CUDA fields "
      "with 32-bit indices");
  auto [cv, gas, offset] = moist->pressure_coefficients(w);
  TORCH_CHECK(
      cv.defined() && cv.numel() == 1 + nv - ICY && gas.numel() == cv.numel() &&
          offset.numel() == cv.numel() && cv.is_contiguous() &&
          gas.is_contiguous() && offset.is_contiguous(),
      "acoustic-filter needs the species coefficients from the stage EOS");

  auto packet =
      torch::zeros({nv + 3 + nt, co->nc3(), co->nc2(), co->nc1()}, w.options());
  Tensor tracer_change;
  if (nt) {
    TORCH_CHECK(ds.defined() && ds.is_contiguous() &&
                    ds.device() == w.device() && ds.dtype() == w.dtype() &&
                    ds.sizes() == packet.narrow(0, nv + 3, nt).sizes(),
                "acoustic-filter needs a tracer increment matching the state "
                "precision");
    // All transport, the vertical implicit correction and native dry
    // sources must have updated both provisional states before this ratio.
    auto dry = dry_density(vars.at("hydro_u")) + delta[IDN];
    auto held = vars.at("scalar_s") + ds;
    packet.narrow(0, nv + 3, nt).copy_(torch::where(dry > 0., held / dry, 0.));
    // Sum the small pair contributions before adding them to an increment
    // that may already remove almost all of a donor's tracer.
    tracer_change = torch::zeros_like(ds);
  }
  auto change = torch::zeros_like(w);
  auto mass = torch::zeros_like(w[IDN]);
  auto velocity = packet.narrow(0, IVX, 3);
  velocity.copy_(w.narrow(0, IVX, 3));
  int panel = 0;
  Tensor alpha, beta;
  if (sphere || polar) {
    alpha = coord->x2v.to(w.options()).view({1, -1, 1});
    beta = coord->x3v.to(w.options()).view({-1, 1, 1});
    if (sphere) {
      auto layout = pmb->get_layout();
      panel = layout->panel_of(layout->options->rank());
      PanelRotation().contra_to_cart_(velocity, panel, alpha, beta);
    } else {
      sph_contra_to_cart_(velocity, alpha, beta);
    }
  }
  double g = options->grav()->grav1();
  packet[nv + 1].copy_(coord->cell_volume_as(w));
  packet[nv + 2].copy_(-g * (coord->x1v - co->global_x1min()));
  double rate = (1. - (start / cfl) * (start / cfl)) /
                (1. - (start / 1.8) * (start / 1.8));
  auto run = [&](auto strength) {
    using Real = decltype(strength);
    using Op = AcousticFilter<Real>;
    Op op{w.data_ptr<Real>(),
          delta.data_ptr<Real>(),
          cv.data_ptr<Real>(),
          gas.data_ptr<Real>(),
          offset.data_ptr<Real>(),
          packet.data_ptr<Real>(),
          change.data_ptr<Real>(),
          mass.data_ptr<Real>(),
          nullptr,
          nullptr,
          nz,
          nx,
          ny,
          ng,
          nv,
          co->nc1(),
          co->nc1() * co->nc2(),
          int(mass.numel()),
          strength,
          horizontal_only,
          nt,
          nt ? tracer_change.data_ptr<Real>() : nullptr};
    auto launch = [&](typename Op::Pass pass,
                      typename Op::Region region = Op::whole) {
      op.region = region;
      if constexpr (std::is_same_v<Real, float>)
        at::native::call_acoustic_filter_float(w.device().type(), w, op, pass);
      else
        at::native::call_acoustic_filter_double(w.device().type(), w, op, pass);
    };
    launch(Op::project);
    if (!box) {
      fill_halos(pmb, packet, 3, horizontal_only);
      launch(Op::transfer);
      return;
    }
    auto field = packet.narrow(0, IDN, 1);
    auto next = torch::zeros_like(field);
    op.next = next.data_ptr<Real>();
    op.base = field.data_ptr<Real>();
    // One schedule on every layout. Each smoothing pass reads one halo layer,
    // which the seams refill before the next pass. A schedule that depends on
    // the rank count makes the increment depend on the rank count as well.
    fill_halos(pmb, packet, 1, horizontal_only);
    auto initial = field.clone();
    op.base = initial.data_ptr<Real>();
    for (int pass = 0; pass < 3; ++pass) {
      launch(Op::smooth);
      field.copy_(next);
      fill_halos(pmb, field, 1, horizontal_only);
    }
    launch(Op::transfer);
  };
  if (w.scalar_type() == torch::kFloat32)
    run(static_cast<float>(rate));
  else
    run(rate);
  if (nt) ds.add_(tracer_change);
  if (sphere) {
    PanelRotation().cart_to_face_rows_(change.narrow(0, IVX, 3), panel, alpha,
                                       beta, coord->cosine_cell_kj_as(w));
  } else if (polar) {
    sph_cart_to_contra_(change.narrow(0, IVX, 3), alpha, beta);
  }
  // All transfers stay on one height when x1 is implicit. The column
  // solver has already accounted for the vertical mass and its work.
  if (horizontal_only || !radial_exact_work()) {
    if (auto &sink = acoustic_filter_capture(); sink)
      sink(pmb, change, tracer_change);
    du.add_(change);
    return;
  }
  // Each pair carries the cell potential. Match the parent's higher moment
  // of gravitational energy for the extra mass transfer as well.
  int is = coord->il(), ie = coord->iu() + 1;
  auto [below, above] = x1_neighbors();
  change[IPR].slice(-1, is, ie) += corrected_pe_works(
      {mass.slice(-1, is, ie)}, coord->x1f_as(w), coord->x1v_as(w), is, ie, g,
      x1_measure(co->type()), below >= 0, above >= 0,
      [&](std::vector<Tensor> &rows) {
        Exchange(pmb).x1_rows(rows, 1, false, kTagAcousticMass);
      },
      &_pe_work)[0];
  if (auto &sink = acoustic_filter_capture(); sink)
    sink(pmb, change, tracer_change);
  du.add_(change);
}
}  // namespace snap
