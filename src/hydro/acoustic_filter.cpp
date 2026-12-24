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

// Every block has the same potential at every horizontal position on
// one radial level, including ghosts. In the first message, use that slot
// for the second layer's r and append its volume. Preserve tracer order.
// The second message carries only two layers of the Horner iterate.
template <typename Real>
Tensor pack_two(const AcousticFilter<Real> &op, Tensor near, Tensor far) {
  int phi = op.nvar + 2;
  std::vector<Tensor> rows{near.narrow(0, 0, phi), far.narrow(0, snap::IDN, 1)};
  if (op.ntracer) rows.push_back(near.narrow(0, phi + 1, op.ntracer));
  rows.push_back(far.narrow(0, op.nvar + 1, 1));
  return torch::cat(rows);
}

template <typename Real>
void unpack_two(const AcousticFilter<Real> &op, Tensor near, Tensor far,
                Tensor rows) {
  if (near.size(0) == 1) {
    near.copy_(rows.narrow(0, 0, 1));
    far.copy_(rows.narrow(0, 1, 1));
    return;
  }
  int phi = op.nvar + 2;
  near.narrow(0, 0, phi).copy_(rows.narrow(0, 0, phi));
  if (op.ntracer)
    near.narrow(0, phi + 1, op.ntracer)
        .copy_(rows.narrow(0, phi + 1, op.ntracer));
  far[snap::IDN].copy_(rows[phi]);
  far[op.nvar + 1].copy_(rows[phi + 1 + op.ntracer]);
}

// The two-pass stencil needs two cells across a face and one across each
// pair of faces. It never reaches a point across three faces. Pack all
// these inputs in the same round, including any split vertical faces.
template <typename Real>
class BoxHalo {
  using Side = snap::Exchange::SeamSide;
  snap::Exchange exchange;
  AcousticFilter<Real> &op;
  std::vector<Side> sides;
  bool periodic[6] = {};
  // Axes are x2, x3, x1 so the first four sides use the panel seam IDs.
  static constexpr int dim[] = {2, 1, 3};
  static constexpr int axes[][2] = {{0, 1}, {0, 2}, {1, 2}};

  // depth 0 and 1 are the first two owned layers, -1 and -2 are ghosts.
  Tensor strip(Tensor f, int side, int depth) const {
    int axis = dim[side / 2];
    int i = op.ng + depth;
    if (side % 2) i = f.size(axis) - 1 - i;
    return f.select(axis, i)
        .narrow(1, op.ng, axis == 1 ? op.nx : op.ny)
        .narrow(2, op.ng, axis == 3 ? op.nx : op.nz);
  }

  // Edges 6..17 run along the remaining axis of each pair, in order.
  Tensor edge(Tensor f, int side, bool ghost) const {
    auto pair = axes[(side - 6) / 4];
    int bits = (side - 6) % 4;
    for (int d = 1; d <= 3; ++d) {
      int k = d == dim[pair[0]] ? 0 : d == dim[pair[1]] ? 1 : -1;
      int n = f.size(d) - 2 * op.ng;
      int i = op.ng;
      if (k >= 0) i += ((bits >> k) & 1) ? n - 1 + ghost : -int(ghost);
      f = f.narrow(d, i, k < 0 ? n : 1);
    }
    return f.flatten(1);
  }

 public:
  BoxHalo(const snap::MeshBlockImpl *block, AcousticFilter<Real> &op)
      : exchange(block), op(op) {
    auto layout = block->get_layout();
    auto opts = layout->options;
    auto loc = layout->loc_of(opts->rank());
    bool panel[4] = {};
    op.split_column = !op.horizontal_only && opts->pz() > 1;
    sides.reserve(layout->has_distributed_panels() ? 4 : 18);
    for (int i = 0; i < (op.horizontal_only ? 4 : 6); ++i) {
      int axis = 4 - dim[i / 2];
      Side s{axis, i < 4 ? i : i - 4, {}, {}};
      bool split = (i < 4 && opts->is_cubed_sphere()) || opts->nb(axis) > 1;
      if (!split || !exchange.resolve_seam(s, false)) {
        periodic[i] =
            exchange.kind(2 * (axis - 1) + i % 2) == snap::FaceKind::periodic;
        continue;
      }
      if (i < 4) {
        panel[i] = opts->is_cubed_sphere() &&
                   layout->panel_of(s.peer) != layout->panel_of(opts->rank());
        op.reversed[i] = s.reversed;
      } else {
        s.side += 4;
        s.peer_side += 4;
      }
      op.peer_side[i] = s.peer_side;
      sides.push_back(s);
    }

    for (int p = 0; p < (op.split_column ? 3 : 1); ++p) {
      for (int bits = 0; bits < 4; ++bits) {
        int a = 2 * axes[p][0] + bits % 2;
        int b = 2 * axes[p][1] + bits / 2;
        if (op.peer_side[a] < 0 || op.peer_side[b] < 0) continue;
        if (p == 0 && panel[a] && panel[b]) {
          op.vertex[bits] = true;
          continue;
        }
        int offset[3] = {};
        for (int i : {a, b}) offset[dim[i / 2] - 1] = i % 2 ? 1 : -1;
        int tag = 6 + 4 * p;
        Side s{0, tag + bits, {}, {}};
        s.peer = layout->neighbor_rank(loc, {offset[0], offset[1], offset[2]});
        TORCH_CHECK(s.peer >= 0, "missing acoustic halo edge ", s.side);
        s.peer_side = tag + (bits ^ 3);
        if (p == 0 && (panel[a] || panel[b])) {
          // One panel crossing. Its normal maps to the peer's seam.
          // The return tangential step changes sign unless reversed.
          int cross = panel[a] ? a : b, other = panel[a] ? b : a;
          int normal = op.peer_side[cross];
          int along = (other % 2) ^ !op.reversed[cross];
          s.peer_side = tag + (normal < 2 ? normal + 2 * along
                                          : along + 2 * (normal % 2));
        }
        sides.push_back(s);
      }
    }
  }

  // Copy physical sides last so the copies include the adjacent peer
  // strips at a wall or local periodic wrap, including radial end levels.
  void physical(Tensor f) const {
    for (int i = 0; i < (op.horizontal_only ? 4 : 6); ++i) {
      if (op.peer_side[i] >= 0) continue;
      int d = dim[i / 2];
      physical_halo(f, d, op.ng, f.size(d) - 2 * op.ng, 1, i % 2, periodic[i]);
    }
  }

  void fill(Tensor f, std::function<void()> const &interior) {
    bool first = f.size(0) > 1;
    for (auto &s : sides) {
      s.recv = Tensor();
      if (s.side >= 6) {
        auto e = edge(f, s.side, false);
        s.send = first ? torch::stack({e[0], e[op.nvar + 1]}) : e.clone();
      } else {
        auto near = strip(f, s.side, 0), far = strip(f, s.side, 1);
        if (!first) {
          s.send = torch::cat({near, far});
        } else if (s.dim == 1) {
          // Across radial seams the potential is not horizontally shared.
          s.send = torch::cat(
              {near, far.narrow(0, 0, 1), far.narrow(0, op.nvar + 1, 1)});
        } else {
          s.send = pack_two(op, near, far);
        }
      }
    }
    if (!op.split_column && !op.horizontal_only) physical(f);
    exchange.seam_exchange(sides, snap::kTagAcousticSides, interior);
    for (auto &s : sides) {
      auto rows = s.reversed ? s.recv.flip(1) : s.recv;
      if (s.side >= 6) {
        auto e = edge(f, s.side, true);
        e[0].copy_(rows[0]);
        if (first) e[op.nvar + 1].copy_(rows[1]);
      } else {
        auto near = strip(f, s.side, -1), far = strip(f, s.side, -2);
        if (first && s.dim == 1) {
          near.copy_(rows.narrow(0, 0, near.size(0)));
          far[0].copy_(rows[near.size(0)]);
          far[op.nvar + 1].copy_(rows[near.size(0) + 1]);
        } else {
          unpack_two(op, near, far, rows);
        }
      }
    }
    physical(f);
  }
};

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
                                          Variables const &vars, Tensor ds,
                                          StepDt dt) {
  auto coord = pmb->pcoord;
  auto co = coord->options;
  int nz = co->nx1(), nx = co->nx2(), ny = co->nx3(), ng = co->nghost();
  bool box = nx > 1 && ny > 1;
  bool sphere = co->type() == "gnomonic-equiangle";
  double cfl = pmb->pintg->options->cfl();
  double start = box ? .7 : .9;
  constexpr double kMaxCfl = 1.5;  // the largest configured CFL accepted
  // Sets the filter strength, which is full at this CFL. It is not a limit.
  constexpr double kFullStrengthCfl = 1.8;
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
  TORCH_CHECK(
      cfl > 0. && cfl <= kMaxCfl && pmb->options->intg()->type() == "rk3",
      "acoustic-filter requires RK3 and a configured CFL in (0, ", kMaxCfl,
      "]. The limit of ", kMaxCfl,
      " is tested for cells with a horizontal-to-vertical aspect ratio of "
      "1.25 or more. See docs/user_guide/acoustic_filter.rst");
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
    TORCH_CHECK(
        ds.defined() && ds.is_contiguous() && ds.device() == w.device() &&
            (ds.dtype() == torch::kFloat32 || ds.dtype() == torch::kFloat64) &&
            ds.sizes() == packet.narrow(0, nv + 3, nt).sizes(),
        "acoustic-filter needs an FP32 or FP64 tracer increment "
        "matching the state layout");
    // All transport, the vertical implicit correction and native dry
    // sources must have updated both provisional states before this ratio.
    auto dry = dry_density(vars.at("hydro_u")) + delta[IDN];
    auto held = vars.at("scalar_s") + ds;
    packet.narrow(0, nv + 3, nt).copy_(torch::where(dry > 0., held / dry, 0.));
    // Sum the small pair contributions before adding them to an increment
    // that may already remove almost all of a donor's tracer. The kernel
    // writes in the state's dtype; a wide tracer increment (R2-1) takes the
    // change back in ds.add_ below.
    tracer_change = torch::zeros_like(ds, w.options());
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
                (1. - (start / kFullStrengthCfl) * (start / kFullStrengthCfl));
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
    auto layout = pmb->get_layout();
    if (layout && layout->has_process_group() && !in_capture_rehearsal() &&
        !in_segment_capture()) {
      BoxHalo<Real> halo(pmb, op);
      auto smooth_pair = [&](Tensor payload) {
        halo.fill(payload, [&]() { launch(Op::smooth, Op::interior); });
        launch(Op::smooth, Op::boundary);
        launch(Op::smooth, Op::halo);
      };
      smooth_pair(packet);
      // Save r only after the incoming first-layer values are present.
      auto initial = field.clone();
      op.base = initial.data_ptr<Real>();
      field.copy_(next);
      halo.physical(field);
      launch(Op::smooth);
      field.copy_(next);
      smooth_pair(field);
      field.copy_(next);
      halo.physical(field);
    } else {
      // Local meshes and captured graphs keep the single-layer schedule.
      fill_halos(pmb, packet, 1, horizontal_only);
      auto initial = field.clone();
      op.base = initial.data_ptr<Real>();
      for (int pass = 0; pass < 3; ++pass) {
        launch(Op::smooth);
        field.copy_(next);
        fill_halos(pmb, field, 1, horizontal_only);
      }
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
  // solver has accounted for its own vertical mass and work, and it solves
  // the exchange again so that the vertical momentum follows the new pressure.
  if (horizontal_only || !radial_exact_work()) {
    if (auto &sink = acoustic_filter_capture(); sink)
      sink(pmb, change, tracer_change);
    if (picorr && (dt.on_device() || dt.value() > 0.))
      _add_filter_change(w_in, du, change, vars, ds, dt);
    else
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
