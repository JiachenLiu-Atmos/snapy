#include "sphere_reconstruction.hpp"

#include <snap/layout/cubed_sphere_constants.h>

#include <snap/eb/geometry.hpp>
#include <snap/eb/sphere_transport.hpp>
#include <snap/mesh/meshblock.hpp>

namespace snap {
using Tensor = torch::Tensor;

namespace {
// World-frame edge vectors of every background cell of a panel, [9, x3, x2,
// x1]: the radial edge dr * n, then the edges r (n(a+) - n(a-)) and
// r (n(b+) - n(b-)) across the cell along the two panel coordinates, where n
// is the unit ray at the cell center.
Tensor cell_edges(const MeshBlockImpl& b, int panel, Tensor const& like) {
  auto c = b.pcoord;
  auto f64 = like.options().dtype(torch::kFloat64);
  double o[3], u[3], v[3];
  cs_face_xyz_from_tan(panel, 0., 0., o, o + 1, o + 2);
  cs_face_xyz_from_tan(panel, 1., 0., u, u + 1, u + 2);
  cs_face_xyz_from_tan(panel, 0., 1., v, v + 1, v + 2);
  // Unit ray at gnomonic tangents ta [1, x2 or 1, 1], tb [x3 or 1, 1, 1].
  auto ray = [&](Tensor const& ta, Tensor const& tb) {
    std::vector<Tensor> x;
    for (int k = 0; k < 3; ++k)
      x.push_back(o[k] + (u[k] - o[k]) * ta + (v[k] - o[k]) * tb);
    auto n = torch::stack(x);
    return n / n.norm(2, 0, true);
  };
  auto r = c->x1v.to(f64).view({1, 1, -1});
  auto dr = c->dx1f.to(f64).view({1, 1, -1});
  auto ta = c->x2v.to(f64).tan().view({1, -1, 1});
  auto tb = c->x3v.to(f64).tan().view({-1, 1, 1});
  auto fa = c->x2f.to(f64).tan().view({1, -1, 1});
  auto fb = c->x3f.to(f64).tan().view({-1, 1, 1});
  int na = fa.size(1), nb = fb.size(0);
  std::vector<int64_t> shape{3, tb.size(0), ta.size(1), r.size(2)};
  auto a_hi = fa.narrow(1, 1, na - 1), a_lo = fa.narrow(1, 0, na - 1);
  auto b_hi = fb.narrow(0, 1, nb - 1), b_lo = fb.narrow(0, 0, nb - 1);
  auto along_r = (ray(ta, tb) * dr).expand(shape);
  auto along_a = ((ray(a_hi, tb) - ray(a_lo, tb)) * r).expand(shape);
  auto along_b = ((ray(ta, b_hi) - ray(ta, b_lo)) * r).expand(shape);
  TORCH_CHECK(like.sizes().equals(along_r.sizes().slice(1)),
              "cubed-sphere EB geometry does not match the block coordinates");
  return torch::cat({along_r, along_a, along_b}).to(like.options());
}
}  // namespace

Tensor SphereStencil::owned(Tensor t, int dir, int side) const {
  for (int d = 0; d < 3; ++d) {
    int shift = (dir == d + 1) ? side : 0;
    t = t.slice(-1 - d, lo[d] + shift, hi[d] + shift);
  }
  return t;
}

SphereStencil::SphereStencil(const MeshBlockImpl& b, const EBGeometry& g,
                             int width)
    : exchange(b), block(&b) {
  for (int d = 0; d < 3; ++d) {
    int n = g.volume_fraction.size(-1 - d);
    lo[d] = n == 1 ? 0 : b.pcoord->options->nghost();
    hi[d] = n - lo[d];
  }
  std::vector<Tensor> fields{g.volume_fraction};
  for (int k = 0; k < 3; ++k) fields.push_back(g.cell_centroid[k]);
  for (int side = 0; side < 6; ++side) {
    auto f = g.face_fraction[side / 2];
    fields.push_back(f.narrow(-1 - side / 2, side % 2,
                              g.volume_fraction.size(-1 - side / 2)));
  }
  auto edges = cell_edges(b, g.panel, g.volume_fraction);
  for (int k = 0; k < 9; ++k) fields.push_back(edges[k]);
  auto data = exchange.gather(owned(torch::stack(fields)));
  centers = data.slice(0, 1, 4);
  // The points the reconstruction is evaluated at: the six face centroids,
  // in the face slot order of `data`, and the wall centroid. As in
  // CutCellStencil, a face counts when it is open and the wall when the cell
  // is cut (flag 1).
  std::vector<Tensor> points;
  for (int slot = 0; slot < 6; ++slot)
    points.push_back(owned(g.face_centroid[slot / 2], slot / 2 + 1, slot % 2));
  points.push_back(owned(g.wall_centroid));
  points.push_back(
      owned(g.flags.eq(1).to(g.volume_fraction.dtype()).unsqueeze(0)));
  auto at = exchange.gather(torch::cat(points));
  auto active = torch::cat({data.slice(0, 4, 10), at.slice(0, 21, 22)}).gt(0);
  offsets = torch::where(
      active.unsqueeze(1),
      at.slice(0, 0, 21).reshape({7, 3, -1}) - centers.unsqueeze(0), 0.);
  auto adj = exchange.adjacency();
  auto ids = torch::arange(adj.size(1), adj.options()).expand_as(adj);
  // Use topology for detecting every ordinary stencil touching the boundary.
  auto connected = torch::where(adj.ge(0), adj, ids);
  near = data[0].ne(1);
  for (int i = 0; i <= width; ++i)
    near =
        near | near.index_select(0, connected.flatten()).reshape_as(adj).any(0);
  neighbors = torch::where((adj >= 0) & data.slice(0, 4, 10).gt(0), adj, ids);
  auto dx = centers.index_select(1, neighbors.flatten()).reshape({3, 6, -1}) -
            centers.unsqueeze(1);
  // Fit in offsets measured in each cell's own edges, dx = E xi, where the
  // columns of E [cells, 3, 3] are the cell's world-frame edge vectors. With
  // physical offsets, in a cell much wider than tall the radial neighbour,
  // whose fluid centroid sits a small fraction of the cell width off
  // laterally, sets the lateral slope by itself; that slope is extrapolated
  // across the wide cell to its side faces, and a rest state over a sloped
  // floor grows from round-off. Each owner scales the world-frame offsets to
  // all six of its neighbours with its own E, so a neighbour on another panel,
  // across a seam or a cube corner, is treated like any other; its frame never
  // enters. On a Cartesian grid E = diag(dx1, dx2, dx3), as in CutCellStencil.
  auto E = data.slice(0, 10, 19).reshape({3, 3, -1}).permute({2, 1, 0});
  auto to_cell = torch::linalg_inv(E.to(torch::kCPU, torch::kFloat64)).to(E);
  dx = torch::einsum("nij,jkn->ikn", {to_cell, dx});
  auto dist2 = dx.square().sum(0, true);
  auto unit = dx / torch::where(dist2 > 0, dist2, 1.);
  auto metric = torch::bmm(unit.permute({2, 0, 1}), dx.permute({2, 1, 0}));
  // Map is static; use double CPU SVD on backends without linalg_pinv.
  auto inverse =
      torch::linalg_pinv(metric.to(torch::kCPU, torch::kFloat64), 1e-11, true)
          .to(metric);
  // Slopes per cell coordinate back to world-frame gradients: g = E^-T s.
  coeff = torch::bmm(to_cell.transpose(1, 2),
                     torch::bmm(inverse, unit.permute({2, 0, 1})))
              .permute({1, 2, 0})
              .contiguous();
}

SphereReconstruction::SphereReconstruction(const SphereStencil& stencil,
                                           const Tensor& state, bool velocity)
    : s_(stencil), state_(state), velocity_(velocity) {
  if (velocity) {
    state_ = state.clone();
    auto v = state_.narrow(0, IVX, 3);
    v.copy_(sphere_velocity_to_cart(*s_.block, v));
  }
  values_ = s_.exchange.gather(s_.owned(state_));
  auto adjacent = values_.index_select(1, s_.neighbors.flatten())
                      .reshape({state.size(0), 6, -1});
  low_ = torch::minimum(values_, adjacent.amin(1));
  high_ = torch::maximum(values_, adjacent.amax(1));
  slopes_ = ((adjacent - values_.unsqueeze(1)).unsqueeze(1) *
             s_.coeff.to(values_.options()))
                .sum(2);
  // Limit the gradient once per cell and component over its open faces and
  // its wall (Barth-Jespersen), as CutCellReconstruction does. Clipping each
  // face point separately lets an outgoing face export high pressure even
  // when the donor is at a local pressure minimum.
  auto offsets = s_.offsets.to(values_.options());
  auto rise = torch::zeros_like(values_), fall = torch::zeros_like(values_);
  for (int f = 0; f < offsets.size(0); ++f) {
    auto delta = (slopes_ * offsets[f]).sum(1);
    rise = torch::maximum(rise, delta);
    fall = torch::maximum(fall, -delta);
  }
  auto limit = [](Tensor const& peak, Tensor const& room) {
    auto exceeds = peak > room;
    return torch::where(exceeds, room / torch::where(exceeds, peak, 1.), 1.);
  };
  auto factor =
      torch::minimum(limit(rise, high_ - values_), limit(fall, values_ - low_));
  slopes_.mul_(factor.unsqueeze(1));
}

// True owner or its open-face neighbor evaluated at this physical point.
Tensor SphereReconstruction::evaluate(const Tensor& points, int side) const {
  auto select = [&](Tensor x) {
    if (side >= 0) x = x.index_select(1, s_.neighbors[side]);
    return s_.exchange.take(x);
  };
  auto delta =
      points.to(values_.options()) - select(s_.centers).to(values_.options());
  auto q = select(values_);
  for (int d = 0; d < 3; ++d) q = q + delta[d] * select(slopes_.select(1, d));
  return torch::clamp(q, select(low_), select(high_));
}

Tensor SphereReconstruction::faces(const Tensor& regular, int dim) const {
  int d = 3 - dim, dir = d + 1;
  const auto& g = *s_.block->eb_geometry();
  auto result = regular.clone();
  auto native = [&](Tensor q, int side) {
    if (velocity_) {
      auto full = state_.clone();
      s_.owned(full, dir, side).copy_(q);
      auto m = full.narrow(0, IVX, 3);
      m.copy_(sphere_cart_to_velocity(*s_.block, m, dir));
      return s_.owned(full, dir, side);
    }
    return q;
  };
  for (int side = 0; side <= 1; ++side) {
    int slot = 2 * d + side;
    auto p = s_.owned(g.face_centroid[d], dir, side);
    auto direct = evaluate(p, -1);
    auto peer = evaluate(p, slot);
    auto nb = s_.exchange.adjacency()[slot];
    auto other = s_.near.index_select(0, nb.clamp_min(0));
    auto affected =
        s_.exchange.take((s_.near | ((nb >= 0) & other)).unsqueeze(0));
    auto has_peer = s_.exchange.take(nb.ge(0).unsqueeze(0));
    auto donor = s_.owned(result[side ? ILT : IRT], dir, side);
    auto opposite = s_.owned(result[side ? IRT : ILT], dir, side);
    donor.copy_(torch::where(affected, native(direct, side), donor));
    opposite.copy_(
        torch::where(affected & has_peer, native(peer, side), opposite));
  }
  return result;
}

Tensor SphereReconstruction::wall() const {
  auto wall = state_.clone();
  s_.owned(wall).copy_(
      evaluate(s_.owned(s_.block->eb_geometry()->wall_centroid), -1));
  return wall;
}
}  // namespace snap
