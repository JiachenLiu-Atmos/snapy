#include "gravity.hpp"

#include <kintera/thermo/thermo.hpp>
#include <snap/eos/equation_of_state.hpp>
#include <snap/hydro/gravity_work.hpp>
#include <snap/layout/exchange.hpp>
#include <snap/mesh/meshblock.hpp>

namespace snap {
using torch::Tensor;

double eb_background_temperature(MeshBlockImpl const& b) {
  double t = b.phydro->options->eb_background_temperature();
  if (t != 0.) return t;
  auto const& th = b.phydro->peos->options->thermo();
  return th ? th->Tref() : 0.;
}

Tensor EBGravity::moist_reference(Tensor const& u, Tensor const& rho0,
                                  Tensor const& phi, EquationOfStateImpl& eos,
                                  int vapors) const {
  auto total = mass(u, nvar);
  auto positive = total > 0.;
  auto vapor = torch::where(
      positive, u.narrow(0, ICY, vapors) / torch::where(positive, total, 1.),
      0.);
  auto w = torch::zeros({nvar, rho0.size(0), rho0.size(1), rho0.size(2)},
                        rho0.options());
  w[IDN].copy_(rho0);
  w[IPR].copy_(rho0 * rt);  // pref * sigma
  w.narrow(0, ICY, vapors).copy_(vapor);
  auto r = torch::zeros({nvar + 1, rho0.size(0), rho0.size(1), rho0.size(2)},
                        rho0.options());
  r[IDN].copy_(rho0 * (1. - vapor.sum(0)));
  r.narrow(0, ICY, vapors).copy_(rho0 * vapor);
  r[IPR].copy_(eos.compute("W->I", {w}));
  r[nvar].copy_(phi);
  return r;
}

EBGravity::EBGravity(MeshBlockImpl const& b) {
  const auto& eb = *b.eb_geometry();
  auto c = b.pcoord;
  auto eos = b.phydro->peos;
  auto th = eos->options->thermo();
  g = b.phydro->options->grav()->grav1();
  rt = eos->gas_constant_dry() * eb_background_temperature(b);
  pref = th->Pref();
  nvar = eos->nvar();
  // Internal energy of the dry reference at sigma = 1, through the EOS: a
  // moist type adds its dry u0 offset, and an isothermal state's energy is
  // proportional to its density. For ideal-gas this is pref / (gammad - 1).
  auto w0 = torch::zeros({nvar, 1, 1, 1}, c->x1f.options());
  w0[IDN].fill_(pref / rt);
  w0[IPR].fill_(pref);
  double e0 = eos->compute("W->I", {w0}).flatten()[0].item<double>();
  if (eb.height.defined())
    topography = std::make_shared<HeightGraphPressure>(b);
  if (b.phydro->options->level_set_velocity() &&
      c->options->x1min() == c->options->global_x1min())
    terrain_velocity = std::make_shared<HeightGraphVelocity>(b);
  double z0 = c->options->global_x1min();
  phi = -g * (eb.cell_centroid[0] - z0);
  sigma = (-phi / rt).exp();
  rho0 = (pref / rt) * sigma;
  energy0 = e0 * sigma;
  wall_sigma = (g * (eb.wall_centroid[0] - z0) / rt).exp();
  auto volume = c->cell_volume().reshape_as(phi);
  auto inv =
      torch::where(volume > 0., 1. / torch::where(volume > 0., volume, 1.), 0.);
  // The discrete surface integral of reference pressure must cancel the
  // corresponding Riemann and wall fluxes, including on inclined cut cells.
  force0 = pref * wall_sigma * eb.wall_area_vector;
  std::array<Tensor, 3> areas{c->face_area1(), c->face_area2(),
                              c->face_area3()};
  for (int d = 0; d < 3; ++d) {
    int ax = 2 - d, n = phi.size(ax);
    auto pf = -g * (eb.face_centroid[d][0] - z0);
    auto scale = (-pf / rt).exp();
    face_sigma[d] = scale.narrow(ax, 0, n);
    if (n == 1) continue;
    auto lo = areas[d].narrow(ax, 0, n), hi = areas[d].narrow(ax, 1, n);
    force0[d].add_(pref * (hi * scale.narrow(ax, 1, n) - lo * face_sigma[d]));
    // A shared mass flux carries potential energy at the open-face centroid.
    // Subtracting phi_cell times its mass tendency gives the gas-energy work.
    work_low[d] = inv * lo * (phi - pf.narrow(ax, 0, n));
    work_high[d] = inv * hi * (phi - pf.narrow(ax, 1, n));
  }
  force0.mul_(inv);
  // The booking mask is set by book_corrected_pe once the reach of state
  // redistribution is known; until then no cell books the work.
  cpe_cells = torch::zeros_like(phi, torch::kBool);

  // Continuation of q = w / sigma across each reflecting x1 wall: the cubic
  // through the four owned centroid heights nearest the wall, evaluated at
  // each ghost's centroid height (the mirror of an owned one), in Lagrange
  // form relative to the wall cell, so a uniform q continues exactly.
  int ng = c->options->nghost(), n = phi.size(2);
  const auto& boundaries = b.options->bfuncs();
  for (int side = 0; side < 2 && n - 2 * ng >= 4; ++side) {
    if (side >= static_cast<int>(boundaries.size()) ||
        !is_reflecting(boundaries[side]))
      continue;
    int first = side ? n - ng - 1 : ng, step = side ? -1 : 1;
    std::array<Tensor, 4> z;
    auto open = torch::ones_like(phi.select(2, 0), torch::kBool);
    for (int j = 0; j < 4; ++j) {
      z[j] = eb.cell_centroid[0].select(2, first + step * j);
      open &= eb.volume_fraction.select(2, first + step * j) > 0.;
    }
    std::vector<Tensor> layers;
    for (int k = 0; k < ng; ++k) {
      auto zg = eb.cell_centroid[0].select(2, side ? n - ng + k : ng - 1 - k);
      for (int j = 1; j < 4; ++j) {
        auto l = torch::ones_like(zg);
        for (int m = 0; m < 4; ++m)
          if (m != j) l = l * (zg - z[m]) / (z[j] - z[m]);
        layers.push_back(l);
      }
    }
    auto coeff = torch::stack(layers).view({ng, 3, phi.size(0), phi.size(1)});
    wall_coeff[side] = coeff;
    wall_open[side] = open & coeff.isfinite().all(0).all(0);
  }
}

void EBGravity::continue_wall(Tensor q, int side) const {
  int ng = wall_coeff[side].size(0), n = q.size(-1);
  int first = side ? n - ng - 1 : ng, step = side ? -1 : 1;
  auto keep = wall_open[side].clone();
  std::array<Tensor, 2> ghosts;
  for (int r = 0; r < 2; ++r) {
    auto row = q[r ? IPR : IDN];
    auto q0 = row.select(2, first);
    std::vector<Tensor> layers;
    for (int k = 0; k < ng; ++k) {
      auto sum = wall_coeff[side][k][0] * (row.select(2, first + step) - q0);
      for (int j = 2; j < 4; ++j)
        sum +=
            wall_coeff[side][k][j - 1] * (row.select(2, first + step * j) - q0);
      layers.push_back(q0 + sum);
    }
    ghosts[r] = torch::stack(layers);
    // Where the continued density or pressure is not positive, the column
    // keeps its mirrored ghosts.
    keep &= (ghosts[r] > 0.).all(0);
  }
  for (int r = 0; r < 2; ++r) {
    auto row = q[r ? IPR : IDN];
    for (int k = 0; k < ng; ++k) {
      auto ghost = row.select(2, side ? n - ng + k : ng - 1 - k);
      ghost.copy_(torch::where(keep, ghosts[r][k], ghost));
    }
  }
}

void EBGravity::book_corrected_pe(MeshBlockImpl const& b, Tensor writable) {
  // #405: a cell books the corrected-PE work only if no input of its own x1
  // slope can be written by state redistribution (writable, on the block's
  // cells, ghosts included). The inputs are read from the stencil
  // corrected_pe_works uses (centred, one-sided at a physical x1 end,
  // centred across an x1 seam with the neighbour's row).
  auto c = b.pcoord;
  cpe_cells = torch::zeros_like(writable);
  int is = c->il(), ie = c->iu() + 1;
  auto [below, above] = Exchange(&b).x1_neighbors();
  int lo = below >= 0 ? is - 1 : is, hi = above >= 0 ? ie + 1 : ie;
  auto slope = centroid_slope_stencil(c->x1v.slice(0, lo, hi));
  if (slope.idx[0].defined()) {
    auto touched = torch::zeros_like(writable.slice(-1, is, ie));
    for (int k = 0; k < 3; ++k) {
      auto rows =
          slope.idx[k].narrow(0, is - lo, ie - is).to(writable.device()) + lo;
      touched.logical_or_(writable.index_select(-1, rows));
    }
    cpe_cells.slice(-1, is, ie).copy_(touched.logical_not());
  }
}

Tensor EBGravity::normalized(Tensor const& w, MeshBlockImpl const& b) const {
  auto q = w.clone();
  for (int row : {IDN, IPR}) q[row].div_(sigma);
  // Reflect the normalized thermodynamic state even when the ghost and
  // interior cut-cell centroids have different heights. Across an x1 wall,
  // normal to gravity, a stratified q is continued instead where it can be.
  int ng = b.pcoord->options->nghost();
  const auto& boundaries = b.options->bfuncs();
  for (size_t face = 0; face < std::min<size_t>(6, boundaries.size()); ++face) {
    int axis = 2 - static_cast<int>(face / 2);
    int n = sigma.size(axis);
    if (n == 1 || !is_reflecting(boundaries[face])) continue;
    bool upper = face % 2;
    for (int row : {IDN, IPR})
      q[row]
          .narrow(axis, upper ? n - ng : 0, ng)
          .copy_(q[row].narrow(axis, upper ? n - 2 * ng : ng, ng).flip({axis}));
    if (face < 2 && wall_coeff[face].defined()) continue_wall(q, face);
  }
  return q;
}

void EBGravity::restore(Tensor lr, int d) const {
  for (int row : {IDN, IPR}) lr.select(1, row).mul_(face_sigma[d]);
}

void EBGravity::add(Tensor du, Tensor const& rho,
                    const std::array<Tensor, 3>& flux, double dt) const {
  du.narrow(0, IVX, 3).add_(dt * force0);
  du[IVX].add_(dt * g * (rho - rho0));
  for (int d = 0; d < 3; ++d) {
    if (!flux[d].defined() || !work_low[d].defined()) continue;
    // The work of the total mass flux, as the regular path books it.
    auto flow = mass(flux[d], nvar);
    du[IPR].add_(dt *
                 (work_high[d] * flow.roll(-1, 2 - d) - work_low[d] * flow));
  }
}

}  // namespace snap
