// A rest state over a gently sloped floor on the six-panel cubed sphere, in
// radial layers much thinner than the cells are wide. The mapped cut-cell
// slope fit (SphereStencil) must keep it at rest to round-off.
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <snap/coord/cubed_sphere_utils.hpp>
#include <snap/eb/geometry.hpp>
#include <snap/mesh/mesh.hpp>

namespace {
using namespace snap;

struct SlopedFloor {
  Mesh m;
  MeshVariables vars;
  int seam = 0, corner = 0;  // cut cells with an open seam / corner face pair

  // Floor radius 10 + h (r0 + tilt x), x the global x of the unit ray. The
  // pressure carries a fixed pseudo-random perturbation of amplitude eps.
  SlopedFloor(int nx1, int nx2, double x1max, double r0, double tilt,
              double eps)
      : m(make(nx1, nx2, x1max)) {
    double h = x1max - 10.;
    for (auto& block : m->blocks) {
      auto c = block->pcoord;
      auto l = block->get_layout();
      int p = std::get<2>(l->loc_of(l->options->rank()));
      auto phi = torch::empty({c->x3f.numel(), c->x2f.numel(), c->x1f.numel()},
                              torch::kFloat64);
      auto a = phi.accessor<double, 3>();
      for (int k = 0; k < phi.size(0); ++k)
        for (int j = 0; j < phi.size(1); ++j) {
          auto u = cs_ab_to_xyz(CS_FACE_NAMES[p], c->x2f[j].item<double>(),
                                c->x3f[k].item<double>());
          for (int i = 0; i < phi.size(2); ++i)
            a[k][j][i] = c->x1f[i].item<double>() - 10. - h * (r0 + tilt * u.x);
        }
      auto g = EBGeometry::from_cubed_sphere_level_set(phi, c->x1f, c->x2f,
                                                       c->x3f, p);
      block->set_embedded_boundary(g);
      count_seam_cells(*block);
      auto w = torch::zeros_like(block->phydro->named_buffers()["D"]);
      w[IDN].fill_(1.);
      w[IPR].fill_(1.);
      if (eps > 0.) {
        auto gen = at::detail::createCPUGenerator(1234 + p);
        auto noise = torch::rand(w[IPR].sizes(), gen, w.options());
        w[IPR] += eps * (2. * noise - 1.);
      }
      vars.push_back({{"hydro_w", w},
                      {"scalar_r", torch::full_like(w.narrow(0, 0, 1), 0.17)}});
    }
    m->initialize(vars);
  }

  // cfl 0.24 instead of the deck's 0.12 halves the steps: max|m| at the
  // times checked below agrees with cfl 0.12 to within 1%, with or without
  // the mapped slope weighting and with the once-per-cell sphere limiter.
  static Mesh make(int nx1, int nx2, double x1max) {
    auto o = MeshOptionsImpl::from_yaml("test_eb_sphere_transport.yaml");
    o->block()->intg()->cfl(0.24);
    o->block()->coord()->global_nx1(nx1).nx1(nx1).x1max(x1max).global_x1max(
        x1max);
    o->block()->coord()->global_nx2(nx2).nx2(nx2).global_nx3(nx2).nx3(nx2);
    return Mesh(o);
  }

  // Each block is a whole panel: its first and last owned x2/x3 columns sit
  // on panel seams. A cut cell there whose seam face is open takes its
  // SphereStencil neighbour from the adjacent panel.
  void count_seam_cells(const MeshBlockImpl& b) {
    auto c = b.pcoord;
    auto g = b.eb_geometry();
    auto vf = g->volume_fraction;
    auto f2 = g->face_fraction[1], f3 = g->face_fraction[2];
    int jl = c->jl(), ju = c->ju(), kl = c->kl(), ku = c->ku();
    for (int k = kl; k <= ku; ++k)
      for (int j = jl; j <= ju; ++j)
        for (int i = c->il(); i <= c->iu(); ++i) {
          double v = vf[k][j][i].item<double>();
          if (v <= 0. || v >= 1.) continue;
          bool open2 = (j == jl && f2[k][j][i].item<double>() > 0.) ||
                       (j == ju && f2[k][j + 1][i].item<double>() > 0.);
          bool open3 = (k == kl && f3[k][j][i].item<double>() > 0.) ||
                       (k == ku && f3[k + 1][j][i].item<double>() > 0.);
          seam += open2 || open3;
          corner += open2 && open3;
        }
  }

  double max_momentum() {
    double mx = 0.;
    for (size_t i = 0; i < vars.size(); ++i) {
      auto b = m->blocks[i];
      auto active = b->part({0, 0, 0}, PartOptions().exterior(false));
      auto fluid = b->eb_geometry()->volume_fraction.gt(0.).unsqueeze(0);
      auto mom =
          (vars[i].at("hydro_u").narrow(0, IVX, 3).abs() * fluid).index(active);
      mx = std::max(mx, mom.max().item<double>());
    }
    return mx;
  }

  void advance(double dt, int steps) {
    for (int n = 0; n < steps; ++n)
      for (size_t s = 0; s < m->blocks[0]->pintg->stages.size(); ++s)
        m->forward(vars, dt, s);
  }
};

// Cells about 32 times wider (r dalpha = 1.98) than tall (dr = 0.0625), the
// floor between r = 10.05 and 10.25. In a slope fit weighted by the physical
// centroid distance, the radial neighbour, displaced laterally by a small
// fraction of the cell width, sets the lateral slope by itself, and that
// slope is extrapolated across the wide cell. Started from rest, the
// momentum then grows from round-off (0.39 per unit time to 1.2e-10 at
// t = 25 on a finer shell); seeded with a 1e-8 pressure perturbation, the
// same mode dominates after t = 3 and grows instead of decaying. Without
// the mapped slope weighting, max|m| goes from 1.4e-9 at t = 3.17 to 3.9e-9
// at t = 6.34; with it, it decays to below 1e-9.
TEST(SphereEmbeddedSlope, rest_over_a_sloped_floor_in_thin_layers) {
  SlopedFloor run(8, 8, 10.5, 0.3, 0.2, 1.e-8);
  // The floor cuts every column, including seam and corner columns.
  EXPECT_GT(run.seam, 0);
  EXPECT_GT(run.corner, 0);
  double dt = run.m->max_time_step(run.vars);
  run.advance(dt, 250);
  double early = run.max_momentum();
  run.advance(dt, 250);
  double late = run.max_momentum();
  std::printf("seam cut cells %d, corner %d; max|m| t=%.3f %.3e, t=%.3f %.3e\n",
              run.seam, run.corner, 250 * dt, early, 500 * dt, late);
  EXPECT_LT(late, early);
  EXPECT_LT(late, 3.e-9);
}

// Control: a floor on the radial face r = 10.125 has no slope to fit.
TEST(SphereEmbeddedSlope, rest_over_a_face_aligned_floor) {
  SlopedFloor run(8, 8, 10.5, 0.25, 0., 0.);
  double dt = run.m->max_time_step(run.vars);
  run.advance(dt, 50);
  double m = run.max_momentum();
  std::printf("face-aligned floor: max|m| t=%.3f %.3e\n", 50 * dt, m);
  EXPECT_LT(m, 1.e-12);
}
}  // namespace
