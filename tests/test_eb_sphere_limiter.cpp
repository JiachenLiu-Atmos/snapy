// F7: the mapped cut-cell reconstruction (SphereReconstruction) at a local
// pressure minimum. The Cartesian path (#374, F1) limits each cut cell's
// gradient once over all its open faces and its wall (Barth-Jespersen), so a
// cell at a local minimum reconstructs its own value on every face. Clipping
// each face point separately to [min, max] of the stencil instead lets the
// faces on the rising side export pressure well above the cell's own value.
//
// Two probe decks. ProbeCase is a reconstruction from the review description
// (a cut cell at pressure 0.1 inside a sloped floor on the six-panel cubed
// sphere). The reviewer's own deck (the plane level set of
// test_eb_sphere_transport, cut cell (4,13,3) of block 3) is the second case,
// reviewer_deck_at_a_local_pressure_minimum, at the end of this file.
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <exception>
#include <snap/coord/cubed_sphere_utils.hpp>
#include <snap/eb/geometry.hpp>
#include <snap/eb/sphere_reconstruction.hpp>
#include <snap/hydro/sweep.hpp>
#include <snap/mesh/mesh.hpp>
#include <string>
#include <thread>
#include <vector>

namespace {
using namespace snap;

struct ProbeCase {
  int nx1 = 8, nx2 = 8;
  double x1max = 10.5, r0 = 0.3, tilt = 0.2;  // floor 10 + h (r0 + tilt x)
  double minimum = 0.1;                       // pressure of the probe cut cell
  double background = 1.;
  double radial = 4.;   // the probe's outer radial neighbour
  double lateral = 2.;  // the probe's +x2 neighbour
};

// World-frame linear field, reconstructed exactly by an unlimited fit.
double linear(double x, double y, double z) {
  return 10. + 0.75 * x - 0.25 * y + 0.5 * z;
}
torch::Tensor linear(torch::Tensor const& x) {
  return 10. + 0.75 * x[0] - 0.25 * x[1] + 0.5 * x[2];
}

Mesh sloped_floor(ProbeCase const& c) {
  auto o = MeshOptionsImpl::from_yaml("test_eb_sphere_transport.yaml");
  o->block()->coord()->global_nx1(c.nx1).nx1(c.nx1).x1max(c.x1max).global_x1max(
      c.x1max);
  o->block()->coord()->global_nx2(c.nx2).nx2(c.nx2).global_nx3(c.nx2).nx3(
      c.nx2);
  Mesh m(o);
  double h = c.x1max - 10.;
  for (auto& block : m->blocks) {
    auto pc = block->pcoord;
    auto l = block->get_layout();
    int p = std::get<2>(l->loc_of(l->options->rank()));
    auto phi = torch::empty({pc->x3f.numel(), pc->x2f.numel(), pc->x1f.numel()},
                            torch::kFloat64);
    auto a = phi.accessor<double, 3>();
    for (int k = 0; k < phi.size(0); ++k)
      for (int j = 0; j < phi.size(1); ++j) {
        auto u = cs_ab_to_xyz(CS_FACE_NAMES[p], pc->x2f[j].item<double>(),
                              pc->x3f[k].item<double>());
        for (int i = 0; i < phi.size(2); ++i)
          a[k][j][i] =
              pc->x1f[i].item<double>() - 10. - h * (c.r0 + c.tilt * u.x);
      }
    block->set_embedded_boundary(EBGeometry::from_cubed_sphere_level_set(
        phi, pc->x1f, pc->x2f, pc->x3f, p));
  }
  return m;
}

// Values reconstructed on the probe cell's open faces and its wall.
struct Sample {
  std::vector<double> value[2], exact;  // [pressure, linear], linear(x_f)
  std::vector<std::string> where;
  double low = 0., high = 0.;  // pressure range of the stencil neighbourhood
  int open = 0;
};

// Cut cell (flags 1) in the middle column of block 0 with the most open
// faces, away from panel seams, so that its stencil neighbours are the six
// index neighbours.
Sample probe(ProbeCase const& c, bool extremum) {
  auto m = sloped_floor(c);
  auto b0 = m->blocks[0];
  auto g0 = b0->eb_geometry();
  auto pc = b0->pcoord;
  int k = (pc->kl() + pc->ku()) / 2, j = (pc->jl() + pc->ju()) / 2, i = -1;
  int best = 0;
  auto open_faces = [&](int ii) {
    int n = 0;
    for (int d = 0; d < 3; ++d)
      for (int side = 0; side <= 1; ++side) {
        int kk = k + (d == 2) * side, jj = j + (d == 1) * side,
            iq = ii + (d == 0) * side;
        n += g0->face_fraction[d][kk][jj][iq].item<double>() > 0.;
      }
    return n;
  };
  for (int ii = pc->il() + 1; ii < pc->iu(); ++ii)
    if (g0->flags[k][j][ii].item<int>() == 1 && open_faces(ii) > best)
      best = open_faces(ii), i = ii;
  TORCH_CHECK(i >= 0, "no cut cell in the probe column");

  std::vector<torch::Tensor> states;
  for (auto& block : m->blocks) {
    auto g = block->eb_geometry();
    auto x = g->cell_centroid;
    auto p = extremum ? torch::full_like(g->volume_fraction, c.background)
                      : linear(x) * 0.5 - 3.;
    states.push_back(torch::stack({p, linear(x)}));
  }
  if (extremum) {
    auto p = states[0][0];
    p[k][j][i] = c.minimum;
    p[k][j][i + 1] = c.radial;
    p[k][j + 1][i] = c.lateral;
  }

  Sample s;
  // The stencil neighbourhood: the cell and its neighbours across open faces.
  auto p0 = states[0][0];
  s.low = s.high = p0[k][j][i].item<double>();
  for (int d = 0; d < 3; ++d)
    for (int side = 0; side <= 1; ++side) {
      int kk = k + (d == 2) * side, jj = j + (d == 1) * side,
          iq = i + (d == 0) * side;
      if (g0->face_fraction[d][kk][jj][iq].item<double>() <= 0.) continue;
      int step = 2 * side - 1;
      double v =
          p0[k + (d == 2) * step][j + (d == 1) * step][i + (d == 0) * step]
              .item<double>();
      s.low = std::min(s.low, v), s.high = std::max(s.high, v);
    }

  std::vector<std::array<torch::Tensor, 3>> faces(m->blocks.size());
  std::vector<torch::Tensor> walls(m->blocks.size());
  // Every panel gathers the global fields: the blocks run concurrently.
  std::vector<std::exception_ptr> errors(m->blocks.size());
  std::vector<std::thread> threads;
  for (size_t n = 0; n < m->blocks.size(); ++n)
    threads.emplace_back([&, n] {
      try {
        auto& block = m->blocks[n];
        auto bc = block->pcoord;
        CutCellReconstruction cut(
            *block->eb_geometry(), states[n], 2,
            std::array<torch::Tensor, 3>{bc->dx1f, bc->dx2f, bc->dx3f},
            block.get(), false);
        auto regular = torch::zeros_like(torch::stack({states[n], states[n]}));
        for (int d = 0; d < 3; ++d) faces[n][d] = cut.faces(regular, 3 - d, 2);
        walls[n] = cut.wall_state();
      } catch (...) {
        errors[n] = std::current_exception();
      }
    });
  for (auto& t : threads) t.join();
  for (auto& e : errors)
    if (e) std::rethrow_exception(e);

  const char* axis[3] = {"x1", "x2", "x3"};
  for (int d = 0; d < 3; ++d)
    for (int side = 0; side <= 1; ++side) {
      int kk = k + (d == 2) * side, jj = j + (d == 1) * side,
          iq = i + (d == 0) * side;
      if (g0->face_fraction[d][kk][jj][iq].item<double>() <= 0.) continue;
      auto donor = faces[0][d][side ? ILT : IRT];
      auto xf = g0->face_centroid[d];
      for (int v = 0; v < 2; ++v)
        s.value[v].push_back(donor[v][kk][jj][iq].item<double>());
      s.exact.push_back(linear(xf[0][kk][jj][iq].item<double>(),
                               xf[1][kk][jj][iq].item<double>(),
                               xf[2][kk][jj][iq].item<double>()));
      s.where.push_back(std::string(axis[d]) + (side ? "+" : "-"));
      ++s.open;
    }
  auto xw = g0->wall_centroid;
  for (int v = 0; v < 2; ++v)
    s.value[v].push_back(walls[0][v][k][j][i].item<double>());
  s.exact.push_back(linear(xw[0][k][j][i].item<double>(),
                           xw[1][k][j][i].item<double>(),
                           xw[2][k][j][i].item<double>()));
  s.where.push_back("wall");
  std::printf("probe cell (k,j,i) = (%d,%d,%d), vf %.4f, %d open faces\n", k, j,
              i, g0->volume_fraction[k][j][i].item<double>(), s.open);
  return s;
}

// The probe: a cut cell at a local pressure minimum. Every value on its open
// faces and its wall must lie in [min, max] of its stencil neighbourhood, and
// the once-per-cell bound of F1 (the same limited gradient for all faces and
// the wall) then leaves the minimum's own value on every one of them.
TEST(SphereEmbeddedLimiter, cut_cell_faces_at_a_local_pressure_minimum) {
  ProbeCase c;
  auto s = probe(c, true);
  ASSERT_GE(s.open, 3);
  double peak = -1.e300;
  for (size_t n = 0; n < s.where.size(); ++n) {
    double p = s.value[0][n], q = s.value[1][n];
    std::printf("  %-5s p %.6f  linear %.12f (exact %.12f)\n",
                s.where[n].c_str(), p, q, s.exact[n]);
    peak = std::max(peak, p);
    EXPECT_GE(p, s.low - 1.e-12) << s.where[n];
    EXPECT_LE(p, s.high + 1.e-12) << s.where[n];
    EXPECT_NEAR(p, c.minimum, 1.e-12) << s.where[n];
    EXPECT_NEAR(q, s.exact[n], 1.e-10) << s.where[n];
  }
  std::printf(
      "stencil range [%.6f, %.6f]; max face/wall pressure %.6f (bound %.6f), "
      "overshoot %.6f\n",
      s.low, s.high, peak, c.minimum, peak - c.minimum);
}

// Control: linear data is reconstructed exactly, with no clipping, on the
// probe cell's open faces and wall.
TEST(SphereEmbeddedLimiter, linear_field_is_reconstructed_exactly) {
  ProbeCase c;
  auto s = probe(c, false);
  double err = 0.;
  for (size_t n = 0; n < s.where.size(); ++n) {
    double expect = 0.5 * s.exact[n] - 3.;
    err = std::max({err, std::abs(s.value[0][n] - expect),
                    std::abs(s.value[1][n] - s.exact[n])});
    EXPECT_NEAR(s.value[0][n], expect, 1.e-10) << s.where[n];
    EXPECT_NEAR(s.value[1][n], s.exact[n], 1.e-10) << s.where[n];
  }
  std::printf("linear field: max |error| on faces and wall %.3e\n", err);
}
}  // namespace

namespace {
// Control over the whole shell (all six panels): linear data. A cut-cell
// value may differ from the exact linear value only in a cell where the
// exact value at one of its open faces or its wall leaves [min, max] of its
// stencil neighbourhood, i.e. where the F1 bound itself requires a limit.
// Every owned fluid cell is checked (cut and regular, seam and corner cells
// included); the neighbourhood comes from the SphereStencil neighbours
// across open faces.
TEST(SphereEmbeddedLimiter, linear_field_is_limited_only_where_bound) {
  ProbeCase c;
  auto m = sloped_floor(c);
  size_t nb = m->blocks.size();
  std::vector<int> cut(nb, 0), outside(nb, 0), limited(nb, 0), stray(nb, 0);
  std::vector<double> worst(nb, 0.);
  std::vector<std::exception_ptr> errors(nb);
  std::vector<std::thread> threads;
  for (size_t n = 0; n < nb; ++n)
    threads.emplace_back([&, n] {
      try {
        auto& block = m->blocks[n];
        auto g = block->eb_geometry();
        auto bc = block->pcoord;
        auto state = linear(g->cell_centroid).unsqueeze(0);
        CutCellReconstruction rec(
            *g, state, 2,
            std::array<torch::Tensor, 3>{bc->dx1f, bc->dx2f, bc->dx3f},
            block.get(), false);
        // Faces the cut-cell reconstruction leaves alone keep the exact value.
        std::array<torch::Tensor, 3> f;
        for (int d = 0; d < 3; ++d) {
          int axis = 2 - d, size = g->volume_fraction.size(axis);
          auto exact = linear(g->face_centroid[d].narrow(axis + 1, 0, size));
          auto regular = torch::stack({exact, exact}).unsqueeze(1);
          f[d] = rec.faces(regular, 3 - d, 2);
        }
        auto wall = rec.wall_state();
        // [6, owned cells]: the linear value of each stencil neighbour (the
        // cell itself across a closed face)
        SphereStencil st(*block, *g, 2);
        auto global = linear(st.centers.to(torch::kFloat64));
        auto nbv = st.exchange.take(
            global.index_select(0, st.neighbors.flatten()).reshape({6, -1}));
        auto at = [](torch::Tensor const& x, int k, int j, int i) {
          return linear(x[0][k][j][i].item<double>(),
                        x[1][k][j][i].item<double>(),
                        x[2][k][j][i].item<double>());
        };
        for (int k = bc->kl(); k <= bc->ku(); ++k)
          for (int j = bc->jl(); j <= bc->ju(); ++j)
            for (int i = bc->il(); i <= bc->iu(); ++i) {
              if (g->volume_fraction[k][j][i].item<double>() <= 0.) continue;
              bool walled = g->flags[k][j][i].item<int>() == 1;
              ++cut[n];
              double u = state[0][k][j][i].item<double>(), lo = u, hi = u;
              auto around = nbv.select(1, k - bc->kl())
                                .select(1, j - bc->jl())
                                .select(1, i - bc->il());
              lo = std::min(lo, around.min().item<double>());
              hi = std::max(hi, around.max().item<double>());
              std::vector<double> got, exact;
              for (int d = 0; d < 3; ++d)
                for (int side = 0; side <= 1; ++side) {
                  int kk = k + (d == 2) * side, jj = j + (d == 1) * side,
                      iq = i + (d == 0) * side;
                  if (g->face_fraction[d][kk][jj][iq].item<double>() <= 0.)
                    continue;
                  got.push_back(
                      f[d][side ? ILT : IRT][0][kk][jj][iq].item<double>());
                  exact.push_back(at(g->face_centroid[d], kk, jj, iq));
                }
              if (walled) {
                got.push_back(wall[0][k][j][i].item<double>());
                exact.push_back(at(g->wall_centroid, k, j, i));
              }
              bool out = false;
              double err = 0.;
              for (size_t q = 0; q < got.size(); ++q) {
                out |= exact[q] < lo - 1.e-12 || exact[q] > hi + 1.e-12;
                err = std::max(err, std::abs(got[q] - exact[q]));
              }
              outside[n] += out;
              limited[n] += err > 1.e-10;
              stray[n] += err > 1.e-10 && !out;
              worst[n] = std::max(worst[n], err);
            }
      } catch (...) {
        errors[n] = std::current_exception();
      }
    });
  for (auto& t : threads) t.join();
  for (auto& e : errors)
    if (e) std::rethrow_exception(e);
  for (size_t n = 0; n < nb; ++n) {
    std::printf(
        "block %zu: %d fluid cells, %d with an exact face/wall value outside "
        "the stencil range, %d limited (max |err| %.3e), %d limited inside "
        "the range\n",
        n, cut[n], outside[n], limited[n], worst[n], stray[n]);
    EXPECT_GT(cut[n], 0);
    EXPECT_EQ(stray[n], 0);
  }
}
}  // namespace

namespace {
// Second probe: the reviewer's deck from the #376 review at 650c16f3. It is
// the fixture of test_eb_sphere_transport (test_eb_sphere_transport.yaml,
// plane level set, rho = p = 1 at rest, tracer 0.17, Mesh::initialize). The
// first owned cut cell, over the blocks in order, with 0.05 < vf < 0.95, open
// +x2 and +x3 faces, and fluid +x2 and +x3 neighbours, at least one cell
// inside the owned x2 and x3 range, is block 3, (k,j,i) = (4,13,3), in the
// bottom radial layer. It gets p = 0.1, its +x2 neighbour p = 2 and its +x3
// neighbour p = 4. Both of these neighbours are slivers. Before the
// once-per-cell limit, the open faces reconstructed 0.306692 (x1-), 0.106715
// (x2-) and 1.05354 (x3+), and the wall 0.513486.
double plane_level(double, Vec3 const& u) {
  return u.x - u.y + 0.12 * u.z - 0.075;
}

TEST(SphereEmbeddedLimiter, reviewer_deck_at_a_local_pressure_minimum) {
  auto m = Mesh(MeshOptionsImpl::from_yaml("test_eb_sphere_transport.yaml"));
  MeshVariables vars;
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
          a[k][j][i] = plane_level(c->x1f[i].item<double>(), u);
      }
    block->set_embedded_boundary(EBGeometry::from_cubed_sphere_level_set(
        phi, c->x1f, c->x2f, c->x3f, p));
    auto w = torch::zeros_like(block->phydro->named_buffers()["D"]);
    w[IDN].fill_(1.);
    w[IPR].fill_(1.);
    vars.push_back({{"hydro_w", w},
                    {"scalar_r", torch::full_like(w.narrow(0, 0, 1), 0.17)}});
  }
  m->initialize(vars);

  size_t bi = 0;
  int ck = -1, cj = -1, ci = -1;
  for (size_t n = 0; n < m->blocks.size() && ck < 0; ++n) {
    auto g = m->blocks[n]->eb_geometry();
    int ng = m->blocks[n]->pcoord->options->nghost();
    auto vf = g->volume_fraction.contiguous();
    auto ff2 = g->face_fraction[1].contiguous();
    auto ff3 = g->face_fraction[2].contiguous();
    auto v = vf.accessor<double, 3>();
    auto a2 = ff2.accessor<double, 3>();
    auto a3 = ff3.accessor<double, 3>();
    int K = vf.size(0), J = vf.size(1), I = vf.size(2);
    for (int k = ng + 1; k < K - ng - 1 && ck < 0; ++k)
      for (int j = ng + 1; j < J - ng - 1 && ck < 0; ++j)
        for (int i = ng; i < I - ng && ck < 0; ++i)
          if (v[k][j][i] > 0.05 && v[k][j][i] < 0.95 && a2[k][j + 1][i] > 0 &&
              a3[k + 1][j][i] > 0 && v[k][j + 1][i] > 0 && v[k + 1][j][i] > 0)
            ck = k, cj = j, ci = i, bi = n;
  }
  ASSERT_GE(ck, 0) << "no suitable cut cell on any panel";
  // The reviewer's cell.
  EXPECT_EQ(bi, 3u);
  EXPECT_EQ(ck, 4);
  EXPECT_EQ(cj, 13);
  EXPECT_EQ(ci, 3);

  const double minimum = 0.1;
  std::vector<torch::Tensor> states;
  for (auto& v : vars) states.push_back(v.at("hydro_w").clone());
  states[bi][IPR][ck][cj][ci] = minimum;
  states[bi][IPR][ck][cj + 1][ci] = 2.;
  states[bi][IPR][ck + 1][cj][ci] = 4.;

  std::vector<std::array<torch::Tensor, 3>> faces(m->blocks.size());
  std::vector<torch::Tensor> walls(m->blocks.size());
  std::vector<std::exception_ptr> errors(m->blocks.size());
  std::vector<std::thread> threads;
  for (size_t n = 0; n < m->blocks.size(); ++n)
    threads.emplace_back([&, n] {
      try {
        auto& block = m->blocks[n];
        auto bc = block->pcoord;
        CutCellReconstruction cut(
            *block->eb_geometry(), states[n], 2,
            std::array<torch::Tensor, 3>{bc->dx1f, bc->dx2f, bc->dx3f},
            block.get(), false);
        auto regular = torch::zeros_like(torch::stack({states[n], states[n]}));
        for (int d = 0; d < 3; ++d) faces[n][d] = cut.faces(regular, 3 - d, 2);
        walls[n] = cut.wall_state();
      } catch (...) {
        errors[n] = std::current_exception();
      }
    });
  for (auto& t : threads) t.join();
  for (auto& e : errors)
    if (e) std::rethrow_exception(e);

  // Stencil range: the cell and its owned neighbours across open faces. The
  // x1- neighbour of a bottom-layer cell is a ghost below the radial
  // boundary, which the sphere stencil does not use.
  auto g = m->blocks[bi]->eb_geometry();
  auto pc = m->blocks[bi]->pcoord;
  auto p0 = states[bi][IPR];
  double low = minimum, high = minimum, peak = -1.e300;
  const char* axis[3] = {"x1", "x2", "x3"};
  for (int d = 0; d < 3; ++d)
    for (int side = 0; side <= 1; ++side) {
      int kk = ck + (d == 2) * side, jj = cj + (d == 1) * side,
          iq = ci + (d == 0) * side;
      if (g->face_fraction[d][kk][jj][iq].item<double>() <= 0.) continue;
      int step = 2 * side - 1;
      int nk = ck + (d == 2) * step, nj = cj + (d == 1) * step,
          ni = ci + (d == 0) * step;
      if (nk < pc->kl() || nk > pc->ku() || nj < pc->jl() || nj > pc->ju() ||
          ni < pc->il() || ni > pc->iu())
        continue;
      double v = p0[nk][nj][ni].item<double>();
      low = std::min(low, v), high = std::max(high, v);
    }
  std::printf("reviewer deck: block %zu cell (k,j,i) = (%d,%d,%d), vf %.6f\n",
              bi, ck, cj, ci, g->volume_fraction[ck][cj][ci].item<double>());
  int open = 0;
  auto check = [&](std::string const& where, double p) {
    std::printf("  %-5s p %.6g\n", where.c_str(), p);
    peak = std::max(peak, p);
    EXPECT_GE(p, low - 1.e-12) << where;
    EXPECT_LE(p, high + 1.e-12) << where;
    EXPECT_NEAR(p, minimum, 1.e-12) << where;
  };
  for (int d = 0; d < 3; ++d)
    for (int side = 0; side <= 1; ++side) {
      int kk = ck + (d == 2) * side, jj = cj + (d == 1) * side,
          iq = ci + (d == 0) * side;
      if (g->face_fraction[d][kk][jj][iq].item<double>() <= 0.) continue;
      ++open;
      check(std::string(axis[d]) + (side ? "+" : "-"),
            faces[bi][d][side ? ILT : IRT][IPR][kk][jj][iq].item<double>());
    }
  check("wall", walls[bi][IPR][ck][cj][ci].item<double>());
  EXPECT_EQ(open, 6);
  std::printf(
      "stencil range [%.6f, %.6f]; max face/wall pressure %.6g (bound %.6f), "
      "overshoot %.6g\n",
      low, high, peak, minimum, peak - minimum);
}
}  // namespace
