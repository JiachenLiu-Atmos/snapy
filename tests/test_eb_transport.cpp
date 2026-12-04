#include <gtest/gtest.h>

#include <chrono>
#include <cmath>
#include <filesystem>
#include <functional>
#include <snap/eb/topography.hpp>
#include <snap/hydro/sweep.hpp>
#include <snap/mesh/mesh.hpp>
#include <snap/output/output_type.hpp>

#include "cuda_test_gate.hpp"

using namespace snap;

namespace {
Mesh mesh(int blocks, std::string integrator = "rk3",
          std::string output_dir = {}, bool periodic_x2 = false,
          torch::Device device = torch::kCPU) {
  auto b = MeshBlockOptionsImpl::from_yaml("test_eb_transport.yaml");
  b->intg()->type(integrator);
  if (!output_dir.empty()) {
    auto rst = OutputOptionsImpl::create();
    rst->file_type("restart");
    b->outputs({rst});
    b->output_dir(output_dir).basename("eb");
  }
  b->layout()->px(blocks).periodic_x(periodic_x2);
  if (device.is_cuda()) b->layout()->device("cuda").device_id(device.index());
  auto opts = MeshOptionsImpl::create();
  opts->block(b);
  opts->blocks_per_process(blocks);
  auto m = Mesh(opts);
  if (device.is_cuda()) m->to(device);
  return m;
}

MeshVariables initialize(Mesh &m, bool uniform) {
  MeshVariables vars;
  for (auto &b : m->blocks) {
    auto c = b->pcoord;
    auto nodes = torch::meshgrid({c->x3f, c->x2f, c->x1f}, "ij");
    // Small cut cells on both sides of the x2 decomposition seam.
    auto phi = nodes[2] + 0.3 * nodes[1] - 0.41;
    b->set_embedded_boundary(
        EBGeometry::from_level_set(phi, c->x1f, c->x2f, c->x3f));
    auto rho = uniform
                   ? torch::ones_like(
                         phi.slice(0, 0, -1).slice(1, 0, -1).slice(2, 0, -1))
                   : 1. + 0.05 * torch::sin(c->x2v.view({1, -1, 1}) * 6.) *
                              torch::cos(c->x1v * 7.);
    auto w = torch::zeros({5, c->x3v.size(0), c->x2v.size(0), c->x1v.size(0)},
                          rho.options());
    w[IDN].copy_(rho);
    w[IPR].copy_(rho);
    vars.push_back({{"hydro_w", w},
                    {"scalar_r", torch::full_like(w.narrow(0, 0, 1), 0.23)}});
  }
  m->initialize(vars);
  return vars;
}
}  // namespace

TEST(EmbeddedBoundary, cut_cell_faces_at_a_local_pressure_minimum) {
  auto xy = torch::arange(7, torch::kFloat64);
  auto z = torch::arange(2, xy.options());
  auto phi = (xy + xy.view({-1, 1}) - 4.2).expand({2, 7, 7});
  auto g = EBGeometry::from_level_set(phi, xy, xy, z);
  // The wall clips one corner of cell (2,2), leaving four open faces.
  auto pressure = torch::ones_like(g.volume_fraction);
  pressure[0][2][2] = 0.1;
  pressure[0][2][3] = 2.;
  pressure[0][3][2] = 4.;
  auto linear = [](torch::Tensor const &x) {
    return 10. + 0.75 * x[0] - 0.25 * x[1];
  };
  auto state = torch::stack({pressure, linear(g.cell_centroid)});
  CutCellReconstruction cut(g, state, 2, {xy.diff(), xy.diff(), z.diff()});
  auto regular = torch::zeros_like(torch::stack({state, state}));
  for (int d : {0, 1}) {
    auto faces = cut.faces(regular, 3 - d, 2);
    for (int side : {0, 1}) {
      int i = 2 + (d == 0 ? side : 0), j = 2 + (d == 1 ? side : 0);
      auto donor = faces[side ? ILT : IRT];
      EXPECT_NEAR(donor[0][0][j][i].item<double>(), 0.1, 1.e-12);
      EXPECT_NEAR(donor[1][0][j][i].item<double>(),
                  linear(g.face_centroid[d])[0][j][i].item<double>(), 1.e-12);
    }
  }
  auto wall = cut.wall_state();
  EXPECT_NEAR(wall[0][0][2][2].item<double>(), 0.1, 1.e-12);
  EXPECT_NEAR(wall[1][0][2][2].item<double>(),
              linear(g.wall_centroid)[0][2][2].item<double>(), 1.e-12);
}

TEST(EmbeddedBoundary, single_block_periodic_face_metrics) {
  auto m = mesh(1, "rk3", {}, true);
  auto b = m->blocks[0];
  auto c = b->pcoord;
  auto nodes = torch::meshgrid({c->x3f, c->x2f, c->x1f}, "ij");
  auto make = [&](double slope) {
    return EBGeometry::from_level_set(nodes[2] - 0.41 + slope * nodes[1],
                                      c->x1f, c->x2f, c->x3f);
  };
  const auto hi = c->x2f.size(0) - 1 - c->options->nghost();
  auto g = make(0.);
  auto aperture = g.face_fraction[1].select(1, hi);
  auto tangent = g.face_centroid[1][0].select(1, hi);
  // Closed faces have no physical centroid. Matching open faces translate
  // by one period in x2 and have identical tangential coordinates.
  tangent.masked_fill_(aperture.eq(0), 17.);
  b->set_embedded_boundary(g);
  EXPECT_NO_THROW(b->prepare_embedded_boundary());

  tangent.add_((aperture.gt(0) & aperture.lt(1)) * 0.001);
  b->set_embedded_boundary(g);
  EXPECT_THROW(b->prepare_embedded_boundary(), c10::Error);

  // The sloped wall gives two different, locally consistent apertures.
  b->set_embedded_boundary(make(0.005));
  EXPECT_THROW(b->prepare_embedded_boundary(), c10::Error);
}

TEST(EmbeddedBoundary, quadratic_velocity_on_an_inclined_height_field) {
  auto m = mesh(1);
  auto block = m->blocks.front();
  auto c = block->pcoord;
  const int i = c->il(), j = c->jl() + 2;
  const double slope = 0.012, u = 1.5;
  auto h = 0.02 + slope * c->x2f;
  auto install = [&](const torch::Tensor &height) {
    block->set_embedded_boundary(EBGeometry::from_height_field(
        height.expand({c->x3f.numel(), -1}), c->x1f, c->x2f, c->x3f));
  };
  install(h);
  HeightGraphVelocity recon(*block);
  auto w = torch::zeros({5, 1, c->x2v.numel(), c->x1v.numel()}, h.options());
  w[IVY].fill_(u);
  auto q = [](auto s) { return 2. * s + 5. * s * s; };
  auto integral = [](auto s) { return s * s * (1. + (5. / 3.) * s); };
  // Independent two-point Gauss integration in x of the vertical integrals.
  auto d = c->x1f[i + 1] - 0.5 * (h.slice(0, 0, -1) + h.slice(0, 1));
  auto offset = slope * c->dx2f / (2. * std::sqrt(3.));
  auto lo = d - offset, hi = d + offset, dz = c->dx1f[i + 1];
  auto avg = 0.5 * (integral(lo) + integral(hi));
  w[IVX].select(-1, i).copy_(slope * u + avg / d);
  w[IVX].select(-1, i + 1).copy_(
      slope * u + (0.5 * (integral(lo + dz) + integral(hi + dz)) - avg) / dz);
  auto fit = recon.fit(w);
  auto faces = torch::stack({w, w});
  auto original = faces.clone();
  recon.top_face(faces, fit);
  EXPECT_TRUE(torch::equal(faces[IRT], original[IRT]));
  EXPECT_NEAR(faces[ILT][IVX][0][j][i + 1].item<double>(),
              slope * u + 0.5 * (q(lo[j]) + q(hi[j])).item<double>(), 1.e-12);
  faces = original.clone();
  recon.side_faces(faces, fit);
  auto depth = (c->x1f[i + 1] - h[j]).item<double>();
  for (int side : {ILT, IRT})
    EXPECT_NEAR(faces[side][IVX][0][j][i].item<double>(),
                slope * u + integral(depth) / depth, 1.e-12);
  install(h + c->dx1f[i]);
  EXPECT_THROW((HeightGraphVelocity(*block)), c10::Error);
}

TEST(EmbeddedBoundary, height_field_restart) {
  auto m = mesh(1);
  auto b = m->blocks.front();
  auto c = b->pcoord;
  auto h = (0.41 - 0.3 * c->x2f).expand({c->x3f.numel(), -1});
  auto graph = EBGeometry::from_height_field(h, c->x1f, c->x2f, c->x3f);
  b->set_embedded_boundary(graph);
  // Every face of the box reflects, so the installed ghost layers are the
  // mirror of the owned cells; the owned cells keep the graph's flags.
  auto installed = b->eb_geometry()->flags.clone();
  auto interior = b->part({0, 0, 0}, PartOptions().exterior(false).ndim(3));
  EXPECT_TRUE(
      torch::equal(installed.index(interior), graph.flags.index(interior)));
  Variables checkpoint;
  b->write_eb_restart(checkpoint);
  auto restored = mesh(1);
  auto next = restored->blocks.front();
  next->read_eb_restart(checkpoint);
  EXPECT_TRUE(torch::equal(next->eb_geometry()->height, h));
  EXPECT_TRUE(torch::equal(next->eb_geometry()->flags, installed));
  checkpoint.erase("eb.height");
  next->read_eb_restart(checkpoint);
  EXPECT_FALSE(next->eb_geometry()->height.defined());
}

TEST(EmbeddedBoundary, moving_block_reinstalls_its_geometry) {
  auto m = mesh(1);
  auto vars = initialize(m, true);
  auto b = m->blocks.front();
  auto flags = b->eb_geometry()->flags.clone();
  b->to(vars.front().at("hydro_u").device());
  EXPECT_TRUE(torch::equal(flags, b->eb_geometry()->flags));
  EXPECT_NO_THROW(b->prepare_embedded_boundary());
}

TEST(EmbeddedBoundary, stationary_oblique_wall) {
  for (auto rk : {"rk1", "rk2", "rk3", "rk3s4"}) {
    auto m = mesh(1, rk);
    auto v = initialize(m, true);
    auto start = v[0]["hydro_u"].clone();
    auto dt = m->max_time_step(v);
    ASSERT_GT(dt, 0.);
    for (size_t stage = 0; stage < m->blocks[0]->pintg->stages.size(); ++stage)
      m->forward(v, dt, stage);
    EXPECT_TRUE(torch::allclose(v[0]["hydro_u"], start, 1.e-10, 1.e-10)) << rk;
  }
}

TEST(EmbeddedBoundary, decomposition) {
  auto single = mesh(1), split = mesh(2);
  auto a = initialize(single, false), b = initialize(split, false);
  double dt = single->max_time_step(a);
  for (size_t stage = 0; stage < single->blocks[0]->pintg->stages.size();
       ++stage) {
    single->forward(a, dt, stage);
    split->forward(b, dt, stage);
  }
  std::vector<torch::Tensor> parts;
  for (size_t i = 0; i < b.size(); ++i)
    parts.push_back(b[i]["hydro_u"].index(
        split->blocks[i]->part({0, 0, 0}, PartOptions().exterior(false))));
  auto full = a[0]["hydro_u"].index(
      single->blocks[0]->part({0, 0, 0}, PartOptions().exterior(false)));
  EXPECT_TRUE(torch::allclose(torch::cat(parts, 2), full, 1.e-10, 1.e-10));
}

static void check_restart_and_retry(torch::Device device) {
  auto dir = std::filesystem::temp_directory_path();
  dir /= "snapy-eb-" +
         std::to_string(
             std::chrono::steady_clock::now().time_since_epoch().count());
  std::filesystem::create_directories(dir);
  auto first = mesh(1, "rk3", dir.string(), false, device);
  auto v = initialize(first, false);
  ASSERT_EQ(v[0].at("hydro_u").device(), device);
  double dt = first->max_time_step(v);
  auto before = v[0]["hydro_u"].clone();
  first->forward(v, dt, 0);
  EXPECT_EQ(first->blocks[0]->apply_redo(v[0], 1), 1);
  EXPECT_TRUE(torch::equal(before, v[0]["hydro_u"]));
  first->make_outputs(v, 0.);
  auto next = mesh(1, "rk3", {}, false, device);
  MeshVariables restored(1);
  auto checkpoint = dir / "eb.00000.restart";
  next->initialize(restored, checkpoint.c_str());
  ASSERT_EQ(restored[0].at("hydro_u").device(), device);
  EXPECT_TRUE(torch::equal(v[0]["hydro_u"], restored[0]["hydro_u"]));
  auto mass = [&](MeshVariables const &state) {
    auto b = first->blocks[0];
    return (state[0].at("hydro_u")[IDN] * b->pcoord->cell_volume())
        .index(b->part({0, 0, 0}, PartOptions().exterior(false).ndim(3)))
        .sum()
        .item<double>();
  };
  double m0 = mass(v);
  for (size_t stage = 0; stage < first->blocks[0]->pintg->stages.size();
       ++stage) {
    first->forward(v, dt, stage);
    next->forward(restored, dt, stage);
  }
  EXPECT_TRUE(torch::equal(v[0]["hydro_u"], restored[0]["hydro_u"]));
  EXPECT_NEAR(mass(v), m0, 1.e-12);
  auto interior =
      first->blocks[0]->part({0, 0, 0}, PartOptions().exterior(false).ndim(3));
  auto fluid =
      first->blocks[0]->eb_geometry()->volume_fraction.index(interior).gt(0);
  auto r = v[0]["scalar_s"][0] / v[0]["hydro_u"][IDN];
  r = r.index(interior);
  EXPECT_TRUE(torch::allclose(r.masked_select(fluid),
                              torch::full_like(r.masked_select(fluid), 0.23)));
  // Some Linux LibTorch builds export a broken filesystem::remove_all.
  EXPECT_TRUE(std::filesystem::remove(checkpoint));
  EXPECT_TRUE(std::filesystem::remove(dir));
}

TEST(EmbeddedBoundary, restart_and_retry) {
  check_restart_and_retry(torch::kCPU);
}

TEST(EmbeddedBoundary, restart_and_retry_cuda) {
  if (!snapy_cuda_test_enabled())
    GTEST_SKIP() << "CUDA build and device required";
  check_restart_and_retry(torch::Device(torch::kCUDA, 0));
}

TEST(EmbeddedBoundary, rejects_retired_mask) {
  auto m = mesh(1);
  Variables v{{"solid", torch::zeros({1, 1, 1})}};
  EXPECT_THROW(m->blocks[0]->initialize_local(v), c10::Error);
}

namespace {
// The reflecting 16x16x1 box of test_eb_transport.yaml with a smooth bump,
// a uniform oblique velocity (-0.4, 0.3, 0.2) and a sinusoidal tracer.
// Every face of the box reflects and no force acts along x3, so the total
// x3 momentum can change only through a momentum flux on a reflecting face.
struct Drift {
  double mass, momentum3;
};

using LevelSet = std::function<torch::Tensor(torch::Tensor const &x,
                                             torch::Tensor const &y)>;

Drift reflecting_box_drift(LevelSet const &phi, int steps) {
  auto m = mesh(1);
  auto b = m->blocks[0];
  auto c = b->pcoord;
  auto nodes = torch::meshgrid({c->x3f, c->x2f, c->x1f}, "ij");
  b->set_embedded_boundary(EBGeometry::from_level_set(phi(nodes[2], nodes[1]),
                                                      c->x1f, c->x2f, c->x3f));
  auto x = c->x1v.view({1, 1, -1}), y = c->x2v.view({1, -1, 1});
  auto bump = torch::exp(-((x - 0.45).square() + (y - 0.5).square()) / 0.02);
  auto w = torch::zeros({5, c->x3v.size(0), c->x2v.size(0), c->x1v.size(0)},
                        c->x1v.options());
  w[IDN].copy_(1. + 0.3 * bump);
  w[IPR].copy_(1. + 0.5 * bump);
  w[IVX].fill_(-0.4);
  w[IVY].fill_(0.3);
  w[IVZ].fill_(0.2);
  auto r = torch::zeros_like(w.narrow(0, 0, 1));
  r.copy_((0.2 + 0.1 * torch::sin(2. * M_PI * y)).expand_as(r[0]));
  MeshVariables v{{{"hydro_w", w}, {"scalar_r", r}}};
  m->initialize(v);
  auto interior = b->part({0, 0, 0}, PartOptions().exterior(false).ndim(3));
  auto total = [&](int row) {
    return (v[0].at("hydro_u")[row] * c->cell_volume())
        .index(interior)
        .sum()
        .item<double>();
  };
  double m0 = total(IDN), z0 = total(IVZ), dt = 1.125e-2;
  EXPECT_LE(dt, 1.001 * m->max_time_step(v));
  for (int n = 0; n < steps; ++n)
    for (size_t stage = 0; stage < b->pintg->stages.size(); ++stage)
      m->forward(v, dt, stage);
  return {std::abs(total(IDN) - m0) / m0, std::abs(total(IVZ) - z0) / z0};
}

// The plane wall (x - 0.1875 - s) + tan(angle) (y - 0.5) = 0 with fluid on
// the +x side, shifted by s in [0, dx) so the smallest interior cut volume
// fraction is closest to `vf` on a logarithmic scale.
LevelSet plane_wall(double degrees, double vf) {
  auto m = mesh(1);
  auto c = m->blocks[0]->pcoord;
  auto nodes = torch::meshgrid({c->x3f, c->x2f, c->x1f}, "ij");
  int ng = c->options->nghost();
  double slope = std::tan(degrees * M_PI / 180.), dx = 1. / 16.;
  auto wall = [slope](double s) {
    return [slope, s](torch::Tensor const &x, torch::Tensor const &y) {
      return (x - 0.1875 - s) + slope * (y - 0.5);
    };
  };
  double best = 0., miss = INFINITY;
  for (int k = 0; k < 400; ++k) {
    double s = k * dx / 400.;
    auto g = EBGeometry::from_level_set(wall(s)(nodes[2], nodes[1]), c->x1f,
                                        c->x2f, c->x3f);
    auto f = g.volume_fraction.slice(1, ng, -ng).slice(2, ng, -ng);
    auto cut = f.masked_select(f.gt(0.) & f.lt(1.));
    if (cut.numel() == 0) continue;
    double d = std::abs(std::log(cut.min().item<double>() / vf));
    if (d < miss) miss = d, best = s;
  }
  return wall(best);
}
}  // namespace

// An oblique wall crosses the reflecting x1-inner and x2-inner faces. A wall
// face prescribes zero mass and energy flux but keeps the momentum rows, so
// the tangential momentum flux there vanishes only if the two face states are
// mirror images. The ghost states mirror the owned cells; the ghost geometry
// read by the cut-cell reconstruction must mirror them too, or x3 momentum
// leaks through the reflecting face while mass is still conserved. 200 RK3
// steps at the deck's dt (CFL 0.3) keep an aligned wall at a few 1e-16;
// 1e-13 leaves room for summation order, far below the leak (3e-4 at 30
// degrees, 5e-5 at 10 degrees).
TEST(EmbeddedBoundary, oblique_wall_meets_reflecting_box_faces) {
  constexpr int steps = 200;
  constexpr double tol = 1.e-13;
  auto aligned = reflecting_box_drift(plane_wall(0., 1.e-2), steps);
  EXPECT_LE(aligned.momentum3, tol) << "aligned wall";
  EXPECT_LE(aligned.mass, tol) << "aligned wall";
  auto oblique = reflecting_box_drift(plane_wall(30., 1.e-2), steps);
  EXPECT_LE(oblique.momentum3, tol) << "30 degree wall, minimum cut vf 1e-2";
  EXPECT_LE(oblique.mass, tol) << "30 degree wall, minimum cut vf 1e-2";
}

namespace {
// The reflecting box of test_eb_transport.yaml stretched to x2max = 16
// (dx2 = 16 dx1), at rest (rho = p = 1, tracer 0.2), with the tilted slab
// 0.39 < x1 + 0.14 x2 < 0.62 as solid. The slab meets the reflecting x1-inner
// and x2-inner faces. Returns the largest momentum component over owned fluid
// cells after `steps` RK3 steps at the CFL time step.
double stretched_slab_rest_momentum(std::string const &solver, int steps) {
  auto b = MeshBlockOptionsImpl::from_yaml("test_eb_transport.yaml");
  b->hydro()->riemann()->type(solver);
  b->coord()->x2max(16.).global_x2max(16.);
  auto opts = MeshOptionsImpl::create();
  opts->block(b);
  auto m = Mesh(opts);
  auto block = m->blocks[0];
  auto c = block->pcoord;
  auto nodes = torch::meshgrid({c->x3f, c->x2f, c->x1f}, "ij");
  auto s = nodes[2] + 0.14 * nodes[1];
  block->set_embedded_boundary(EBGeometry::from_level_set(
      (s - 0.39) * (s - 0.62), c->x1f, c->x2f, c->x3f));
  auto w = torch::zeros({5, c->x3v.size(0), c->x2v.size(0), c->x1v.size(0)},
                        c->x1v.options());
  w[IDN].fill_(1.);
  w[IPR].fill_(1.);
  MeshVariables v{
      {{"hydro_w", w}, {"scalar_r", torch::full_like(w.narrow(0, 0, 1), 0.2)}}};
  m->initialize(v);
  double dt = m->max_time_step(v);
  for (int n = 0; n < steps; ++n)
    for (size_t stage = 0; stage < block->pintg->stages.size(); ++stage)
      m->forward(v, dt, stage);
  auto interior = block->part({0, 0, 0}, PartOptions().exterior(false));
  auto fluid = block->eb_geometry()->volume_fraction.gt(0.).unsqueeze(0);
  auto momentum = v[0].at("hydro_u").narrow(0, IVX, 3).abs() * fluid;
  return momentum.index(interior).max().item<double>();
}
}  // namespace

// A rest state must stay at rest. Where the slab meets the reflecting x2-inner
// face, the mirrored ghost cells make the first fluid row see its own mirror
// image across an open face. On these 1/16 x 1 cells the cut-cell slopes there
// grew a momentum mode from round-off at 1.15 per unit time (1e-11 after 600
// steps, t = 9.5). The same slab on 8e31ead9, without mirrored ghosts, stays at
// 2e-15 (hllc) and 6e-15 (lmars) over those steps; 1e-13 separates both by an
// order of magnitude or more.
TEST(EmbeddedBoundary, stretched_slab_at_reflecting_face_stays_at_rest) {
  constexpr int steps = 600;
  constexpr double tol = 1.e-13;
  for (auto solver : {"hllc", "lmars"})
    EXPECT_LE(stretched_slab_rest_momentum(solver, steps), tol) << solver;
}
