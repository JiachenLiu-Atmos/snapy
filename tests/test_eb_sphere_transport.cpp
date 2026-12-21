#include <gtest/gtest.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <limits>
#include <memory>
#include <snap/coord/cubed_sphere_utils.hpp>
#include <snap/eb/geometry.hpp>
#include <snap/eb/sphere_transport.hpp>
#include <snap/mesh/mesh.hpp>

namespace {
using namespace snap;

// Nodal level set phi(r, unit direction); phi > 0 is fluid.
using SphereLevel = std::function<double(double, const Vec3&)>;
double plane_level(double, const Vec3& unit) {
  return unit.x - unit.y + 0.12 * unit.z - 0.075;
}

torch::Tensor nodal_phi(const CoordinateImpl& c, int panel,
                        const SphereLevel& level) {
  auto phi = torch::empty({c.x3f.numel(), c.x2f.numel(), c.x1f.numel()},
                          torch::kFloat64);
  auto values = phi.accessor<double, 3>();
  for (int k = 0; k < phi.size(0); ++k)
    for (int j = 0; j < phi.size(1); ++j) {
      auto unit = cs_ab_to_xyz(CS_FACE_NAMES[panel], c.x2f[j].item<double>(),
                               c.x3f[k].item<double>());
      for (int i = 0; i < phi.size(2); ++i)
        values[k][j][i] = level(c.x1f[i].item<double>(), unit);
    }
  return phi;
}
// A low ridge peaked at the cube corner (1,1,1)/sqrt(3). Its base sits vf/3
// below the first radial face, so bottom-layer cut cells and their side
// faces are open by only ~vf.
SphereLevel ridge(double vf, double amp) {
  return [vf, amp](double r, const Vec3& x) {
    const double s = std::sqrt(1. / 3);
    double d2 =
        (x.x - s) * (x.x - s) + (x.y - s) * (x.y - s) + (x.z - s) * (x.z - s);
    return r - (10.3333 - vf / 3 + amp / 3 * std::exp(-d2 / (0.283 * 0.283)));
  };
}

struct SphereRun {
  Mesh m;
  MeshVariables vars;
  std::vector<torch::Tensor> initial, initial_tracer;
  explicit SphereRun(int split, bool quiet, bool one_layer = false,
                     bool moving = false, SphereLevel level = plane_level)
      : m(make(split, one_layer)) {
    for (auto& block : m->blocks) {
      auto c = block->pcoord;
      auto l = block->get_layout();
      int p = std::get<2>(l->loc_of(l->options->rank()));
      auto g = EBGeometry::from_cubed_sphere_level_set(
          nodal_phi(*c, p, level), c->x1f, c->x2f, c->x3f, p);
      block->set_embedded_boundary(g);
      auto w = torch::zeros_like(block->phydro->named_buffers()["D"]);
      w[IDN].fill_(1.);
      w[IPR].fill_(1.);
      if (!quiet) w[IPR] += 0.03 * g.cell_centroid[0] / 11.0;
      if (moving) {
        auto xyz = torch::zeros_like(w.narrow(0, IVX, 3));
        for (int k = 0; k < 3; ++k)
          xyz[k].copy_(0.01 * (k + 1) + 0.002 * g.cell_centroid[(k + 1) % 3]);
        // Keep total energy constant so every conserved row is affine.
        w[IPR] -= 0.5 * (block->phydro->peos->options->gammad() - 1) *
                  xyz.square().sum(0);
        w.narrow(0, IVX, 3).copy_(sphere_cart_to_velocity(*block, xyz));
      }
      vars.push_back({{"hydro_w", w},
                      {"scalar_r", torch::full_like(w.narrow(0, 0, 1), 0.17)}});
    }
    m->initialize(vars);
    for (auto& v : vars) {
      initial.push_back(v["hydro_u"].clone());
      initial_tracer.push_back(v["scalar_s"].clone());
    }
  }
  static Mesh make(int split, bool one_layer) {
    auto o = MeshOptionsImpl::from_yaml("test_eb_sphere_transport.yaml");
    o->block()->layout()->px(split).py(split);
    o->blocks_per_process(6 * split * split /
                          o->block()->layout()->process_world_size());
    if (one_layer) o->block()->coord()->global_nx1(1).nx1(1);
    return Mesh(o);
  }
  void advance(double dt) {
    for (size_t stage = 0; stage < m->blocks[0]->pintg->stages.size(); ++stage)
      m->forward(vars, dt, stage);
    ASSERT_EQ(m->check_redo(vars), 0);
  }
  torch::Tensor budgets(bool before) {
    auto total = torch::zeros({3}, torch::kFloat64);
    for (size_t i = 0; i < vars.size(); ++i) {
      auto b = m->blocks[i];
      auto active = b->part({0, 0, 0}, PartOptions().exterior(false));
      auto volume = b->pcoord->cell_volume().unsqueeze(0).index(active);
      auto u = (before ? initial[i] : vars[i].at("hydro_u")).index(active);
      auto tracer =
          (before ? initial_tracer[i] : vars[i].at("scalar_s")).index(active);
      total +=
          (torch::stack({u[IDN], u[IPR], tracer[0]}) * volume).sum({1, 2, 3});
    }
    return total;
  }
  torch::Tensor canonical(bool before) {
    auto c = m->blocks.front()->pcoord;
    auto out =
        torch::zeros({6, 6, c->options->global_nx3(), c->options->global_nx2(),
                      c->options->global_nx1()},
                     torch::kFloat64);
    for (size_t i = 0; i < vars.size(); ++i) {
      auto b = m->blocks[i];
      auto l = b->get_layout();
      auto [x, y, p] = l->loc_of(l->options->rank());
      auto v = before ? initial[i] : vars[i].at("hydro_u");
      auto u =
          torch::cat({v, before ? initial_tracer[i] : vars[i].at("scalar_s")});
      auto mom = u.narrow(0, IVX, 3);
      mom.copy_(sphere_momentum_to_cart(*b, mom));
      auto owned = u.index(b->part({0, 0, 0}, PartOptions().exterior(false)));
      int nb = owned.size(1), na = owned.size(2);
      out[p].narrow(1, y * nb, nb).narrow(2, x * na, na).copy_(owned);
    }
    auto layout = m->blocks.front()->get_layout();
    if (layout->has_process_group()) {
      std::vector<torch::Tensor> states{out};
      layout->comm->allreduce(states, c10d::ReduceOp::SUM);
    }
    return out;
  }
};
TEST(SphereEmbeddedTransport, requires_flux_in_each_resolved_direction) {
  for (bool one_layer : {false, true}) {
    auto mesh = SphereRun::make(1, one_layer);
    auto b = mesh->blocks.front();
    auto c = b->pcoord;
    auto phi = torch::ones({c->x3f.numel(), c->x2f.numel(), c->x1f.numel()},
                           c->x1f.options());
    auto g =
        EBGeometry::from_cubed_sphere_level_set(phi, c->x1f, c->x2f, c->x3f, 0);
    auto opt = b->phydro->options;
    for (int d = 1; d <= 3; ++d) {
      opt->disable_flux_x1(d == 1);
      opt->disable_flux_x2(d == 2);
      opt->disable_flux_x3(d == 3);
      if (one_layer && d == 1) {
        EXPECT_NO_THROW(b->set_embedded_boundary(g));
      } else {
        try {
          b->set_embedded_boundary(g);
          ADD_FAILURE() << "accepted disabled resolved direction x" << d;
        } catch (const c10::Error& e) {
          EXPECT_NE(
              std::string(e.what()).find(
                  "require flux in resolved direction x" + std::to_string(d)),
              std::string::npos);
        }
      }
    }
  }
}

TEST(SphereEmbeddedTransport, collapsed_radial_walls_resist_outward_flow) {
  SphereRun run(1, true, true);
  for (size_t i = 0; i < run.m->blocks.size(); ++i) {
    auto block = run.m->blocks[i];
    auto w = run.vars[i].at("hydro_w").clone();
    auto base = sphere_radial_wall_traction(*block->phydro, w);
    w[IVX] = 0.15;
    auto moving = sphere_radial_wall_traction(*block->phydro, w);
    auto radial = sphere_velocity_to_cart(*block, w.narrow(0, IVX, 3));
    auto active = block->part({0, 0, 0}, PartOptions().exterior(false));
    auto regular = (block->eb_geometry()->volume_fraction.eq(1))
                       .unsqueeze(0)
                       .index(active);
    auto work = ((moving - base) * radial)
                    .sum(0, true)
                    .index(active)
                    .masked_select(regular);
    if (work.numel()) EXPECT_GT(work.min().item<double>(), 0.);
  }
}

TEST(SphereEmbeddedTransport,
     initial_redistribution_preserves_affine_world_momentum) {
  SphereRun run(1, true, false, true);
  for (size_t i = 0; i < run.m->blocks.size(); ++i) {
    auto b = run.m->blocks[i];
    auto g = b->eb_geometry();
    auto active = b->part({0, 0, 0}, PartOptions().exterior(false));
    auto fluid = g->volume_fraction.unsqueeze(0).index(active)[0] > 0;
    auto p = sphere_momentum_to_cart(*b, run.initial[i].narrow(0, IVX, 3))
                 .index(active);
    auto x = g->cell_centroid.index(active);
    for (int d = 0; d < 3; ++d) {
      auto exact = 0.01 * (d + 1) + 0.002 * x[(d + 1) % 3];
      EXPECT_TRUE(torch::allclose(p[d].masked_select(fluid),
                                  exact.masked_select(fluid), 1e-11, 1e-12));
    }
  }
}

TEST(SphereEmbeddedTransport, radial_momentum_points_along_physical_panel_ray) {
  SphereRun run(1, true);
  for (auto& b : run.m->blocks) {
    auto c = b->pcoord;
    auto g = b->eb_geometry();
    auto radial = torch::zeros_like(g->cell_centroid);
    radial[0].fill_(1.);
    auto xyz = sphere_momentum_to_cart(*b, radial);
    for (int k : {c->kl(), c->ku()})
      for (int j : {c->jl(), c->ju()}) {
        auto ray =
            cs_ab_to_xyz(CS_FACE_NAMES[g->panel], c->x2v[j].item<double>(),
                         c->x3v[k].item<double>());
        auto value = xyz.index({torch::indexing::Slice(), k, j, c->il()});
        EXPECT_TRUE(torch::allclose(
            value, torch::tensor({ray.x, ray.y, ray.z}, value.options()), 1e-12,
            1e-12));
      }
  }
}

TEST(SphereEmbeddedTransport,
     rest_balances_open_faces_and_wall_in_world_frame) {
  for (bool one_layer : {false, true}) {
    SphereRun run(1, true, one_layer);
    run.advance(run.m->max_time_step(run.vars));
    EXPECT_TRUE(torch::allclose(run.canonical(false), run.canonical(true),
                                1e-10, 1e-10));
  }
}
// The ridge leaves ~1e-3 fluid slivers whose side faces carry round-off of
// order eps times the full face area, not the clipped area (snapy #376 F3b).
TEST(SphereEmbeddedTransport, near_degenerate_ridge_accepts_face_metrics) {
  for (auto [vf, amp] : {std::pair{1e-3, 0.3}, std::pair{2e-3, 0.001}}) {
    SCOPED_TRACE("vf=" + std::to_string(vf) + " amp=" + std::to_string(amp));
    std::unique_ptr<SphereRun> run;
    ASSERT_NO_THROW(run = std::make_unique<SphereRun>(1, false, false, false,
                                                      ridge(vf, amp)));
    double sliver = 1.;
    for (auto& b : run->m->blocks) {
      auto f = b->eb_geometry()->volume_fraction;
      auto cut = f.masked_select(f > 0);
      sliver = std::min(sliver, cut.min().item<double>());
    }
    EXPECT_LT(sliver, 1e-2);  // the deck really is near-degenerate
    auto dt = run->m->max_time_step(run->vars);
    for (int step = 0; step < 3; ++step) run->advance(dt);
    EXPECT_TRUE(
        torch::allclose(run->budgets(false), run->budgets(true), 1e-12, 1e-12));
  }
}

// The unperturbed sliver geometry is accepted, but the same face vector
// rotated by 1000x the full-face tolerance (length kept) is still rejected.
TEST(SphereEmbeddedTransport, rotated_sliver_face_vector_is_rejected) {
  auto mesh = SphereRun::make(1, false);
  auto b = mesh->blocks.front();
  auto l = b->get_layout();
  int p = std::get<2>(l->loc_of(l->options->rank()));
  auto c = b->pcoord;
  auto g = EBGeometry::from_cubed_sphere_level_set(
      nodal_phi(*c, p, ridge(1e-3, 0.3)), c->x1f, c->x2f, c->x3f, p);
  auto f = g.face_fraction[1].reshape(-1);
  auto j = torch::where(f > 0, f, 2.).argmin().item<int64_t>();
  double fj = f[j].item<double>(),
         full = g.background_face_area[1].reshape(-1)[j].item<double>();
  ASSERT_GT(fj, 0.);
  ASSERT_LT(fj, 1e-2);
  auto accept = [&](const std::array<torch::Tensor, 3>& face) {
    return EBGeometry::from_cubed_sphere_metrics(
        g.volume_fraction, g.cell_centroid, g.face_fraction, g.face_centroid,
        face, g.wall_area_vector, g.wall_centroid, c->x1f, c->x2f, c->x3f, p);
  };
  ASSERT_NO_THROW(accept(g.face_area_vector));
  auto av = g.face_area_vector[1].clone();
  auto v = av.view({3, -1}).select(1, j);
  auto e = torch::zeros({3}, v.options());
  e[v.abs().argmin()] = 1.;
  auto perp = torch::linalg_cross(v, e);
  perp /= perp.norm();
  double vn = v.norm().item<double>(),
         delta = 1e3 * 256 * std::numeric_limits<double>::epsilon() * full / vn;
  v.copy_(std::cos(delta) * v + std::sin(delta) * vn * perp);
  auto face = g.face_area_vector;
  face[1] = av;
  try {
    accept(face);
    ADD_FAILURE() << "accepted a rotated face vector (f=" << fj << ")";
  } catch (const c10::Error& err) {
    EXPECT_NE(std::string(err.what())
                  .find("face vector inconsistent with face metric"),
              std::string::npos)
        << err.what();
  }
}

// snapy #376 F4: an embedded boundary with no cut or covered cell on any
// panel must leave main's cubed-sphere discretization untouched. The deck is
// the transport test grid (6 x 3x12x12) with a Gaussian bump in rho and p,
// a solid-body rotation and a tracer gradient, run to t = 1.2 (40 RK2 steps
// at CFL ~0.11). The all-fluid run must equal the run without geometry
// bitwise on every owned cell, cell volume included.
TEST(SphereEmbeddedTransport, all_fluid_sphere_matches_regular_panels) {
  auto run = [](bool all_fluid) {
    auto m = SphereRun::make(1, false);
    MeshVariables vars;
    const double s = 1. / std::sqrt(3.);
    for (auto& block : m->blocks) {
      auto c = block->pcoord;
      auto l = block->get_layout();
      int p = std::get<2>(l->loc_of(l->options->rank()));
      if (all_fluid) {
        auto phi = torch::ones({c->x3f.numel(), c->x2f.numel(), c->x1f.numel()},
                               torch::kFloat64);
        auto g = EBGeometry::from_cubed_sphere_level_set(phi, c->x1f, c->x2f,
                                                         c->x3f, p);
        EXPECT_TRUE(g.volume_fraction.eq(1).all().item<bool>());
        block->set_embedded_boundary(g);
      }
      auto w = torch::zeros_like(block->phydro->named_buffers()["D"]);
      auto r = torch::zeros_like(w.narrow(0, 0, 1));
      int n3 = w.size(1), n2 = w.size(2);
      auto xyz = torch::zeros({3, n3, n2, 1}, torch::kFloat64);
      auto bump = torch::zeros({n3, n2, 1}, torch::kFloat64);
      auto tracer = torch::zeros({n3, n2, 1}, torch::kFloat64);
      for (int k = 0; k < n3; ++k)
        for (int j = 0; j < n2; ++j) {
          auto x = cs_ab_to_xyz(CS_FACE_NAMES[p], c->x2v[j].item<double>(),
                                c->x3v[k].item<double>());
          double d2 = (x.x - s) * (x.x - s) + (x.y - s) * (x.y - s) +
                      (x.z - s) * (x.z - s);
          bump[k][j][0] = std::exp(-d2 / 0.05);
          // 0.05 * (0.3, -0.5, 0.8) x xhat
          xyz[0][k][j][0] = 0.05 * (-0.5 * x.z - 0.8 * x.y);
          xyz[1][k][j][0] = 0.05 * (0.8 * x.x - 0.3 * x.z);
          xyz[2][k][j][0] = 0.05 * (0.3 * x.y + 0.5 * x.x);
          tracer[k][j][0] = 0.17 + 0.05 * (0.3 * x.x - 0.5 * x.y + 0.8 * x.z);
        }
      auto beta = c->x3v.view({-1, 1, 1}).expand({n3, n2, 1}).contiguous();
      auto alpha = c->x2v.view({1, -1, 1}).expand({n3, n2, 1}).contiguous();
      cs_cart_to_contra_(xyz, alpha, beta, p);
      w[IDN].copy_(1. + 0.2 * bump);
      w[IPR].copy_(1. + 0.3 * bump);
      w.narrow(0, IVX, 3).copy_(xyz);
      r[0].copy_(tracer);
      vars.push_back({{"hydro_w", w}, {"scalar_r", r}});
    }
    m->initialize(vars);
    const int steps = 40;
    const double dt = 1.2 / steps;
    for (int n = 0; n < steps; ++n) {
      for (size_t st = 0; st < m->blocks[0]->pintg->stages.size(); ++st)
        m->forward(vars, dt, st);
      EXPECT_EQ(m->check_redo(vars), 0);
    }
    std::vector<torch::Tensor> out;
    for (size_t i = 0; i < vars.size(); ++i) {
      auto b = m->blocks[i];
      auto owned = b->part({0, 0, 0}, PartOptions().exterior(false));
      out.push_back(torch::cat({vars[i].at("hydro_u"), vars[i].at("scalar_s"),
                                b->pcoord->cell_volume().unsqueeze(0)})
                        .index(owned));
    }
    return torch::stack(out);
  };
  auto regular = run(false), all_fluid = run(true);
  auto diff = (all_fluid - regular).abs().amax({0, 2, 3, 4});
  auto scale = regular.abs().amax({0, 2, 3, 4});
  for (int v = 0; v < diff.size(0); ++v)
    std::printf("row %d: max|diff| %.3e  max rel %.3e\n", v,
                diff[v].item<double>(),
                diff[v].item<double>() / scale[v].item<double>());
  EXPECT_TRUE(torch::equal(all_fluid, regular))
      << "all-fluid embedded boundary left main's discretization; max |diff| "
      << (all_fluid - regular).abs().max().item<double>();
}

TEST(SphereEmbeddedTransport, owner_graph_agrees_after_panel_subdivision) {
  const char* reference = std::getenv("SNAPY_SPHERE_REFERENCE");
  const char* world = std::getenv("WORLD_SIZE");
  if (world && std::stoi(world) > 1) {
    ASSERT_NE(reference, nullptr);
    SphereRun split(1, false);
    if (std::stoi(world) == 2) {
      // Confirm the adjacent triples independently of the canonical gather.
      constexpr int adjacent[2][3] = {{0, 1, 3}, {2, 4, 5}};
      ASSERT_EQ(split.m->blocks.size(), 3u);
      for (int i = 0; i < 3; ++i) {
        auto l = split.m->blocks[i]->get_layout();
        int proc = l->options->process_rank();
        EXPECT_EQ(l->panel_of(l->options->rank()), adjacent[proc][i]);
      }
    }
    split.advance(split.m->max_time_step(split.vars));
    torch::Tensor expected;
    torch::load(expected, reference);
    EXPECT_TRUE(torch::allclose(split.canonical(false), expected, 1e-9, 1e-10));
    return;
  }
  SphereRun coarse(1, false), divided(2, false);
  auto before = coarse.canonical(true);
  auto dt = coarse.m->max_time_step(coarse.vars);
  coarse.advance(dt);
  divided.advance(dt);
  auto result = coarse.canonical(false);
  if (reference) torch::save(result, reference);
  EXPECT_TRUE(torch::allclose(coarse.budgets(false), coarse.budgets(true),
                              1e-12, 1e-12));
  EXPECT_TRUE(torch::allclose(divided.budgets(false), divided.budgets(true),
                              1e-12, 1e-12));
  EXPECT_GT((result - before).abs().max().item<double>(), 1e-5);
  EXPECT_TRUE(torch::allclose(result, divided.canonical(false), 1e-9, 1e-10));
  auto fluid = before.select(1, 5) > 0;
  EXPECT_TRUE(torch::allclose(result.select(1, 5).masked_select(fluid),
                              0.17 * result.select(1, 0).masked_select(fluid),
                              1e-10, 1e-10));
}
}  // namespace
