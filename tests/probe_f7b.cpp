// F7b sweep probe (experiment only, never for upstream). One gtest, driven by
// environment variables:
//   PCASE  sphere_slope | sphere_plane | slab_planar | slab_oblique |
//          cart_floor_bump | cart_floor_rest | cart_floor_aniso
//   PCFL   integrator cfl; dt = max_time_step at that cfl. Unset: the case's
//          own test configuration (test mode).
//   PDUMP  file for the final conserved state (owned cells, all blocks, f64)
//   PSAMPLES number of max|m| samples (default 20)
#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <snap/eb/geometry.hpp>
#include <snap/mesh/mesh.hpp>
#include <snap/mesh/meshblock.hpp>
#include <string>
#include <vector>

#if __has_include(<snap/eb/sphere_reconstruction.hpp>)
#define PROBE_SPHERE 1
#include <snap/coord/cubed_sphere_utils.hpp>
#endif

namespace {
using namespace snap;
using Clock = std::chrono::steady_clock;

std::string env(const char* k, std::string d = "") {
  auto v = std::getenv(k);
  return v ? std::string(v) : d;
}

// Generic runner over a Mesh or a single MeshBlock.
struct Runner {
  std::function<void(double)> step;       // one full step (all stages)
  std::function<double()> max_momentum;   // over owned fluid cells
  std::function<double()> max_dt;         // code's own limit
  std::function<std::vector<torch::Tensor>()> state;  // owned hydro_u
  std::function<double()> drift = [] { return 0.; };  // case-specific extra
};

void dump(std::vector<torch::Tensor> const& s) {
  auto path = env("PDUMP");
  if (path.empty()) return;
  std::ofstream f(path, std::ios::binary);
  for (auto t : s) {
    auto c = t.to(torch::kFloat64).contiguous();
    f.write(reinterpret_cast<const char*>(c.data_ptr<double>()),
            c.numel() * sizeof(double));
  }
}

double mesh_max_momentum(Mesh& m, MeshVariables& v) {
  double mx = 0.;
  for (size_t i = 0; i < v.size(); ++i) {
    auto b = m->blocks[i];
    auto active = b->part({0, 0, 0}, PartOptions().exterior(false));
    auto fluid = b->eb_geometry()->volume_fraction.gt(0.).unsqueeze(0);
    auto mom = (v[i].at("hydro_u").narrow(0, IVX, 3).abs() * fluid).index(active);
    mx = std::max(mx, mom.nan_to_num(INFINITY, INFINITY, INFINITY).max().item<double>());
  }
  return mx;
}

std::vector<torch::Tensor> mesh_state(Mesh& m, MeshVariables& v) {
  std::vector<torch::Tensor> out;
  for (size_t i = 0; i < v.size(); ++i) {
    auto active = m->blocks[i]->part({0, 0, 0}, PartOptions().exterior(false));
    out.push_back(v[i].at("hydro_u").index(active).clone());
  }
  return out;
}

#ifdef PROBE_SPHERE
// test_eb_sphere_slope's SlopedFloor deck, cfl from PCFL (test: 0.24).
Mesh sphere_mesh(int nx1, int nx2, double x1max, double cfl) {
  auto o = MeshOptionsImpl::from_yaml("test_eb_sphere_transport.yaml");
  o->block()->intg()->cfl(cfl);
  if (nx1 > 0) {
    o->block()->coord()->global_nx1(nx1).nx1(nx1).x1max(x1max).global_x1max(x1max);
    o->block()->coord()->global_nx2(nx2).nx2(nx2).global_nx3(nx2).nx3(nx2);
  }
  return Mesh(o);
}

void sphere_init(Mesh& m, MeshVariables& vars,
                 std::function<double(double, Vec3 const&)> level, double eps) {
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
          a[k][j][i] = level(c->x1f[i].item<double>(), u);
      }
    block->set_embedded_boundary(
        EBGeometry::from_cubed_sphere_level_set(phi, c->x1f, c->x2f, c->x3f, p));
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
#endif

// Seeded at-rest Cartesian sloped floor (the #374 oblique-wall box) or the
// #374 test's own bump flow.
Mesh cart_mesh(double cfl, double x2max) {
  auto b = MeshBlockOptionsImpl::from_yaml("test_eb_transport.yaml");
  b->intg()->type("rk3");
  if (cfl > 0) b->intg()->cfl(cfl);
  if (x2max != 1.) b->coord()->x2max(x2max).global_x2max(x2max);
  auto opts = MeshOptionsImpl::create();
  opts->block(b);
  opts->blocks_per_process(1);
  return Mesh(opts);
}

// plane_wall(30 deg, 1e-2) of test_eb_transport.cpp: the shift s giving the
// smallest interior cut vf closest to 1e-2.
std::function<torch::Tensor(torch::Tensor const&, torch::Tensor const&)>
plane_wall(Mesh& m, double degrees, double vf) {
  auto c = m->blocks[0]->pcoord;
  auto nodes = torch::meshgrid({c->x3f, c->x2f, c->x1f}, "ij");
  int ng = c->options->nghost();
  double slope = std::tan(degrees * M_PI / 180.), dx = 1. / 16.;
  auto wall = [slope](double s) {
    return [slope, s](torch::Tensor const& x, torch::Tensor const& y) {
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
  std::printf("plane_wall shift s = %.6f\n", best);
  return wall(best);
}

void print_vf(EBGeometry const& g) {
  auto vf = g.volume_fraction;
  auto cut = vf.masked_select(vf.gt(0.) & vf.lt(1.));
  if (cut.numel() == 0) {
    std::printf("cut cells 0\n");
    return;
  }
  std::printf("cut cells %ld (incl. ghosts), min vf %.4e, n(vf<0.5) %ld, "
              "n(vf<0.75) %ld, n(vf<1) %ld\n",
              (long)cut.numel(), cut.min().item<double>(),
              (long)cut.lt(0.5).sum().item<int64_t>(),
              (long)cut.lt(0.75).sum().item<int64_t>(), (long)cut.numel());
}

TEST(ProbeF7b, run) {
  const std::string kase = env("PCASE");
  const bool test_mode = env("PCFL").empty();
  const double cfl = test_mode ? 0. : std::atof(env("PCFL").c_str());
  const int samples = std::atoi(env("PSAMPLES", "20").c_str());
  const char* merge = std::getenv("SNAPY_SRD_MERGE");
  std::printf("case %s cfl %s merge %s\n", kase.c_str(),
              test_mode ? "test" : env("PCFL").c_str(), merge ? merge : "unset");

  // Each case sets up r, dt, total steps, and the early checkpoint.
  Runner r;
  double dt = 0.;
  int total = 0, early_at = 0;
  // keep-alive storage
  std::shared_ptr<void> hold;

#ifdef PROBE_SPHERE
  if (kase == "sphere_slope" || kase == "sphere_plane") {
    struct S { Mesh m; MeshVariables v; };
    auto s = std::make_shared<S>();
    hold = s;
    double c = test_mode ? (kase == "sphere_slope" ? 0.24 : 0.12) : cfl;
    if (kase == "sphere_slope") {
      s->m = sphere_mesh(8, 8, 10.5, c);
      double h = 0.5, r0 = 0.3, tilt = 0.2;
      sphere_init(s->m, s->v, [=](double x1, Vec3 const& u) {
        return x1 - 10. - h * (r0 + tilt * u.x);
      }, 1.e-8);
    } else {
      // Tianhao's deck geometry (plane level set of test_eb_sphere_transport,
      // test_eb_sphere_limiter reviewer_deck), at rest + 1e-8 seed.
      s->m = sphere_mesh(0, 0, 0, c);
      sphere_init(s->m, s->v, [](double, Vec3 const& u) {
        return u.x - u.y + 0.12 * u.z - 0.075;
      }, 1.e-8);
    }
    for (auto& b : s->m->blocks) print_vf(*b->eb_geometry());
    r.step = [s](double dt) {
      for (size_t k = 0; k < s->m->blocks[0]->pintg->stages.size(); ++k)
        s->m->forward(s->v, dt, k);
    };
    r.max_momentum = [s] { return mesh_max_momentum(s->m, s->v); };
    r.max_dt = [s] { return s->m->max_time_step(s->v); };
    r.state = [s] { return mesh_state(s->m, s->v); };
    dt = r.max_dt();
    // Slope test: 250 + 250 steps at cfl 0.24. Same Courant time elsewhere.
    early_at = (int)std::lround(250. * 0.24 / c);
    total = 2 * early_at;
  }
#endif
  if (kase == "slab_planar" || kase == "slab_oblique") {
    // #375 test_eb_vic decks, at rest.
    struct S { std::shared_ptr<MeshBlockImpl> b; Variables v; torch::Tensor u0; std::vector<torch::indexing::TensorIndex> inside; EBGeometry g; };
    auto s = std::make_shared<S>();
    hold = s;
    auto op = MeshBlockOptionsImpl::from_yaml("test_eb_transport.yaml");
    if (kase == "slab_oblique")
      op->coord()->nx1(128).global_nx1(128).nx2(8).global_nx2(8);
    else
      op->hydro()->riemann()->type("hllc");
    op->hydro()->icorr(ImplicitOptionsImpl::create());
    op->hydro()->icorr()->scheme(9);
    if (kase == "slab_planar") op->hydro()->icorr()->shear_cfl(.5);
    if (!test_mode) op->intg()->cfl(cfl);
    MeshBlock b(op);
    s->b = b.ptr();
    auto c = b->pcoord;
    auto nodes = torch::meshgrid({c->x3f, c->x2f, c->x1f}, "ij");
    auto sc = nodes[2] + .14 * nodes[1];
    s->g = kase == "slab_oblique"
               ? EBGeometry::from_level_set((sc - .3415) * (sc - .3415 - .23),
                                            c->x1f, c->x2f, c->x3f)
               : EBGeometry::from_level_set((sc - .39) * (sc - .62), c->x1f,
                                            c->x2f, c->x3f);
    print_vf(s->g);
    b->set_embedded_boundary(s->g);
    auto w = torch::zeros({5, c->x3v.size(0), c->x2v.size(0), c->x1v.size(0)},
                          c->x1v.options());
    w[IDN].fill_(1.);
    w[IPR].fill_(1.);
    s->v = Variables{{"hydro_w", w},
                     {"scalar_r", torch::full_like(w.narrow(0, 0, 1), .2)}};
    b->initialize(s->v);
    s->u0 = s->v.at("hydro_u").clone();
    s->inside = b->part({0, 0, 0}, PartOptions().exterior(false));
    bool oblique = kase == "slab_oblique";
    r.step = [s, oblique](double dt) {
      for (size_t k = 0; k < s->b->pintg->stages.size(); ++k)
        s->b->forward(s->v, dt, k);
      if (oblique) s->b->check_redo(s->v);
    };
    r.max_momentum = [s] {
      auto fluid = s->g.volume_fraction.gt(0.).unsqueeze(0);
      auto m = s->v.at("hydro_u").narrow(0, IVX, 3).abs() * fluid;
      return m.index(s->inside).nan_to_num(INFINITY, INFINITY, INFINITY).max().item<double>();
    };
    r.max_dt = [s] { return s->b->max_time_step(s->v); };
    r.state = [s] {
      return std::vector<torch::Tensor>{s->v.at("hydro_u").index(s->inside).clone()};
    };
    // allclose(u, u0, 1e-10, 1e-10) margin: max(|u-u0| - 1e-10|u0|)
    r.drift = [s] {
      auto u = s->v.at("hydro_u").index(s->inside), u0 = s->u0.index(s->inside);
      return ((u - u0).abs() - 1.e-10 * u0.abs()).max().item<double>();
    };
    if (oblique) {
      // test: dt = 0.5 * max_time_step (deck cfl 0.3), 1000 steps.
      dt = test_mode ? .5 * r.max_dt() : r.max_dt();
      double c = test_mode ? 0.15 : cfl;
      total = (int)std::lround(1000. * 0.15 / c);
    } else {
      // test: one step at dt = 1.3 dx1. Sweep: 200 steps at the deck's
      // Courant time (cfl 0.3).
      if (test_mode) {
        dt = 1.3 * c->options->dx1();
        total = 1;
      } else {
        dt = r.max_dt();
        total = (int)std::lround(200. * 0.3 / cfl);
      }
    }
    early_at = total / 2;
  }
  if (kase.rfind("cart_floor", 0) == 0) {
    struct S { Mesh m; MeshVariables v; double m0 = 0, z0 = 0; torch::Tensor vol; std::vector<torch::indexing::TensorIndex> interior; };
    auto s = std::make_shared<S>();
    hold = s;
    bool aniso = kase == "cart_floor_aniso";
    s->m = cart_mesh(test_mode ? 0. : cfl, aniso ? 16. : 1.);
    auto b = s->m->blocks[0];
    auto c = b->pcoord;
    auto nodes = torch::meshgrid({c->x3f, c->x2f, c->x1f}, "ij");
    torch::Tensor phi;
    if (kase == "cart_floor_none") {
      // Control: the same seeded box with no cut cell (all-fluid EB).
      phi = torch::ones_like(nodes[2]);
    } else if (aniso) {
      // Floor x1 = 0.3 + 0.2 x2/16 (+ 0.0312): rises across 3.2 cells over
      // the 16 columns of 1/16 x 1 cells (dx2 = 16 dx1), like the sphere deck.
      phi = nodes[2] - 0.3312 - 0.2 * nodes[1] / 16.;
    } else {
      auto wall = plane_wall(s->m, 30., 1.e-2);
      phi = wall(nodes[2], nodes[1]);
    }
    auto g = EBGeometry::from_level_set(phi, c->x1f, c->x2f, c->x3f);
    print_vf(g);
    b->set_embedded_boundary(g);
    auto w = torch::zeros({5, c->x3v.size(0), c->x2v.size(0), c->x1v.size(0)},
                          c->x1v.options());
    auto rr = torch::zeros_like(w.narrow(0, 0, 1));
    if (kase == "cart_floor_bump") {
      auto x = c->x1v.view({1, 1, -1}), y = c->x2v.view({1, -1, 1});
      auto bump = torch::exp(-((x - 0.45).square() + (y - 0.5).square()) / 0.02);
      w[IDN].copy_(1. + 0.3 * bump);
      w[IPR].copy_(1. + 0.5 * bump);
      w[IVX].fill_(-0.4);
      w[IVY].fill_(0.3);
      w[IVZ].fill_(0.2);
      rr.copy_((0.2 + 0.1 * torch::sin(2. * M_PI * y)).expand_as(rr[0]));
    } else {
      w[IDN].fill_(1.);
      w[IPR].fill_(1.);
      auto gen = at::detail::createCPUGenerator(1234);
      auto noise = torch::rand(w[IPR].sizes(), gen, w.options());
      w[IPR] += 1.e-8 * (2. * noise - 1.);
      rr.fill_(0.2);
    }
    s->v = MeshVariables{{{"hydro_w", w}, {"scalar_r", rr}}};
    s->m->initialize(s->v);
    s->vol = c->cell_volume();
    s->interior = b->part({0, 0, 0}, PartOptions().exterior(false).ndim(3));
    auto total_of = [s](int row) {
      return (s->v[0].at("hydro_u")[row] * s->vol).index(s->interior).sum().item<double>();
    };
    s->m0 = total_of(IDN);
    s->z0 = total_of(IVZ);
    r.step = [s](double dt) {
      for (size_t k = 0; k < s->m->blocks[0]->pintg->stages.size(); ++k)
        s->m->forward(s->v, dt, k);
    };
    r.max_momentum = [s] { return mesh_max_momentum(s->m, s->v); };
    r.max_dt = [s] { return s->m->max_time_step(s->v); };
    r.state = [s] { return mesh_state(s->m, s->v); };
    bool bump = kase == "cart_floor_bump";
    r.drift = [s, total_of, bump] {
      double dm = std::abs(total_of(IDN) - s->m0) / s->m0;
      double dz = bump ? std::abs(total_of(IVZ) - s->z0) / std::abs(s->z0) : 0.;
      return std::max(dm, dz);
    };
    if (bump) {
      // #374 test: dt = 1.125e-2 (deck cfl 0.3), 200 steps, T = 2.25.
      dt = test_mode ? 1.125e-2 : r.max_dt();
      total = test_mode ? 200 : (int)std::lround(2.25 / dt);
    } else {
      // Seeded rest: 500 steps at cfl 0.24 equivalent (as the sphere deck).
      double c = test_mode ? 0.3 : cfl;
      dt = r.max_dt();
      total = (int)std::lround(500. * 0.24 / c);
    }
    early_at = total / 2;
  }
  ASSERT_TRUE(total > 0) << "unknown case " << kase;
  std::printf("dt %.6e steps %d early %d T %.4f\n", dt, total, early_at, dt * total);

  double peak = 0., early = NAN, first = NAN;
  double peak_t = 0., elapsed = 0.;
  int every = std::max(1, total / samples), done = 0;
  bool blew = false;
  while (done < total) {
    int n = std::min(every, total - done);
    if (done < early_at && done + n > early_at) n = early_at - done;
    auto t0 = Clock::now();
    for (int k = 0; k < n; ++k) r.step(dt);
    elapsed += std::chrono::duration<double>(Clock::now() - t0).count();
    done += n;
    double m = r.max_momentum();
    if (std::isnan(first)) first = m;
    if (!(m <= peak)) peak = m, peak_t = done * dt;
    if (done == early_at) early = m;
    std::printf("step %d t=%.4f max|m| %.4e\n", done, done * dt, m);
    if (!std::isfinite(m) || m > 1.e3) { blew = true; break; }
  }
  double late = r.max_momentum();
  std::printf("RESULT case=%s cfl=%s merge=%s dt=%.6e steps=%d first=%.4e "
              "peak=%.4e peak_t=%.4f early=%.4e late=%.4e drift=%.4e "
              "blew=%d sec_per_step=%.6e\n",
              kase.c_str(), test_mode ? "test" : env("PCFL").c_str(),
              merge ? merge : "0.5", dt, done, first, peak, peak_t, early, late,
              blew ? NAN : r.drift(), (int)blew, elapsed / std::max(done, 1));
  dump(r.state());
}
}  // namespace
