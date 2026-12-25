// Compare one block, a local team, and a team spanning two CPU Gloo ranks.
// Run the executable directly and with torchrun --no-python --nproc-per-node=2.
#include <snap/snap.h>
#include <unistd.h>
#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <future>
#include <iostream>
#include <limits>
#include <snap/hydro/gravity_work.hpp>
#include <snap/mesh/mesh.hpp>
#include <string>
#include <vector>

namespace {
using namespace snap;

constexpr double gravity = -9.8;
enum class Grid { plane, column, box, cube, polar, sphere };

struct Case {
  Grid grid;
  std::string solver, recon;
  int vic = 0;  // nonzero also enables diffusion, settling and dyes
  std::string precision = "float32";
  bool perturbation = true;
};

std::ostream &operator<<(std::ostream &out, Case const &c) {
  auto grid = c.grid == Grid::sphere   ? "sphere"
              : c.grid == Grid::polar  ? "polar"
              : c.grid == Grid::cube   ? "cube"
              : c.grid == Grid::box    ? "box"
              : c.grid == Grid::column ? "column"
                                       : "plane";
  return out << grid << " " << c.solver << " " << c.recon << " VIC=" << c.vic
             << " " << c.precision
             << (c.perturbation ? " perturbation" : " total");
}

Mesh build(Case const &c, int blocks, int processes, bool filter, double cfl,
           bool periodic_column = false) {
  auto cfg = YAML::Load(R"(
reference-state: {Tref: 0., Pref: 1.e5}
species:
  - {name: dry, composition: {O: 0.42, N: 1.56, Ar: 0.01}, cv_R: 2.5}
  - {name: H2O, composition: {H: 2, O: 1}, cv_R: 3.08424, u0_R: 0.}
  - {name: H2O(l), composition: {H: 2, O: 1}, cv_R: 9.070249, u0_R: -6778.6962}
reactions:
  - {equation: H2O <=> H2O(l), type: nucleation, rate-constant: {formula: h2o_bryan}}
geometry:
  type: cartesian
  cells: {nx1: 8, nx2: 16, nx3: 1, nghost: 3}
  bounds: {x1min: 0., x1max: 800., x2min: 0., x2max: 1600., x3min: 0., x3max: 1600.}
distribute: {layout: slab, nb2: 1, nb3: 1, verbose: false}
dynamics:
  reference-column: {pressure: 1.e5, temperature: [300.], mass-fractions: {H2O: [0.01]}}
  equation-of-state: {type: ideal-moist, limiter: true, density-floor: 1.e-10, pressure-floor: 1.e-10}
  reconstruct:
    vertical: {type: weno5, scale: false, shock: false}
    horizontal: {type: weno5, scale: false, shock: false}
  riemann-solver: {type: hllc}
boundary-condition:
  external: {x1-inner: reflecting, x1-outer: reflecting, x2-inner: reflecting,
             x2-outer: reflecting, x3-inner: periodic, x3-outer: periodic}
integration: {type: rk3, cfl: 1.2, implicit-scheme: 0, execution: eager, redo: true,
              nlim: -1, tlim: 1.e6, ncycle_out: 0}
forcing: {const-gravity: {grav1: -9.8}}
)");
  cfg["dynamics"]["riemann-solver"]["type"] = c.solver;
  cfg["dynamics"]["acoustic-filter"] = filter;
  cfg["dynamics"]["precision"] = c.precision;
  cfg["dynamics"]["perturbation"] = c.perturbation;
  if (!c.perturbation) cfg["dynamics"].remove("reference-column");
  if (periodic_column)
    for (auto key : {"x1-inner", "x1-outer"})
      cfg["boundary-condition"]["external"][key] = "periodic";
  cfg["integration"]["cfl"] = cfl;
  if (c.vic) {
    cfg["scalar"] = YAML::Load("{nvar: 5}");
    cfg["integration"]["implicit-scheme"] = c.vic;
    cfg["forcing"]["diffusion"] = YAML::Load("{nu_iso: 2., kappa_iso: 1.}");
    cfg["sedimentation"] =
        YAML::Load("{radius: {}, density: {}, const-vsed: {H2O(l): -2.}}");
  }
  for (auto dir : {"vertical", "horizontal"})
    cfg["dynamics"]["reconstruct"][dir]["type"] = c.recon;

  if (c.grid == Grid::sphere) {
    cfg["geometry"] = YAML::Load(R"(
type: gnomonic-equiangle
cells: {nx1: 8, nx2: 8, nx3: 8, nghost: 3}
bounds: {x1min: 4096., x1max: 4896., x2min_pi: -0.25, x2max_pi: 0.25,
         x3min_pi: -0.25, x3max_pi: 0.25}
)");
    cfg["distribute"]["layout"] = "cubed-sphere";
    if (blocks == 24) {
      cfg["geometry"]["cells"]["nx2"] = 16;
      cfg["geometry"]["cells"]["nx3"] = 16;
      cfg["distribute"]["nb2"] = 2;
      cfg["distribute"]["nb3"] = 2;
    }
    for (auto key : {"x2-inner", "x2-outer", "x3-inner", "x3-outer"})
      cfg["boundary-condition"]["external"][key] = "custom";
  } else {
    if (blocks > 1) cfg["distribute"]["nb2"] = 2;
    if (c.grid == Grid::column || c.grid == Grid::cube) {
      cfg["geometry"]["cells"]["nx1"] = 16;
      cfg["geometry"]["bounds"]["x1max"] = 1600.;
      cfg["distribute"]["layout"] = "cubed";
      if (blocks > 1) cfg["distribute"]["nb1"] = 2;
    }
    if (c.grid == Grid::polar) {
      cfg["geometry"]["type"] = "spherical-polar";
      cfg["geometry"]["bounds"] = YAML::Load(R"(
{x1min: 4096., x1max: 4896., x2min: 1.2, x2max: 1.6, x3min: 0., x3max: 0.4}
)");
      for (auto key : {"x3-inner", "x3-outer"})
        cfg["boundary-condition"]["external"][key] = "reflecting";
    }
    if (c.grid == Grid::box || c.grid == Grid::cube || c.grid == Grid::polar) {
      cfg["geometry"]["cells"]["nx3"] = 16;
      if (blocks > 1) cfg["distribute"]["nb3"] = 2;
    }
  }
  // Also exercise assigning the local block count after reading the deck.
  bool late_count = c.grid == Grid::sphere && processes == 2 && c.vic;
  if (!late_count) cfg["distribute"]["blocks_per_process"] = blocks / processes;

  char path[] = "/tmp/snapy-acoustic-XXXXXX";
  int fd = mkstemp(path);
  TORCH_CHECK(fd >= 0, "could not create temporary deck");
  close(fd);
  std::ofstream(path) << cfg;
  auto op = MeshOptionsImpl::from_yaml(path);
  std::remove(path);
  if (late_count) op->blocks_per_process(blocks / processes);
  // Each process independently computes the in-process reference.
  auto lo = op->block()->layout();
  if (processes == 1) lo->process_rank(0).process_world_size(1);
  lo->device("cpu").backend("gloo");
  auto mesh = Mesh(op);
  auto layout = mesh->blocks.front()->get_layout();
  TORCH_CHECK(layout->has_process_group() == (processes > 1));
  TORCH_CHECK(int(mesh->blocks.size()) * processes == blocks);
  TORCH_CHECK(layout->has_distributed_panels() ==
              (c.grid == Grid::sphere && blocks == 6 && processes > 1));
  auto hydro = mesh->blocks.front()->phydro;
  TORCH_CHECK(hydro->fp32() == (c.precision == "float32"));
  TORCH_CHECK(hydro->options->perturbation() == c.perturbation);
  // Keep Gloo's session alive between configurations on the same rendezvous.
  static std::shared_ptr<ProcessGroupContext> session;
  if (processes > 1) session = layout->comm;
  return mesh;
}

// The row indices include IVX..IVZ. These ratios must never be rotated
// when the scalar and hydro fields share a cubed-sphere exchange.
torch::Tensor uniform_dyes() {
  return torch::arange(1, 5, torch::kFloat64).view({4, 1, 1, 1}) / 16.;
}

MeshVariables initial(Mesh mesh, bool vertical_wave = false) {
  MeshVariables state(mesh->blocks.size());
  for (size_t i = 0; i < state.size(); ++i) {
    auto block = mesh->blocks[i];
    auto co = block->pcoord->options;
    auto w = torch::zeros({ICY + 2, co->nc3(), co->nc2(), co->nc1()},
                          torch::kFloat64);
    auto z = block->pcoord->x1v.view({1, 1, -1}) - co->global_x1min();
    // Use global integer cell indices so every partition starts identically.
    auto line = [](int start, int size) {
      return torch::arange(size, torch::kFloat64) + start;
    };
    auto x = line(co->ix2() - co->nghost(), co->nc2()).view({1, -1, 1});
    auto y = line(co->ix3() - (co->nc3() > 1 ? co->nghost() : 0), co->nc3())
                 .view({-1, 1, 1});
    auto layout = block->get_layout();
    auto panel = layout->options->is_cubed_sphere()
                     ? layout->panel_of(block->options->layout()->rank())
                     : 0;
    auto phase = 1.21 * x - .73 * y + .59 * panel + .007 * z;
    if (vertical_wave) phase = (.007 * z).expand_as(phase);
    auto p = 1.e5 * torch::exp(gravity * z / (289. * 300.));
    w[IDN].copy_(p / (289. * 300.));
    w[IPR].copy_(p + 100. * phase.sin());
    w[IVX].copy_(.4 * phase.cos());
    if (!vertical_wave) {
      w[IVY].copy_(.5 * (.8 * phase).sin());
      w[IVZ].copy_(.3 * (.5 * phase).cos());
    }
    w[ICY].copy_(.01 + .0002 * phase.cos());
    if (block->pscalar->nvar()) {
      w[ICY + 1].copy_(.001 + .0001 * phase.sin());
      auto dye = (.02 + .01 * phase.sin()).unsqueeze(0);
      state[i]["scalar_r"] = torch::cat(
          {dye, uniform_dyes().expand({4, co->nc3(), co->nc2(), co->nc1()})});
    }
    state[i]["hydro_w"] = w;
  }
  mesh->initialize(state);
  if (mesh->blocks.front()->pscalar->nvar()) {
    auto ratios = uniform_dyes();
    for (auto const &v : state) {
      auto r = v.at("scalar_r").narrow(0, 1, 4);
      TORCH_CHECK(torch::allclose(r, ratios.to(r), 1.e-6, 1.e-7),
                  "primitive exchange changed uniform tracer ratios");
    }
  }
  return state;
}

// Assemble only the owned cells in global order, then sum disjoint regions.
torch::Tensor gather(Mesh mesh, MeshVariables const &state, bool volumes) {
  auto layout = mesh->blocks.front()->get_layout();
  int panels = layout->options->is_cubed_sphere() ? 6 : 1;
  auto shape = mesh->blocks.front()->pcoord->options;
  int tracers = mesh->blocks.front()->pscalar->nvar();
  auto result = torch::zeros(
      {volumes ? 1 : ICY + 2 + tracers, panels, shape->global_nx3(),
       shape->global_nx2(), shape->global_nx1()},
      torch::kFloat64);
  for (size_t i = 0; i < state.size(); ++i) {
    auto block = mesh->blocks[i];
    auto co = block->pcoord->options;
    auto plane =
        panels == 1 ? 0 : layout->panel_of(block->options->layout()->rank());
    auto dst = result.select(1, plane)
                   .narrow(1, co->ix3(), co->nx3())
                   .narrow(2, co->ix2(), co->nx2())
                   .narrow(3, co->ix1(), co->nx1());
    auto u = state[i].at("hydro_u");
    TORCH_CHECK(u.scalar_type() ==
                    block->policy.storage(Quantity::kHydroState) &&
                u.size(0) == ICY + 2);
    if (volumes)
      u = block->pcoord->cell_volume().unsqueeze(0);
    else if (tracers)
      u = torch::cat({u, state[i].at("scalar_s")}, 0);
    dst.copy_(u.index(block->part({0, 0, 0}, PartOptions().exterior(false))));
  }
  if (layout->has_process_group()) {
    std::vector<torch::Tensor> payload{result};
    layout->comm->allreduce(payload, c10d::ReduceOp::SUM);
    result = payload[0];
  }
  TORCH_CHECK(result.isfinite().all().item<bool>());
  return result;
}

struct Step {
  torch::Tensor first, final, volume;
};

// Compare increments before adding them to the much larger conserved state.
torch::Tensor panel_pulse(Mesh mesh, MeshVariables const &state, bool corners) {
  MeshVariables impulse(state.size());
  std::vector<std::future<void>> tasks;
  for (size_t i = 0; i < state.size(); ++i) {
    tasks.push_back(std::async(std::launch::async, [&, i] {
      auto block = mesh->blocks[i];
      auto pc = block->pcoord;
      auto panel =
          block->get_layout()->panel_of(block->options->layout()->rank());
      auto du = torch::zeros_like(state[i].at("hydro_u"));
      if (corners) {
        // Distinct pulses on all three faces at each vertex. Exercise both
        // radial walls and the second row inward from each horizontal edge.
        for (int k : {pc->kl(), pc->ku()})
          for (int j : {pc->jl(), pc->ju()}) {
            int m = 1 + 4 * panel + 2 * (k == pc->ku()) + (j == pc->ju());
            int dj = j == pc->jl() ? 1 : -1, dk = k == pc->kl() ? 1 : -1;
            du[IPR][k][j][pc->il()] = 3. * m;
            du[IPR][k][j + dj][pc->il()] = -m;
            du[IPR][k][j][pc->iu()] = 25. - 2. * m;
            du[IPR][k + dk][j][pc->iu()] = m;
          }
      } else if (panel == 1) {
        du[IPR][pc->kl()][pc->jl() + 2][pc->il() + 4] = 100.;
      }
      torch::Tensor ds;
      if (block->pscalar->nvar()) {
        ds = torch::zeros_like(state[i].at("scalar_s"));
        impulse[i]["scalar_s"] = ds;
      }
      block->phydro->filter_acoustic_increment(state[i].at("hydro_w"), du,
                                               state[i], ds);
      impulse[i]["hydro_u"] = du;
    }));
  }
  for (auto &task : tasks) task.get();
  return gather(mesh, impulse, false);
}

// A split vs local comparison alone cannot detect missing exchange on both.
// The pulse on panel 1's bottom edge must reach panel 5's right edge with
// reversed along-edge index (j=2 -> k=5), across processes on two ranks.
void check_panel_exchange(Mesh mesh, MeshVariables const &state,
                          torch::Tensor const &pulse) {
  auto edge = pulse[IPR][5].select(1, 7).abs().amax(1);
  TORCH_CHECK(edge[5].item<double>() > 0. && edge.argmax().item<int64_t>() == 5,
              "expected a reversed pulse on panel 5, found ", edge);
  if (pulse.size(0) > ICY + 2) {
    auto tracer = pulse[ICY + 2];
    TORCH_CHECK(tracer[5][5][7][4].item<double>() > 0.);
    auto integral = tracer * gather(mesh, state, true)[0];
    double tol = state.front().at("hydro_u").scalar_type() == torch::kFloat32
                     ? 2.e-5
                     : 2.e-13;
    TORCH_CHECK(integral.sum().abs().item<double>() <
                tol * integral.abs().sum().item<double>());
  }
}

Step advance(Mesh mesh) {
  auto state = initial(mesh);
  mesh->set_cycle(1);
  auto dt = mesh->max_time_step(state);
  TORCH_CHECK(dt > 0. && std::isfinite(dt));
  TORCH_CHECK(mesh->blocks.front()->pintg->stages.size() == 3);
  mesh->forward(state, dt, 0);
  if (mesh->blocks.front()->pscalar->nvar() &&
      mesh->blocks.front()->get_layout()->options->is_cubed_sphere()) {
    // Refill the horizontal ghosts with a separate scalar-only exchange.
    // Exclude the radial wall ghosts, where boundary conditions also act.
    MeshVariables separate(state.size());
    for (size_t i = 0; i < state.size(); ++i)
      separate[i]["scalar_s"] = state[i].at("scalar_s").clone();
    mesh->exchange_ghost_zones(separate, kScalar);
    auto co = mesh->blocks.front()->pcoord->options;
    for (size_t i = 0; i < state.size(); ++i) {
      auto physical = [&](Variables const &v) {
        return v.at("scalar_s").narrow(3, co->nghost(), co->nx1());
      };
      TORCH_CHECK(torch::equal(physical(state[i]), physical(separate[i])),
                  "conserved tracer ghosts differ from scalar exchange");
    }
  }
  auto first = gather(mesh, state, false);
  for (int s = 1; s < 3; ++s) mesh->forward(state, dt, s);
  TORCH_CHECK(mesh->check_redo(state) == 0, "unexpected RK3 retry");
  return {first, gather(mesh, state, false), gather(mesh, state, true)[0]};
}

// Exercise the full RK stage, including the filter call site. Hold the
// physical step fixed while changing the configured CFL and VIC.
torch::Tensor first_stage(Case const &c, bool filter, double cfl,
                          bool vertical_wave = false) {
  auto mesh = build(c, 1, 1, filter, cfl);
  auto state = initial(mesh, vertical_wave);
  mesh->set_cycle(1);
  mesh->forward(state, .15, 0);
  return gather(mesh, state, false);
}

void bypass_3d() {
  Case box{Grid::box, "hllc", "wenoz"};
  // A strict subthreshold step catches deletion of the early return.
  // Check activation just above .7, including a shift to .75.
  for (double cfl : {.65, .7, .71, .8, 1.2}) {
    auto off = first_stage(box, false, cfl);
    auto on = first_stage(box, true, cfl);
    TORCH_CHECK(torch::equal(off, on) == (cfl <= .7), box,
                " 3D bypass mismatch at CFL ", cfl);
  }
}

void horizontal_vic() {
  for (auto grid : {Grid::plane, Grid::box}) {
    for (int scheme : {0, 1, 9}) {
      Case c{grid, "hllc", "wenoz", scheme};
      auto off = first_stage(c, false, 1.2, true);
      auto on = first_stage(c, true, 1.2, true);
      auto error = (off - on).abs().flatten(1).amax(1);
      auto scale = off.abs().flatten(1).amax(1);
      if (!scheme) {
        TORCH_CHECK(error[IPR].item<double>() > .01 * scale[IPR].item<double>(),
                    c, " vertical wave did not excite the explicit filter");
        continue;
      }
      // The column solve can leave round-off variation across columns.
      double tolerance = 4 * std::numeric_limits<float>::epsilon();
      TORCH_CHECK((error <= tolerance * scale).all().item<bool>(), c,
                  " unexpected response to a purely vertical wave,",
                  " row errors ", error, " scales ", scale);
      // A disabled filter also preserves a vertical wave. Require a
      // response to horizontal structure with the very same solve.
      TORCH_CHECK(!torch::equal(first_stage(c, false, 1.2)[IPR],
                                first_stage(c, true, 1.2)[IPR]),
                  c, " no response to horizontal variation");
    }
  }
}

// The cap acts above CFL 1.2 in total-state runs as well. The filter and
// VIC run after the horizontal face solves, so at a fixed state and step
// the x2 and x3 fluxes of a full stage isolate the cap.
void stress_cap() {
  for (auto solver : {"hllc", "lmars"}) {
    Case c{Grid::box, solver, "weno5", 9, "float64", false};
    auto fluxes = [&](bool filter, double cfl) {
      auto mesh = build(c, 1, 1, filter, cfl);
      auto state = initial(mesh);
      mesh->set_cycle(1);
      mesh->forward(state, .15, 0);
      auto block = mesh->blocks.front();
      auto owned = [&](torch::Tensor flux, int dim) {
        auto pc = block->pcoord;
        return flux.slice(1, pc->kl(), pc->ku() + 1 + (dim == 3))
            .slice(2, pc->jl(), pc->ju() + 1 + (dim == 2))
            .slice(3, pc->il(), pc->iu() + 1)
            .clone();
      };
      return std::vector<torch::Tensor>{owned(block->phydro->flux2(), 2),
                                        owned(block->phydro->flux3(), 3)};
    };
    auto off = fluxes(false, 1.2), below = fluxes(true, 1.2);
    auto mid = fluxes(true, 1.35), high = fluxes(true, 1.5);
    for (int d : {0, 1}) {
      // the normal momentum flux the cap removes
      auto removed = [&](std::vector<torch::Tensor> const &on) {
        return off[d][IVY + d] - on[d][IVY + d];
      };
      auto size = [](torch::Tensor x) { return x.abs().max().item<double>(); };
      std::cout << c << " x" << d + 2 << " flux change in Pa at CFL 1.2, 1.35, "
                << "1.5: " << size(removed(below)) << " " << size(removed(mid))
                << " " << size(removed(high)) << std::endl;
      TORCH_CHECK(torch::equal(off[d], below[d]), c,
                  " the cap changed a flux at CFL 1.2");
      TORCH_CHECK(size(removed(high)) > .1, c,
                  " the cap did not act at CFL 1.5");
      // At low Mach number the cap removes 1 - 1.2 / CFL of the stress.
      TORCH_CHECK(torch::allclose(removed(mid) / (1. - 1.2 / 1.35),
                                  removed(high) / (1. - 1.2 / 1.5), 0., 1.e-8),
                  c, " the removed stress does not follow 1 - 1.2 / CFL");
    }
  }
}

// The difference at stage zero isolates the conservative exchange. Volume
// weighting matters on the sphere. Use the same discrete potential as gravity.
void budgets(Case const &c, Mesh mesh, torch::Tensor delta,
             torch::Tensor const &vol) {
  auto b = mesh->blocks.front();
  auto co = b->pcoord->options;
  TORCH_CHECK((vol > 0.).all().item<bool>(), c, " nonpositive volume");
  int is = b->pcoord->il(), ie = b->pcoord->iu() + 1;
  auto water = delta[ICY] + delta[ICY + 1];
  auto rho = delta[IDN] + water;
  auto x1v = b->pcoord->x1v, x1f = b->pcoord->x1f;
  auto z = x1v.slice(0, is, ie) - co->global_x1min();
  auto pe =
      -gravity * rho * z -
      corrected_pe_work(rho, x1f, x1v, is, ie, gravity, x1_measure(co->type()));
  auto check = [&](torch::Tensor q, char const *name, double factor) {
    auto integral = vol * q;
    double scale = integral.abs().sum().item<double>();
    double err = std::abs(integral.sum().item<double>());
    double limit = factor * std::numeric_limits<float>::epsilon();
    // In FP64 the total-state run subtracts two large energies to
    // isolate a small transfer. Both limits resolve FP32 round-off.
    if (!b->phydro->fp32())
      limit = b->phydro->options->perturbation() ? 2.e-12 : 2.e-10;
    TORCH_CHECK(scale > 0. && err < limit * scale, c, " ", name,
                " relative exchange residual ", err / scale, " limit ", limit);
    return err / scale;
  };
  // Differencing two rounded stage states costs more relative precision
  // for the small water transfer and the horizontally filtered VIC update.
  // The explicit energy budget must resolve both gravitational work terms.
  check(delta[IDN], "dry mass", 8.);
  // This small coupled-plane transfer measured 23.5 to 47.3 FP32 eps
  // across CPU builds, including Ubuntu CI. Keep the extra margin local.
  bool coupled_plane = c.grid == Grid::plane && c.vic == 9 && b->phydro->fp32();
  double water_error = check(water, "water", coupled_plane ? 128. : 32.);
  if (coupled_plane)
    std::cout << c << " water relative exchange residual " << water_error
              << std::endl;
  check(delta[IPR] + pe, "gas plus potential energy",
        b->phydro->picorr ? 4. : 1.);
  if (co->type() == "spherical-polar") {
    // The local momentum bases vary with angle. Integrate the correction
    // in a common Cartesian frame, independently of the filter transforms.
    auto theta =
        b->pcoord->x2v.narrow(0, co->nghost(), co->nx2()).view({1, -1, 1});
    auto phi =
        b->pcoord->x3v.narrow(0, co->nghost(), co->nx3()).view({-1, 1, 1});
    auto radial = delta[IVX] * theta.sin() + delta[IVY] * theta.cos();
    check(radial * phi.cos() - delta[IVZ] * phi.sin(), "x momentum", 16.);
    check(radial * phi.sin() + delta[IVZ] * phi.cos(), "y momentum", 16.);
    check(delta[IVX] * theta.cos() - delta[IVY] * theta.sin(), "z momentum",
          16.);
  }
}

void compare_rows(Case const &c, torch::Tensor const &local,
                  torch::Tensor const &split, char const *what) {
  double tolerance = c.precision == "float32" ? 3.e-5 : 3.e-12;
  // Sphere runs keep the same tiling and stencil order. On macOS the
  // results can still differ by a last bit in both FP32 and FP64.
  // Gather widens both inputs to double, so use the original precision.
  if (c.grid == Grid::sphere)
    tolerance = c.precision == "float32"
                    ? 4 * std::numeric_limits<float>::epsilon()
                    : 4 * std::numeric_limits<double>::epsilon();
  auto scale = local.flatten(1).abs().amax(1);
  auto err = (local - split).flatten(1).abs().amax(1);
  TORCH_CHECK((err <= tolerance * scale).all().item<bool>(), c, " ", what,
              " row errors ", err, " scales ", scale);
}

void compare(Case const &c, Step const &a, Step const &b) {
  TORCH_CHECK(torch::equal(a.volume, b.volume), c,
              " partition changed volumes");
  compare_rows(c, a.first, b.first, "first stage");
  compare_rows(c, a.final, b.final, "final stage");
}

void test(Case const &c, std::string const &name, bool filter = true,
          double filter_cfl = 1.2) {
  bool sphere = c.grid == Grid::sphere;
  int nblocks = sphere                  ? 6
                : c.grid == Grid::plane ? 2
                : c.grid == Grid::cube  ? 8
                                        : 4;
  if (name == "seam") {
    if (!sphere) return;
    auto check_seam = [](Mesh mesh) {
      auto state = initial(mesh);
      // The first native stage populates the EOS projection coefficients.
      mesh->set_cycle(1);
      mesh->forward(state, .15, 0);
      auto edge = panel_pulse(mesh, state, false);
      check_panel_exchange(mesh, state, edge);
      return torch::stack({edge, panel_pulse(mesh, state, true)});
    };
    auto local = check_seam(build(c, 6, 1, true, 1.2));
    if (get_world_size() == 2) {
      auto split = check_seam(build(c, 6, 2, true, 1.2));
      compare_rows(c, local[0], split[0], "edge increments");
      compare_rows(c, local[1], split[1], "corner increments");
    }
  } else {
    if (name == "partition" && sphere && get_world_size() == 1) return;
    double cfl = filter ? filter_cfl : .45;
    auto local = build(c, sphere ? 6 : 1, 1, filter, cfl);
    auto reference = advance(local);
    if (name == "conservation") {
      auto baseline = advance(build(c, sphere ? 6 : 1, 1, false, cfl));
      budgets(c, local, reference.first - baseline.first, reference.volume);
    } else {
      auto split = advance(build(c, nblocks, get_world_size(), filter, cfl));
      compare(c, reference, split);
    }
  }
  if (!get_rank())
    std::cout << "PASS " << name << " " << c << " blocks=" << nblocks
              << " ranks=" << get_world_size() << " filter=" << filter
              << std::endl;
}
}  // namespace

int main(int argc, char **argv) {
  torch::set_num_threads(1);
  torch::set_num_interop_threads(1);
  TORCH_CHECK(get_world_size() == 1 || get_world_size() == 2);
  TORCH_CHECK(argc == 1 || (argc == 3 && std::string(argv[1]) == "--case"),
              "expected --case NAME");
  std::string name = argc == 1 ? "partition" : argv[2];
  if (name == "bypass_3d") {
    bypass_3d();
    return 0;
  }
  if (name == "horizontal_vic") {
    horizontal_vic();
    return 0;
  }
  if (name == "stress_cap") {
    stress_cap();
    return 0;
  }
  TORCH_CHECK(name == "partition" || name == "conservation" || name == "seam",
              "unknown mesh test ", name);
  for (auto grid : {Grid::plane, Grid::column, Grid::box, Grid::sphere})
    for (auto solver : {"hllc", "lmars"})
      for (auto recon : {"weno5", "wenoz"}) test({grid, solver, recon}, name);
  // Full vertical columns on each block. Exercise donor ratios across a
  // slab cut, a Cartesian corner, and a reversed panel seam.
  for (auto grid : {Grid::plane, Grid::box, Grid::sphere})
    test({grid, "hllc", "wenoz", 9}, name);
  // Exercise both filter stencils with FP64 data, including total states
  // and the distributed sphere's paired rounds with passive tracers.
  test({Grid::plane, "hllc", "wenoz", 0, "float64", false}, name);
  test({Grid::box, "hllc", "weno5", 0, "float64"}, name);
  test({Grid::polar, "hllc", "weno5", 0, "float64", false}, name);
  test({Grid::sphere, "hllc", "weno5", 0, "float64", false}, name);
  test({Grid::sphere, "lmars", "wenoz", 9, "float64"}, name);
  // Above the stress cap, both the face pressure work and the horizontal
  // mass transfer contribute to the filtered-minus-unfiltered budget.
  if (name == "conservation" || name == "partition") {
    for (auto solver : {"hllc", "lmars"})
      test({Grid::sphere, solver, "wenoz", 9, "float64"}, name, true, 1.5);
  }
  if (name == "partition") {
    // Split x1 as well as x2 and x3. The filter needs all six faces
    // and the edges shared by pairs of faces in the same round.
    Case cube{Grid::cube, "hllc", "weno5", 0, "float64", false};
    test(cube, name);
    if (get_world_size() == 2) {
      // Test only the filter's halo at a periodic x1 cut. A full RK step
      // with gravity would have a discontinuous potential at the wrap.
      auto pulse = [&](int processes) {
        auto mesh = build(cube, 8, processes, true, 1.2, true);
        TORCH_CHECK(mesh->blocks.front()->get_layout()->options->periodic_z());
        return panel_pulse(mesh, initial(mesh), true);
      };
      auto reference = pulse(1);
      TORCH_CHECK(torch::equal(reference, pulse(2)),
                  "periodic split column changed the filter increment");
      // Hold the 2x2 panel subdivision fixed while moving half its blocks
      // to a second process. Compare all fields after stage one and RK3.
      Case sphere{Grid::sphere, "hllc", "wenoz"};
      auto local = advance(build(sphere, 24, 1, true, 1.2));
      auto split = advance(build(sphere, 24, 2, true, 1.2));
      compare(sphere, local, split);
      if (!get_rank()) std::cout << "PASS partition sphere blocks=24 ranks=2\n";
    }
  }
  // Exercise the same distributed scheduling independently of filtering.
  if (name == "partition" && get_world_size() == 2) {
    test({Grid::polar, "hllc", "weno5", 0, "float64", false}, name, false);
    for (auto grid : {Grid::plane, Grid::column, Grid::box, Grid::sphere}) {
      test({grid, "hllc", "weno5"}, name, false);
      test({grid, "hllc", "weno5", 0, "float64"}, name, false);
      test({grid, "hllc", "weno5", 0, "float64", false}, name, false);
    }
  }
}
