// V3 S4: the post-implicit apply_prescribed (R-5: S's prescribed x1
// faces on the total before any reader, after the implicit correction) must
// also run when a source's post_fluxes wrote total(1) after the x1 sweep's
// own apply: diffusion adds its IPR row on every x1 face, walls included.
// The first V3 S4 version skipped the apply without the implicit correction,
// which left such a flux on the register's wall faces, unbooked; main
// re-prescribed them unconditionally and booked the removal as
// boundary.prescribed.
#include <gtest/gtest.h>
#include <snap/snap.h>
#include <torch/torch.h>

#include <cstdio>
#include <fstream>
#include <memory>
#include <snap/forcing/source_term.hpp>
#include <snap/hydro/flux_register.hpp>
#include <snap/mesh/meshblock.hpp>
#include <tuple>

#include "cuda_test_gate.hpp"

using namespace snap;

namespace {

char const* kDeck = R"(
geometry:
  type: cartesian
  bounds: {x1min: 0., x1max: 6.4e3, x2min: 0., x2max: 12.8e3, x3min: 0., x3max: 12.8e3}
  cells: {nx1: 32, nx2: 32, nx3: 1, nghost: 3}
distribute: {layout: slab, nb2: 1, nb3: 1, verbose: false}
dynamics:
  equation-of-state: {type: ideal-gas, gammad: 1.4, weight: 29.e-3,
                      density-floor: 1.e-10, pressure-floor: 1.e-10, limiter: false}
  reconstruct:
    vertical: {type: weno5, scale: false, shock: false}
    horizontal: {type: weno5, scale: false, shock: false}
  riemann-solver: {type: lmars}
boundary-condition:
  external: {x1-inner: reflecting, x1-outer: reflecting, x2-inner: reflecting,
             x2-outer: reflecting, x3-inner: reflecting, x3-outer: reflecting}
integration: {type: rk3, cfl: 0.9, implicit-scheme: 0, nlim: -1, tlim: 1.e6,
              ncycle_out: 0}
forcing:
  const-gravity: {grav1: -9.8}
)";

// Straka's cold bubble on an adiabatic rest state, eager, no implicit step
MeshBlock bubble(Variables& vars) {
  char fname[] = "/tmp/test-prescribed-after-sources-XXXXXX";
  int fd = mkstemp(fname);
  EXPECT_NE(fd, -1);
  if (fd != -1) close(fd);
  std::ofstream(fname) << kDeck;
  auto block = MeshBlock(MeshBlockOptionsImpl::from_yaml(fname));
  std::remove(fname);
  block->to(torch::kCPU, torch::kFloat64);
  auto co = block->pcoord;
  auto w = torch::zeros({block->phydro->peos->nvar(), co->options->nc3(),
                         co->options->nc2(), co->options->nc1()},
                        torch::kFloat64);
  auto x1 = co->x1v.view({1, 1, -1}), x2 = co->x2v.view({1, -1, 1});
  double const Rd = 8.314462618 / 29.e-3, cp = 3.5 * Rd, Ts = 300.;
  auto temp = Ts - 9.8 * x1 / cp;
  w[IPR] = 1.e5 * (temp / Ts).pow(cp / Rd);
  auto L =
      (((x2 - 6.4e3) / 4.e3).square() + ((x1 - 3.e3) / 2.e3).square()).sqrt();
  temp = temp + torch::where(L <= 1, -15. * ((L * M_PI).cos() + 1.) / 2., 0.);
  w[IDN] = w[IPR] / (Rd * temp);
  vars["hydro_w"] = w;
  block->initialize(vars);
  return block;
}

// a source whose divergence-phase post puts one unit of energy flux on every
// x1 face, the wall planes included, as a diffusion module's IPR row does
struct WallPoster : SourceTerm {
  explicit WallPoster(bool walls = true) : walls_(walls) {
    decl_.name = "test.wall_poster";
    decl_.rows = kEnergy;
  }
  void add(torch::Tensor, StageState const&) override {}
  void post_fluxes(FluxRegister& reg, StageState const&) override {
    auto t = reg.total(1);
    auto one = torch::ones({1, t.size(1), t.size(2), t.size(3)}, t.options());
    if (!walls_) {  // the interior faces only: 0 on the two wall planes
      one.select(-1, il_).fill_(0.);
      one.select(-1, iu1_).fill_(0.);
    }
    reg.add(1, decl_.name, {IPR}, one);
    ++posts;
  }
  bool walls_;
  int il_ = 0, iu1_ = 0;  // the wall planes (set by the test)
  int posts = 0;
};

}  // namespace

TEST(FluxRegister, a_source_post_on_the_walls_is_prescribed_again) {
  Variables vars;
  auto block = bubble(vars);
  ASSERT_FALSE(block->phydro->picorr) << "the deck must have no implicit step";
  auto poster = std::make_shared<WallPoster>();
  block->phydro->sources.add(poster);
  double dt = 0.5 * block->max_time_step(vars);
  block->forward(vars, dt, 0);
  ASSERT_EQ(poster->posts, 1);

  auto& freg = block->phydro->flux_register();
  auto t = freg.total(1);  // [nvar, nc3, nc2, x1 faces]
  auto co = block->pcoord;
  for (int p : {co->il(), co->iu() + 1}) {
    auto plane = t[IPR].select(-1, p);
    EXPECT_EQ(plane.abs().max().item<double>(), 0.)
        << "x1 wall plane " << p << " keeps the source's energy flux";
  }
  // the interior faces keep it, and the walls' removal is booked
  EXPECT_GT(t[IPR].select(-1, co->il() + 1).min().item<double>(), 0.5);
  auto booked = freg.monitor().amounts("boundary.prescribed")[IPR];
  EXPECT_NE(booked.item<double>(), 0.);
}

// R-5: the prescribed faces are prescribed before any reader. A source's
// divergence-phase post writes the totals after the sweeps' applies, and the
// divergence reads them next: the wall planes must be prescribed again
// before it, or the wall flux reaches du while the register books its
// removal. The same post on the interior faces only must give the same du.
TEST(FluxRegister, a_source_post_on_the_walls_does_not_reach_du) {
  auto run = [](bool walls) {
    Variables vars;
    auto block = bubble(vars);
    auto poster = std::make_shared<WallPoster>(walls);
    poster->il_ = block->pcoord->il();
    poster->iu1_ = block->pcoord->iu() + 1;
    block->phydro->sources.add(poster);
    double dt = 0.5 * block->max_time_step(vars);
    auto du = block->phydro->forward(dt, vars.at("hydro_u"), vars);
    EXPECT_EQ(poster->posts, 1);
    return du;
  };
  auto with = run(true), without = run(false);
  auto diff = (with[IPR] - without[IPR]).abs();
  EXPECT_EQ(diff.max().item<double>(), 0.)
      << "the wall post reached du, max |d du_IPR| = "
      << diff.max().item<double>();
}

// a conducting column: diffusion with a prescribed wall temperature on the
// reflecting x1 walls (the Cartesian form the diffusion module accepts), a
// uniform density and a temperature linear in x1
char const* kConductingDeck = R"(
reference-state: {Tref: 300., Pref: 1.e5}
species:
  - name: dry
    composition: {O: 0.42, N: 1.56, Ar: 0.01}
    cv_R: 2.5
geometry:
  type: cartesian
  bounds: {x1min: 0., x1max: 6., x2min: 0., x2max: 1., x3min: 0., x3max: 1.}
  cells: {nx1: 6, nx2: 1, nx3: 1, nghost: 3}
distribute: {layout: slab, nb2: 1, nb3: 1, verbose: false}
dynamics:
  equation-of-state: {type: ideal-gas, limiter: false}
  reconstruct:
    vertical: {type: weno5, scale: false, shock: false}
    horizontal: {type: weno5, scale: false, shock: false}
  riemann-solver: {type: lmars}
boundary-condition:
  external: {x1-inner: reflecting, x1-outer: reflecting}
integration: {type: rk3, cfl: 0.9, implicit-scheme: 0, nlim: -1, tlim: 1.e6,
              ncycle_out: 0}
forcing:
  diffusion: {dynamic: true, nu_iso: 0., kappa_iso: 2.}
)";

MeshBlock conducting_column(Variables& vars, double t_inner, double t_outer) {
  char fname[] = "/tmp/test-conducting-column-XXXXXX";
  int fd = mkstemp(fname);
  EXPECT_NE(fd, -1);
  if (fd != -1) close(fd);
  std::ofstream(fname) << kConductingDeck;
  auto options = MeshBlockOptionsImpl::from_yaml(fname);
  std::remove(fname);
  options->hydro()->diffusion()->temperature_inner(t_inner).temperature_outer(
      t_outer);
  auto block = MeshBlock(options);
  block->to(torch::kCPU, torch::kFloat64);
  auto co = block->pcoord;
  auto w = torch::zeros({block->phydro->peos->nvar(), co->options->nc3(),
                         co->options->nc2(), co->options->nc1()},
                        torch::kFloat64);
  auto temperature = 300. + 10. * co->x1v.view({1, 1, -1});
  double gas = block->phydro->peos->species_cv_ref() *
               (block->phydro->peos->options->gammad() - 1.);
  w[IDN].fill_(1.);
  w[IPR] = gas * temperature;  // rho = 1
  vars["hydro_w"] = w;
  block->initialize(vars);
  return block;
}

// A wall whose boundary prescribes a temperature has no mass flux but
// conducts: the diffusion's energy flux on that plane reaches du in a full
// step and nothing is booked as its removal. Raising the lower wall 5 K above
// the linear profile injects K dT / (dz/2) = 20 per unit time; the walls
// without a prescribed temperature stay at zero flux and book nothing.
TEST(FluxRegister, a_prescribed_wall_temperature_conducts_in_a_full_step) {
  auto run = [](double t_inner, double t_outer) {
    Variables vars;
    auto block = conducting_column(vars, t_inner, t_outer);
    auto u0 = vars.at("hydro_u").clone();
    double dt = 0.5 * block->max_time_step(vars);
    block->forward(vars, dt, 0);  // rk3 stage 0: u1 = u0 + dt du
    auto cells = block->part({0, 0, 0}, PartOptions().exterior(false).ndim(3));
    auto volume = block->pcoord->cell_volume();
    double de = ((vars.at("hydro_u") - u0)[IPR] * volume)
                    .index(cells)
                    .sum()
                    .item<double>();
    auto booked = block->phydro->flux_register()
                      .monitor()
                      .amounts("boundary.prescribed")[IPR]
                      .item<double>();
    // round-off of a mirrored wall's zero-gradient flux is measured against
    // the column's energy, not against the conduction
    double tol = 1.e-12 * (u0[IPR] * volume).index(cells).sum().item<double>();
    return std::make_tuple(de, booked, dt, tol);
  };
  auto [de, booked, dt, tol] = run(305., 360.);
  EXPECT_NEAR(de, 20. * dt, 1.e-9 * 20. * dt)
      << "the prescribed-temperature wall did not conduct into du";
  EXPECT_NEAR(booked, 0., tol) << "the conduction was booked as a removal";
  auto [de0, booked0, dt0, tol0] = run(0., 0.);
  EXPECT_LT(tol0, 1.e-3 * 20. * dt0)
      << "the round-off bound reaches the signal";
  EXPECT_NEAR(de0, 0., tol0) << "a reflecting wall conducted";
  EXPECT_NEAR(booked0, 0., tol0);
}

// The mark the post-implicit apply reads: every add, scale and replace sets
// it, apply_prescribed clears it; the prescription itself and keep do not
// set it
TEST(FluxRegister, the_written_mark_follows_the_writers) {
  Variables vars;
  auto block = bubble(vars);
  auto& freg = block->phydro->flux_register();
  auto t = freg.total(1);
  ASSERT_TRUE(t.defined());
  auto one = torch::ones({1, t.size(1), t.size(2), t.size(3)}, t.options());
  freg.apply_prescribed(1);
  EXPECT_FALSE(freg.written_since_prescribed(1));
  freg.add(1, "test.writes", {IPR}, one);
  EXPECT_TRUE(freg.written_since_prescribed(1));
  freg.apply_prescribed(1);
  EXPECT_FALSE(freg.written_since_prescribed(1));
  freg.scale(1, "test.writes", {IPR}, one[0]);
  EXPECT_TRUE(freg.written_since_prescribed(1));
  freg.apply_prescribed(1);
  EXPECT_FALSE(freg.written_since_prescribed(1));
  auto faces =
      torch::zeros(t.sizes().slice(1), t.options().dtype(torch::kBool));
  faces.select(-1, 3).fill_(true);
  std::vector<torch::Tensor> rows = {t.clone()};  // the dense peer: the
  for (auto const& part : freg.kept_parts(1))     // total's rows, then the
    rows.push_back(freg.kept(1, part).clone());   // kept parts'
  freg.replace(1, faces, torch::cat(rows, 0), SeamRule::mean);
  EXPECT_TRUE(freg.written_since_prescribed(1));
}

// With dynamics.perturbation and precision: float32 the hydro fluxes are FP32
// and the tracer fluxes FP64, and both registers book their walls through the
// block's WallBatch storage. Each register's bookings must survive the other's
// pushes, and no booking buffer may move from stage to stage: a captured stage
// recaptures when one does. The CUDA cases are skipped without a device.
char const* kKeyedDeck = R"(
reference-state: {Tref: 0., Pref: 1.e5}
species:
  - {name: dry, composition: {O: 0.42, N: 1.56, Ar: 0.01}, cv_R: 2.5}
geometry:
  type: cartesian
  bounds: {x1min: 0., x1max: 6.4e3, x2min: 0., x2max: 1.7321e3, x3min: 0., x3max: 1.}
  cells: {nx1: 32, nx2: 4, nx3: 1, nghost: 3}
distribute: {layout: slab, nb2: 1, nb3: 1, verbose: false}
dynamics:
  perturbation: true
  precision: float32
  reference-column: {pressure: 1.e5, height: [0., 6.4e3],
                     potential-temperature: [300., 312.]}
  equation-of-state: {type: ideal-moist, density-floor: 1.e-10,
                      pressure-floor: 1.e-10, limiter: false}
  reconstruct:
    vertical: {type: weno5, scale: false, shock: false}
    horizontal: {type: weno5, scale: false, shock: false}
  riemann-solver: {type: hllc}
scalar: {nvar: 1, names: [dye]}
boundary-condition:
  external: {x1-inner: reflecting, x1-outer: reflecting, x2-inner: periodic,
             x2-outer: periodic}
integration: {type: rk3, cfl: 0.9, implicit-scheme: 0, nlim: -1, tlim: 1.e6,
              ncycle_out: 0}
forcing:
  const-gravity: {grav1: -9.8}
)";

// the reference column at rest with a uniform tracer: every wall flux of the
// deck itself is zero, so the walls book what a test posts there and no more
MeshBlock keyed_column(Variables& vars, torch::Device device = torch::kCPU,
                       std::string const& execution = "eager",
                       bool key = true) {
  char fname[] = "/tmp/test-prescribed-keyed-XXXXXX";
  int fd = mkstemp(fname);
  EXPECT_NE(fd, -1);
  if (fd != -1) close(fd);
  std::string deck = kKeyedDeck;
  std::string const at = "ncycle_out: 0";
  deck.replace(deck.find(at), at.size(), at + ", execution: " + execution);
  if (!key) {  // the same column on the total state, in FP64
    auto from = deck.find("  perturbation: true");
    deck.erase(from, deck.find("  equation-of-state:") - from);
  }
  std::ofstream(fname) << deck;
  auto block = MeshBlock(MeshBlockOptionsImpl::from_yaml(fname));
  std::remove(fname);
  if (device.is_cuda())
    block->to(device);
  else
    block->to(torch::kCPU, torch::kFloat64);
  auto co = block->pcoord;
  auto w = torch::zeros({block->phydro->peos->nvar(), co->options->nc3(),
                         co->options->nc2(), co->options->nc1()},
                        co->x1v.options().dtype(torch::kFloat64));
  double const Rd = 8.314462618 / 29.e-3, cp = 3.5 * Rd;
  auto exner = 1. - 9.8 * co->x1v.view({1, 1, -1}) / (cp * 300.);
  w[IPR] = (1.e5 * exner.pow(cp / Rd)).expand_as(w[IPR]);
  w[IDN] = w[IPR] / (Rd * 300. * exner);
  vars["hydro_w"] = w;
  vars["scalar_r"] = torch::full_like(w.narrow(0, 0, 1), 1.e-3);
  block->initialize(vars);
  return block;
}

struct KeyedBooking {
  double hydro;                            // the booked step amount
  double tracer;                           // the booked step amount
  double hydro_expected, tracer_expected;  // formed here in FP64
  double hydro_quiet;                      // booked without the energy post
};

// Stage 0 in its parts. The energy post is a source's; no source reaches the
// tracer register, and a wall without mass flux carries no tracer, so the
// tracer flux is posted on the wall planes after the tracer forward and
// prescribed away again, as the hydro register does with a source's post.
KeyedBooking keyed_booking(torch::Device device = torch::kCPU) {
  double const flux = 0.1, dt = 0.7;  // 0.1 is not an FP32 number
  auto run = [&](bool post) {
    Variables vars;
    auto block = keyed_column(vars, device);
    EXPECT_EQ(vars.at("hydro_u").scalar_type(), torch::kFloat32);
    EXPECT_EQ(vars.at("scalar_s").scalar_type(), torch::kFloat64);
    if (post) block->phydro->sources.add(std::make_shared<WallPoster>());
    block->stage_advance(vars, dt, 0);
    auto co = block->pcoord;
    if (post) {
      auto& reg = block->pscalar->freg;
      auto t = reg.total(1);
      auto f = torch::zeros_like(t);
      for (int p : {co->il(), co->iu() + 1}) f.select(-1, p).fill_(flux);
      reg.add(1, "test.wall_tracer", {0}, f);
      reg.apply_prescribed(1);
    }
    block->stage_combine(vars, dt, 0);
    auto& hydro = block->phydro->flux_register().monitor();
    auto& tracer = block->pscalar->freg.monitor();
    double area = 0.;
    for (int p : {co->il(), co->iu() + 1})
      area += co->face_area1()
                  .select(-1, p)
                  .to(torch::kFloat64)
                  .sum()
                  .item<double>();
    double w2dt = block->pintg->stages[0].wght2() * dt;
    return std::make_tuple(
        hydro.amounts("boundary.prescribed")[IPR].item<double>(),
        tracer.amounts("boundary.prescribed")[0].item<double>(), -w2dt * area,
        -w2dt * area * flux);
  };
  auto [h, t, he, te] = run(true);
  auto quiet = std::get<0>(run(false));
  return {h, t, he, te, quiet};
}

TEST(FluxRegister, keyed_hydro_wall_bookings_survive_the_tracer) {
  auto b = keyed_booking();
  EXPECT_NEAR(b.hydro - b.hydro_quiet, b.hydro_expected,
              1.e-6 * std::abs(b.hydro_expected))
      << "booked " << b.hydro << ", without the post " << b.hydro_quiet;
}

TEST(FluxRegister, keyed_tracer_wall_bookings_survive_the_hydro) {
  auto b = keyed_booking();
  EXPECT_NEAR(b.tracer, b.tracer_expected, 1.e-6 * std::abs(b.tracer_expected));
}

// neither the posted flux nor the total is an FP32 number, so an FP32 flux,
// product, sum or rate shows
TEST(FluxRegister, keyed_tracer_wall_bookings_are_fp64) {
  auto b = keyed_booking();
  double narrow = static_cast<float>(b.tracer_expected);
  ASSERT_GT(std::abs(narrow / b.tracer_expected - 1.), 1.e-9);
  EXPECT_NEAR(b.tracer, b.tracer_expected, 1.e-14 * std::abs(b.tracer_expected))
      << "relative error " << b.tracer / b.tracer_expected - 1.
      << "; the expected total rounded to FP32 is off by "
      << narrow / b.tracer_expected - 1.;
}

// What a captured stage does at its start: hand the block's booking buffers to
// the state store, whose generation is part of the graph key. The method is
// private; an explicit instantiation may name it.
namespace {
void register_booking_storage(MeshBlockImpl& block);
template <auto method>
struct Reach {
  friend void register_booking_storage(MeshBlockImpl& block) {
    (block.*method)();
  }
};
template struct Reach<&MeshBlockImpl::register_flux_storage>;

// the tracer tendency between a stage's advance and its combine
torch::Tensor stage_tracer_tendency(MeshBlockImpl& block);
template <auto member>
struct ReachTendency {
  friend torch::Tensor stage_tracer_tendency(MeshBlockImpl& block) {
    return block.*member;
  }
};
template struct ReachTendency<&MeshBlockImpl::_stage_ds>;

// a source that, once the hydro walls are prescribed, puts a dry mass flux on
// every x1 face, the walls included, of the part the tracer rides on: the
// tracer solve then carries tracer through the walls, and the tracer's own
// prescription removes and books it. The hydro total is not touched.
struct WallCarrier : SourceTerm {
  explicit WallCarrier(FluxRegister& reg) : reg_(reg) {
    decl_.name = "test.wall_carrier";
    decl_.rows = kEnergy;
  }
  void add(torch::Tensor, StageState const&) override {
    reg_.keep(1, "mass.dry.limited",
              torch::full_like(reg_.total(1)[IDN], 1.e-3));
  }
  FluxRegister& reg_;  // the block's hydro register
};
}  // namespace

// The tracer's step amounts against the tracer itself: a different flux
// enters through the lower wall in every stage of steps of different size, and
// what amounts() reports for a step is what the column gained in it. A total
// that keeps an earlier step's (or an abandoned attempt's) rates, or drops a
// stage's weight, misses the gain. The flux is posted on the interior rows
// only: the register books the wall planes with their ghost rows.
TEST(FluxRegister, tracer_step_amounts_equal_the_inventory_change) {
  for (bool key : {false, true}) {
    SCOPED_TRACE(key ? "perturbation, FP32" : "total state, FP64");
    Variables vars;
    auto block = keyed_column(vars, torch::kCPU, "eager", key);
    auto co = block->pcoord;
    auto cells = block->part({0, 0, 0}, PartOptions().exterior(false));
    auto volume = co->cell_volume().to(torch::kFloat64).unsqueeze(0);
    auto area = co->face_area1().select(-1, co->il()).to(torch::kFloat64);
    auto inventory = [&] {
      return (vars.at("scalar_s") * volume).index(cells).sum().item<double>();
    };
    auto& reg = block->pscalar->freg;
    int nstage = block->pintg->stages.size();
    auto stage = [&](double dt, double influx, int s) {
      block->exchange_ghost_zones(vars);
      block->stage_advance(vars, dt, s);
      auto f = torch::zeros_like(reg.total(1));
      f.index(cells).select(-1, 0).fill_(influx);
      auto wall = torch::zeros_like(f, torch::kBool);
      wall.select(-1, co->il()).fill_(true);
      reg.set_prescribed(1, wall, f);
      reg.apply_prescribed(1);
      // the same flux enters the state through the wall cells
      auto cell = stage_tracer_tendency(*block)[0].select(-1, co->il());
      cell.add_(dt * influx * area / volume[0].select(-1, co->il()));
      block->stage_combine(vars, dt, s);
    };
    auto amount = [&] {
      return reg.monitor().amounts("boundary.prescribed")[0].item<double>();
    };
    double const dts[] = {0.1, 0.25, 0.07};
    for (int n = 0; n < 3; ++n) {
      double start = inventory();
      for (int s = 0; s < nstage; ++s)
        stage(dts[n], 1.e2 * (1 + n) * (1 + s), s);
      double gained = inventory() - start;
      ASSERT_GT(gained, 1.e-6 * start);
      EXPECT_NEAR(amount(), gained, 1.e-12 * gained)
          << "step " << n << ": booked " << amount() << ", gained " << gained;
      std::printf("key %d step %d booked %.17g gained %.17g\n", key, n,
                  amount(), gained);
    }
    // an attempt that is rejected leaves nothing, and its redo books alone
    double start = inventory();
    for (int s = 0; s < nstage; ++s) stage(0.2, 7.e2, s);
    ASSERT_EQ(block->apply_redo(vars, 1), 1);
    EXPECT_EQ(amount(), 0.) << "after the rollback";
    EXPECT_NEAR(inventory(), start, 1.e-12 * start);
    for (int s = 0; s < nstage; ++s) stage(0.1, 3.e2, s);
    double gained = inventory() - start;
    EXPECT_NEAR(amount(), gained, 1.e-12 * gained) << "after the redo";
  }
}

// the rates of one step do not reach the next: every step books the same
// constant flux, so after s stages of any step the slots hold s equal rates
TEST(FluxRegister, tracer_stage_rates_start_from_zero_in_every_step) {
  Variables vars;
  auto block = keyed_column(vars);
  auto& reg = block->pscalar->freg;
  auto co = block->pcoord;
  double area = co->face_area1()
                    .select(-1, co->il())
                    .to(torch::kFloat64)
                    .sum()
                    .item<double>();
  int wall = reg.monitor().amount_index("boundary.prescribed");
  int nstage = block->pintg->stages.size();
  for (int n = 0; n < 3; ++n)
    for (int s = 0; s < nstage; ++s) {
      block->stage_advance(vars, 0.1, s);
      auto f = torch::zeros_like(reg.total(1));
      f.select(-1, co->il()).fill_(0.5);
      reg.add(1, "test.wall_tracer", {0}, f);
      reg.apply_prescribed(1);
      block->stage_combine(vars, 0.1, s);
      auto rates = reg.monitor().amount_storage()[0].sum(0);
      EXPECT_NEAR(rates[wall][0].item<double>(), -0.5 * area * (s + 1),
                  1.e-12 * area)
          << "step " << n << " stage " << s;
    }
}

// the CPU form of "no recapture", for one booking buffer or several: after
// the first stage no registered buffer moves
TEST(FluxRegister, keyed_booking_buffers_stay_in_place) {
  Variables vars;
  auto block = keyed_column(vars);
  int settled = 0, nstage = block->pintg->stages.size();
  for (int n = 0; n < 2 * nstage; ++n) {
    block->forward(vars, 0.7, n % nstage);
    register_booking_storage(*block);  // it holds the buffer until the next
    if (n == 0) settled = block->state_generation();
    EXPECT_EQ(block->state_generation(), settled)
        << "a booking buffer was laid out again in stage " << n;
  }
}

TEST(FluxRegister, keyed_wall_bookings_on_cuda) {
  if (!snapy_cuda_test_enabled()) GTEST_SKIP() << "CUDA is not available";
  auto b = keyed_booking(torch::Device(torch::kCUDA, 0));
  double hydro = b.hydro - b.hydro_quiet;
  std::printf(
      "hydro wall total   %.17g analytic %.17g relative error %.3e\n"
      "tracer wall total  %.17g analytic %.17g relative error %.3e\n",
      hydro, b.hydro_expected, hydro / b.hydro_expected - 1., b.tracer,
      b.tracer_expected, b.tracer / b.tracer_expected - 1.);
  EXPECT_NEAR(hydro, b.hydro_expected, 1.e-6 * std::abs(b.hydro_expected));
  EXPECT_NEAR(b.tracer, b.tracer_expected,
              1.e-14 * std::abs(b.tracer_expected));
}

// one capture per stage, replayed in every later step
TEST(FluxRegister, keyed_stages_are_captured_once_on_cuda) {
  if (!snapy_cuda_test_enabled()) GTEST_SKIP() << "CUDA is not available";
  Variables vars;
  auto block = keyed_column(vars, torch::Device(torch::kCUDA, 0), "cuda-graph");
  int nstage = block->pintg->stages.size();
  for (int n = 0; n < 4 * nstage; ++n) block->forward(vars, 0.7, n % nstage);
  auto report = block->execution_report();
  std::printf("captures %lld replays %lld eager %lld\n",
              static_cast<long long>(report.at("captures")),
              static_cast<long long>(report.at("replays")),
              static_cast<long long>(report.at("eager")));
  EXPECT_EQ(report.at("captures"), nstage);
  EXPECT_EQ(report.at("eager"), 0);
}

// a captured stage books the tracer's walls as an eager one does: the passes
// that warm a stage up and capture it leave no booking behind, and a redo and
// the steps after it replay with the right stage weights
void tracer_amounts_match_eager(torch::Device device, std::string const& mode) {
  Variables gvars, evars;
  auto graph = keyed_column(gvars, device, mode);
  auto eager = keyed_column(evars, device);
  for (auto* b : {graph.get(), eager.get()})
    b->phydro->sources.add(
        std::make_shared<WallCarrier>(b->phydro->flux_register()));
  int nstage = eager->pintg->stages.size();
  auto step = [&](double dt) {
    for (int s = 0; s < nstage; ++s) {
      graph->forward(gvars, dt, s);
      eager->forward(evars, dt, s);
    }
  };
  auto same = [&](char const* when) {
    auto g = graph->pscalar->freg.monitor().amounts("boundary.prescribed");
    auto e = eager->pscalar->freg.monitor().amounts("boundary.prescribed");
    EXPECT_LT(e[0].item<double>(), 0.) << when << ": nothing was booked";
    EXPECT_TRUE(torch::equal(g, e))
        << when << ": " << g.cpu() << " vs " << e.cpu();
  };
  for (int n = 0; n < 4; ++n) {
    step(0.1 * (1. + 0.3 * n));
    same("a step");
  }
  step(0.2);
  ASSERT_EQ(graph->apply_redo(gvars, 1), 1);
  ASSERT_EQ(eager->apply_redo(evars, 1), 1);
  step(0.1);
  same("a redo");
  graph->pintg->current_redo = eager->pintg->current_redo = 0;
  step(0.12);
  same("the step after a redo");
  if (mode == "eager") return;
  auto report = graph->execution_report();
  EXPECT_EQ(report.at("captures"), nstage);
  EXPECT_EQ(report.at("eager"), 0);
}

TEST(FluxRegister, tracer_amounts_of_a_block_step) {
  tracer_amounts_match_eager(torch::kCPU, "eager");
}

TEST(FluxRegister, tracer_amounts_match_eager_on_cuda) {
  if (!snapy_cuda_test_enabled()) GTEST_SKIP() << "CUDA is not available";
  tracer_amounts_match_eager(torch::Device(torch::kCUDA, 0), "cuda-graph");
}
