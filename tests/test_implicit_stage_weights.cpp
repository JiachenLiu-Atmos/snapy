// integration/implicit-stage-weights: the factor each RK stage applies to the
// dt of the implicit correction's operator (dt_corr in hydro_forward.cpp).
// (i) parsing: a list of finite numbers in (0, 1], one per integrator stage;
//     no list keeps the built-in rule (w2 of the stage for 3+ stage
//     integrators, the full dt otherwise);
// (ii) the built-in rule spelled out ([1, 0.25, 2/3] for rk3) steps bitwise
//     like the deck without the key, on a moist deck with x1 + x2 lines;
// (iii) a non-default list ([1, 1, 1]: the full dt in every stage) and a
//     non-default implicit-theta change the step and keep it finite;
// (iv) a list whose length is not the integrator's stage count is refused.

#include <gtest/gtest.h>
#include <torch/torch.h>

#include <cmath>
#include <cstdio>
#include <fstream>
#include <snap/hydro/hydro.hpp>
#include <snap/implicit/implicit_hydro.hpp>
#include <snap/mesh/meshblock.hpp>
#include <string>

using namespace snap;

namespace {

std::string card(std::string const& integration_extra) {
  return R"(
reference-state: {Tref: 0., Pref: 1.e5}
species:
  - name: dry
    composition: {O: 0.42, N: 1.56, Ar: 0.01}
    cv_R: 2.5
  - name: H2O
    composition: {H: 2, O: 1}
    cv_R: 2.5
    u0_R: 0.
  - name: H2O(l)
    composition: {H: 2, O: 1}
    cv_R: 9.0
    u0_R: -3430.
  - name: H2O(l,p)
    composition: {H: 2, O: 1}
    cv_R: 9.0
    u0_R: -3430.
geometry:
  type: cartesian
  bounds: {x1min: 0., x1max: 1600., x2min: 0., x2max: 400., x3min: -0.5, x3max: 0.5}
  cells: {nx1: 16, nx2: 4, nx3: 1, nghost: 3}
dynamics:
  equation-of-state: {type: ideal-moist, density-floor: 1.e-10, pressure-floor: 1.e-10, limiter: true}
  reconstruct:
    vertical: {type: weno5, scale: false, shock: false}
    horizontal: {type: weno5, scale: false, shock: false}
  riemann-solver: {type: lmars}
boundary-condition:
  external: {x1-inner: reflecting, x1-outer: reflecting, x2-inner: periodic,
             x2-outer: periodic, x3-inner: periodic, x3-outer: periodic}
integration:
  type: rk3
  cfl: 0.9
  implicit-scheme: 9
  implicit-directions: [1, 2]
  nlim: -1
  tlim: 1.e9)" + integration_extra +
         R"(
forcing:
  const-gravity: {grav1: -9.8}
sedimentation:
  radius:
    H2O(l,p): 1.0e-10
  density:
    H2O(l,p): 1000.
  const-vsed:
    H2O(l,p): -10.0
reactions:
  - equation: H2O <=> H2O(l)
    type: nucleation
    rate-constant: {formula: h2o_ideal}
  - equation: H2O(l) => H2O(l,p)
    type: coagulation
    rate-constant: {A: 0.1, b: 0, Ea_R: 0.}
  - equation: H2O(l,p) => H2O
    type: evaporation
    rate-constant: {formula: h2o_ideal, diff_c: 0.2e-4, diff_T: 1.75, diff_P: -1., vm: 18.e-6, diameter: 1.e-4}
)";
}

std::string write(std::string const& extra, std::string const& tag) {
  auto path = "test-stage-weights-" + tag + ".yaml";
  std::ofstream f(path);
  f << card(extra);
  return path;
}

MeshBlock make_block(std::string const& extra, std::string const& tag) {
  auto path = write(extra, tag);
  auto opts = MeshBlockOptionsImpl::from_yaml(path);
  std::remove(path.c_str());
  return MeshBlock(opts);
}

ImplicitOptions parse(std::string const& extra, std::string const& tag) {
  auto path = write(extra, tag);
  struct Rm {
    std::string p;
    ~Rm() { std::remove(p.c_str()); }
  } rm{path};
  return ImplicitOptionsImpl::from_yaml(path);
}

//! a subsaturated column at rest carrying rain in its upper half
Variables init(MeshBlock& b) {
  auto pc = b->pcoord;
  auto c = pc->options;
  int nvar = b->phydro->peos->nvar();
  auto w = torch::zeros({nvar, c->nc3(), c->nc2(), c->nc1()}, torch::kFloat64);
  auto z = pc->x1v.view({1, 1, -1});
  auto x = pc->x2v.view({1, -1, 1});
  w[IPR] = 1.e5 * torch::exp(-z / 8000.) + 0. * x;
  w[IDN] = 1.16 * torch::exp(-z / 8000.) + 0. * x;
  w[ICY + 0] = 1.e-3;
  w[ICY + 2] = torch::where(z > 800., 2.e-3, 0.) *
               (1. + 0.1 * torch::sin(2. * M_PI * x / 400.));
  Variables vars{{"hydro_w", w}};
  b->initialize(vars);
  return vars;
}

//! three RK3 steps of 2 s (horizontal acoustic Courant number ~7 on 100 m)
torch::Tensor run(std::string const& extra, std::string const& tag) {
  auto b = make_block(extra, tag);
  auto v = init(b);
  for (int n = 0; n < 3; ++n)
    for (int s = 0; s < 3; ++s) b->forward(v, 2.0, s);
  return v.at("hydro_u").clone();
}

}  // namespace

// (i) parsing
TEST(ImplicitStageWeights, Parsing) {
  EXPECT_NO_THROW(parse("", "none"));
  EXPECT_NO_THROW(parse("\n  implicit-stage-weights: [1., 0.5, 0.25]", "some"));
  for (auto bad : {"\n  implicit-stage-weights: 0.5",
                   "\n  implicit-stage-weights: []",
                   "\n  implicit-stage-weights: [1., 0., 1.]",
                   "\n  implicit-stage-weights: [1., -0.5, 1.]",
                   "\n  implicit-stage-weights: [1., 1.5, 1.]",
                   "\n  implicit-stage-weights: [1., .nan, 1.]",
                   "\n  implicit-stage-weights: [1., one, 1.]"}) {
    SCOPED_TRACE(bad);
    EXPECT_THROW(parse(bad, "bad"), c10::Error);
  }
}

// (ii) the built-in rule spelled out is the default, bit for bit
TEST(ImplicitStageWeights, BuiltInRuleIsBitwiseDefault) {
  auto def = run("", "def");
  auto rule = run("\n  implicit-stage-weights: [1., 0.25, 0.6666666666666666]",
                  "rule");
  ASSERT_TRUE(torch::isfinite(def).all().item<bool>());
  EXPECT_TRUE(torch::equal(def, rule))
      << "max |diff| " << (def - rule).abs().max().item<double>();
}

// (iii) non-default weights and theta change the step and stay finite
TEST(ImplicitStageWeights, NonDefaultChangesAndStaysFinite) {
  auto def = run("", "def3");
  struct Case {
    char const* name;
    std::string extra;
  } cases[] = {{"stage weights [1, 1, 1]",
                "\n  implicit-stage-weights: [1., 1., 1.]"},
               {"implicit-theta 0.8", "\n  implicit-theta: 0.8"}};
  for (auto const& c : cases) {
    SCOPED_TRACE(c.name);
    auto u = run(c.extra, "nd");
    EXPECT_TRUE(torch::isfinite(u).all().item<bool>());
    double diff = ((u - def).abs().max() / def.abs().max()).item<double>();
    std::printf("[stage-weights] %-24s max |u - default| / max |u| = %.3e\n",
                c.name, diff);
    EXPECT_GT(diff, 1.e-12);
  }
}

// (iv) one weight per integrator stage
TEST(ImplicitStageWeights, LengthMustMatchStages) {
  auto b = make_block("\n  implicit-stage-weights: [1., 0.5]", "len");
  auto v = init(b);
  EXPECT_THROW(b->forward(v, 2.0, 0), c10::Error);
}
