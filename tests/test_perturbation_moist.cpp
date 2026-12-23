// Lane 3 of dynamics.perturbation (docs/derivations/perturbation-form.md):
// species rows stored as departures, the phase adjustment by kintera's
// forward_increments (CANOE-79 option A, closure (ii)) and its write-back
// rule (Cheng's ruling 2: skip exact-zero increments, write NaN), and moist
// Gate 1 (CANOE-78) in its two permitted variants.
// std::filesystem is avoided: its symbols clash with libtorch's copy here.
#include <dirent.h>
#include <gtest/gtest.h>
#include <snap/snap.h>
#include <unistd.h>
#include <yaml-cpp/yaml.h>

#include <cmath>
#include <fstream>
#include <limits>
#include <snap/layout/layout.hpp>
#include <snap/mesh/meshblock.hpp>
#include <snap/output/restart.hpp>

#include "cuda_test_gate.hpp"

using namespace snap;

namespace {
double const kNaN = std::numeric_limits<double>::quiet_NaN();
//! the reference-column fixture deck (Bryan's H2O <=> H2O(l)) patched by
//! YAML `patch`: a map merges into its section, anything else replaces it
std::string deck(std::string const& name, std::string const& patch) {
  auto node = YAML::LoadFile("test_reference_column.yaml");
  for (auto sec : YAML::Load(patch)) {
    auto key = sec.first.as<std::string>();
    if (!sec.second.IsMap() || !node[key])
      node[key] = sec.second;
    else
      for (auto kv : sec.second)
        node[key][kv.first.as<std::string>()] = kv.second;
  }
  char cwd[4096];
  auto path = std::string(getcwd(cwd, sizeof cwd)) + "/pm_" + name + ".yaml";
  std::ofstream(path) << node;
  return path;
}

//! a condensate-bearing reference (the fixture: saturated near the ground)
char const* kCloudy = "{}";
//! a condensate-free reference (subsaturated everywhere) with Stokes
//! fallout of the condensate switched on
char const* kClearFallout =
    "{dynamics: {reference-column: {pressure: 1.e5, height: [0., 6.4e3], "
    "potential-temperature: [300., 312.], mass-fractions: {H2O: [1.e-3, "
    "1.e-5]}}}, sedimentation: {radius: {H2O(l): 1.e-5}, density: {H2O(l): "
    "1000.}}}";

//! the same two references in FP32 with the phase step solved in FP32
//! (dynamics.phase-precision: float32, option B)
char const* kCloudyFp32 =
    "{dynamics: {precision: float32, phase-precision: float32}}";
char const* kClearFalloutFp32 =
    "{dynamics: {precision: float32, phase-precision: float32, "
    "reference-column: {pressure: 1.e5, height: [0., 6.4e3], "
    "potential-temperature: [300., 312.], mass-fractions: {H2O: [1.e-3, "
    "1.e-5]}}}, sedimentation: {radius: {H2O(l): 1.e-5}, density: {H2O(l): "
    "1000.}}}";

MeshBlock make_block(std::string const& path, torch::Device dev) {
  auto op = MeshBlockOptionsImpl::from_yaml(path);
  // the device a restart moves its variables to (MeshBlock::device_str)
  op->layout()->device(dev.is_cuda() ? "cuda" : "cpu").device_id(0);
  auto block = MeshBlock(op);
  block->to(dev, torch::kFloat64);
  return block;
}

//! the restart file `block` writes at the current state, in a fresh dir
struct Restart {
  std::string old, dir, file;
  Restart(MeshBlock block, Variables const& vars) {
    char cwd[4096], tmpl[] = "/tmp/pm_XXXXXX";
    old = getcwd(cwd, sizeof cwd), dir = mkdtemp(tmpl);
    EXPECT_EQ(chdir(dir.c_str()), 0);
    block->make_outputs(vars, 0., true);
    auto* d = opendir(dir.c_str());
    while (auto* e = readdir(d))
      if (std::string(e->d_name).find("final.restart") != std::string::npos)
        file = dir + "/" + e->d_name;
    closedir(d);
  }
  ~Restart() {
    EXPECT_EQ(chdir(old.c_str()), 0);
    std::system(("rm -rf " + dir).c_str());
  }
};

//! the state at rest on the reference column itself: every stored row is
//! exactly zero after initialize (the reference is W->U of the same w). The
//! column exists once a block is initialized, from any state, so a scout
//! block on the same device is initialized first
Variables at_rest(MeshBlock block, std::string const& path, torch::Device dev) {
  auto const& o = block->pcoord->options;
  int ny = block->phydro->peos->nvar() - ICY;
  auto w = torch::zeros({ny + ICY, o->nc3(), o->nc2(), o->nc1()},
                        torch::dtype(torch::kFloat64).device(dev));
  w[IDN].fill_(1.), w[IPR].fill_(1.e5);
  auto scout = make_block(path, dev);
  Variables sv{{"hydro_w", w.clone()}};
  scout->initialize(sv);
  auto c = scout->phydro->column_cells().to(dev);
  w[IDN] = c[0].view({1, 1, -1});
  w[IPR] = c[1].view({1, 1, -1});
  w.narrow(0, ICY, ny) = c.narrow(0, 3, ny).view({ny, 1, 1, -1});
  Variables vars{{"hydro_w", w}};
  block->initialize(vars);
  return vars;
}

void step(MeshBlock block, Variables& vars, double dt) {
  for (int s = 0; s < (int)block->pintg->stages.size(); ++s)
    block->forward(vars, dt, s);
  ASSERT_EQ(block->check_redo(vars), 0);
}

std::vector<torch::Device> devices() {
  std::vector<torch::Device> d{torch::kCPU};
  // a CPU build skips CUDA even with a GPU visible (the build is the gate)
  if (snapy_cuda_test_enabled()) d.emplace_back(torch::kCUDA, 0);
  return d;
}

bool signbit_at(torch::Tensor const& t, int i) {
  return std::signbit(t.flatten()[i].item<double>());
}
}  // namespace

// (1) the write-back rule itself: +0.0 and -0.0 increments skip (a stored
// -0.0 keeps its sign), a NaN increment is written, others are added
TEST(PhaseWriteBack, skips_exact_zero_writes_nan) {
  for (auto dtype : {torch::kFloat64, torch::kFloat32}) {
    auto rows =
        torch::tensor({-0., -0., 1., 2., 3.}, torch::kFloat64).to(dtype);
    auto inc =
        torch::tensor({0., -0., -0., kNaN, 0.5}, torch::kFloat64).to(dtype);
    apply_phase_increments_(rows, inc);
    EXPECT_TRUE(signbit_at(rows, 0)) << "-0.0 + (+0.0) must not be written";
    EXPECT_TRUE(signbit_at(rows, 1)) << "-0.0 + (-0.0) must not be written";
    EXPECT_EQ(rows[2].item<double>(), 1.);
    EXPECT_TRUE(std::isnan(rows[3].item<double>())) << "NaN must be written";
    EXPECT_EQ(rows[4].item<double>(), 3.5);
  }
}

// (2) a stored -0.0 species departure survives the step's phase adjustment
// in a cell the solve did not change (the block at rest: every increment is
// zero), on CPU and CUDA
TEST(PerturbationMoist, minus_zero_departure_survives_the_adjustment) {
  auto path = deck("minus_zero", kCloudy);
  for (auto dev : devices()) {
    auto block = make_block(path, dev);
    auto vars = at_rest(block, path, dev);
    auto u = vars.at("hydro_u");
    ASSERT_TRUE(block->phydro->species_departures(u));
    int ny = u.size(0) - ICY, k = block->pcoord->il() + 3;
    int j = block->pcoord->jl() + 1;  // an interior cell
    // every species row of that cell, -0.0 (it stands for the same total as
    // +0.0, so the solve sees the reference and returns zero increments)
    u.narrow(0, ICY, ny).select(-1, k).select(-1, j).fill_(-0.);
    auto before = u.clone();
    int last = block->pintg->stages.size() - 1;
    block->stage_saturation(vars, 1., last);
    auto after = vars.at("hydro_u").cpu();
    for (int n = 0; n < ny; ++n)
      EXPECT_TRUE(std::signbit(after[ICY + n][0][j][k].item<double>()))
          << dev << ": species row " << n << " lost its -0.0";
    EXPECT_TRUE(torch::equal(after, before.cpu())) << dev;
    std::printf("-0.0 survival checked on %s\n", dev.str().c_str());
  }
  std::remove(path.c_str());
}

// (3) a NaN departure (limiter off, so the conserved limiter does not zero
// it first) gives a NaN increment, which is written, not skipped
TEST(PerturbationMoist, nan_increment_is_written) {
  auto path = deck("nan",
                   "{dynamics: {equation-of-state: {type: ideal-moist, "
                   "limiter: false}}}");
  for (auto dev : devices()) {
    auto block = make_block(path, dev);
    auto vars = at_rest(block, path, dev);
    auto u = vars.at("hydro_u");
    int k = block->pcoord->il() + 3, j = block->pcoord->jl() + 1;
    u[ICY][0][j][k] = kNaN;  // the vapour departure of one interior cell
    auto before = u.cpu().clone();
    int last = block->pintg->stages.size() - 1;
    block->stage_saturation(vars, 1., last);
    auto after = vars.at("hydro_u").cpu();
    int ny = u.size(0) - ICY;
    // every species row of the NaN cell is written with NaN (the condensate
    // row's stored departure was 0, so only a write makes it NaN)
    for (int n = 0; n < ny; ++n)
      EXPECT_TRUE(std::isnan(after[ICY + n][0][j][k].item<double>()))
          << dev << ": species row " << n;
    // and nothing else changed
    after.narrow(0, ICY, ny).select(-1, k).select(-1, j).zero_();
    before.narrow(0, ICY, ny).select(-1, k).select(-1, j).zero_();
    EXPECT_TRUE(torch::equal(after, before)) << dev;
    std::printf("NaN write checked on %s\n", dev.str().c_str());
  }
  std::remove(path.c_str());
}

// (6) the conserved limiter's departure write-back with a repair that fires:
// one interior cell's condensate departure is pushed below minus its
// reference, so its total is negative and the limiter borrows the deficit
// from the parent vapour of the same cell. The stored rows of that cell
// become rows + (totals after the repair - totals before), formed in the
// stored dtype (the condensate total is then zero to round-off of the
// reference, the vapour total takes the deficit); every other element of
// hydro_u stays bitwise. FP64 and FP32 storage, CPU and CUDA
TEST(PerturbationMoist, limiter_write_back_of_a_repair) {
  auto p64 = deck("repair64", kCloudy);
  auto p32 = deck("repair32",
                  "{dynamics: {precision: float32, riemann-solver: {type: "
                  "hllc}}}");
  for (auto path : {p64, p32})
    for (auto dev : devices()) {
      auto block = make_block(path, dev);
      auto vars = at_rest(block, path, dev);
      auto u = vars.at("hydro_u");
      auto ph = block->phydro;
      ASSERT_TRUE(ph->species_departures(u));
      int ny = u.size(0) - ICY, il = block->pcoord->il();
      int j = block->pcoord->jl() + 1;
      // the totals the limiter reads, in the stored dtype
      auto tot = [&](torch::Tensor const& c) {
        return (c.narrow(0, ICY, ny) + ph->species_ref_as(c)).cpu();
      };
      // the interior cell of row j with the most reference condensate
      int nx1 = block->pcoord->iu() - il + 1;
      int i = il + tot(u)[1][0][j].narrow(0, il, nx1).argmax().item<int>();
      double ref_c = tot(u)[1][0][j][i].item<double>();  // u is 0 at rest
      ASSERT_GT(ref_c, 0.) << "the fixture's reference carries condensate";
      u[ICY + 1][0][j][i] = -ref_c - 1.e-6;  // condensate total -1e-6
      auto before = u.cpu().clone();
      double dep_c0 = before[ICY + 1][0][j][i].item<double>();
      auto t0 = tot(u);
      double cv = t0[0][0][j][i].item<double>(),
             cc = t0[1][0][j][i].item<double>();
      ASSERT_LT(cc, 0.) << dev;
      ASSERT_GT(cv + cc, 0.) << "the vapour must cover the deficit";
      ph->peos->apply_conserved_limiter_(u);
      auto after = u.cpu();
      // the cell's species rows: rows + (now - old) in the stored dtype
      auto want = before.narrow(0, ICY, ny).select(-1, i).select(-1, j).clone();
      auto now = t0.select(-1, i).select(-1, j).clone();
      now[0] += now[1];  // H2O(l)'s parent is H2O, mass fraction 1
      now[1] = 0.;
      want += now - t0.select(-1, i).select(-1, j);
      auto got = after.narrow(0, ICY, ny).select(-1, i).select(-1, j).clone();
      EXPECT_TRUE(torch::equal(got, want))
          << dev << " " << u.scalar_type() << ": got " << got << " want "
          << want;
      double c_after = tot(u)[1][0][j][i].item<double>();
      double eps = u.scalar_type() == torch::kFloat32
                       ? std::numeric_limits<float>::epsilon()
                       : std::numeric_limits<double>::epsilon();
      EXPECT_LE(std::abs(c_after), 2. * eps * std::abs(ref_c) + 1.e-30)
          << "the condensate total is not zero after the write-back";
      // and nothing else changed
      after.narrow(0, ICY, ny).select(-1, i).select(-1, j).zero_();
      before.narrow(0, ICY, ny).select(-1, i).select(-1, j).zero_();
      EXPECT_TRUE(torch::equal(after, before)) << dev;
      EXPECT_TRUE(torch::equal(torch::signbit(after), torch::signbit(before)));
      std::printf(
          "limiter write-back on %s %s, cell i=%d: condensate departure "
          "%.9e -> %.9e (reference %.9e), total after %.3e\n",
          dev.str().c_str(), c10::toString(u.scalar_type()), i, dep_c0,
          got[1][0].item<double>(), ref_c, c_after);
    }
  std::remove(p64.c_str());
  std::remove(p32.c_str());
}

// (4) moist Gate 1 (CANOE-78, CANOE-79 option A + closure (ii)) in the two
// permitted variants, on CPU and CUDA
using Rest = std::pair<char const*, char const*>;
class MoistRest : public testing::TestWithParam<Rest> {};

// (4a) lane 3's part: at rest on the reference, the step's phase
// adjustment (and the conserved limiter before it) leaves every stored row
// bitwise unchanged, fresh and resumed from a restart
TEST_P(MoistRest, phase_adjustment_bitwise_fresh_and_resumed) {
  auto [name, patch] = GetParam();
  auto path = deck(name, patch);
  for (auto dev : devices()) {
    auto a = make_block(path, dev);
    auto va = at_rest(a, path, dev);
    auto u0 = va.at("hydro_u").clone();
    Restart r(a, va);
    ASSERT_FALSE(r.file.empty());
    auto b = make_block(path, dev);
    Variables vb;
    b->initialize(vb, r.file.c_str());
    int last = a->pintg->stages.size() - 1;
    for (auto [block, vars] : {std::pair{a, &va}, {b, &vb}}) {
      block->stage_saturation(*vars, 1., last);
      EXPECT_TRUE(torch::equal(vars->at("hydro_u"), u0)) << name << " " << dev;
      // torch::equal takes -0.0 == +0.0: every stored zero keeps its sign
      EXPECT_TRUE(torch::equal(torch::signbit(vars->at("hydro_u")),
                               torch::signbit(u0)));
    }
    std::printf("%s: phase step at rest checked on %s\n", name,
                dev.str().c_str());
  }
  std::remove(path.c_str());
}

// (4b) the whole gate: the stored rows bitwise unchanged after one full RK3
// step, fresh and resumed from a restart
TEST_P(MoistRest, rows_bitwise_after_rk3_and_restart) {
  auto [name, patch] = GetParam();
  auto path = deck(name, patch);
  for (auto dev : devices()) {
    auto a = make_block(path, dev);
    auto va = at_rest(a, path, dev);
    auto u0 = va.at("hydro_u").clone();
    EXPECT_EQ(u0.abs().max().item<double>(), 0.) << dev;
    Restart r(a, va);
    ASSERT_FALSE(r.file.empty());
    double dt = a->max_time_step(va);
    step(a, va, dt);
    auto du = (va.at("hydro_u") - u0).abs();
    std::printf(
        "%s on %s: max |stored row change| after RK3 = %.3e (IDN "
        "%.3e, momentum %.3e, IPR %.3e, species %.3e)\n",
        name, dev.str().c_str(), du.max().item<double>(),
        du[IDN].max().item<double>(), du.narrow(0, IVX, 3).max().item<double>(),
        du[IPR].max().item<double>(),
        du.narrow(0, ICY, du.size(0) - ICY).max().item<double>());
    EXPECT_TRUE(torch::equal(va.at("hydro_u"), u0)) << name << " " << dev;
    auto b = make_block(path, dev);
    Variables vb;
    b->initialize(vb, r.file.c_str());
    EXPECT_TRUE(torch::equal(vb.at("hydro_u"), u0)) << "restart " << dev;
    step(b, vb, dt);
    EXPECT_TRUE(torch::equal(vb.at("hydro_u"), va.at("hydro_u")))
        << "resumed " << dev;
  }
  std::remove(path.c_str());
}
INSTANTIATE_TEST_SUITE_P(
    Gate1, MoistRest,
    testing::Values(Rest{"cloudy_no_fallout", kCloudy},
                    Rest{"clear_with_fallout", kClearFallout},
                    Rest{"cloudy_fp32_phase", kCloudyFp32},
                    Rest{"clear_with_fallout_fp32_phase", kClearFalloutFp32}),
    [](auto const& p) { return std::string(p.param.first); });
