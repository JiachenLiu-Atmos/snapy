#include <gtest/gtest.h>
#include <snap/implicit/forward_sweep_impl.h>
#include <torch/torch.h>
#include <yaml-cpp/yaml.h>

#include <cmath>
#include <fstream>
#include <limits>
#include <optional>
#include <snap/implicit/implicit_dispatch.hpp>
#include <snap/mesh/mesh.hpp>
#include <snap/mesh/meshblock.hpp>

#include "cuda_test_gate.hpp"

namespace {

template <typename T, int N>
void factor_cases() {
  using Mat = Eigen::Matrix<T, N, N, Eigen::RowMajor>;
  int ix[N];
  Mat a = Mat::Identity();
  EXPECT_EQ(ludcmp(a, ix), 1);
  a.setIdentity();
  a.row(0).swap(a.row(1));
  EXPECT_EQ(ludcmp(a, ix), -1);
  for (T scale : {T(1.e-10), T(1), T(1.e10)}) {
    a.setIdentity();
    a *= scale;
    EXPECT_NE(ludcmp(a, ix), 0);
    a.setIdentity();
    a.row(1) = a.row(0);
    a(1, 1) = T(4) * std::numeric_limits<T>::epsilon();
    a *= scale;
    EXPECT_EQ(ludcmp(a, ix), 0) << "near-singular row scale " << scale;
  }
  a.setIdentity();
  a.row(0).setZero();
  EXPECT_EQ(ludcmp(a, ix), 0);
  a.setIdentity();
  a.row(N - 1) = a.row(0);
  EXPECT_EQ(ludcmp(a, ix), 0) << "final zero pivot";
  for (T bad : {std::numeric_limits<T>::quiet_NaN(),
                std::numeric_limits<T>::infinity()}) {
    a.setIdentity();
    a(0, N - 1) = bad;
    EXPECT_EQ(ludcmp(a, ix), 0);
  }
  // Finite inputs whose elimination overflows must also be refused.
  a.setIdentity();
  T large = std::numeric_limits<T>::max();
  a(0, 0) = large;
  a(0, 1) = large;
  a(1, 0) = -large;
  a(1, 1) = large;
  EXPECT_EQ(ludcmp(a, ix), 0);
}

template <typename T, int N>
void sweep_cases() {
  using Mat = Eigen::Matrix<T, N, N>;
  using Vec = Eigen::Matrix<T, N, 1>;
  for (int badcell = 0; badcell < 2; ++badcell) {
    for (int kind = 0; kind < 5; ++kind) {
      Mat a[2], b[2], c[2];
      Vec delta[2];
      T du[10];
      for (auto& x : du) x = 1;
      for (int i = 0; i < 2; ++i) {
        a[i].setIdentity();
        b[i].setZero();
        c[i].setZero();
        delta[i].setZero();
      }
      if (kind == 1 || kind == 2) {
        a[badcell].row(1) = a[badcell].row(0);
        if (kind == 2)
          a[badcell](1, 1) = T(4) * std::numeric_limits<T>::epsilon();
      }
      if (kind == 3) a[badcell](0, 0) = std::numeric_limits<T>::infinity();
      if (kind == 4)
        du[snap::IPR * 2 + badcell] = std::numeric_limits<T>::infinity();
      bool ok = snap::ForwardSweep(a, b, c, delta, du, 1., 0, 1, 0, 0, 2, 1,
                                   true, true);
      EXPECT_EQ(ok, kind == 0)
          << "N=" << N << " cell=" << badcell << " kind=" << kind;
      if (ok) {
        EXPECT_TRUE(delta[0].allFinite());
        EXPECT_TRUE(delta[1].allFinite());
      }
    }
  }
}

void retry_case(int scheme, bool stop, bool assembly_failure = false,
                torch::Device device = torch::kCPU,
                bool near_singular = false) {
  using namespace snap;
  auto node = YAML::Load(R"(
geometry:
  type: cartesian
  cells: {nx1: 8, nx2: 4, nx3: 1, nghost: 3}
  bounds: {x1min: 0, x1max: 8, x2min: 0, x2max: 4, x3min: 0, x3max: 1}
dynamics:
  equation-of-state: {type: ideal-gas, gammad: 1.4, weight: 0.029}
  reconstruct:
    vertical: {type: plm}
    horizontal: {type: plm}
  riemann-solver: {type: lmars}
forcing:
  const-gravity: {grav1: -1}
integration: {type: rk3, implicit-scheme: 9, cfl: 0.5}
boundary-condition:
  external: {x1-inner: reflecting, x1-outer: reflecting,
             x2-inner: periodic, x2-outer: periodic,
             x3-inner: periodic, x3-outer: periodic}
)");
  node["integration"]["implicit-scheme"] = scheme;
  auto path = std::string("test-lu-retry-") + std::to_string(scheme) +
              (stop ? "-stop.yaml" : "-redo.yaml");
  {
    std::ofstream card(path);
    card << node;
  }
  auto opts = MeshBlockOptionsImpl::from_yaml(path);
  std::remove(path.c_str());
  auto block = MeshBlock(opts);
  block->to(device);
  if (near_singular) block->to(torch::kFloat32);
  auto coord = block->pcoord;
  auto w = torch::zeros(
      {5, coord->options->nc3(), coord->options->nc2(), coord->options->nc1()},
      torch::TensorOptions()
          .dtype(near_singular ? torch::kFloat32 : torch::kFloat64)
          .device(device));
  w[IDN].fill_(1);
  w[IPR].fill_(1.e5);
  Variables vars{{"hydro_w", w}};
  block->initialize(vars);
  auto saved = vars.at("hydro_u").clone();
  block->named_buffers()["u0"].copy_(saved);
  // Simulate an earlier RK stage: retry/stop must restore STEP input, not
  // merely the correction input. The remaining hydro state is finite.
  vars.at("hydro_u")[IPR].mul_(1.01);
  auto du = torch::ones_like(w);
  auto before = du.clone();
  auto gamma =
      torch::full_like(w[IDN], (assembly_failure || near_singular)
                                   ? 1.4
                                   : std::numeric_limits<double>::quiet_NaN());
  auto prim = vars.at("hydro_w").clone();
  if (near_singular)
    prim[IPR].mul_(1. + 0.01 * torch::arange(prim.size(-1), prim.options()));
  auto prim0 = prim.clone();
  if (near_singular) {
    ASSERT_TRUE(torch::isfinite(du).all().item<bool>());
    ASSERT_TRUE(torch::isfinite(prim).all().item<bool>());
    ASSERT_TRUE(torch::isfinite(gamma).all().item<bool>());
    // Finite float32 assembly with a long, positive time step: rejection
    // must come from the relative pivot guard, not a NaN or dt=0 input.
    block->phydro->picorr->forward_stage(du, prim, gamma, 1.e4);
    EXPECT_TRUE(block->phydro->picorr->solve_failed());
  } else {
    block->phydro->picorr->forward(du, prim, gamma, assembly_failure ? 0. : 1.);
  }
  EXPECT_TRUE(torch::equal(du, before));
  EXPECT_TRUE(torch::equal(prim, prim0));
  if (stop) block->pintg->current_redo = block->pintg->options->max_redo();
  block->cycle = 7;
  EXPECT_EQ(block->check_redo(vars), stop ? -1 : 1);
  EXPECT_EQ(block->cycle, 7);
  EXPECT_TRUE(torch::equal(vars.at("hydro_u"), saved));
}

}  // namespace

TEST(lu_failure, float_three) { factor_cases<float, 3>(); }
TEST(lu_failure, float_five) { factor_cases<float, 5>(); }
TEST(lu_failure, double_three) { factor_cases<double, 3>(); }
TEST(lu_failure, double_five) { factor_cases<double, 5>(); }
TEST(lu_failure, current_float_three) { sweep_cases<float, 3>(); }
TEST(lu_failure, current_float_five) { sweep_cases<float, 5>(); }
TEST(lu_failure, current_double_three) { sweep_cases<double, 3>(); }
TEST(lu_failure, current_double_five) { sweep_cases<double, 5>(); }
TEST(lu_failure, partial_retry_restores_step) { retry_case(1, false); }
TEST(lu_failure, full_retry_restores_step) { retry_case(9, false); }
TEST(lu_failure, partial_stop_restores_step) { retry_case(1, true); }
TEST(lu_failure, full_stop_restores_step) { retry_case(9, true); }
TEST(lu_failure, partial_assembly_retry_restores_step) {
  retry_case(1, false, true);
}
TEST(lu_failure, full_assembly_retry_restores_step) {
  retry_case(9, false, true);
}
TEST(lu_failure, partial_assembly_stop_restores_step) {
  retry_case(1, true, true);
}
TEST(lu_failure, full_assembly_stop_restores_step) {
  retry_case(9, true, true);
}

TEST(lu_failure, cuda_partial_assembly_retry_restores_step) {
  if (!snapy_cuda_test_enabled()) GTEST_SKIP() << "CPU build or no CUDA device";
  retry_case(1, false, true, torch::kCUDA);
}
TEST(lu_failure, cuda_full_assembly_retry_restores_step) {
  if (!snapy_cuda_test_enabled()) GTEST_SKIP() << "CPU build or no CUDA device";
  retry_case(9, false, true, torch::kCUDA);
}
TEST(lu_failure, cuda_partial_assembly_stop_restores_step) {
  if (!snapy_cuda_test_enabled()) GTEST_SKIP() << "CPU build or no CUDA device";
  retry_case(1, true, true, torch::kCUDA);
}
TEST(lu_failure, cuda_full_assembly_stop_restores_step) {
  if (!snapy_cuda_test_enabled()) GTEST_SKIP() << "CPU build or no CUDA device";
  retry_case(9, true, true, torch::kCUDA);
}

TEST(lu_failure, mesh_terminal_failure_restores_all_blocks) {
  using namespace snap;
  auto opts = MeshBlockOptionsImpl::from_yaml("test_mesh_multi_block.yaml");
  opts->coord()->nx1(8);
  // the 8-cell column this test means: without it the deck's global nx1 = 1
  // gives a 1-cell column, which only the host screen (gone in I-5) kept
  // from reaching the post-solve code
  opts->coord()->global_nx1(8);
  opts->coord()->nghost(3);
  opts->layout()->px(2);
  opts->layout()->py(1);
  auto gravity = ConstGravityOptionsImpl::create();
  gravity->grav1(-1.);
  opts->hydro()->grav() = gravity;
  auto implicit = ImplicitOptionsImpl::create();
  implicit->scheme(9);
  opts->hydro()->icorr() = implicit;
  auto mo = MeshOptionsImpl::create();
  mo->block(opts);
  mo->blocks_per_process(2);
  auto mesh = Mesh(mo);
  ASSERT_EQ(mesh->blocks.size(), 2);
  MeshVariables vars(2);
  for (int n = 0; n < 2; ++n) {
    auto coord = mesh->blocks[n]->pcoord;
    auto w = torch::zeros({5, coord->options->nc3(), coord->options->nc2(),
                           coord->options->nc1()},
                          torch::kFloat64);
    w[IDN].fill_(1.);
    w[IPR].fill_(1.e5);
    vars[n]["hydro_w"] = w;
  }
  mesh->initialize(vars);
  std::vector<torch::Tensor> saved;
  for (int n = 0; n < 2; ++n) {
    saved.push_back(vars[n].at("hydro_u").clone());
    mesh->blocks[n]->named_buffers()["u0"].copy_(saved.back());
    vars[n].at("hydro_u")[IPR].mul_(1.01);
    mesh->blocks[n]->pintg->current_redo =
        mesh->blocks[n]->pintg->options->max_redo();
  }
  auto prim = vars[1].at("hydro_w").clone();
  auto du = torch::ones_like(prim);
  auto gamma = torch::full_like(prim[IDN], 1.4);
  mesh->blocks[1]->phydro->picorr->forward(du, prim, gamma, 0.);
  mesh->set_cycle(7);
  EXPECT_EQ(mesh->check_redo(vars), -1);
  for (auto const& block : mesh->blocks) EXPECT_EQ(block->cycle, 7);
  for (int n = 0; n < 2; ++n)
    EXPECT_TRUE(torch::equal(vars[n].at("hydro_u"), saved[n]))
        << "local block " << n << " was not restored on terminal failure";
}

TEST(lu_failure, finite_near_singular_forward_masked) {
  retry_case(9, false, false, torch::kCPU, true);
}

TEST(lu_failure, cuda_finite_near_singular_forward_masked) {
  if (!snapy_cuda_test_enabled()) GTEST_SKIP() << "CPU build or no CUDA device";
  retry_case(9, false, false, torch::kCUDA, true);
}

namespace {
void rest_column_clamp(torch::Dtype dtype) {
  using namespace snap;
  auto opts = MeshBlockOptionsImpl::from_yaml("test_mesh_multi_block.yaml");
  opts->coord()->nx1(8);
  opts->coord()->nx2(2);
  opts->coord()->nx3(1);
  opts->coord()->nghost(3);
  opts->coord()->global_nx1(8);
  opts->coord()->global_nx2(2);
  opts->coord()->global_nx3(1);
  opts->coord()->x2max(1.);
  opts->coord()->x3max(1.);
  opts->layout()->px(1);
  opts->layout()->py(1);
  auto gravity = ConstGravityOptionsImpl::create();
  gravity->grav1(0.);
  opts->hydro()->grav() = gravity;
  auto implicit = ImplicitOptionsImpl::create();
  implicit->scheme(9);
  opts->hydro()->icorr() = implicit;
  auto block = MeshBlock(opts);
  block->to(dtype);
  auto coord = block->pcoord;
  auto w = torch::zeros(
      {5, coord->options->nc3(), coord->options->nc2(), coord->options->nc1()},
      dtype);
  w[IDN].fill_(1.);
  w[IPR].fill_(1.);
  Variables vars{{"hydro_w", w}};
  block->initialize(vars);
  auto prim = vars.at("hydro_w").clone();
  auto before = prim.clone();
  auto du = torch::zeros_like(prim);
  auto gamma = torch::full_like(prim[IDN], 1.4);
  for (int step = 0; step < 2; ++step) {
    auto correction = block->phydro->picorr->forward_stage(du, prim, gamma, 1.);
    ASSERT_FALSE(block->phydro->picorr->solve_failed());
    EXPECT_TRUE(torch::equal(du, torch::zeros_like(du)));
    EXPECT_TRUE(torch::equal(correction, torch::zeros_like(correction)));
    EXPECT_TRUE(torch::equal(prim, before));
    auto residual = block->phydro->picorr->clamp_residual();
    EXPECT_TRUE(torch::isfinite(residual).all().item<bool>());
    EXPECT_EQ(residual.item<double>(), 0.);
  }
}
}  // namespace

TEST(lu_failure, float_rest_column_finite_vicclamp) {
  rest_column_clamp(torch::kFloat32);
}
TEST(lu_failure, double_rest_column_finite_vicclamp) {
  rest_column_clamp(torch::kFloat64);
}

// V3 I-5: each column's status is set on the device by its own kernel
// thread. A nonfinite gamma in one column flags that column only (input
// screen; the sweep then rejects it), the whole block is undone with device
// masks as before, solve_failed_tensor() is the status OR, and
// reset_status() clears it.
namespace {
void column_status_case(torch::Device device) {
  using namespace snap;
  auto opts = MeshBlockOptionsImpl::from_yaml("test_mesh_multi_block.yaml");
  opts->coord()->nx1(8);
  opts->coord()->nx2(4);
  opts->coord()->nx3(1);
  opts->coord()->nghost(3);
  opts->coord()->global_nx1(8);
  opts->coord()->global_nx2(4);
  opts->coord()->global_nx3(1);
  opts->coord()->x2max(1.);
  opts->coord()->x3max(1.);
  opts->layout()->px(1);
  opts->layout()->py(1);
  auto gravity = ConstGravityOptionsImpl::create();
  gravity->grav1(-9.8);
  opts->hydro()->grav() = gravity;
  auto implicit = ImplicitOptionsImpl::create();
  implicit->scheme(9);
  opts->hydro()->icorr() = implicit;
  auto block = MeshBlock(opts);
  block->to(device, torch::kFloat64);
  auto coord = block->pcoord;
  auto w = torch::zeros(
      {5, coord->options->nc3(), coord->options->nc2(), coord->options->nc1()},
      torch::TensorOptions().dtype(torch::kFloat64).device(device));
  w[IDN].fill_(1.);
  w[IPR].fill_(1.e5);
  Variables vars{{"hydro_w", w}};
  block->initialize(vars);
  auto& ic = block->phydro->picorr;
  auto prim = vars.at("hydro_w").clone(), prim0 = prim.clone();
  auto du = 1.e-3 * torch::ones_like(prim), du0 = du.clone();
  auto gamma = torch::full_like(prim[IDN], 1.4);
  int j = coord->jl() + 2;  // the bad column
  gamma.select(-2, j).fill_(std::numeric_limits<double>::quiet_NaN());
  ic->forward_stage(du, prim, gamma, 1.);
  auto st = ic->col_status().cpu();
  ASSERT_EQ(st.scalar_type(), torch::kInt32);
  EXPECT_EQ(st.sizes(), (std::vector<int64_t>{coord->options->nc3(),
                                              coord->options->nc2()}));
  EXPECT_TRUE(st[0][j].item<int>() & kVicInputNonfinite);
  EXPECT_EQ((st != 0).sum().item<int64_t>(), 1);  // that column only
  EXPECT_TRUE(ic->status().item<bool>());
  EXPECT_EQ(ic->solve_failed_tensor(torch::kFloat64).item<double>(), 1.);
  // I-6: undone per column; the other columns keep their solution
  EXPECT_TRUE(torch::equal(du.select(-2, j), du0.select(-2, j)));
  EXPECT_FALSE(torch::equal(du, du0));
  EXPECT_TRUE(torch::equal(prim, prim0));  // Cartesian: the projection is exact
  EXPECT_EQ(ic->correction().select(-2, j).abs().sum().item<double>(), 0.);
  ic->reset_status();
  EXPECT_FALSE(ic->status().item<bool>());
  gamma.fill_(1.4);  // a clean solve leaves every column clear
  ic->forward_stage(du, prim, gamma, 1.);
  EXPECT_FALSE(ic->status().item<bool>());
  EXPECT_GT(ic->correction().abs().max().item<double>(), 0.);
}
}  // namespace

TEST(lu_failure, column_status_flags_the_bad_column_only) {
  column_status_case(torch::kCPU);
}

TEST(lu_failure, cuda_column_status_flags_the_bad_column_only) {
  if (!snapy_cuda_test_enabled()) GTEST_SKIP() << "CPU build or no CUDA device";
  column_status_case(torch::kCUDA);
}

// V3 I-6: the predicated FP64 stage. A column whose FP32 solve failed is
// the stage's predicate (stage_failed()); the FP64 stage solves it alone and
// leaves every other column as it came in. A retried column that succeeds is
// not a failure of the step; one that fails again is (status(), and so
// implicit.column and solve_failed_tensor()).
namespace {
void fp64_retry_case(bool fp64_fails) {
  using namespace snap;
  auto opts = MeshBlockOptionsImpl::from_yaml("test_mesh_multi_block.yaml");
  opts->coord()->nx1(8);
  opts->coord()->nx2(4);
  opts->coord()->nx3(1);
  opts->coord()->nghost(3);
  opts->coord()->global_nx1(8);
  opts->coord()->global_nx2(4);
  opts->coord()->global_nx3(1);
  opts->coord()->x2max(1.);
  opts->coord()->x3max(1.);
  opts->layout()->px(1);
  opts->layout()->py(1);
  auto gravity = ConstGravityOptionsImpl::create();
  gravity->grav1(-9.8);
  opts->hydro()->grav() = gravity;
  auto implicit = ImplicitOptionsImpl::create();
  implicit->scheme(9);
  opts->hydro()->icorr() = implicit;
  auto block = MeshBlock(opts);
  block->to(torch::kFloat64);
  auto coord = block->pcoord;
  auto w = torch::zeros(
      {5, coord->options->nc3(), coord->options->nc2(), coord->options->nc1()},
      torch::kFloat64);
  w[IDN].fill_(1.);
  w[IPR].fill_(1.e5);
  Variables vars{{"hydro_w", w}};
  block->initialize(vars);
  auto& ic = block->phydro->picorr;
  int j = coord->jl() + 1;
  // the FP32 stage: one column's gamma is not finite
  auto prim32 = vars.at("hydro_w").to(torch::kFloat32);
  auto du32 = 1.e-3 * torch::ones_like(prim32);
  auto gamma32 = torch::full_like(prim32[IDN], 1.4);
  gamma32.select(-2, j).fill_(std::numeric_limits<float>::quiet_NaN());
  ic->forward_stage(du32, prim32, gamma32, 1.);
  auto retry = ic->stage_failed();
  ASSERT_TRUE(retry.defined());
  EXPECT_EQ(retry.sum().item<int64_t>(), 1);
  EXPECT_TRUE(retry[0][j].item<bool>());
  EXPECT_TRUE(ic->status().item<bool>());  // failed, not yet retried
  // the FP64 stage, from the FP64 inputs
  auto prim64 = vars.at("hydro_w").clone(), prim64_0 = prim64.clone();
  auto du64 = 1.e-3 * torch::ones_like(prim64), du64_0 = du64.clone();
  auto gamma64 = torch::full_like(prim64[IDN], 1.4);
  if (fp64_fails)
    gamma64.select(-2, j).fill_(std::numeric_limits<double>::quiet_NaN());
  ic->forward_stage(du64, prim64, gamma64, 1., nullptr, 0., retry);
  // the other columns are left as they came in, bit for bit
  auto other = retry.logical_not().unsqueeze(0).unsqueeze(-1).expand_as(du64);
  EXPECT_TRUE(
      torch::equal(du64.masked_select(other), du64_0.masked_select(other)));
  EXPECT_TRUE(torch::equal(prim64, prim64_0));
  int bits = ic->col_status()[0][j].item<int>();
  EXPECT_TRUE(bits & kVicFp64Retried);
  EXPECT_TRUE(bits & kVicInputNonfinite);  // from the FP32 stage
  EXPECT_EQ(bool(bits & kVicFp64Failed), fp64_fails);
  EXPECT_EQ(ic->status().item<bool>(), fp64_fails);
  EXPECT_EQ(ic->solve_failed_tensor(torch::kFloat64).item<double>(),
            fp64_fails ? 1. : 0.);
  if (!fp64_fails)  // the retried column is solved in FP64
    EXPECT_FALSE(torch::equal(du64.select(-2, j), du64_0.select(-2, j)));
  else
    EXPECT_TRUE(torch::equal(du64.select(-2, j), du64_0.select(-2, j)));
}
}  // namespace

TEST(lu_failure, fp64_retry_solves_the_failed_column_only) {
  fp64_retry_case(false);
}

TEST(lu_failure, fp64_retry_that_fails_again_fails_the_step) {
  fp64_retry_case(true);
}

// V3 I-8 (I-8.scheme0, I-8.tests): implicit scheme 0 has no module. A scheme-0
// module built from code is refused at construction, with a message that
// names the YAML spelling; implicit-scheme: 0 in YAML still means no implicit
// module.
TEST(lu_failure, a_scheme_zero_module_is_refused) {
  using namespace snap;
  auto deck = [](int scheme) {
    auto node = YAML::Load(R"(
geometry:
  type: cartesian
  cells: {nx1: 8, nx2: 4, nx3: 1, nghost: 3}
  bounds: {x1min: 0, x1max: 8, x2min: 0, x2max: 4, x3min: 0, x3max: 1}
dynamics:
  equation-of-state: {type: ideal-gas, gammad: 1.4, weight: 0.029}
  reconstruct:
    vertical: {type: plm}
    horizontal: {type: plm}
  riemann-solver: {type: lmars}
forcing:
  const-gravity: {grav1: -1}
integration: {type: rk3, implicit-scheme: 9, cfl: 0.5}
boundary-condition:
  external: {x1-inner: reflecting, x1-outer: reflecting,
             x2-inner: periodic, x2-outer: periodic,
             x3-inner: periodic, x3-outer: periodic}
)");
    node["integration"]["implicit-scheme"] = scheme;
    std::string path = "test-lu-scheme0-" + std::to_string(scheme) + ".yaml";
    {
      std::ofstream card(path);
      card << node;
    }
    auto opts = MeshBlockOptionsImpl::from_yaml(path);
    std::remove(path.c_str());
    return opts;
  };
  // from YAML: no module, the block builds and runs explicit
  auto none = deck(0);
  EXPECT_FALSE(none->hydro()->icorr());
  auto explicit_block = MeshBlock(none);
  EXPECT_FALSE(explicit_block->phydro->picorr);
  // from code: a scheme-0 module is refused when the block is built
  auto opts = deck(9);
  ASSERT_TRUE(opts->hydro()->icorr());
  opts->hydro()->icorr()->scheme(0);
  std::string msg;
  try {
    auto block = MeshBlock(opts);
  } catch (c10::Error const& e) {
    msg = e.what_without_backtrace();
  }
  EXPECT_NE(msg.find("implicit-scheme 0 has no module"), std::string::npos)
      << "no refusal; got: '" << msg << "'";
  EXPECT_NE(msg.find("implicit-scheme: 0 in YAML"), std::string::npos) << msg;
}

// #470: with the acoustic filter on, the filter's change goes through the
// column solve right after the stage's own increment, on the same matrix. The
// second solve uses the first one's kept factors. It must give, bit for bit,
// what a rebuild gives (the same calls with the filter off), and each solve
// must keep its own set of failed columns.
namespace {
struct TwoSolves {
  std::vector<torch::Tensor> out;
  torch::Tensor failed1, failed2;
  std::vector<bool> reused;  // per second solve: did it use the kept factors
};

TwoSolves two_solves(bool filter, torch::Dtype dtype, torch::Device device) {
  using namespace snap;
  auto opts = MeshBlockOptionsImpl::from_yaml("test_mesh_multi_block.yaml");
  opts->coord()->nx1(8);
  opts->coord()->nx2(6);
  opts->coord()->nx3(1);
  opts->coord()->nghost(3);
  opts->coord()->global_nx1(8);
  opts->coord()->global_nx2(6);
  opts->coord()->global_nx3(1);
  opts->coord()->x1max(8.e3);
  opts->coord()->global_x1max(8.e3);
  opts->coord()->x2max(1.);
  opts->coord()->x3max(1.);
  opts->layout()->px(1);
  opts->layout()->py(1);
  auto gravity = ConstGravityOptionsImpl::create();
  gravity->grav1(-9.8);
  opts->hydro()->grav() = gravity;
  auto implicit = ImplicitOptionsImpl::create();
  implicit->scheme(9);
  opts->hydro()->icorr() = implicit;
  opts->hydro()->acoustic_filter(filter);
  auto block = MeshBlock(opts);
  block->to(device, torch::kFloat64);
  auto coord = block->pcoord;
  auto f64 = torch::TensorOptions().dtype(torch::kFloat64).device(device);
  auto x = torch::arange(coord->options->nc1(), f64);
  auto y = torch::arange(coord->options->nc2(), f64).unsqueeze(-1);
  auto w = torch::zeros(
      {5, coord->options->nc3(), coord->options->nc2(), coord->options->nc1()},
      f64);
  w[IPR].copy_(1.e5 * torch::exp(-0.12 * x) * (1. + 0.01 * torch::sin(y)));
  w[IDN].copy_(w[IPR] / 7.e4);
  w[IVX].copy_(0.3 * torch::sin(x + y));
  w[IVY].copy_(20. + torch::cos(x - y));
  w[IVZ].copy_(5. * torch::sin(y));
  auto increment = [&](double phase) {
    auto du = torch::zeros_like(w);
    for (int n = 0; n < 5; ++n)
      du[n].copy_(1.e-3 * w[n == IDN ? IDN : IPR] *
                  (n == IDN || n == IPR ? 1. : 1.e-5) *
                  torch::sin(phase + n + x + 2. * y));
    return du;
  };
  int j1 = coord->jl() + 1, j2 = coord->jl() + 4;
  double inf = std::numeric_limits<double>::infinity();
  auto& ic = block->phydro->picorr;
  bool narrow = dtype == torch::kFloat32;
  TwoSolves r;
  auto keep = [&](torch::Tensor const& t) { r.out.push_back(t.clone()); };
  // as HydroImpl::prepare_implicit. Without it the first FP64 stage allocates
  // its scratch, which drops the factors the FP32 solve has just kept
  ic->prepare(device, dtype, w.sizes(),
              narrow ? std::optional(torch::kFloat64) : std::nullopt);
  // A solve on kept factors does not read the first cell's lower block b, as
  // that cell has no row above it, but every assembly writes it. A mark put
  // there before a second solve is still there afterwards only if that solve
  // did not build a new matrix.
  double const mark = 12345.;
  auto first_lower_block = [&] {
    return ic->named_buffers(/*recurse=*/false)["b"].narrow(-1, 0, 25);
  };
  // as HydroImpl::_solve_increment: the solve, then the FP64 stage
  auto solve = [&](torch::Tensor du64, double dt, torch::Tensor base) {
    auto du = du64.to(dtype, false, /*copy=*/true);
    auto prim = w.to(dtype, false, /*copy=*/true);
    auto gamma = torch::full_like(prim[IDN], 1.4);
    if (base.defined()) first_lower_block().fill_(mark);
    ic->forward_stage(du, prim, gamma, dt, nullptr, 0., {},
                      base.defined() ? base.to(dtype) : base);
    if (base.defined())
      r.reused.push_back((first_lower_block() == mark).all().item<bool>());
    auto failed = ic->stage_failed().clone();
    if (narrow) {
      auto prim64 = w.clone();
      ic->forward_stage(du64, prim64, torch::full_like(prim64[IDN], 1.4), dt,
                        nullptr, 0., failed, base);
      ic->merge_fp64(failed);
      keep(du64);
    }
    keep(du);
    keep(ic->correction());
    keep(ic->mass_correction());
    keep(ic->col_status());
    return failed;
  };
  // the first right-hand side fails in column j1, the second one in j2
  auto first = increment(0.), second = increment(1.), base = increment(2.);
  auto bad1 = first.clone(), bad2 = second.clone();
  bad1[IPR].select(-2, j1).fill_(inf);
  bad2[IPR].select(-2, j2).fill_(inf);
  r.failed1 = solve(bad1, 40., {}).cpu();
  r.failed2 = solve(bad2, 40., base).cpu();
  EXPECT_EQ(r.failed1.sum().item<int64_t>(), 1);
  EXPECT_EQ(r.failed2.sum().item<int64_t>(), 1);
  EXPECT_TRUE(r.failed1[0][j1].item<bool>());
  EXPECT_TRUE(r.failed2[0][j2].item<bool>());
  // the factors serve one second solve: a new state and step build their own
  solve(first.clone(), 40., {});
  solve(second.clone(), 40., base);
  w[IPR].mul_(1.1);
  solve(second.clone(), 25., base);
  solve(first.clone(), 90., {});
  solve(second.clone(), 90., base);
  return r;
}

void kept_factors_case(torch::Device device) {
  for (auto dtype : {torch::kFloat32, torch::kFloat64}) {
    auto kept = two_solves(true, dtype, device);
    auto rebuilt = two_solves(false, dtype, device);
    // all second solves use the kept factors, except the third: its state and
    // step are new, with no first solve before it. The filter off keeps none.
    EXPECT_EQ(kept.reused, (std::vector<bool>{true, true, false, true}))
        << dtype;
    EXPECT_EQ(rebuilt.reused, std::vector<bool>(4, false)) << dtype;
    ASSERT_EQ(kept.out.size(), rebuilt.out.size());
    for (size_t n = 0; n < kept.out.size(); ++n)
      EXPECT_TRUE(torch::equal(torch::nan_to_num(kept.out[n]),
                               torch::nan_to_num(rebuilt.out[n])))
          << dtype << " output " << n;
    // the correction of the second solve is not trivially zero
    EXPECT_GT(
        kept.out[dtype == torch::kFloat32 ? 7 : 5].abs().max().item<double>(),
        0.);
  }
}
}  // namespace

TEST(lu_failure, second_solve_on_kept_factors_equals_a_rebuild) {
  kept_factors_case(torch::kCPU);
}

TEST(lu_failure, cuda_second_solve_on_kept_factors_equals_a_rebuild) {
  if (!snapy_cuda_test_enabled()) GTEST_SKIP() << "CPU build or no CUDA device";
  kept_factors_case(torch::kCUDA);
}
