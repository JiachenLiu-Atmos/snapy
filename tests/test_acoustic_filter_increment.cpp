// The acoustic-filter increment must be bitwise equal on one rank and two
// ranks. Run with torchrun --standalone --no-python --nproc-per-node=2.
//
// The two-rank schedule is allowed to differ from the one-rank schedule in
// how many halo layers it exchanges and in how it splits the smoothing into
// regions; neither may reach the owned cells of the increment it adds to du.
#include <snap/snap.h>
#include <unistd.h>
#include <yaml-cpp/yaml.h>

#include <cmath>
#include <fstream>
#include <iostream>
#include <map>
#include <mutex>
#include <snap/hydro/hydro.hpp>
#include <snap/mesh/mesh.hpp>
#include <string>
#include <vector>

namespace {
using namespace snap;

constexpr double gravity = -9.8;

// The case the #453 measurement used: six cubed-sphere panels, the implicit
// column solve, FP64 data and a CFL that activates the filter.
Mesh build(int processes) {
  auto cfg = YAML::Load(R"(
reference-state: {Tref: 0., Pref: 1.e5}
species:
  - {name: dry, composition: {O: 0.42, N: 1.56, Ar: 0.01}, cv_R: 2.5}
  - {name: H2O, composition: {H: 2, O: 1}, cv_R: 3.08424, u0_R: 0.}
  - {name: H2O(l), composition: {H: 2, O: 1}, cv_R: 9.070249, u0_R: -6778.6962}
reactions:
  - {equation: H2O <=> H2O(l), type: nucleation, rate-constant: {formula: h2o_bryan}}
geometry:
  type: gnomonic-equiangle
  cells: {nx1: 8, nx2: 8, nx3: 8, nghost: 3}
  bounds: {x1min: 4096., x1max: 4896., x2min_pi: -0.25, x2max_pi: 0.25,
           x3min_pi: -0.25, x3max_pi: 0.25}
distribute: {layout: cubed-sphere, nb2: 1, nb3: 1, verbose: false}
dynamics:
  reference-column: {pressure: 1.e5, temperature: [300.], mass-fractions: {H2O: [0.01]}}
  equation-of-state: {type: ideal-moist, limiter: true, density-floor: 1.e-10, pressure-floor: 1.e-10}
  reconstruct:
    vertical: {type: wenoz, scale: false, shock: false}
    horizontal: {type: wenoz, scale: false, shock: false}
  riemann-solver: {type: lmars}
  acoustic-filter: true
  precision: float64
  perturbation: true
boundary-condition:
  external: {x1-inner: reflecting, x1-outer: reflecting, x2-inner: custom,
             x2-outer: custom, x3-inner: custom, x3-outer: custom}
integration: {type: rk3, cfl: 1.2, implicit-scheme: 9, execution: eager, redo: true,
              nlim: -1, tlim: 1.e6, ncycle_out: 0}
scalar: {nvar: 5}
sedimentation: {radius: {}, density: {}, const-vsed: {H2O(l): -2.}}
forcing: {const-gravity: {grav1: -9.8}, diffusion: {nu_iso: 2., kappa_iso: 1.}}
)");
  cfg["distribute"]["blocks_per_process"] = 6 / processes;

  char path[] = "/tmp/snapy-acoustic-increment-XXXXXX";
  int fd = mkstemp(path);
  TORCH_CHECK(fd >= 0, "could not create temporary deck");
  close(fd);
  std::ofstream(path) << cfg;
  auto op = MeshOptionsImpl::from_yaml(path);
  std::remove(path);
  // Each process independently computes the in-process reference.
  auto lo = op->block()->layout();
  if (processes == 1) lo->process_rank(0).process_world_size(1);
  lo->device("cpu").backend("gloo");
  auto mesh = Mesh(op);
  auto layout = mesh->blocks.front()->get_layout();
  TORCH_CHECK(layout->has_process_group() == (processes > 1));
  TORCH_CHECK(int(mesh->blocks.size()) * processes == 6);
  TORCH_CHECK(layout->has_distributed_panels() == (processes > 1));
  // Keep Gloo's session alive between configurations on the same rendezvous.
  static std::shared_ptr<ProcessGroupContext> session;
  if (processes > 1) session = layout->comm;
  return mesh;
}

torch::Tensor uniform_dyes() {
  return torch::arange(1, 5, torch::kFloat64).view({4, 1, 1, 1}) / 16.;
}

MeshVariables initial(Mesh mesh) {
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
    auto y = line(co->ix3() - co->nghost(), co->nc3()).view({-1, 1, 1});
    auto layout = block->get_layout();
    auto panel = layout->panel_of(block->options->layout()->rank());
    auto phase = 1.21 * x - .73 * y + .59 * panel + .007 * z;
    auto p = 1.e5 * torch::exp(gravity * z / (289. * 300.));
    w[IDN].copy_(p / (289. * 300.));
    w[IPR].copy_(p + 100. * phase.sin());
    w[IVX].copy_(.4 * phase.cos());
    w[IVY].copy_(.5 * (.8 * phase).sin());
    w[IVZ].copy_(.3 * (.5 * phase).cos());
    w[ICY].copy_(.01 + .0002 * phase.cos());
    w[ICY + 1].copy_(.001 + .0001 * phase.sin());
    auto dye = (.02 + .01 * phase.sin()).unsqueeze(0);
    state[i]["scalar_r"] = torch::cat(
        {dye, uniform_dyes().expand({4, co->nc3(), co->nc2(), co->nc1()})});
    state[i]["hydro_w"] = w;
  }
  mesh->initialize(state);
  return state;
}

// One filter increment per block per RK stage, taken from the seam.
struct Captured {
  std::mutex mutex;
  std::map<MeshBlockImpl const*, std::vector<torch::Tensor>> hydro, tracer;
};

// Assemble the owned cells of one captured stage in global order.
torch::Tensor assemble(
    Mesh mesh,
    std::map<MeshBlockImpl const*, std::vector<torch::Tensor>> const &captured,
    int stage, int nvar) {
  auto layout = mesh->blocks.front()->get_layout();
  auto shape = mesh->blocks.front()->pcoord->options;
  auto result = torch::zeros({nvar, 6, shape->global_nx3(), shape->global_nx2(),
                              shape->global_nx1()},
                             torch::kFloat64);
  for (auto const &block : mesh->blocks) {
    auto co = block->pcoord->options;
    auto plane = layout->panel_of(block->options->layout()->rank());
    auto dst = result.select(1, plane)
                   .narrow(1, co->ix3(), co->nx3())
                   .narrow(2, co->ix2(), co->nx2())
                   .narrow(3, co->ix1(), co->nx1());
    auto const &rows = captured.at(block.get());
    TORCH_CHECK(stage < int(rows.size()), "no stage ", stage, " increment");
    dst.copy_(rows[stage].index(
        block->part({0, 0, 0}, PartOptions().exterior(false))));
  }
  if (layout->has_process_group()) {
    std::vector<torch::Tensor> payload{result};
    layout->comm->allreduce(payload, c10d::ReduceOp::SUM);
    result = payload[0];
  }
  TORCH_CHECK(result.isfinite().all().item<bool>());
  return result;
}

// Advance one full RK3 cycle and return the owned increment of every stage.
std::pair<std::vector<torch::Tensor>, std::vector<torch::Tensor>> increments(
    int processes) {
  auto mesh = build(processes);
  auto state = initial(mesh);
  mesh->set_cycle(1);
  auto dt = mesh->max_time_step(state);
  TORCH_CHECK(dt > 0. && std::isfinite(dt));
  TORCH_CHECK(mesh->blocks.front()->pintg->stages.size() == 3);

  Captured cap;
  acoustic_filter_capture() = [&cap](MeshBlockImpl const *block,
                                     torch::Tensor const &change,
                                     torch::Tensor const &tracer) {
    std::lock_guard<std::mutex> lock(cap.mutex);
    cap.hydro[block].push_back(change.clone());
    if (tracer.defined()) cap.tracer[block].push_back(tracer.clone());
  };
  for (int s = 0; s < 3; ++s) mesh->forward(state, dt, s);
  acoustic_filter_capture() = nullptr;
  TORCH_CHECK(mesh->check_redo(state) == 0, "unexpected RK3 retry");
  for (auto const &block : mesh->blocks) {
    TORCH_CHECK(cap.hydro.at(block.get()).size() == 3,
                "expected one increment per stage per block");
  }

  int nv = cap.hydro.begin()->second.front().size(0);
  int nt = cap.tracer.empty() ? 0 : cap.tracer.begin()->second.front().size(0);
  std::vector<torch::Tensor> hydro, tracer;
  for (int s = 0; s < 3; ++s) {
    hydro.push_back(assemble(mesh, cap.hydro, s, nv));
    if (nt) tracer.push_back(assemble(mesh, cap.tracer, s, nt));
  }
  return {hydro, tracer};
}

// Report every difference, then demand bitwise equality.
bool require_equal(torch::Tensor const &local, torch::Tensor const &split,
                   char const *what) {
  auto diff = (local - split).abs();
  auto flat = diff.flatten();
  auto nz = torch::nonzero(flat).flatten();
  auto total = flat.size(0);
  if (nz.size(0) == 0) {
    if (!get_rank())
      std::cout << "PASS " << what << ": bitwise equal (" << total
                << " elements)" << std::endl;
    return true;
  }
  if (!get_rank()) {
    auto worst = nz[flat.index_select(0, nz).argmax().item<int64_t>()]
                     .item<int64_t>();
    std::cout << "FAIL " << what << ": " << nz.size(0) << " of " << total
              << " elements differ, max |d| = " << flat[worst].item<double>()
              << std::endl;
    auto sizes = local.sizes();
    int64_t k1 = sizes[4], k2 = sizes[3], k3 = sizes[2];
    int64_t i1 = worst % k1, i2 = (worst / k1) % k2;
    int64_t i3 = (worst / (k1 * k2)) % k3;
    int64_t panel = (worst / (k1 * k2 * k3)) % sizes[1];
    int64_t row = worst / (k1 * k2 * k3 * sizes[1]);
    std::cout << "  largest at row " << row << " panel " << panel << " k3="
              << i3 << " k2=" << i2 << " k1=" << i1 << std::endl;
    auto rows = diff.flatten(1);
    auto counts = (rows > 0.).sum(1);
    auto maxima = rows.amax(1);
    for (int r = 0; r < counts.size(0); ++r) {
      if (counts[r].item<int64_t>() == 0) continue;
      std::cout << "  row " << r << ": " << counts[r].item<int64_t>()
                << " elements, max |d| = " << maxima[r].item<double>()
                << std::endl;
    }
  }
  return false;
}
}  // namespace

int main(int argc, char **argv) {
  torch::set_num_threads(1);
  torch::set_num_interop_threads(1);
  TORCH_CHECK(argc == 1, "no arguments");
  TORCH_CHECK(get_world_size() == 1 || get_world_size() == 2,
              "run with one or two ranks");
  bool ok = true;

  if (get_world_size() == 1) {
    // One rank: the seam must fire once per block per stage and repeat.
    auto a = increments(1);
    auto b = increments(1);
    for (int s = 0; s < 3; ++s) {
      std::string what =
          "stage " + std::to_string(s) + " hydro increment, one rank twice";
      ok &= require_equal(a.first[s], b.first[s], what.c_str());
    }
    for (size_t s = 0; s < a.second.size(); ++s) {
      std::string what =
          "stage " + std::to_string(s) + " tracer increment, one rank twice";
      ok &= require_equal(a.second[s], b.second[s], what.c_str());
    }
    TORCH_CHECK(ok, "the one-rank increment does not repeat bitwise");
    return 0;
  }

  auto local = increments(1);
  auto split = increments(2);
  for (int s = 0; s < 3; ++s) {
    std::string what = "stage " + std::to_string(s) +
                       " hydro increment, one rank vs two ranks";
    ok &= require_equal(local.first[s], split.first[s], what.c_str());
  }
  for (size_t s = 0; s < local.second.size(); ++s) {
    std::string what = "stage " + std::to_string(s) +
                       " tracer increment, one rank vs two ranks";
    ok &= require_equal(local.second[s], split.second[s], what.c_str());
  }
  TORCH_CHECK(ok, "the acoustic-filter increment is not bitwise equal on one "
                  "rank and two ranks");
  return 0;
}
