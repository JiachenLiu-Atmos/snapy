// The acoustic-filter increment must be bitwise equal on one rank and two
// ranks. Run with torchrun --standalone --no-python --nproc-per-node=2.
//
// The two-rank schedule is allowed to differ from the one-rank schedule in
// how many halo layers it exchanges and in how it splits the smoothing into
// regions; neither may reach the owned cells of the increment it adds to du.
//
// --case rounding, one rank: a rounding-size change of the initial pressure
// must stay at rounding size over five cycles (#469).
// --case trace_cloud: with dynamics.perturbation off, a cloud far below the
// rounding level of the cell's mass must not change the pressure (#469).
// --case trace_donor: the library's kernel must give the same transfer with
// and without a rounding-level cloud, in FP64 and FP32.
// All run on the device named by DEVICE and exit with 125 without CUDA.
#include <snap/snap.h>
#include <unistd.h>
#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <mutex>
#include <snap/hydro/hydro.hpp>
#include <snap/mesh/mesh.hpp>
#include <string>
#include <type_traits>
#include <vector>

// after torch, which it needs
#include <snap/hydro/acoustic_filter_dispatch.hpp>

#include "cuda_test_gate.hpp"

namespace {
using namespace snap;

constexpr double gravity = -9.8;

// The case the #453 measurement used: six cubed-sphere panels, the implicit
// column solve, FP64 data and a CFL that activates the filter.
Mesh build(int processes, torch::Device device = torch::kCPU,
           bool perturbation = true) {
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
  if (!perturbation) {
    cfg["dynamics"]["perturbation"] = false;
    cfg["dynamics"].remove("reference-column");
  }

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
  lo->device(device.is_cuda() ? "cuda" : "cpu").backend("gloo");
  if (device.is_cuda()) lo->device_id(0);
  auto mesh = Mesh(op);
  if (device.is_cuda()) mesh->to(device, torch::kFloat64);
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

// nudge is a relative change of the initial pressure, with a varying sign.
// A nonnegative trace replaces the cloud: this share in every fifth cell
// along each axis, none in the others.
MeshVariables initial(Mesh mesh, double nudge = 0., double trace = -1.) {
  MeshVariables state(mesh->blocks.size());
  for (size_t i = 0; i < state.size(); ++i) {
    auto block = mesh->blocks[i];
    auto co = block->pcoord->options;
    auto w = torch::zeros({ICY + 2, co->nc3(), co->nc2(), co->nc1()},
                          torch::kFloat64);
    auto device = block->pcoord->x1v.device();
    auto z = block->pcoord->x1v.cpu().view({1, 1, -1}) - co->global_x1min();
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
    if (nudge) w[IPR].mul_(1. + nudge * (7. * phase).sin().sign());
    w[IVX].copy_(.4 * phase.cos());
    w[IVY].copy_(.5 * (.8 * phase).sin());
    w[IVZ].copy_(.3 * (.5 * phase).cos());
    w[ICY].copy_(.01 + .0002 * phase.cos());
    w[ICY + 1].copy_(.001 + .0001 * phase.sin());
    if (trace >= 0.) {
      auto cell = x + y + line(0, co->nc1()).view({1, 1, -1}) + panel;
      w[ICY + 1].copy_(trace * (cell.remainder(5.) == 0.));
    }
    auto dye = (.02 + .01 * phase.sin()).unsqueeze(0);
    state[i]["scalar_r"] = torch::cat(
        {dye, uniform_dyes().expand({4, co->nc3(), co->nc2(), co->nc1()})});
    state[i]["scalar_r"] = state[i]["scalar_r"].to(device);
    state[i]["hydro_w"] = w.to(device);
  }
  mesh->initialize(state);
  return state;
}

// One filter increment per block per RK stage, taken from the seam.
struct Captured {
  std::mutex mutex;
  std::map<MeshBlockImpl const *, std::vector<torch::Tensor>> hydro, tracer;
};

// Assemble the owned cells of one captured stage in global order.
torch::Tensor assemble(
    Mesh mesh,
    std::map<MeshBlockImpl const *, std::vector<torch::Tensor>> const &captured,
    int stage, int nvar) {
  auto layout = mesh->blocks.front()->get_layout();
  auto shape = mesh->blocks.front()->pcoord->options;
  auto result = torch::zeros(
      {nvar, 6, shape->global_nx3(), shape->global_nx2(), shape->global_nx1()},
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
    auto worst =
        nz[flat.index_select(0, nz).argmax().item<int64_t>()].item<int64_t>();
    std::cout << "FAIL " << what << ": " << nz.size(0) << " of " << total
              << " elements differ, max |d| = " << flat[worst].item<double>()
              << std::endl;
    auto sizes = local.sizes();
    int64_t k1 = sizes[4], k2 = sizes[3], k3 = sizes[2];
    int64_t i1 = worst % k1, i2 = (worst / k1) % k2;
    int64_t i3 = (worst / (k1 * k2)) % k3;
    int64_t panel = (worst / (k1 * k2 * k3)) % sizes[1];
    int64_t row = worst / (k1 * k2 * k3 * sizes[1]);
    std::cout << "  largest at row " << row << " panel " << panel
              << " k3=" << i3 << " k2=" << i2 << " k1=" << i1 << std::endl;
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

// The owned pressure of every block after each of five RK3 cycles.
std::vector<torch::Tensor> pressures(torch::Device device, bool perturbation,
                                     double nudge, double trace = -1.) {
  auto mesh = build(1, device, perturbation);
  TORCH_CHECK(mesh->blocks.front()->phydro->options->perturbation() ==
              perturbation);
  auto state = initial(mesh, nudge, trace);
  if (trace > 0.) {
    auto cloud = state[0]["hydro_w"][ICY + 1].max().item<double>();
    TORCH_CHECK(cloud > .5 * trace && cloud < 2. * trace, "cloud ", cloud);
  }
  std::vector<torch::Tensor> result;
  for (int cycle = 1; cycle <= 5; ++cycle) {
    mesh->set_cycle(cycle);
    auto dt = mesh->max_time_step(state);
    for (int s = 0; s < 3; ++s) mesh->forward(state, dt, s);
    TORCH_CHECK(mesh->check_redo(state) == 0, "unexpected RK3 retry");
    std::vector<torch::Tensor> rows;
    TORCH_CHECK(state[0]["hydro_w"].device().type() == device.type());
    for (size_t i = 0; i < state.size(); ++i)
      rows.push_back(state[i]["hydro_w"][IPR].index(mesh->blocks[i]->part(
          {0, 0, 0}, PartOptions().exterior(false).ndim(3))));
    result.push_back(torch::stack(rows).cpu().clone());
  }
  return result;
}

// The largest pressure difference over the five cycles.
double largest(std::vector<torch::Tensor> const &a,
               std::vector<torch::Tensor> const &b) {
  double worst = 0.;
  for (size_t c = 0; c < a.size(); ++c) {
    TORCH_CHECK(a[c].isfinite().all().item<bool>());
    TORCH_CHECK(b[c].isfinite().all().item<bool>());
    auto d = (a[c] - b[c]).abs().max().item<double>();
    std::cout << "cycle " << c + 1 << " max |dp| = " << d << " Pa" << std::endl;
    worst = std::max(worst, d);
  }
  return worst;
}

// The cloud evaporates in the first cycle and leaves residues of about
// 1e-19 in cells that rounding selects. They must not steer the filter.
void rounding(torch::Device device) {
  auto worst =
      largest(pressures(device, true, 0.),
              pressures(device, true, std::numeric_limits<double>::epsilon()));
  TORCH_CHECK(worst > 0., "the initial pressure change was lost");
  TORCH_CHECK(worst < 1.e-6, "a rounding-size change grew to ", worst, " Pa");
}

// The full state holds the cloud itself here, not a departure. A few cells
// lose all of theirs within a stage, which must not close them as donors.
void trace_cloud(torch::Device device) {
  auto worst = largest(pressures(device, false, 0., 0.),
                       pressures(device, false, 0., 1.e-19));
  TORCH_CHECK(worst < 1.e-6, "a trace cloud moved the pressure by ", worst,
              " Pa");
}

// Eight owned donors with cloud y and increment d inside a ghost layer that
// only receives. Returns the available mass, then what each donor gives of
// total mass, dry air, energy, vapor and cloud, for a request of r.
template <typename Real>
torch::Tensor donate(double y, double d, double r, torch::Device device) {
  using Op = AcousticFilter<Real>;
  constexpr int n = 4, cells = n * n * n, nv = ICY + 2;
  torch::TensorOptions like(device);
  like = like.dtype(std::is_same_v<Real, float> ? torch::kFloat32
                                                : torch::kFloat64);
  torch::Tensor cv = torch::tensor({717.5, 1423., 4186.}, like);
  torch::Tensor gas = torch::tensor({287., 462., 0.}, like);
  torch::Tensor offset = torch::tensor({0., 24000., -3.1e6}, like);
  torch::Tensor w = torch::zeros({nv, cells}, like), du = torch::zeros_like(w);
  torch::Tensor change = torch::zeros_like(w), mass = torch::zeros_like(w[0]);
  torch::Tensor packet = torch::zeros({nv + 3, cells}, like);
  w[IDN].fill_(1.);
  w[IPR].fill_(1.e5);
  w[ICY].fill_(.01);
  w[ICY + 1].fill_(y);
  du[ICY + 1].fill_(d);
  packet[nv + 1].fill_(1.);
  Op op{w.data_ptr<Real>(),
        du.data_ptr<Real>(),
        cv.data_ptr<Real>(),
        gas.data_ptr<Real>(),
        offset.data_ptr<Real>(),
        packet.data_ptr<Real>(),
        change.data_ptr<Real>(),
        mass.data_ptr<Real>(),
        nullptr,
        nullptr,
        2,
        2,
        2,
        1,
        nv,
        n,
        n * n,
        cells,
        Real(1)};
  auto launch = [&](typename Op::Pass pass) {
    if constexpr (std::is_same_v<Real, float>)
      at::native::call_acoustic_filter_float(device.type(), w, op, pass);
    else
      at::native::call_acoustic_filter_double(device.type(), w, op, pass);
  };
  launch(Op::project);
  auto owned = packet[IPR].ne(0.);  // only these cells have an enthalpy
  packet[IDN].copy_(owned * r);
  launch(Op::transfer);
  auto rows = torch::stack({packet[nv], mass, change[IDN], change[IPR],
                            change[ICY], change[ICY + 1]});
  TORCH_CHECK(rows.device().type() == device.type());
  return rows.cpu().masked_select(owned.cpu()).view({6, 8}).to(torch::kFloat64);
}

template <typename Real>
void trace_donor(torch::Device device) {
  constexpr double eps = std::numeric_limits<Real>::epsilon();
  constexpr double tiny = std::numeric_limits<double>::epsilon();
  torch::Tensor empty = donate<Real>(0., -1.e-18, 1.e-3, device);
  torch::Tensor trace = donate<Real>(2.e-19, -1.e-18, 1.e-3, device);
  std::cout << device << (eps > tiny ? " FP32" : " FP64")
            << " available: no cloud " << empty[0].min().item<double>()
            << ", residue " << trace[0].min().item<double>() << std::endl;
  TORCH_CHECK((empty[0] == 1.).all().item<bool>());
  TORCH_CHECK((empty[1] < 0.).all().item<bool>(), "no transfer");
  TORCH_CHECK((trace[0] > .99).all().item<bool>(), "a residue closes a donor");
  torch::Tensor given = empty.slice(0, 1, 5);
  TORCH_CHECK(((trace.slice(0, 1, 5) - given).abs() <= 8 * eps * given.abs())
                  .all()
                  .item<bool>(),
              "a residue changes the transfer");
  // A nearly drained species stays nonnegative on both sides of the threshold.
  for (double y : {tiny / 2, 4 * tiny, 5.e-10, .01}) {
    torch::Tensor gives = donate<Real>(y, -.999 * y, 1., device)[5];
    TORCH_CHECK((gives + (1. - .999) * y >= -eps * y).all().item<bool>(),
                "negative cloud from ", y);
  }
  // A thin real cloud limits its donor in both precisions.
  torch::Tensor thin = donate<Real>(5.e-10, -4.5e-10, 1., device)[0];
  TORCH_CHECK(((thin - .1).abs() < 16 * eps).all().item<bool>(), thin);
}
}  // namespace

int main(int argc, char **argv) {
  torch::set_num_threads(1);
  torch::set_num_interop_threads(1);
  if (argc == 3 && std::string(argv[1]) == "--case") {
    std::string name = argv[2];
    TORCH_CHECK(
        name == "rounding" || name == "trace_cloud" || name == "trace_donor",
        "no case ", name);
    TORCH_CHECK(get_world_size() == 1, "run one case with one rank");
    auto wanted = std::getenv("DEVICE");
    auto device = torch::Device(wanted ? wanted : "cpu");
    if (device.is_cuda() && !snapy_cuda_test_enabled()) {
      std::cout << "SKIP: no CUDA build or device" << std::endl;
      return 125;
    }
    if (name == "rounding") {
      rounding(device);
    } else if (name == "trace_cloud") {
      trace_cloud(device);
    } else {
      trace_donor<double>(device);
      trace_donor<float>(device);
    }
    return 0;
  }
  TORCH_CHECK(argc == 1, "usage: ", argv[0],
              " [--case rounding|trace_cloud|trace_donor]");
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
  TORCH_CHECK(ok,
              "the acoustic-filter increment is not bitwise equal on one "
              "rank and two ranks");
  return 0;
}
