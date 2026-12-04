// A cubed-sphere block with cut cells that runs above cfl 0.30 logs one
// warning per process (snapy #376 F7b, follow-up snapy #401). The warning
// only logs: it changes no time step, state or control flow. Cartesian cut
// cells and an all-fluid sphere geometry never log it.
//
// Every case runs in this one process, in this order, because the warning
// is process-wide: once it is logged, no later run logs it again.
#include <fcntl.h>
#include <gtest/gtest.h>
#include <unistd.h>

#include <cstdio>
#include <fstream>
#include <functional>
#include <iostream>
#include <snap/coord/cubed_sphere_utils.hpp>
#include <snap/eb/geometry.hpp>
#include <snap/mesh/mesh.hpp>
#include <sstream>
#include <string>

namespace {
using namespace snap;

// The worker threads of a multi-block mesh use the default warning handler,
// which writes to stderr. Run f with file descriptor 2 sent to a file in the
// working directory, and count the warnings there by their issue link.
int count_warnings(std::function<void()> const& f) {
  char const* path = "test_eb_sphere_cfl_warning.stderr";
  struct Redirect {
    int saved;
    explicit Redirect(char const* path) : saved(dup(2)) {
      std::fflush(stderr);
      int fd = open(path, O_CREAT | O_TRUNC | O_WRONLY, 0644);
      dup2(fd, 2);
      close(fd);
    }
    ~Redirect() {
      std::cerr.flush();
      std::fflush(stderr);
      dup2(saved, 2);
      close(saved);
    }
  };
  {
    Redirect redirect(path);
    f();
  }
  std::ifstream in(path);
  std::stringstream text;
  text << in.rdbuf();
  in.close();
  std::remove(path);
  std::string const s = text.str(),
                    key = "https://github.com/chengcli/snapy/issues/401";
  int n = 0;
  for (auto at = s.find(key); at != std::string::npos;
       at = s.find(key, at + key.size()))
    ++n;
  return n;
}

void advance(Mesh& m, MeshVariables& vars, int steps) {
  double dt = m->max_time_step(vars);
  for (int n = 0; n < steps; ++n)
    for (size_t s = 0; s < m->blocks[0]->pintg->stages.size(); ++s)
      m->forward(vars, dt, s);
}

// Six blocks, one per panel, over a sloped floor at radius 10 + h (r0 +
// tilt x) in 8 radial layers (the test_eb_sphere_slope geometry).
// With r0 < 0 the floor lies below the shell and no cell is cut.
int sphere_run(double cfl, double r0, int steps) {
  auto o = MeshOptionsImpl::from_yaml("test_eb_sphere_transport.yaml");
  double x1max = 10.5, h = x1max - 10.;
  o->block()->intg()->cfl(cfl);
  o->block()->coord()->global_nx1(8).nx1(8).x1max(x1max).global_x1max(x1max);
  o->block()->coord()->global_nx2(8).nx2(8).global_nx3(8).nx3(8);
  Mesh m(o);
  MeshVariables vars;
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
          a[k][j][i] = c->x1f[i].item<double>() - 10. - h * (r0 + 0.2 * u.x);
      }
    block->set_embedded_boundary(EBGeometry::from_cubed_sphere_level_set(
        phi, c->x1f, c->x2f, c->x3f, p));
    auto w = torch::zeros_like(block->phydro->named_buffers()["D"]);
    w[IDN].fill_(1.);
    w[IPR].fill_(1.);
    vars.push_back({{"hydro_w", w},
                    {"scalar_r", torch::full_like(w.narrow(0, 0, 1), 0.17)}});
  }
  return count_warnings([&] {
    m->initialize(vars);
    advance(m, vars, steps);
  });
}

// Two Cartesian blocks with small cut cells on both sides of their seam.
int cartesian_run(double cfl, int steps) {
  auto b = MeshBlockOptionsImpl::from_yaml("test_eb_transport.yaml");
  b->intg()->cfl(cfl);
  b->layout()->px(2);
  auto opts = MeshOptionsImpl::create();
  opts->block(b);
  opts->blocks_per_process(2);
  Mesh m(opts);
  MeshVariables vars;
  for (auto& block : m->blocks) {
    auto c = block->pcoord;
    auto nodes = torch::meshgrid({c->x3f, c->x2f, c->x1f}, "ij");
    block->set_embedded_boundary(EBGeometry::from_level_set(
        nodes[2] + 0.3 * nodes[1] - 0.41, c->x1f, c->x2f, c->x3f));
    auto w = torch::zeros({5, c->x3v.size(0), c->x2v.size(0), c->x1v.size(0)},
                          c->x1f.options());
    w[IDN].fill_(1.);
    w[IPR].fill_(1.);
    vars.push_back({{"hydro_w", w},
                    {"scalar_r", torch::full_like(w.narrow(0, 0, 1), 0.23)}});
  }
  return count_warnings([&] {
    m->initialize(vars);
    advance(m, vars, steps);
  });
}

TEST(SphereCutCellCfl, warns_once_per_process_above_0_30) {
  // Not on the Cartesian path, nor without a sphere cut cell, nor at or
  // below 0.30.
  EXPECT_EQ(cartesian_run(0.36, 3), 0);
  EXPECT_EQ(sphere_run(0.36, -1., 3), 0);
  EXPECT_EQ(sphere_run(0.24, 0.3, 3), 0);
  EXPECT_EQ(sphere_run(0.30, 0.3, 3), 0);
  // Six cut blocks, two stages per step, three steps: logged exactly once.
  EXPECT_EQ(sphere_run(0.36, 0.3, 3), 1);
  // A second run in the same process does not log it again.
  EXPECT_EQ(sphere_run(0.36, 0.3, 3), 0);
}
}  // namespace
