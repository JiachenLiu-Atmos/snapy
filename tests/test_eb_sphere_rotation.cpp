#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <snap/coord/cubed_sphere_utils.hpp>
#include <snap/eb/geometry.hpp>
#include <snap/eb/sphere_transport.hpp>
#include <snap/mesh/mesh.hpp>

// The 90-degree rotations about global z and x map the cubed sphere onto
// itself. Rotating the embedded boundary and the initial state together must
// rotate the solution: every cut cell of the rotated run, mapped back, must
// match the reference run to rounding.
namespace {
using namespace snap;
using Mat = std::array<std::array<double, 3>, 3>;

const Mat kIdentity{{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}};
const Mat kRotZ{{{0, -1, 0}, {1, 0, 0}, {0, 0, 1}}};
const Mat kRotX{{{1, 0, 0}, {0, 0, -1}, {0, 1, 0}}};

Vec3 back(const Mat& r, double x, double y, double z) {  // R^T v
  return {r[0][0] * x + r[1][0] * y + r[2][0] * z,
          r[0][1] * x + r[1][1] * y + r[2][1] * z,
          r[0][2] * x + r[1][2] * y + r[2][2] * z};
}

// The vertical plane and pressure ramp of test_eb_sphere_transport on its
// N=12 shell, both evaluated at R^T x.
struct RotatedRun {
  Mesh m;
  MeshVariables vars;
  explicit RotatedRun(const Mat& r) : m(make()) {
    for (auto& block : m->blocks) {
      auto c = block->pcoord;
      auto l = block->get_layout();
      int p = std::get<2>(l->loc_of(l->options->rank()));
      auto phi = torch::empty({c->x3f.numel(), c->x2f.numel(), c->x1f.numel()},
                              torch::kFloat64);
      auto values = phi.accessor<double, 3>();
      for (int k = 0; k < phi.size(0); ++k)
        for (int j = 0; j < phi.size(1); ++j) {
          auto x = cs_ab_to_xyz(CS_FACE_NAMES[p], c->x2f[j].item<double>(),
                                c->x3f[k].item<double>());
          auto u = back(r, x.x, x.y, x.z);
          for (int i = 0; i < phi.size(2); ++i)
            values[k][j][i] = u.x - u.y + 0.12 * u.z - 0.075;
        }
      auto g = EBGeometry::from_cubed_sphere_level_set(phi, c->x1f, c->x2f,
                                                       c->x3f, p);
      block->set_embedded_boundary(g);
      auto w = torch::zeros_like(block->phydro->named_buffers()["D"]);
      w[IDN].fill_(1.);
      auto x = r[0][0] * g.cell_centroid[0] + r[1][0] * g.cell_centroid[1] +
               r[2][0] * g.cell_centroid[2];
      w[IPR] = 1. + 0.03 * x / 11.0;
      vars.push_back({{"hydro_w", w},
                      {"scalar_r", torch::full_like(w.narrow(0, 0, 1), 0.17)}});
    }
    m->initialize(vars);
  }
  static Mesh make() {
    auto o = MeshOptionsImpl::from_yaml("test_eb_sphere_transport.yaml");
    o->block()->layout()->px(1).py(1);
    o->blocks_per_process(6 / o->block()->layout()->process_world_size());
    return Mesh(o);
  }
  void advance(double dt) {
    for (size_t stage = 0; stage < m->blocks[0]->pintg->stages.size(); ++stage)
      m->forward(vars, dt, stage);
    ASSERT_EQ(m->check_redo(vars), 0);
  }
  // [panel, row, k, j, i]: conserved rows with Cartesian momentum, tracer,
  // then the cut-cell flag.
  torch::Tensor owned() {
    std::vector<torch::Tensor> out(6);
    for (size_t i = 0; i < vars.size(); ++i) {
      auto b = m->blocks[i];
      auto g = b->eb_geometry();
      auto u = torch::cat({vars[i].at("hydro_u"), vars[i].at("scalar_s"),
                           g->flags.to(torch::kFloat64).unsqueeze(0)});
      auto mom = u.narrow(0, IVX, 3);
      mom.copy_(sphere_momentum_to_cart(*b, mom));
      out[g->panel] =
          u.index(b->part({0, 0, 0}, PartOptions().exterior(false)));
    }
    return torch::stack(out);
  }
};

// Largest cut-cell difference after mapping the rotated run back by R^T.
double mismatch(torch::Tensor ref, torch::Tensor rot, const Mat& r, int& cut) {
  const int flag = ref.size(1) - 1, n = ref.size(3);
  auto R = ref.accessor<double, 5>(), S = rot.accessor<double, 5>();
  auto center = [&](int p, int k, int j) {
    return cs_ab_to_xyz(CS_FACE_NAMES[p], -M_PI / 4 + (j + 0.5) * M_PI / 2 / n,
                        -M_PI / 4 + (k + 0.5) * M_PI / 2 / n);
  };
  double worst = 0;
  cut = 0;
  for (int p = 0; p < 6; ++p)
    for (int k = 0; k < n; ++k)
      for (int j = 0; j < n; ++j) {
        auto c = center(p, k, j);
        auto x = back(r, c.x, c.y, c.z);
        int q0 = -1, k0 = -1, j0 = -1;
        for (int q = 0; q < 6; ++q)
          for (int kk = 0; kk < n; ++kk)
            for (int jj = 0; jj < n; ++jj) {
              auto e = center(q, kk, jj);
              if (std::hypot(e.x - x.x, e.y - x.y, e.z - x.z) < 1e-12)
                q0 = q, k0 = kk, j0 = jj;
            }
        EXPECT_GE(q0, 0) << "rotation does not map the cubed sphere to itself";
        if (q0 < 0) return INFINITY;
        for (int i = 0; i < ref.size(4); ++i) {
          EXPECT_EQ(S[p][flag][k][j][i], R[q0][flag][k0][j0][i]);
          if (R[q0][flag][k0][j0][i] != 1) continue;
          ++cut;
          auto m = back(r, S[p][IVX][k][j][i], S[p][IVY][k][j][i],
                        S[p][IVZ][k][j][i]);
          double moved[] = {m.x, m.y, m.z};
          for (int v = 0; v < flag; ++v) {
            double a =
                (v >= IVX && v <= IVZ) ? moved[v - IVX] : S[p][v][k][j][i];
            worst = std::max(worst, std::abs(a - R[q0][v][k0][j0][i]));
          }
        }
      }
  return worst;
}

TEST(SphereEmbeddedTransport,
     vertical_plane_is_equivariant_under_cube_rotations) {
  // Without tie-aware neighborhoods, rounding chose between mirror-image
  // redistribution neighbors and one step differed by 4e-3 in total energy.
  RotatedRun reference(kIdentity), about_z(kRotZ), about_x(kRotX);
  for (auto* run : {&reference, &about_z, &about_x}) run->advance(0.03);
  auto ref = reference.owned();
  for (auto [name, run, r] : {std::tuple{"z", &about_z, kRotZ},
                              std::tuple{"x", &about_x, kRotX}}) {
    int cut = 0;
    double worst = mismatch(ref, run->owned(), r, cut);
    EXPECT_EQ(cut, 210) << name;
    EXPECT_LE(worst, 1e-12) << "rotation about " << name;
    printf("rotation about %s: %d cut cells, max cut-cell mismatch %.3e\n",
           name, cut, worst);
  }
}
}  // namespace
