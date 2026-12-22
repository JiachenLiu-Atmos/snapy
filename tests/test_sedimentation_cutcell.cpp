// C/C++
#include <cmath>

// external
#include <gtest/gtest.h>

// torch
#include <torch/torch.h>

// snap
#include <snap/snap.h>

#include "../src/sedimentation/sed_hydro_dispatch.hpp"

using namespace snap;

namespace {
// One column of six cells, one settling cloud (const vsed -2 by default) on
// row ICY + 1, with the EOS temperature and species energy given directly:
// the kernel takes them as inputs, so no block is needed
struct Column {
  int nc1 = 6, nvar = ICY + 2;
  torch::Tensor w, temp, energy, flux, vsed, cosine, radius, density,
      const_vsed, ids;
  SedParams p;
  explicit Column(double vsed_value = -2.) {
    auto o = torch::TensorOptions().dtype(torch::kFloat64);
    w = torch::zeros({nvar, 1, 1, nc1}, o);
    for (int i = 0; i < nc1; ++i) {
      w[IDN][0][0][i] = 1. + 0.1 * i;
      w[IVX][0][0][i] = 0.3 * i - 0.7;
      w[IVY][0][0][i] = 1.9 + 0.13 * i;
      w[IPR][0][0][i] = 1.e5 * (1. - 0.03 * i);
      w[ICY][0][0][i] = 0.01;
      w[ICY + 1][0][0][i] = 0.01 * (i + 1);
    }
    temp = torch::full({1, 1, nc1}, 280., o);
    energy = torch::zeros({2, 1, 1, nc1}, o);
    for (int i = 0; i < nc1; ++i) energy[1][0][0][i] = 2.e5 * (i + 1);
    flux = torch::zeros_like(w);
    vsed = torch::zeros({1, 1, 1, nc1}, o);
    cosine = torch::ones({1, 1}, o);
    radius = torch::zeros({1}, o);
    density = torch::zeros({1}, o);
    const_vsed = torch::full({1}, vsed_value, o);
    ids = torch::tensor({int64_t(ICY + 1)}, torch::kLong);
    p.il = 0;  // face 0 sealed (the block's lower wall), faces 1..5 active
    p.iu = nc1 - 1;
    p.grav = -1.;
    p.upper_limit = 5.e3;  // the velocity cap; 0 would clamp vsed to 0
  }
  void run(torch::Tensor open1 = {}, torch::Tensor flags = {}) {
    flux.zero_();
    vsed.zero_();
    sedimentation_flux(w, temp, energy, flux, vsed, cosine, radius, density,
                       const_vsed, ids, open1, flags, p);
  }
  double at(torch::Tensor const& t, int i) const {
    return t[0][0][i].item<double>();
  }
};
}  // namespace

// Without a geometry the kernel is the regular one: every active face takes
// its settling donor, the cell above it
TEST(sedimentation_cutcell, regular_column_settles_from_the_cell_above) {
  Column c;
  c.run();
  for (int i = 1; i < c.nc1; ++i) {
    EXPECT_EQ(c.at(c.flux[ICY + 1], i),
              -2. * c.at(c.w[IDN], i) * c.at(c.w[ICY + 1], i))
        << "face " << i;
    EXPECT_EQ(c.at(c.vsed[0], i), -2.) << "face " << i;
  }
  EXPECT_EQ(c.at(c.flux[ICY + 1], 0), 0.);
}

// An all-open geometry with no covered cell reproduces the regular kernel
// bit for bit
TEST(sedimentation_cutcell, open_geometry_is_the_regular_kernel) {
  Column plain, geom;
  plain.run();
  geom.run(torch::ones({1, 1, geom.nc1}, torch::kFloat64),
           torch::zeros({1, 1, geom.nc1}, torch::kUInt8));
  EXPECT_TRUE(torch::equal(plain.flux, geom.flux));
  EXPECT_TRUE(torch::equal(plain.vsed, geom.vsed));
}

// Terrain fills cells 0 and 1 (covered, placeholder NaN storage) and cuts
// cell 2, whose lower face is closed: settling into the terrain is sealed,
// the covered cells never donate, and the faces above are untouched
TEST(sedimentation_cutcell, closed_faces_seal_and_covered_cells_do_not_donate) {
  for (double vsed_value : {-2., 2.}) {
    SCOPED_TRACE(vsed_value);
    Column plain(vsed_value), geom(vsed_value);
    plain.run();
    auto open1 = torch::ones({1, 1, geom.nc1}, torch::kFloat64);
    auto flags = torch::zeros({1, 1, geom.nc1}, torch::kUInt8);
    open1[0][0][1] = 0.;   // between the two covered cells
    open1[0][0][2] = 0.;   // the terrain surface under cell 2
    open1[0][0][3] = 0.4;  // a partly open face stays a donor face
    flags[0][0][0] = 2;
    flags[0][0][1] = 2;
    flags[0][0][2] = 1;
    for (int i : {0, 1}) geom.w.select(-1, i).fill_(std::nan(""));
    geom.temp.select(-1, 0).fill_(std::nan(""));
    geom.energy.select(-1, 1).fill_(std::nan(""));
    geom.run(open1, flags);
    EXPECT_TRUE(geom.flux.isfinite().all().item<bool>());
    EXPECT_TRUE(geom.vsed.isfinite().all().item<bool>());
    for (int i : {0, 1, 2}) {
      EXPECT_EQ(geom.at(geom.flux[ICY + 1], i), 0.) << "face " << i;
      EXPECT_EQ(geom.at(geom.flux[IPR], i), 0.) << "face " << i;
      EXPECT_EQ(geom.at(geom.vsed[0], i), 0.) << "face " << i;
    }
    for (int i = 3; i < geom.nc1; ++i) {
      EXPECT_EQ(geom.at(geom.flux[ICY + 1], i),
                plain.at(plain.flux[ICY + 1], i))
          << "face " << i;
      EXPECT_EQ(geom.at(geom.flux[IPR], i), plain.at(plain.flux[IPR], i))
          << "face " << i;
      EXPECT_EQ(geom.at(geom.vsed[0], i), plain.at(plain.vsed[0], i))
          << "face " << i;
    }
  }
}

// A covered donor beside an open face (a degenerate geometry) is skipped
// rather than read: the face takes only its fluid donor
TEST(sedimentation_cutcell, covered_cell_beside_an_open_face_is_skipped) {
  Column geom(2.);  // rising: face i takes cell i - 1
  auto open1 = torch::ones({1, 1, geom.nc1}, torch::kFloat64);
  auto flags = torch::zeros({1, 1, geom.nc1}, torch::kUInt8);
  flags[0][0][2] = 2;
  geom.w.select(-1, 2).fill_(std::nan(""));
  geom.run(open1, flags);
  EXPECT_TRUE(geom.flux.isfinite().all().item<bool>());
  EXPECT_EQ(geom.at(geom.flux[ICY + 1], 3), 0.);  // face 3 rises from cell 2
  EXPECT_EQ(geom.at(geom.vsed[0], 3), 0.);
  EXPECT_EQ(geom.at(geom.flux[ICY + 1], 4),
            2. * geom.at(geom.w[IDN], 3) * geom.at(geom.w[ICY + 1], 3));
}

// the kernel refuses a geometry of the wrong shape, dtype or layout
TEST(sedimentation_cutcell, geometry_inputs_are_checked) {
  Column c;
  EXPECT_THROW(c.run(torch::ones({1, 1, c.nc1 + 1}, torch::kFloat64)),
               c10::Error);
  EXPECT_THROW(c.run(torch::ones({1, 1, c.nc1}, torch::kFloat32)), c10::Error);
  EXPECT_THROW(c.run({}, torch::zeros({1, 1, c.nc1}, torch::kInt32)),
               c10::Error);
  EXPECT_THROW(c.run({}, torch::zeros({1, 1, c.nc1 - 1}, torch::kUInt8)),
               c10::Error);
}
