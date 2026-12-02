// C/C++
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <vector>

// external
#include <gtest/gtest.h>

// torch
#include <torch/torch.h>

// fvm
#include <snap/recon/reconstruct.hpp>

// tests
#include "device_testing.hpp"
#include "interp_simple.hpp"
#include "make_interp.hpp"

using namespace snap;

TEST_P(DeviceTest, interp_plm) {
  double phim1 = 1.0;
  double phi = 2.0;
  double phip1 = 3.0;
  double result = interp_plm(phim1, phi, phip1);
  double expected_result = 1.5;
  EXPECT_NEAR(result, expected_result, 1.E-10);
}

TEST_P(DeviceTest, interp_plm_torch1) {
  auto interp = make_interp("plm");
  interp->to(device, dtype);

  for (int i = 0; i < 10; ++i) {
    torch::Tensor phi = torch::randn({3}, torch::device(device).dtype(dtype));
    if (dtype == torch::kFloat32) {
      auto result1l = interp_plm(phi[0].item<float>(), phi[1].item<float>(),
                                 phi[2].item<float>());
      auto result1r = interp_plm(phi[2].item<float>(), phi[1].item<float>(),
                                 phi[0].item<float>());

      auto [resultl, resultr] = interp->forward(phi, 0);

      EXPECT_NEAR(result1l, resultl.item<float>(), 2.E-6);
      EXPECT_NEAR(result1r, resultr.item<float>(), 2.E-6);
    } else {
      auto result1l = interp_plm(phi[0].item<double>(), phi[1].item<double>(),
                                 phi[2].item<double>());
      auto result1r = interp_plm(phi[2].item<double>(), phi[1].item<double>(),
                                 phi[0].item<double>());

      auto [resultl, resultr] = interp->forward(phi, 0);
      EXPECT_NEAR(result1l, resultl.item<double>(), 1.E-6);
      EXPECT_NEAR(result1r, resultr.item<double>(), 1.E-6);
    }
  }
}

TEST_P(DeviceTest, interp_plm_torch2) {
  auto interp = make_interp("plm");
  interp->to(device, dtype);

  for (int i = 0; i < 10; ++i) {
    torch::Tensor phi =
        torch::randn({2, 3}, torch::device(device).dtype(dtype));
    if (dtype == torch::kFloat32) {
      auto result1l =
          interp_plm(phi[0][0].item<float>(), phi[0][1].item<float>(),
                     phi[0][2].item<float>());
      auto result1r =
          interp_plm(phi[0][2].item<float>(), phi[0][1].item<float>(),
                     phi[0][0].item<float>());
      auto result2l =
          interp_plm(phi[1][0].item<float>(), phi[1][1].item<float>(),
                     phi[1][2].item<float>());
      auto result2r =
          interp_plm(phi[1][2].item<float>(), phi[1][1].item<float>(),
                     phi[1][0].item<float>());

      auto [resultl, resultr] = interp->forward(phi, 1);

      EXPECT_NEAR(result1l, resultl[0].item<float>(), 2.E-6);
      EXPECT_NEAR(result1r, resultr[0].item<float>(), 2.E-6);

      EXPECT_NEAR(result2l, resultl[1].item<float>(), 2.E-6);
      EXPECT_NEAR(result2r, resultr[1].item<float>(), 2.E-6);
    } else {
      auto result1l =
          interp_plm(phi[0][0].item<double>(), phi[0][1].item<double>(),
                     phi[0][2].item<double>());
      auto result1r =
          interp_plm(phi[0][2].item<double>(), phi[0][1].item<double>(),
                     phi[0][0].item<double>());
      auto result2l =
          interp_plm(phi[1][0].item<double>(), phi[1][1].item<double>(),
                     phi[1][2].item<double>());
      auto result2r =
          interp_plm(phi[1][2].item<double>(), phi[1][1].item<double>(),
                     phi[1][0].item<double>());

      auto [resultl, resultr] = interp->forward(phi, 1);

      EXPECT_NEAR(result1l, resultl[0].item<double>(), 2.E-6);
      EXPECT_NEAR(result1r, resultr[0].item<double>(), 2.E-6);

      EXPECT_NEAR(result2l, resultl[1].item<double>(), 2.E-6);
      EXPECT_NEAR(result2r, resultr[1].item<double>(), 2.E-6);
    }
  }
}

TEST_P(DeviceTest, interp_plm_torch3) {
  auto interp = make_interp("plm");
  interp->to(device, dtype);

  for (int i = 0; i < 10; ++i) {
    torch::Tensor phi =
        torch::randn({3, 2}, torch::device(device).dtype(dtype));
    if (dtype == torch::kFloat32) {
      auto result1l =
          interp_plm(phi[0][0].item<float>(), phi[1][0].item<float>(),
                     phi[2][0].item<float>());

      auto result1r =
          interp_plm(phi[2][0].item<float>(), phi[1][0].item<float>(),
                     phi[0][0].item<float>());

      auto result2l =
          interp_plm(phi[0][1].item<float>(), phi[1][1].item<float>(),
                     phi[2][1].item<float>());

      auto result2r =
          interp_plm(phi[2][1].item<float>(), phi[1][1].item<float>(),
                     phi[0][1].item<float>());

      auto [resultl, resultr] = interp->forward(phi, 0);

      EXPECT_NEAR(result1l, resultl[0][0].item<float>(), 2.E-6);
      EXPECT_NEAR(result1r, resultr[0][0].item<float>(), 2.E-6);

      EXPECT_NEAR(result2l, resultl[0][1].item<float>(), 2.E-6);
      EXPECT_NEAR(result2r, resultr[0][1].item<float>(), 2.E-6);
    } else {
      auto result1l =
          interp_plm(phi[0][0].item<double>(), phi[1][0].item<double>(),
                     phi[2][0].item<double>());

      auto result1r =
          interp_plm(phi[2][0].item<double>(), phi[1][0].item<double>(),
                     phi[0][0].item<double>());

      auto result2l =
          interp_plm(phi[0][1].item<double>(), phi[1][1].item<double>(),
                     phi[2][1].item<double>());

      auto result2r =
          interp_plm(phi[2][1].item<double>(), phi[1][1].item<double>(),
                     phi[0][1].item<double>());

      auto [resultl, resultr] = interp->forward(phi, 0);

      EXPECT_NEAR(result1l, resultl[0][0].item<double>(), 2.E-6);
      EXPECT_NEAR(result1r, resultr[0][0].item<double>(), 2.E-6);

      EXPECT_NEAR(result2l, resultl[0][1].item<double>(), 2.E-6);
      EXPECT_NEAR(result2r, resultr[0][1].item<double>(), 2.E-6);
    }
  }
}

// Round-off-sized slopes: the old FLT_MIN-guarded denominator divided 0/0.
TEST_P(DeviceTest, interp_plm_round_off_slopes_stay_finite) {
  auto interp = make_interp("plm");
  interp->to(device, dtype);

  std::vector<std::array<double, 3>> stencils = {
      {std::numeric_limits<float>::min(), 0., 0.}};
  if (dtype == torch::kFloat64) {
    stencils.push_back({-1.97568603841971563e-23, -1.97568603841971622e-23,
                        -1.97568603841971681e-23});
    stencils.push_back({3.81738396164642948e-24, 3.81738396164642948e-24,
                        3.81738396164641773e-24});
  }
  for (auto const &s : stencils) {
    auto phi = torch::tensor({s[0], s[1], s[2]}, torch::kFloat64)
                   .to(torch::device(device).dtype(dtype));
    auto [resultl, resultr] = interp->forward(phi, 0);
    ASSERT_TRUE(torch::isfinite(resultl).all().item<bool>());
    ASSERT_TRUE(torch::isfinite(resultr).all().item<bool>());
    if (dtype == torch::kFloat64) {
      EXPECT_EQ(interp_plm(s[0], s[1], s[2]), resultl.item<double>());
      EXPECT_EQ(interp_plm(s[2], s[1], s[0]), resultr.item<double>());
    }
  }
}

TEST_P(DeviceTest, reconstruct_preserves_a_constant_field) {
  auto w = torch::full({1, 8, 9, 10}, 2., torch::device(device).dtype(dtype));
  for (const auto *type : {"dc", "plm", "weno5"}) {
    auto options = ReconstructOptionsImpl::create();
    options->interp()->type(type);
    Reconstruct recon(options);
    recon->to(device, dtype);
    for (int dim : {1, 2, 3}) {
      auto result = recon->forward(w, dim);
      auto shape = w.sizes().vec();
      shape.insert(shape.begin(), 2);
      EXPECT_EQ(result.sizes().vec(), shape) << type << " dim=" << dim;
      EXPECT_TRUE(torch::allclose(result, torch::full_like(result, 2.)))
          << type << " dim=" << dim;
    }
  }
}

TEST_P(DeviceTest, plm_both_faces_and_ghosts_match_compact_interpolation) {
  auto opts = torch::device(device).dtype(dtype);
  auto options = ReconstructOptionsImpl::create();
  options->interp()->type("plm");
  Reconstruct recon(options);
  auto interp = make_interp("plm");
  auto w = (2. + (0.031 * torch::arange(3 * 4 * 7 * 1031, opts)).sin())
               .reshape({3, 4, 7, 1031});
  for (auto const &input : {w, w.transpose(2, 3)}) {
    for (int dim : {1, 2, 3}) {
      int n = input.size(dim);
      auto face = torch::arange(n, opts.dtype(torch::kLong)).clamp(2, n - 2);
      auto [minus, plus] = interp->forward(input, dim);
      auto result = recon->forward(input, dim);
      EXPECT_TRUE(result[IRT].equal(minus.index_select(dim, face - 1))) << dim;
      EXPECT_TRUE(result[ILT].equal(plus.index_select(dim, face - 2))) << dim;
    }
  }
}

TEST_P(DeviceTest,
       paired_reconstruction_rejects_gradients_and_runs_in_no_grad) {
  auto x = torch::arange(1, 10, torch::device(device).dtype(dtype))
               .requires_grad_(true);
  for (auto type : {"plm", "weno5"}) {
    auto options = ReconstructOptionsImpl::create();
    options->interp()->type(type);
    Reconstruct recon(options);
    auto interp = recon->pinterp1;
    EXPECT_THROW(interp->forward(x, 0), c10::Error);
    EXPECT_THROW(recon->forward(x, 0), c10::Error);
    torch::NoGradGuard guard;
    EXPECT_TRUE(recon->forward(x, -1).equal(recon->forward(x.detach(), 0)));
    auto [minus, plus] = interp->forward(x, -1);
    auto expected = interp->forward(x.detach(), 0);
    EXPECT_TRUE(minus.equal(expected.first));
    EXPECT_TRUE(plus.equal(expected.second));
  }
}

TEST(reconstruction_mps, paired_faces_match_cpu) {
  if (!torch::hasMPS()) GTEST_SKIP() << "MPS is unavailable";
  auto w = (2 + torch::arange(120, torch::kFloat32).sin()).reshape({2, 6, 10});
  for (auto type : {"dc", "plm", "cp3", "weno3", "cp5", "weno5", "wenoz"}) {
    auto options = ReconstructOptionsImpl::create();
    options->interp()->type(type);
    Reconstruct cpu(options), mps(options);
    mps->to(torch::kMPS, torch::kFloat32);
    EXPECT_TRUE(
        mps->forward(w.to(torch::kMPS), 2).cpu().equal(cpu->forward(w, 2)))
        << type;
  }
}

TEST_P(DeviceTest, scalar_faces_apply_the_nonnegative_floor) {
  auto opts = torch::device(device).dtype(dtype);
  auto x = torch::tensor({-2., -2., -2., -1., -0., -0., -0., 0., 1., 2., 3.,
                          std::numeric_limits<double>::quiet_NaN()},
                         opts)
               .reshape({1, 1, 1, -1});
  for (auto scheme : {"plm", "weno5"}) {
    auto options = ReconstructOptionsImpl::create();
    options->interp()->type(scheme);
    Reconstruct recon(options);
    recon->to(device, dtype);
    auto [m, p] = recon->pinterp1->forward(x, 3);
    int ng = recon->pinterp1->stencils() / 2 + 1;
    auto face = torch::arange(x.size(3), opts.dtype(torch::kLong))
                    .clamp(ng, x.size(3) - ng) -
                ng;
    auto expected =
        torch::stack({p.index_select(3, face), m.index_select(3, face + 1)})
            .clamp_min_(0.);
    auto actual = recon->forward(x, 3);
    EXPECT_TRUE(torch::allclose(actual, expected, 1.e-6, 1.e-6, true))
        << scheme;
    if (device.is_cuda())
      EXPECT_TRUE(
          torch::equal(torch::signbit(actual.masked_select(expected == 0.)),
                       torch::signbit(expected.masked_select(expected == 0.))))
          << scheme;
  }
}

int main(int argc, char **argv) {
  testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
