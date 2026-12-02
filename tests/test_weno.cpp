// C/C++
#include <algorithm>
#include <cmath>
#include <vector>

// external
#include <gtest/gtest.h>

// torch
#include <torch/torch.h>

// snap
#include <snap/recon/reconstruct.hpp>

// tests
#include "device_testing.hpp"
#include "interp_simple.hpp"
#include "make_interp.hpp"

using namespace snap;

namespace {
// WENO-Z at the plus face of cell i. Evaluate the published, unscaled weights
// in double so that the very large ratios at a piecewise-constant shock fit.
double wenoz_face(std::vector<double> const& q, int i, int direction) {
  double a = q[i - 2 * direction], b = q[i - direction], c = q[i];
  double d = q[i + direction], e = q[i + 2 * direction];
  auto sq = [](double x) { return x * x; };
  double beta[] = {13. / 12. * sq(a - 2 * b + c) + .25 * sq(a - 4 * b + 3 * c),
                   13. / 12. * sq(b - 2 * c + d) + .25 * sq(b - d),
                   13. / 12. * sq(c - 2 * d + e) + .25 * sq(3 * c - 4 * d + e)};
  double tau = std::abs(beta[0] - beta[2]);
  double weights[] = {.1, .6, .3};
  for (int s = 0; s < 3; ++s) {
    weights[s] *= 1. + sq(tau / (beta[s] + 1.e-42));
  }
  return (weights[0] * (2 * a - 7 * b + 11 * c) +
          weights[1] * (-b + 5 * c + 2 * d) +
          weights[2] * (2 * c + 5 * d - e)) /
         (6 * (weights[0] + weights[1] + weights[2]));
}
}  // namespace

TEST_P(DeviceTest, compact_and_padded_faces_on_long_linear_rows) {
  constexpr int n = 1031;
  constexpr double slope = 1. / 256.;
  auto opts = torch::TensorOptions().device(device).dtype(dtype);
  auto rows = 3. + 0.25 * torch::arange(6, opts).reshape({2, 1, 3, 1}) +
              slope * torch::arange(n, opts);
  double tol = dtype == torch::kFloat32 ? 2.e-6 : 2.e-13;
  for (auto name : {"dc", "cp3", "weno3", "cp5", "wenoz"}) {
    auto config = ReconstructOptionsImpl::create();
    config->interp()->type(name);
    Reconstruct recon(config);
    recon->to(device, dtype);
    const int r = recon->pinterp1->stencils() / 2;
    auto face =
        torch::arange(n, opts.dtype(torch::kLong)).clamp(r + 1, n - r - 1);
    for (int dim : {1, 3}) {
      SCOPED_TRACE(::testing::Message() << name << " dim " << dim);
      auto w = rows.transpose(dim, 3).contiguous();
      auto centers = w.narrow(dim, r, n - 2 * r);
      // DC supplies the cell value on both faces. All higher-order schemes
      // reproduce both edge values of a linear profile.
      double half = r == 0 ? 0. : 0.5 * slope;
      auto minus = centers - half, plus = centers + half;
      auto compact = recon->pinterp1->forward(w, dim);
      EXPECT_TRUE(torch::allclose(compact.first, minus, tol, tol));
      EXPECT_TRUE(torch::allclose(compact.second, plus, tol, tol));
      auto padded = recon->forward(w, dim);
      EXPECT_TRUE(torch::allclose(padded[IRT],
                                  minus.index_select(dim, face - r), tol, tol));
      EXPECT_TRUE(torch::allclose(
          padded[ILT], plus.index_select(dim, face - r - 1), tol, tol));
    }
  }
}

TEST_P(DeviceTest, compact_dc_accepts_a_zero_stride_singleton) {
  auto w = torch::arange(5, torch::device(device).dtype(dtype))
               .as_strided({5, 1}, {1, 0});
  ASSERT_TRUE(w.is_contiguous());
  auto [minus, plus] = make_interp("dc")->forward(w, 1);
  EXPECT_TRUE(minus.equal(w));
  EXPECT_TRUE(plus.equal(w));
}

TEST_P(DeviceTest, wenoz_faces_track_edits_to_each_coefficient_table) {
  constexpr int n = 1031;
  auto opts = torch::TensorOptions().device(device).dtype(dtype);
  auto w = (3. + torch::sin(0.43 * torch::arange(2 * n, opts)))
               .reshape({2, 1, 1, n});
  auto face = torch::arange(n, opts.dtype(torch::kLong)).clamp(3, n - 3);
  double tol = dtype == torch::kFloat32 ? 4.e-6 : 2.e-13;
  auto config = ReconstructOptionsImpl::create();
  config->interp()->type("wenoz");
  Reconstruct recon(config);
  // A different buffer dtype also exercises invalidation of the FP32 casts.
  recon->to(device, torch::kFloat64);
  auto interp = recon->pinterp1;
  for (bool stretched : {false, true}) {
    SCOPED_TRACE(stretched ? "stretched" : "uniform");
    if (stretched) {
      auto x = torch::arange(n + 1, torch::kFloat64);
      recon->set_x1_faces(x + 0.2 * x.sin());
    }
    auto [minus, plus] = interp->forward(w, 3);
    // Scaling the three candidate polynomial rows scales the reconstructed
    // face by the same factor, independently of the nonlinear weights.
    auto m = stretched ? interp->cm_x1 : interp->cm;
    auto p = stretched ? interp->cp_x1 : interp->cp;
    auto gain = stretched ? 1. + torch::arange(n - 4, m.options()).remainder(3)
                          : torch::full({1}, 2., m.options());
    m.view({-1, kWeno5NuCoeff}).narrow(1, 0, 15).mul_(gain.unsqueeze(1));
    p.view({-1, kWeno5NuCoeff}).narrow(1, 0, 15).div_(gain.unsqueeze(1));
    auto expected_m = minus * gain.to(dtype),
         expected_p = plus / gain.to(dtype);
    auto compact = interp->forward(w, 3);
    EXPECT_TRUE(torch::allclose(compact.first, expected_m, tol, tol));
    EXPECT_TRUE(torch::allclose(compact.second, expected_p, tol, tol));
    auto padded = recon->forward(w, 3);
    EXPECT_TRUE(torch::allclose(
        padded[IRT], expected_m.index_select(3, face - 2), tol, tol));
    EXPECT_TRUE(torch::allclose(
        padded[ILT], expected_p.index_select(3, face - 3), tol, tol));
  }
}

TEST_P(DeviceTest, wenoz_faces_match_reference_including_shock_and_ghosts) {
  // Density across the Double Mach shock gives both a zero beta and nonzero
  // tau. Squaring tau / epsilon directly in FP32 overflows on that stencil.
  std::vector<double> q{8.,  8., 8.,  8.,  8.,  1.4, 1.4, 1.4, 1.4,
                        1.4, 2., 2.3, 3.1, 3.5, 3.2, 2.7, 3.6, 4.2};
  const int n = q.size();
  auto opts = torch::TensorOptions().device(device).dtype(dtype);
  auto offset = torch::arange(8, opts).reshape({2, 2, 2, 1});
  auto line = torch::tensor(q, opts).reshape({1, 1, 1, n}) + offset;
  std::vector<double> minus(n - 4), plus(n - 4);
  for (int i = 2; i < n - 2; ++i) {
    minus[i - 2] = wenoz_face(q, i, -1);
    plus[i - 2] = wenoz_face(q, i, 1);
  }
  auto wm = torch::tensor(minus, opts).reshape({1, 1, 1, n - 4}) + offset;
  auto wp = torch::tensor(plus, opts).reshape({1, 1, 1, n - 4}) + offset;
  auto face = torch::arange(n, opts.dtype(torch::kLong)).clamp(3, n - 3);
  double tol = dtype == torch::kFloat32 ? 2.e-6 : 1.e-13;
  for (bool scale : {false, true}) {
    auto config = ReconstructOptionsImpl::create();
    config->interp()->type("wenoz").scale(scale);
    Reconstruct recon(config);
    recon->to(device, dtype);
    auto check = [&](int dim) {
      SCOPED_TRACE(::testing::Message() << "dim " << dim << " scale " << scale);
      auto w = line.transpose(3, dim).contiguous();
      auto [left, right] = recon->pinterp1->forward(w, dim);
      auto expected_l = wm.transpose(3, dim);
      auto expected_r = wp.transpose(3, dim);
      EXPECT_TRUE(torch::allclose(left, expected_l, tol, tol));
      EXPECT_TRUE(torch::allclose(right, expected_r, tol, tol));
      auto padded = recon->forward(w, dim);
      EXPECT_TRUE(torch::allclose(
          padded[IRT], expected_l.index_select(dim, face - 2), tol, tol));
      EXPECT_TRUE(torch::allclose(
          padded[ILT], expected_r.index_select(dim, face - 3), tol, tol));
    };
    for (int dim : {1, 2, 3}) check(dim);
    // A uniform x1 table exercises the nonuniform kernel against the same
    // scalar Z weights, including stencils that distinguish WENO-Z from JS.
    SCOPED_TRACE("per-face x1 rows");
    recon->set_x1_faces(torch::arange(n + 1, torch::kFloat64));
    check(3);
  }
}

TEST_P(DeviceTest, wenoz_unscaled_smoothness_handles_extreme_amplitudes) {
  const int n = 8;
  auto opts = torch::TensorOptions().device(device).dtype(dtype);
  double tol = dtype == torch::kFloat32 ? 6.e-6 : 1.e-13;
  for (double amplitude : {1.e-21, 1.e20}) {
    SCOPED_TRACE(amplitude);
    // At one amplitude the WENO-Z epsilon affects the weights. At the other
    // amplitude squaring the differences in FP32 overflows.
    std::vector<double> q{4., 3., 2., 1.5, 3., 4.5, 3., 2.5};
    for (auto& value : q) value *= amplitude;
    auto w = torch::tensor(q, opts).reshape({1, 1, 1, n});
    auto config = ReconstructOptionsImpl::create();
    config->interp()->type("wenoz").scale(false);
    Reconstruct recon(config);
    recon->to(device, dtype);
    for (bool rows : {false, true}) {
      SCOPED_TRACE(rows);
      if (rows) recon->set_x1_faces(torch::arange(n + 1, torch::kFloat64));
      auto faces = recon->forward(w, 3).reshape({2, n}).cpu();
      for (int i = 3; i <= n - 3; ++i) {
        EXPECT_NEAR(faces[IRT][i].item<double>() / amplitude,
                    wenoz_face(q, i, -1) / amplitude, tol);
        EXPECT_NEAR(faces[ILT][i].item<double>() / amplitude,
                    wenoz_face(q, i - 1, 1) / amplitude, tol);
      }
    }
  }
}

TEST_P(DeviceTest, tensor_cast_cache_tracks_edits_and_storage_changes) {
  auto target = torch::empty({1}, torch::device(device).dtype(dtype));
  auto other = dtype == torch::kFloat32 ? torch::kFloat64 : torch::kFloat32;
  auto src = torch::arange(12, target.options().dtype(other)).reshape({3, 4});
  TensorCastCache cache;
  auto first = cache.get(src, target);
  EXPECT_TRUE(cache.get(src, target).is_same(first));
  auto check = [&] {
    EXPECT_TRUE(torch::equal(cache.get(src, target), src.to(target.options())));
  };
  src.add_(2.);
  check();
  cache.get(src, target).zero_();
  check();
  src = src.clone().add_(3.);
  check();
  // set_data can preserve the source TensorImpl and its version counter.
  src.set_data(torch::full_like(src, 7.));
  check();
  src.set_data(src.transpose(0, 1));
  check();
  src.set_data(src.to(dtype));
  EXPECT_TRUE(cache.get(src, target).is_same(src));
  src.set_data(src.to(other));
  check();
  // A device round trip must not reuse the old conversion.
  src.set_data(src.cpu());
  check();
  src.set_data(src.to(device));
  check();
  {
    c10::InferenceMode guard;
    auto inference_src = torch::ones({3}, target.options().dtype(other));
    cache.get(inference_src, target);
    inference_src.add_(1.);
    EXPECT_TRUE(torch::equal(cache.get(inference_src, target),
                             inference_src.to(target.options())));
  }
}

TEST_P(DeviceTest, uniform_coeff_cache_tracks_module_buffer_changes) {
  auto w = torch::randn({2, 12}, torch::device(device).dtype(dtype));
  auto check_interp = [&](auto interp, auto reference) {
    auto other = dtype == torch::kFloat32 ? torch::kFloat64 : torch::kFloat32;
    interp->to(device, other);
    reference->to(device, dtype);
    auto check = [&] {
      reference->cm.copy_(interp->cm);
      reference->cp.copy_(interp->cp);
      auto a = interp->forward(w, 1);
      auto b = reference->forward(w, 1);
      EXPECT_TRUE(torch::equal(a.first, b.first));
      EXPECT_TRUE(torch::equal(a.second, b.second));
    };
    check();
    check();
    interp->cm.mul_(0.99);
    interp->cp.mul_(1.01);
    check();
    interp->cm.set_data(interp->cm.clone().mul_(0.99));
    interp->cp.set_data(interp->cp.clone().mul_(1.01));
    check();
    interp->to(device, dtype);
    check();
    interp->to(device, other);
    check();
  };
  check_interp(make_interp("cp5"), make_interp("cp5"));
  check_interp(make_interp("weno5"), make_interp("weno5"));
}

TEST_P(DeviceTest, interp_cp5m_torch1) {
  auto interp = make_interp("cp5");
  interp->to(device, dtype);

  for (int i = 0; i < 10; ++i) {
    torch::Tensor phi = torch::randn({5}, torch::device(device).dtype(dtype));

    if (dtype == torch::kFloat32) {
      auto result1 = interp_cp5(phi[0].item<float>(), phi[1].item<float>(),
                                phi[2].item<float>(), phi[3].item<float>(),
                                phi[4].item<float>());
      auto result2 = torch::zeros({1}, phi.options());
      interp->left(phi, 0, result2);
      EXPECT_NEAR(result1, result2.item<float>(), 1.E-6);
    } else {
      auto result1 = interp_cp5(phi[0].item<double>(), phi[1].item<double>(),
                                phi[2].item<double>(), phi[3].item<double>(),
                                phi[4].item<double>());
      auto result2 = torch::zeros({1}, phi.options());
      interp->left(phi, 0, result2);
      EXPECT_NEAR(result1, result2.item<double>(), 1.E-6);
    }
  }
}

TEST_P(DeviceTest, interp_cp5m_torch2) {
  auto interp = make_interp("cp5");
  interp->to(device, dtype);

  for (int i = 0; i < 10; ++i) {
    torch::Tensor phi =
        torch::randn({2, 5}, torch::device(device).dtype(dtype));
    if (dtype == torch::kFloat32) {
      auto result1 =
          interp_cp5(phi[0][0].item<float>(), phi[0][1].item<float>(),
                     phi[0][2].item<float>(), phi[0][3].item<float>(),
                     phi[0][4].item<float>());
      auto result2 =
          interp_cp5(phi[1][0].item<float>(), phi[1][1].item<float>(),
                     phi[1][2].item<float>(), phi[1][3].item<float>(),
                     phi[1][4].item<float>());
      auto result = torch::zeros({2, 1}, phi.options());
      interp->left(phi, 1, result);
      EXPECT_NEAR(result1, result[0].item<float>(), 1.E-6);
      EXPECT_NEAR(result2, result[1].item<float>(), 1.E-6);
    } else {
      auto result1 =
          interp_cp5(phi[0][0].item<double>(), phi[0][1].item<double>(),
                     phi[0][2].item<double>(), phi[0][3].item<double>(),
                     phi[0][4].item<double>());
      auto result2 =
          interp_cp5(phi[1][0].item<double>(), phi[1][1].item<double>(),
                     phi[1][2].item<double>(), phi[1][3].item<double>(),
                     phi[1][4].item<double>());
      auto result = torch::zeros({2, 1}, phi.options());
      interp->left(phi, 1, result);
      EXPECT_NEAR(result1, result[0].item<double>(), 1.E-6);
      EXPECT_NEAR(result2, result[1].item<double>(), 1.E-6);
    }
  }
}

TEST_P(DeviceTest, interp_cp5m_torch3) {
  auto interp = make_interp("cp5");
  interp->to(device, dtype);

  for (int i = 0; i < 10; ++i) {
    torch::Tensor phi =
        torch::randn({5, 2}, torch::device(device).dtype(dtype));
    if (dtype == torch::kFloat32) {
      auto result1 =
          interp_cp5(phi[0][0].item<float>(), phi[1][0].item<float>(),
                     phi[2][0].item<float>(), phi[3][0].item<float>(),
                     phi[4][0].item<float>());
      auto result2 =
          interp_cp5(phi[0][1].item<float>(), phi[1][1].item<float>(),
                     phi[2][1].item<float>(), phi[3][1].item<float>(),
                     phi[4][1].item<float>());
      auto result = torch::zeros({1, 2}, phi.options());
      interp->left(phi, 0, result);
      result = result.squeeze(0);
      EXPECT_NEAR(result1, result[0].item<float>(), 1.E-6);
      EXPECT_NEAR(result2, result[1].item<float>(), 1.E-6);
    } else {
      auto result1 =
          interp_cp5(phi[0][0].item<double>(), phi[1][0].item<double>(),
                     phi[2][0].item<double>(), phi[3][0].item<double>(),
                     phi[4][0].item<double>());
      auto result2 =
          interp_cp5(phi[0][1].item<double>(), phi[1][1].item<double>(),
                     phi[2][1].item<double>(), phi[3][1].item<double>(),
                     phi[4][1].item<double>());
      auto result = torch::zeros({1, 2}, phi.options());
      interp->left(phi, 0, result);
      result = result.squeeze(0);
      EXPECT_NEAR(result1, result[0].item<double>(), 1.E-6);
      EXPECT_NEAR(result2, result[1].item<double>(), 1.E-6);
    }
  }
}

TEST_P(DeviceTest, interp_cp5p_torch4) {
  auto interp = make_interp("cp5");
  interp->to(device, dtype);

  for (int i = 0; i < 10; ++i) {
    torch::Tensor phi = torch::randn({5}, torch::device(device).dtype(dtype));
    if (dtype == torch::kFloat32) {
      auto result1 = interp_cp5(phi[4].item<float>(), phi[3].item<float>(),
                                phi[2].item<float>(), phi[1].item<float>(),
                                phi[0].item<float>());
      auto result2 = torch::zeros({1}, phi.options());
      interp->right(phi, 0, result2);
      EXPECT_NEAR(result1, result2.item<float>(), 1.E-6);
    } else {
      auto result1 = interp_cp5(phi[4].item<double>(), phi[3].item<double>(),
                                phi[2].item<double>(), phi[1].item<double>(),
                                phi[0].item<double>());
      auto result2 = torch::zeros({1}, phi.options());
      interp->right(phi, 0, result2);
      EXPECT_NEAR(result1, result2.item<double>(), 1.E-6);
    }
  }
}

TEST_P(DeviceTest, interp_weno3a) {
  double phim1 = 1.0;
  double phi = 2.0;
  double phip1 = 3.0;
  double result = interp_weno3(phim1, phi, phip1);
  double expected_result = 1.5;
  EXPECT_NEAR(result, expected_result, 1.E-10);
}

TEST_P(DeviceTest, interp_weno3_smooth_limit) {
  auto interp = make_interp("weno3");
  interp->to(device, torch::kFloat64);

  constexpr double eps = 1.e-7;
  auto phi = torch::tensor({1. + eps, 1. + 2. * eps, 1. + 4. * eps},
                           torch::device(device).dtype(torch::kFloat64));

  auto left_expected = interp_cp3(phi[0].item<double>(), phi[1].item<double>(),
                                  phi[2].item<double>());
  auto left_result = torch::zeros({1}, phi.options());
  interp->left(phi, 0, left_result);
  EXPECT_NEAR(left_expected, left_result.item<double>(), 1.E-6);

  auto right_expected = interp_cp3(phi[2].item<double>(), phi[1].item<double>(),
                                   phi[0].item<double>());
  auto right_result = torch::zeros({1}, phi.options());
  interp->right(phi, 0, right_result);
  EXPECT_NEAR(right_expected, right_result.item<double>(), 1.E-6);
}

TEST_P(DeviceTest, interp_weno5b) {
  double phim2 = 1.0;
  double phim1 = 2.0;
  double phi = 3.0;
  double phip1 = 4.0;
  double phip2 = 5.0;
  double result = interp_weno5(phim2, phim1, phi, phip1, phip2);
  double expected_result = 2.5000000000000004;
  EXPECT_NEAR(result, expected_result, 1.E-10);
}

TEST_P(DeviceTest, interp_weno3m_torch1) {
  auto interp = make_interp("weno3");
  interp->to(device, dtype);

  for (int i = 0; i < 10; ++i) {
    torch::Tensor phi = torch::randn({3}, torch::device(device).dtype(dtype));
    if (dtype == torch::kFloat32) {
      auto result1 = interp_weno3(phi[0].item<float>(), phi[1].item<float>(),
                                  phi[2].item<float>());
      auto result2 = torch::zeros({1}, phi.options());
      interp->left(phi, 0, result2);
      EXPECT_NEAR(result1, result2.item<float>(), 1.E-6);
    } else {
      auto result1 = interp_weno3(phi[0].item<double>(), phi[1].item<double>(),
                                  phi[2].item<double>());
      auto result2 = torch::zeros({1}, phi.options());
      interp->left(phi, 0, result2);
      EXPECT_NEAR(result1, result2.item<double>(), 1.E-6);
    }
  }
}

TEST_P(DeviceTest, interp_weno3m_torch2) {
  auto interp = make_interp("weno3");
  interp->to(device, dtype);

  for (int i = 0; i < 10; ++i) {
    torch::Tensor phi =
        torch::randn({2, 3}, torch::device(device).dtype(dtype));
    if (dtype == torch::kFloat32) {
      auto result1 =
          interp_weno3(phi[0][0].item<float>(), phi[0][1].item<float>(),
                       phi[0][2].item<float>());
      auto result2 =
          interp_weno3(phi[1][0].item<float>(), phi[1][1].item<float>(),
                       phi[1][2].item<float>());
      auto result = torch::zeros({2, 1}, phi.options());
      interp->left(phi, 1, result);
      EXPECT_NEAR(result1, result[0].item<float>(), 1.E-6);
      EXPECT_NEAR(result2, result[1].item<float>(), 1.E-6);
    } else {
      auto result1 =
          interp_weno3(phi[0][0].item<double>(), phi[0][1].item<double>(),
                       phi[0][2].item<double>());
      auto result2 =
          interp_weno3(phi[1][0].item<double>(), phi[1][1].item<double>(),
                       phi[1][2].item<double>());
      auto result = torch::zeros({2, 1}, phi.options());
      interp->left(phi, 1, result);
      EXPECT_NEAR(result1, result[0].item<double>(), 1.E-6);
      EXPECT_NEAR(result2, result[1].item<double>(), 1.E-6);
    }
  }
}

TEST_P(DeviceTest, interp_weno3m_torch3) {
  auto interp = make_interp("weno3");
  interp->to(device, dtype);

  for (int i = 0; i < 10; ++i) {
    torch::Tensor phi =
        torch::randn({3, 2}, torch::device(device).dtype(dtype));
    if (dtype == torch::kFloat32) {
      auto result1 =
          interp_weno3(phi[0][0].item<float>(), phi[1][0].item<float>(),
                       phi[2][0].item<float>());
      auto result2 =
          interp_weno3(phi[0][1].item<float>(), phi[1][1].item<float>(),
                       phi[2][1].item<float>());
      auto result = torch::zeros({1, 2}, phi.options());
      interp->left(phi, 0, result);
      result = result.squeeze(0);
      EXPECT_NEAR(result1, result[0].item<float>(), 1.E-6);
      EXPECT_NEAR(result2, result[1].item<float>(), 1.E-6);
    } else {
      auto result1 =
          interp_weno3(phi[0][0].item<double>(), phi[1][0].item<double>(),
                       phi[2][0].item<double>());
      auto result2 =
          interp_weno3(phi[0][1].item<double>(), phi[1][1].item<double>(),
                       phi[2][1].item<double>());
      auto result = torch::zeros({1, 2}, phi.options());
      interp->left(phi, 0, result);
      result = result.squeeze(0);
      EXPECT_NEAR(result1, result[0].item<double>(), 1.E-6);
      EXPECT_NEAR(result2, result[1].item<double>(), 1.E-6);
    }
  }
}

TEST_P(DeviceTest, interp_weno3p_torch4) {
  auto interp = make_interp("weno3");
  interp->to(device, dtype);

  for (int i = 0; i < 10; ++i) {
    torch::Tensor phi = torch::randn({3}, torch::device(device).dtype(dtype));
    if (dtype == torch::kFloat32) {
      auto result1 = interp_weno3(phi[2].item<float>(), phi[1].item<float>(),
                                  phi[0].item<float>());
      auto result2 = torch::zeros({1}, phi.options());
      interp->right(phi, 0, result2);
      EXPECT_NEAR(result1, result2.item<float>(), 1.E-6);
    } else {
      auto result1 = interp_weno3(phi[2].item<double>(), phi[1].item<double>(),
                                  phi[0].item<double>());
      auto result2 = torch::zeros({1}, phi.options());
      interp->right(phi, 0, result2);
      EXPECT_NEAR(result1, result2.item<double>(), 1.E-6);
    }
  }
}

TEST_P(DeviceTest, interp_weno3p_torch5) {
  auto interp = make_interp("weno3");
  interp->to(device, dtype);

  for (int i = 0; i < 10; ++i) {
    torch::Tensor phi =
        torch::randn({2, 3}, torch::device(device).dtype(dtype));
    if (dtype == torch::kFloat32) {
      auto result1 =
          interp_weno3(phi[0][2].item<float>(), phi[0][1].item<float>(),
                       phi[0][0].item<float>());
      auto result2 =
          interp_weno3(phi[1][2].item<float>(), phi[1][1].item<float>(),
                       phi[1][0].item<float>());
      auto result = torch::zeros({2, 1}, phi.options());
      interp->right(phi, 1, result);
      EXPECT_NEAR(result1, result[0].item<float>(), 1.E-6);
      EXPECT_NEAR(result2, result[1].item<float>(), 1.E-6);
    } else {
      auto result1 =
          interp_weno3(phi[0][2].item<double>(), phi[0][1].item<double>(),
                       phi[0][0].item<double>());
      auto result2 =
          interp_weno3(phi[1][2].item<double>(), phi[1][1].item<double>(),
                       phi[1][0].item<double>());
      auto result = torch::zeros({2, 1}, phi.options());
      interp->right(phi, 1, result);
      EXPECT_NEAR(result1, result[0].item<double>(), 1.E-6);
      EXPECT_NEAR(result2, result[1].item<double>(), 1.E-6);
    }
  }
}

TEST_P(DeviceTest, interp_weno3p_torch6) {
  auto interp = make_interp("weno3");
  interp->to(device, dtype);

  for (int i = 0; i < 10; ++i) {
    torch::Tensor phi =
        torch::randn({3, 2}, torch::device(device).dtype(dtype));
    if (dtype == torch::kFloat32) {
      auto result1 =
          interp_weno3(phi[2][0].item<float>(), phi[1][0].item<float>(),
                       phi[0][0].item<float>());
      auto result2 =
          interp_weno3(phi[2][1].item<float>(), phi[1][1].item<float>(),
                       phi[0][1].item<float>());
      auto result = torch::zeros({1, 2}, phi.options());
      interp->right(phi, 0, result);
      result = result.squeeze(0);
      EXPECT_NEAR(result1, result[0].item<float>(), 1.E-6);
      EXPECT_NEAR(result2, result[1].item<float>(), 1.E-6);
    } else {
      auto result1 =
          interp_weno3(phi[2][0].item<double>(), phi[1][0].item<double>(),
                       phi[0][0].item<double>());
      auto result2 =
          interp_weno3(phi[2][1].item<double>(), phi[1][1].item<double>(),
                       phi[0][1].item<double>());
      auto result = torch::zeros({1, 2}, phi.options());
      interp->right(phi, 0, result);
      result = result.squeeze(0);
      EXPECT_NEAR(result1, result[0].item<double>(), 1.E-6);
      EXPECT_NEAR(result2, result[1].item<double>(), 1.E-6);
    }
  }
}

TEST_P(DeviceTest, interp_weno5m_torch1) {
  auto interp = make_interp("weno5");
  interp->to(device, dtype);

  for (int i = 0; i < 10; ++i) {
    torch::Tensor phi = torch::randn({5}, torch::device(device).dtype(dtype));
    if (dtype == torch::kFloat32) {
      auto result1 = interp_weno5(phi[0].item<float>(), phi[1].item<float>(),
                                  phi[2].item<float>(), phi[3].item<float>(),
                                  phi[4].item<float>());
      auto result2 = torch::zeros({1}, phi.options());
      interp->left(phi, 0, result2);
      EXPECT_NEAR(result1, result2.item<float>(), 1.E-6);
    } else {
      auto result1 = interp_weno5(phi[0].item<double>(), phi[1].item<double>(),
                                  phi[2].item<double>(), phi[3].item<double>(),
                                  phi[4].item<double>());
      auto result2 = torch::zeros({1}, phi.options());
      interp->left(phi, 0, result2);
      EXPECT_NEAR(result1, result2.item<double>(), 1.E-6);
    }
  }
}

TEST_P(DeviceTest, interp_weno5m_torch2) {
  auto interp = make_interp("weno5");
  interp->to(device, dtype);

  for (int i = 0; i < 10; ++i) {
    torch::Tensor phi =
        torch::randn({2, 5}, torch::device(device).dtype(dtype));
    if (dtype == torch::kFloat32) {
      auto result1 =
          interp_weno5(phi[0][0].item<float>(), phi[0][1].item<float>(),
                       phi[0][2].item<float>(), phi[0][3].item<float>(),
                       phi[0][4].item<float>());
      auto result2 =
          interp_weno5(phi[1][0].item<float>(), phi[1][1].item<float>(),
                       phi[1][2].item<float>(), phi[1][3].item<float>(),
                       phi[1][4].item<float>());
      torch::Tensor result = torch::zeros({2, 1}, phi.options());
      interp->left(phi, 1, result);
      EXPECT_NEAR(result1, result[0].item<float>(), 2.E-6);
      EXPECT_NEAR(result2, result[1].item<float>(), 2.E-6);
    } else {
      auto result1 =
          interp_weno5(phi[0][0].item<double>(), phi[0][1].item<double>(),
                       phi[0][2].item<double>(), phi[0][3].item<double>(),
                       phi[0][4].item<double>());
      auto result2 =
          interp_weno5(phi[1][0].item<double>(), phi[1][1].item<double>(),
                       phi[1][2].item<double>(), phi[1][3].item<double>(),
                       phi[1][4].item<double>());
      torch::Tensor result = torch::zeros({2, 1}, phi.options());
      interp->left(phi, 1, result);
      EXPECT_NEAR(result1, result[0].item<double>(), 1.E-6);
      EXPECT_NEAR(result2, result[1].item<double>(), 1.E-6);
    }
  }
}

TEST_P(DeviceTest, interp_weno5m_torch3) {
  auto interp = make_interp("weno5");
  interp->to(device, dtype);

  for (int i = 0; i < 10; ++i) {
    torch::Tensor phi =
        torch::randn({5, 2}, torch::device(device).dtype(dtype));
    if (dtype == torch::kFloat32) {
      auto result1 =
          interp_weno5(phi[0][0].item<float>(), phi[1][0].item<float>(),
                       phi[2][0].item<float>(), phi[3][0].item<float>(),
                       phi[4][0].item<float>());
      auto result2 =
          interp_weno5(phi[0][1].item<float>(), phi[1][1].item<float>(),
                       phi[2][1].item<float>(), phi[3][1].item<float>(),
                       phi[4][1].item<float>());
      torch::Tensor result = torch::zeros({1, 2}, phi.options());
      interp->left(phi, 0, result);
      result = result.squeeze(0);
      EXPECT_NEAR(result1, result[0].item<float>(), 1.E-6);
      EXPECT_NEAR(result2, result[1].item<float>(), 1.E-6);
    } else {
      auto result1 =
          interp_weno5(phi[0][0].item<double>(), phi[1][0].item<double>(),
                       phi[2][0].item<double>(), phi[3][0].item<double>(),
                       phi[4][0].item<double>());
      auto result2 =
          interp_weno5(phi[0][1].item<double>(), phi[1][1].item<double>(),
                       phi[2][1].item<double>(), phi[3][1].item<double>(),
                       phi[4][1].item<double>());
      torch::Tensor result = torch::zeros({1, 2}, phi.options());
      interp->left(phi, 0, result);
      result = result.squeeze(0);
      EXPECT_NEAR(result1, result[0].item<double>(), 1.E-6);
      EXPECT_NEAR(result2, result[1].item<double>(), 1.E-6);
    }
  }
}

TEST_P(DeviceTest, interp_weno5p_torch4) {
  auto interp = make_interp("weno5");
  interp->to(device, dtype);

  for (int i = 0; i < 10; ++i) {
    torch::Tensor phi = torch::randn({5}, torch::device(device).dtype(dtype));
    if (dtype == torch::kFloat32) {
      auto result1 = interp_weno5(phi[4].item<float>(), phi[3].item<float>(),
                                  phi[2].item<float>(), phi[1].item<float>(),
                                  phi[0].item<float>());
      auto result2 = torch::zeros({1}, phi.options());
      interp->right(phi, 0, result2);
      EXPECT_NEAR(result1, result2.item<float>(), 1.E-6);
    } else {
      auto result1 = interp_weno5(phi[4].item<double>(), phi[3].item<double>(),
                                  phi[2].item<double>(), phi[1].item<double>(),
                                  phi[0].item<double>());
      auto result2 = torch::zeros({1}, phi.options());
      interp->right(phi, 0, result2);
      EXPECT_NEAR(result1, result2.item<double>(), 1.E-6);
    }
  }
}

TEST_P(DeviceTest, interp_weno5p_torch5) {
  auto interp = make_interp("weno5");
  interp->to(device, dtype);

  for (int i = 0; i < 10; ++i) {
    torch::Tensor phi =
        torch::randn({2, 5}, torch::device(device).dtype(dtype));
    if (dtype == torch::kFloat32) {
      auto result1 =
          interp_weno5(phi[0][4].item<float>(), phi[0][3].item<float>(),
                       phi[0][2].item<float>(), phi[0][1].item<float>(),
                       phi[0][0].item<float>());
      auto result2 =
          interp_weno5(phi[1][4].item<float>(), phi[1][3].item<float>(),
                       phi[1][2].item<float>(), phi[1][1].item<float>(),
                       phi[1][0].item<float>());
      torch::Tensor result = torch::zeros({2, 1}, phi.options());
      interp->right(phi, 1, result);
      EXPECT_NEAR(result1, result[0].item<float>(), 1.E-6);
      EXPECT_NEAR(result2, result[1].item<float>(), 1.E-6);
    } else {
      auto result1 =
          interp_weno5(phi[0][4].item<double>(), phi[0][3].item<double>(),
                       phi[0][2].item<double>(), phi[0][1].item<double>(),
                       phi[0][0].item<double>());
      auto result2 =
          interp_weno5(phi[1][4].item<double>(), phi[1][3].item<double>(),
                       phi[1][2].item<double>(), phi[1][1].item<double>(),
                       phi[1][0].item<double>());
      torch::Tensor result = torch::zeros({2, 1}, phi.options());
      interp->right(phi, 1, result);
      EXPECT_NEAR(result1, result[0].item<double>(), 1.E-6);
      EXPECT_NEAR(result2, result[1].item<double>(), 1.E-6);
    }
  }
}

TEST_P(DeviceTest, interp_weno5p_torch6) {
  auto interp = make_interp("weno5");
  interp->to(device, dtype);

  for (int i = 0; i < 10; ++i) {
    torch::Tensor phi =
        torch::randn({5, 2}, torch::device(device).dtype(dtype));
    if (dtype == torch::kFloat32) {
      auto result1 =
          interp_weno5(phi[4][0].item<float>(), phi[3][0].item<float>(),
                       phi[2][0].item<float>(), phi[1][0].item<float>(),
                       phi[0][0].item<float>());
      auto result2 =
          interp_weno5(phi[4][1].item<float>(), phi[3][1].item<float>(),
                       phi[2][1].item<float>(), phi[1][1].item<float>(),
                       phi[0][1].item<float>());
      torch::Tensor result = torch::zeros({1, 2}, phi.options());
      interp->right(phi, 0, result);
      result = result.squeeze(0);
      EXPECT_NEAR(result1, result[0].item<float>(), 1.E-6);
      EXPECT_NEAR(result2, result[1].item<float>(), 1.E-6);
    } else {
      auto result1 =
          interp_weno5(phi[4][0].item<double>(), phi[3][0].item<double>(),
                       phi[2][0].item<double>(), phi[1][0].item<double>(),
                       phi[0][0].item<double>());
      auto result2 =
          interp_weno5(phi[4][1].item<double>(), phi[3][1].item<double>(),
                       phi[2][1].item<double>(), phi[1][1].item<double>(),
                       phi[0][1].item<double>());
      torch::Tensor result = torch::zeros({1, 2}, phi.options());
      interp->right(phi, 0, result);
      result = result.squeeze(0);
      EXPECT_NEAR(result1, result[0].item<double>(), 1.E-6);
      EXPECT_NEAR(result2, result[1].item<double>(), 1.E-6);
    }
  }
}

TEST(weno5, interp_weno5b) {
  double result = interp_weno5<double>(1, 2, 3, 4, 5);

  std::cout << "=== 1 pixels ===" << std::endl;

  result = interp_weno5<double>(1e9, 2, 3, 4, 5);
  std::cout << "1) " << result << std::endl;

  result = interp_weno5<double>(1, 1e9, 3, 4, 5);
  std::cout << "2) " << result << std::endl;

  result = interp_weno5<double>(1, 2, 1e9, 4, 5);
  std::cout << "x3) " << result << std::endl;

  result = interp_weno5<double>(1, 2, 3, 1e9, 5);
  std::cout << "4) " << result << std::endl;

  result = interp_weno5<double>(1, 2, 3, 4, 1e9);
  std::cout << "5) " << result << std::endl;

  std::cout << "=== 2 pixels ===" << std::endl;

  result = interp_weno5<double>(1e9, 1e9, 3, 4, 5);
  std::cout << "1) " << result << std::endl;

  result = interp_weno5<double>(1e9, 2, 1e9, 4, 5);
  std::cout << "x2) " << result << std::endl;

  result = interp_weno5<double>(1e9, 2, 3, 1e9, 5);
  std::cout << "3) " << result << std::endl;

  result = interp_weno5<double>(1e9, 2, 3, 4, 1e9);
  std::cout << "4) " << result << std::endl;

  result = interp_weno5<double>(1, 1e9, 1e9, 4, 5);
  std::cout << "x5) " << result << std::endl;

  result = interp_weno5<double>(1, 1e9, 3, 1e9, 5);
  std::cout << "6) " << result << std::endl;

  result = interp_weno5<double>(1, 1e9, 3, 4, 1e9);
  std::cout << "7) " << result << std::endl;

  result = interp_weno5<double>(1, 2, 1e9, 1e9, 5);
  std::cout << "x8) " << result << std::endl;

  result = interp_weno5<double>(1, 2, 1e9, 4, 1e9);
  std::cout << "x9) " << result << std::endl;

  result = interp_weno5<double>(1, 2, 3, 1e9, 1e9);
  std::cout << "10) " << result << std::endl;

  std::cout << "=== 3 pixels ===" << std::endl;
  result = interp_weno5<double>(1e9, 1e9, 1e9, 4, 5);
  std::cout << "x1) " << result << std::endl;

  result = interp_weno5<double>(1e9, 1e9, 3, 1e9, 5);
  std::cout << "2) " << result << std::endl;

  result = interp_weno5<double>(1e9, 1e9, 3, 4, 1e9);
  std::cout << "3) " << result << std::endl;

  result = interp_weno5<double>(1e9, 2, 1e9, 1e9, 5);
  std::cout << "x4) " << result << std::endl;

  result = interp_weno5<double>(1e9, 2, 1e9, 4, 1e9);
  std::cout << "x5) " << result << std::endl;

  result = interp_weno5<double>(1e9, 2, 3, 1e9, 1e9);
  std::cout << "6) " << result << std::endl;

  result = interp_weno5<double>(1, 1e9, 1e9, 1e9, 5);
  std::cout << "x7) " << result << std::endl;

  result = interp_weno5<double>(1, 1e9, 1e9, 4, 1e9);
  std::cout << "x8) " << result << std::endl;

  result = interp_weno5<double>(1, 1e9, 3, 1e9, 1e9);
  std::cout << "9) " << result << std::endl;

  result = interp_weno5<double>(1, 2, 1e9, 1e9, 1e9);
  std::cout << "x10) " << result << std::endl;

  std::cout << "=== 4 pixels ===" << std::endl;
  result = interp_weno5<double>(1e9, 1e9, 3, 1e9, 1e9);
  std::cout << "1) " << result << std::endl;

  result = interp_weno5<double>(1, 1, -3 / 1e9, 1, 1);
  std::cout << "1) " << result << std::endl;
}

int main(int argc, char** argv) {
  testing::InitGoogleTest(&argc, argv);

  return RUN_ALL_TESTS();
}
