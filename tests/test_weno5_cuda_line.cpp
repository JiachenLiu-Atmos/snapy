// Check CUDA reconstruction on rows shorter and longer than 1024 cells.

#include <gtest/gtest.h>
#include <torch/torch.h>

#include <cmath>
#include <exception>
#include <snap/recon/recon_dispatch.hpp>
#include <snap/recon/reconstruct.hpp>
#include <sstream>
#include <vector>

#include "cuda_test_gate.hpp"
#include "make_interp.hpp"

using namespace snap;

namespace {

enum class Kind { Weno5, Weno3, Cp5, Cp3 };

char const* kind_name(Kind kind) {
  switch (kind) {
    case Kind::Weno5:
      return "weno5";
    case Kind::Weno3:
      return "weno3";
    case Kind::Cp5:
      return "cp5";
    case Kind::Cp3:
      return "cp3";
  }
  return "unknown";
}

int overhang(Kind kind) {
  switch (kind) {
    case Kind::Weno5:
    case Kind::Cp5:
      return 4;
    case Kind::Weno3:
    case Kind::Cp3:
      return 2;
  }
  return 0;
}

// left or right faces of w along dim; with x1f (the x1 faces of w's cells,
// ghosts included) the interpolator takes its stretched-x1 rows.
torch::Tensor recon(Kind kind, torch::Tensor w, int dim, torch::Device device,
                    bool left = true, torch::Tensor x1f = {}) {
  auto out_sizes = w.sizes().vec();
  out_sizes[dim] -= overhang(kind);
  auto out = torch::empty(out_sizes, w.options().device(device));
  auto input = w.to(device);
  auto run = [&](auto& interp) {
    interp->to(device, w.scalar_type());
    if (x1f.defined()) {
      interp->set_x1_coeffs(x1f);
    }
    if (left) {
      interp->left(input, dim, out);
    } else {
      interp->right(input, dim, out);
    }
  };
  if (kind == Kind::Weno5) {
    auto interp = make_interp("weno5");
    run(interp);
  } else if (kind == Kind::Weno3) {
    auto interp = make_interp("weno3");
    run(interp);
  } else if (kind == Kind::Cp5) {
    auto interp = make_interp("cp5");
    run(interp);
  } else {
    auto interp = make_interp("cp3");
    run(interp);
  }
  if (device.is_cuda()) {
    torch::cuda::synchronize();
  }
  return out;
}

torch::Tensor make_line(int nvar, int n, torch::TensorOptions opts) {
  auto x = torch::arange(n, opts);
  auto w = torch::empty({nvar, 1, 1, n}, opts);
  for (int v = 0; v < nvar; ++v) {
    w[v][0][0] = torch::sin((v + 1) * x / n);
  }
  return w;
}

void expect_matches_cpu(Kind kind, torch::Tensor w, int dim) {
  torch::Tensor cpu, gpu;
  ASSERT_NO_THROW(cpu = recon(kind, w, dim, torch::kCPU));
  bool launched = true;
  try {
    gpu = recon(kind, w, dim, torch::kCUDA);
  } catch (std::exception const& err) {
    launched = false;
    ADD_FAILURE() << kind_name(kind) << " dim=" << dim << " shape=" << w.sizes()
                  << " CUDA failed: " << err.what();
  }
  if (!launched) {
    return;
  }
  auto diff = (gpu.cpu() - cpu).abs().max().item<double>();
  EXPECT_LT(diff, 1e-12) << kind_name(kind) << " dim=" << dim
                         << " shape=" << w.sizes() << " max abs diff " << diff;
}

}  // namespace

// Both padded faces must agree with the corresponding compact values,
// including the duplicate faces at either end.
TEST(recon_cuda, full_faces_match_padded_compact_interpolation) {
  if (!snapy_cuda_test_enabled()) GTEST_SKIP() << "no CUDA device";
  for (auto dtype : {torch::kFloat32, torch::kFloat64}) {
    auto opts = torch::TensorOptions().device(torch::kCUDA).dtype(dtype);
    for (auto name : {"cp3", "weno3", "cp5", "weno5"}) {
      auto options = ReconstructOptionsImpl::create();
      options->interp()->type(name).scale(true);
      int ng = make_interp(name)->stencils() / 2 + 1;
      for (int dim : {1, 2, 3}) {
        for (int length : {2 * ng, 31, 1024, 1025}) {
          ReconstructImpl recon(options);
          recon.to(torch::kCUDA, dtype);
          auto interp = recon.pinterp1;
          SCOPED_TRACE(::testing::Message()
                       << name << " dim=" << dim << " length=" << length);
          std::vector<int64_t> shape{5, 2, 3, 4};
          shape[dim] = length;
          auto w = torch::rand(shape, opts);
          auto check = [&] {
            auto [minus, plus] = interp->forward(w, dim);
            auto j = torch::arange(length, opts.dtype(torch::kLong))
                         .clamp(ng, length - ng) -
                     ng;
            auto expect = torch::stack(
                {plus.index_select(dim, j), minus.index_select(dim, j + 1)});
            EXPECT_TRUE(
                torch::equal(recon.forward(w, dim), expect.clamp_min_(0)));
          };
          check();
          if (dim == 3 && interp->stencils() == 5) {
            auto faces = torch::linspace(0., 1., length + 1, torch::kFloat64);
            recon.set_x1_faces(faces + 0.125 * faces.square());
            check();
          }
        }
      }
    }
  }
}

TEST(recon_cuda, split_radial_floor_matches_wide_reference) {
  if (!snapy_cuda_test_enabled()) GTEST_SKIP() << "no CUDA device";
  auto narrow =
      torch::TensorOptions().device(torch::kCUDA).dtype(torch::kFloat32);
  auto wide = narrow.dtype(torch::kFloat64);
  auto p = torch::tensor({1.e-4, 0., -3., 7.}, narrow);
  auto rho = torch::tensor({-1., -2., 2., 1.e-8}, narrow);
  auto pf = torch::empty_like(p, narrow.dtype(torch::kBool));
  auto rf = torch::empty_like(pf);
  auto base = torch::tensor({1.e5, 1.e5, 1., 0.}, wide);
  auto delta = torch::tensor({1.e-6, 2.e-6, -1.e-6, 1.}, wide);
  auto gauge = torch::tensor({-1.e5, -1.e5, 0., 0.}, wide);
  auto dr = torch::tensor({1. + 1.e-10, 2., -3., 0.}, wide);
  auto fallback = torch::tensor({4., 5., 6., 7.}, wide);
  auto goodp = (p + base) + gauge > 0.;
  auto goodr = rho + dr > 0.;
  auto expected_p = torch::where(goodp, p + delta, delta - gauge).to(narrow);
  auto expected_r = torch::where(goodr, rho + dr, fallback).to(narrow);
  auto iter = at::TensorIteratorConfig()
                  .resize_outputs(false)
                  .check_all_same_dtype(false)
                  .add_output(p)
                  .add_output(rho)
                  .add_output(pf)
                  .add_output(rf)
                  .add_input(base)
                  .add_input(delta)
                  .add_input(gauge)
                  .add_input(dr)
                  .add_input(fallback)
                  .build();
  at::native::call_restore_split_face(p.device().type(), iter);
  EXPECT_TRUE(torch::equal(expected_p, p));
  EXPECT_TRUE(torch::equal(expected_r, rho));
  EXPECT_TRUE(torch::equal(pf, goodp.logical_not()));
  EXPECT_TRUE(torch::equal(rf, goodr.logical_not()));
}

TEST(recon_cuda, weno5_direct_loads_support_strided_inputs_and_outputs) {
  if (!snapy_cuda_test_enabled()) GTEST_SKIP() << "no CUDA device";
  auto options = ReconstructOptionsImpl::create();
  options->interp()->type("weno5");
  for (auto dtype : {torch::kFloat32, torch::kFloat64}) {
    SCOPED_TRACE(dtype);
    ReconstructImpl recon(options);
    auto w = (1.5 + torch::rand({2, 3, 17, 23},
                                torch::device(torch::kCUDA).dtype(dtype)))
                 .transpose(2, 3);
    recon.to(torch::kCUDA, dtype);
    auto oracle = make_interp("weno5");
    oracle->options->scale(options->interp()->scale());
    oracle->to(torch::kCPU, dtype);
    double tol = dtype == torch::kFloat32 ? 2.e-6 : 1.e-13;
    for (int dim : {2, 3}) {
      SCOPED_TRACE(dim);
      auto [minus, plus] = oracle->forward(w.cpu().contiguous(), dim);
      auto storage = torch::full_like(minus, -1., w.options())
                         .unsqueeze(-1)
                         .repeat({1, 1, 1, 1, 3});
      auto left = storage.select(-1, 0), right = storage.select(-1, 2);
      recon.pinterp1->forward(w, dim, left, right);
      EXPECT_TRUE(torch::allclose(left.cpu(), minus, tol, tol));
      EXPECT_TRUE(torch::allclose(right.cpu(), plus, tol, tol));
      EXPECT_TRUE((storage.select(-1, 1) == -1.).all().item<bool>());
      auto faces = recon.forward(w, dim);
      int n = w.size(dim);
      auto face = torch::arange(n, torch::kInt64).clamp(3, n - 3);
      EXPECT_TRUE(torch::allclose(faces[IRT].cpu(),
                                  minus.index_select(dim, face - 2), tol, tol));
      EXPECT_TRUE(torch::allclose(faces[ILT].cpu(),
                                  plus.index_select(dim, face - 3), tol, tol));
    }
  }
}

TEST(recon_cuda, line_above_1024_matches_cpu) {
  if (!snapy_cuda_test_enabled()) {
    GTEST_SKIP() << "no CUDA device";
  }
  auto opts = torch::TensorOptions().dtype(torch::kFloat64);
  Kind kinds[] = {Kind::Weno5, Kind::Weno3, Kind::Cp5, Kind::Cp3};
  for (Kind kind : kinds) {
    for (int n : {32, 1024, 1025, 1030, 1280}) {
      expect_matches_cpu(kind, make_line(5, n, opts), /*dim=*/3);
    }
    // Different input on each line exposes accidental reuse of a line offset.
    auto two = torch::empty({5, 1, 2, 1025}, opts);
    auto x = torch::arange(1025, opts);
    for (int v = 0; v < 5; ++v) {
      two[v][0][0] = torch::sin((v + 1) * x / 1025);
      two[v][0][1] = torch::cos((v + 1) * x / 1025);
    }
    expect_matches_cpu(kind, two, /*dim=*/3);

    // Reconstruction along dim 2, so the line stride is not 1.
    auto narrow = torch::empty({5, 1, 32, 4}, opts);
    auto y = torch::arange(32, opts);
    for (int v = 0; v < 5; ++v) {
      for (int a = 0; a < 4; ++a) {
        narrow[v][0].select(1, a) = torch::sin((v + 1) * y / 32 + a);
      }
    }
    expect_matches_cpu(kind, narrow, /*dim=*/2);

    auto wide = torch::empty({5, 1, 1030, 4}, opts);
    auto z = torch::arange(1030, opts);
    for (int v = 0; v < 5; ++v) {
      for (int a = 0; a < 4; ++a) {
        wide[v][0].select(1, a) = torch::sin((v + 1) * z / 1030 + a);
      }
    }
    expect_matches_cpu(kind, wide, /*dim=*/2);
  }
}

namespace {

// nvar variables over many decades, as chemical tracers have, on a
// {nvar, 2, 3, 3} block with n cells along dim.
torch::Tensor many_tracers(int nvar, int dim, int n,
                           torch::TensorOptions opts) {
  std::vector<int64_t> shape = {nvar, 2, 3, 3};
  shape[dim] = n;
  auto w = torch::empty(shape, opts);
  auto x = torch::arange(w[0].numel(), opts).view(w[0].sizes());
  for (int v = 0; v < nvar; ++v) {
    w[v] =
        std::pow(10., -0.3 * (v % 60)) * (1.5 + torch::sin((v + 1) * x / 37.));
  }
  return w;
}

// Every variable of one CUDA call on w must equal, bit for bit, its own
// one-variable call.
void expect_each_as_alone(Kind kind, torch::Tensor w, int dim, bool left,
                          torch::Tensor x1f, torch::Dtype bits) {
  std::ostringstream where;
  where << kind_name(kind) << (left ? " left" : " right") << " dim=" << dim
        << " n=" << w.size(dim) << " nvar=" << w.size(0)
        << (x1f.defined() ? " stretched" : " uniform");
  torch::Tensor all;
  try {
    all = recon(kind, w, dim, torch::kCUDA, left, x1f).cpu();
  } catch (std::exception const& err) {
    ADD_FAILURE() << where.str() << " CUDA failed: " << err.what();
    return;
  }
  for (int v = 0; v < w.size(0); ++v) {
    auto one = recon(kind, w.narrow(0, v, 1).contiguous(), dim, torch::kCUDA,
                     left, x1f)
                   .cpu();
    ASSERT_TRUE(torch::equal(all.narrow(0, v, 1).contiguous().view(bits),
                             one.view(bits)))
        << where.str() << " variable " << v << " differs from its own launch";
  }
}

struct ManyCase {
  torch::Dtype dtype;
  torch::Dtype bits;
  int nvar;
};

// 57 fp64 variables fill 48 KB on a 106-cell line; 58 is one past it.
constexpr ManyCase kManyCases[] = {{torch::kFloat64, torch::kInt64, 57},
                                   {torch::kFloat64, torch::kInt64, 58},
                                   {torch::kFloat64, torch::kInt64, 90},
                                   {torch::kFloat32, torch::kInt32, 116}};

}  // namespace

// These cases crossed the old 48 KB shared-memory limit with many tracers.
// Each variable must match its own launch on both contiguous and strided axes.
TEST(recon_cuda, many_variables_match_one_at_a_time) {
  if (!snapy_cuda_test_enabled()) {
    GTEST_SKIP() << "no CUDA device";
  }
  for (auto const& cs : kManyCases) {
    auto opts = torch::TensorOptions().dtype(cs.dtype);
    for (Kind kind : {Kind::Weno5, Kind::Weno3, Kind::Cp5, Kind::Cp3}) {
      for (int dim : {3, 2}) {
        for (int n : {70, 106}) {
          auto w = many_tracers(cs.nvar, dim, n, opts);
          for (bool left : {true, false}) {
            expect_each_as_alone(kind, w, dim, left, {}, cs.bits);
          }
        }
      }
    }
  }
}

// The same on a stretched x1 grid, where WENO5 and cp5 take per-face rows
// (cells growing by 1.1 per cell, so every face's row differs).
TEST(recon_cuda, many_variables_match_one_at_a_time_stretched_x1) {
  if (!snapy_cuda_test_enabled()) {
    GTEST_SKIP() << "no CUDA device";
  }
  constexpr double kRatio = 1.1;
  for (auto const& cs : kManyCases) {
    auto opts = torch::TensorOptions().dtype(cs.dtype);
    for (Kind kind : {Kind::Weno5, Kind::Cp5}) {
      for (int n : {70, 106}) {
        auto widths = torch::pow(kRatio, torch::arange(n, torch::kFloat64));
        auto x1f = torch::cat(
            {torch::zeros(1, torch::kFloat64), torch::cumsum(widths, 0)});
        auto w = many_tracers(cs.nvar, /*dim=*/3, n, opts);
        for (bool left : {true, false}) {
          expect_each_as_alone(kind, w, 3, left, x1f, cs.bits);
        }
      }
    }
  }
}
