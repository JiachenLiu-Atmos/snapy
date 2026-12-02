#include <gtest/gtest.h>
#include <snap/snap.h>
#include <torch/torch.h>

#include <snap/hydro/hydro_dispatch.hpp>

#include "cuda_test_gate.hpp"

using namespace snap;

TEST(DryFluxCovariance, all_rows_match_tensor_stencil) {
  if (!snapy_cuda_test_enabled()) GTEST_SKIP() << "no CUDA device";
  const auto opts =
      torch::TensorOptions().device(torch::kCUDA).dtype(torch::kFloat32);
  for (int n : {7, 32, 141}) {
    auto w = 0.2 + torch::rand({ICY, 2, 3, n}, opts);
    auto enth = 1000.f * torch::rand_like(w[IDN]);
    auto wide = opts.dtype(torch::kFloat64);
    auto p = 1.e5 + 1.e-4 * torch::rand(enth.sizes(), wide);
    auto x = (1. + torch::rand({n}, wide)).cumsum(0);
    auto ds = torch::rand({n}, wide);
    auto s2 = torch::rand({n}, opts);
    int il = 3, iu = n - 4;
    for (int normal : {IVY, IVZ}) {
      auto interior = [n](const torch::Tensor& q) {
        return q.narrow(-1, 1, n - 2);
      };
      auto d1 = [n, &x](const torch::Tensor& q) -> torch::Tensor {
        auto width = (x.slice(0, 2) - x.slice(0, 0, n - 2)).to(q.options());
        return (q.slice(-1, 2) - q.slice(-1, 0, n - 2)) / width;
      };
      auto rho = w[IDN], un = w[normal], mass = rho * un;
      auto shift = interior(ds).to(opts);
      auto expected = torch::zeros_like(w);
      interior(expected[IDN]).copy_(-shift * d1(mass));
      interior(expected[IPR])
          .copy_(interior(s2 * rho) * d1(enth / rho) * d1(un) -
                 shift * d1(enth * un));
      for (int v = IVX; v <= IVZ; ++v)
        interior(expected[v]).copy_(-shift * d1(mass * w[v]));
      auto dp = d1(p);
      dp.select(-1, il - 1)
          .copy_((p.select(-1, il + 1) - p.select(-1, il)) /
                 (x[il + 1] - x[il]));
      dp.select(-1, iu - 1)
          .copy_((p.select(-1, iu) - p.select(-1, iu - 1)) /
                 (x[iu] - x[iu - 1]));
      interior(expected[normal]).sub_(interior(ds) * dp);
      auto out = torch::empty_like(w);
      at::native::call_dry_covariance(w.device().type(), w, enth, p, x, s2, ds,
                                      out, normal, il, iu);
      for (int v = 0; v < ICY; ++v)
        EXPECT_TRUE(torch::equal(out[v], expected[v]))
            << "n=" << n << " normal=" << normal << " row=" << v;
    }
  }
}
