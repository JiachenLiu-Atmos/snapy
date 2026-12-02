// The EOS species sums on CUDA: bitwise equal to the per-species loop on
// strided (nvar, nc3, nc2, nc1) views, in FP64 and FP32, in one launch a call.
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAGuard.h>
#include <gtest/gtest.h>
#include <torch/torch.h>

#include <snap/eos/species_sum.hpp>

#include "cuda_test_gate.hpp"

using namespace snap;
using torch::Tensor;

// the loop of species_sum.hpp at 2f4da591, the reference
Tensor ref_dot(Tensor y, Tensor c) {
  auto a = y[0] * c[0];
  for (int64_t k = 1; k < y.size(0); ++k) a = a + y[k] * c[k];
  return a;
}
Tensor ref_total(Tensor y) {
  auto a = y[0];
  for (int64_t k = 1; k < y.size(0); ++k) a = a + y[k];
  return a;
}
Tensor ref_complement(Tensor like, Tensor y) {
  auto a = torch::ones_like(like);
  for (int64_t k = 0; k < y.size(0); ++k) a = a - y[k];
  return a;
}

// kernel nodes one call records into a CUDA graph
template <typename F>
size_t launches(F f) {
  at::cuda::CUDAGraph g(/*keep_graph=*/true);
  auto s = c10::cuda::getStreamFromPool();
  c10::cuda::CUDAStreamGuard guard(s);
  g.capture_begin();
  f();
  g.capture_end();
  size_t n = 0;
  C10_CUDA_CHECK(cudaGraphGetNodes(g.raw_cuda_graph(), nullptr, &n));
  return n;
}

TEST(SpeciesSumCuda, BitwiseOnStridedViewsInOneLaunch) {
  if (!snapy_cuda_test_enabled()) GTEST_SKIP() << "no CUDA";
  torch::manual_seed(7);
  for (auto dt : {torch::kFloat64, torch::kFloat32}) {
    auto o = torch::TensorOptions().dtype(dt).device(torch::kCUDA);
    // magnitudes spread over 1e-6..1e6, so a fused multiply-add would show
    auto u = torch::rand({14, 5, 7, 9}, o) *
             torch::pow(10., torch::randint(-6, 7, {14, 5, 7, 9}, o));
    for (int64_t ny : {1, 2, 9}) {
      auto c = torch::randn({2 * ny}, o).slice(0, 0, 2 * ny, 2);  // strided c
      for (auto y : {u.narrow(0, 5, ny), u.narrow(0, 5, ny).narrow(2, 1, 4)}) {
        auto like = y[0];
        EXPECT_TRUE(torch::equal(species_dot(y, c), ref_dot(y, c))) << ny;
        EXPECT_TRUE(torch::equal(species_total(y), ref_total(y))) << ny;
        EXPECT_TRUE(
            torch::equal(species_complement(like, y), ref_complement(like, y)))
            << ny;
        EXPECT_EQ(launches([&] { species_dot(y, c); }), 1u) << ny;
        // ny = 1: the total is y[0] itself, no launch
        EXPECT_EQ(launches([&] { species_total(y); }), ny > 1 ? 1u : 0u) << ny;
        EXPECT_EQ(launches([&] { species_complement(like, y); }), 1u) << ny;
      }
    }
  }
}
