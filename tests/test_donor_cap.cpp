// external
#include <gtest/gtest.h>
#include <torch/torch.h>

// snap
#include <snap/snap.h>

#include <snap/hydro/hydro.hpp>
#include <snap/implicit/implicit_dispatch.hpp>
#include <snap/mesh/mesh.hpp>

#include "cuda_test_gate.hpp"

using namespace snap;

// The passive-scalar donor cap of the implicit transfer must count what a
// cell receives through the face above before it limits what the cell sends
// through the face below (#484), and a cell the explicit update left SHORT
// must fill its shortfall from that inflow before it passes anything on. A
// tracer that varies with height sees both; a uniform one sees neither.
// Three cells of unit volume; P(i) is the transfer through the face between
// cells i-1 and i, negative = downward; held(i) is the cell's tracer content
// after the explicit update, signed.
//
// These call donor_cap alone. At 9e9dd11f the downward case already passed
// here, because the fault was the caller's cut of the content at zero in
// carry_implicit_transfer, before donor_cap saw it (test_tracer_shortfall
// covers that path with full steps); the upward case failed here, because
// donor_cap started the upward limit from the signed content and turned a
// 0.15 upward request into a -0.1 downward send.

namespace {

void downward_fills_the_shortfall_first(torch::Device dev) {
  auto opt = torch::dtype(torch::kFloat64).device(dev);
  auto held = torch::tensor({0.2, -0.1, 1.0}, opt).view({1, 1, 1, 3});
  // 0.15 asked down through both faces
  auto P = torch::tensor({0.0, -0.15, -0.15}, opt).view({1, 1, 1, 3});
  at::native::donor_cap(dev.type(), P, held, 0, 2);
  auto p = P.cpu().flatten();
  EXPECT_NEAR(p[2].item<double>(), -0.15, 1e-12);  // cell 2 holds 1
  // cell 1 holds -0.1, receives 0.15: it may send on 0.05, not 0.15
  EXPECT_NEAR(p[1].item<double>(), -0.05, 1e-12);
  auto end = held.cpu().flatten() +
             torch::tensor({-p[1].item<double>(),
                            p[1].item<double>() - p[2].item<double>(),
                            p[2].item<double>()});
  EXPECT_GE(end[1].item<double>(), 0.0);
}

// A short cell behind a relaying neighbour (XinyueWang05, review 6501678664):
// the donor's own neighbour is not short, but has to pass the tracer on. Four
// cells; before the fix the donor split its content by request size and the
// far cell ended at -0.5 (and the mirrored case too).
void relay_passes_the_need_on(torch::Device dev) {
  auto opt = torch::dtype(torch::kFloat64).device(dev);
  // cell 1 holds 1, asked 1 down to cell 0 and 1 up to cell 2, which is asked
  // to pass 1 up to the short cell 3: everything goes up
  auto held = torch::tensor({0.0, 1.0, 0.0, -1.0}, opt).view({1, 1, 1, 4});
  auto P = torch::tensor({0.0, -1.0, 1.0, 1.0}, opt).view({1, 1, 1, 4});
  at::native::donor_cap(dev.type(), P, held, 0, 3);
  auto p = P.cpu().flatten();
  EXPECT_NEAR(p[1].item<double>(), 0.0, 1e-12);
  EXPECT_NEAR(p[2].item<double>(), 1.0, 1e-12);
  EXPECT_NEAR(p[3].item<double>(), 1.0, 1e-12);
  // mirrored: cell 2 holds 1, asked 1 down to cell 1, which is asked to pass
  // 1 down to the short cell 0, and 1 up to cell 3: everything goes down
  held = torch::tensor({-1.0, 0.0, 1.0, 0.0}, opt).view({1, 1, 1, 4});
  P = torch::tensor({0.0, -1.0, -1.0, 1.0}, opt).view({1, 1, 1, 4});
  at::native::donor_cap(dev.type(), P, held, 0, 3);
  p = P.cpu().flatten();
  EXPECT_NEAR(p[1].item<double>(), -1.0, 1e-12);
  EXPECT_NEAR(p[2].item<double>(), -1.0, 1e-12);
  EXPECT_NEAR(p[3].item<double>(), 0.0, 1e-12);  // cell 2 has nothing left
}

// Two more columns (UCzhangxi, design thread): a donor with a short
// neighbour on each side repays both; a need passed on through a cell that
// is short itself.
void two_sided_and_passed_on(torch::Device dev) {
  auto opt = torch::dtype(torch::kFloat64).device(dev);
  // middle cell holds 1, asked 0.1 down and 0.2 up: both neighbours repaid
  auto held = torch::tensor({-0.1, 1.0, -0.2}, opt).view({1, 1, 1, 3});
  auto P = torch::tensor({0.0, -0.1, 0.2}, opt).view({1, 1, 1, 3});
  at::native::donor_cap(dev.type(), P, held, 0, 2);
  auto p = P.cpu().flatten();
  EXPECT_NEAR(p[1].item<double>(), -0.1, 1e-12);
  EXPECT_NEAR(p[2].item<double>(), 0.2, 1e-12);
  // (-0.5, -0.1, 0.7, 0): 0.5 asked down through the lower face of cell 1
  // and 0.6 down through the lower face of cell 2; cell 1 relays the need,
  // the cells end at 0, 0, 0.1, 0
  held = torch::tensor({-0.5, -0.1, 0.7, 0.0}, opt).view({1, 1, 1, 4});
  P = torch::tensor({0.0, -0.5, -0.6, 0.0}, opt).view({1, 1, 1, 4});
  at::native::donor_cap(dev.type(), P, held, 0, 3);
  p = P.cpu().flatten();
  EXPECT_NEAR(p[1].item<double>(), -0.5, 1e-12);
  EXPECT_NEAR(p[2].item<double>(), -0.6, 1e-12);
  EXPECT_NEAR(p[3].item<double>(), 0.0, 1e-12);
}

// XinyueWang05's five-cell case (design thread): (-0.5, 0, 1.2, 0, -0.5),
// the centre asked 2 up and 1 down, each end's neighbour asked to pass
// exactly 0.5 on. The requests exceed what the centre holds, so this is the
// case that tells a SIGNED held in need_dn from a clipped one: signed, 0.5
// is reserved for each end and no cell ends negative (0, 0.05, 0, 0.15, 0,
// sum 0.2); clipped, nothing is reserved for the bottom and it ends near
// -0.22.
void five_cells_reserve_both_ends(torch::Device dev) {
  auto opt = torch::dtype(torch::kFloat64).device(dev);
  auto held =
      torch::tensor({-0.5, 0.0, 1.2, 0.0, -0.5}, opt).view({1, 1, 1, 5});
  auto P = torch::tensor({0.0, -0.5, -1.0, 2.0, 0.5}, opt).view({1, 1, 1, 5});
  at::native::donor_cap(dev.type(), P, held, 0, 4);
  auto p = P.cpu().flatten();
  EXPECT_NEAR(p[1].item<double>(), -0.5, 1e-12);   // the bottom repaid
  EXPECT_NEAR(p[2].item<double>(), -0.55, 1e-12);  // 0.5 reserved + 0.05 share
  EXPECT_NEAR(p[3].item<double>(), 0.65, 1e-12);   // what the centre has left
  EXPECT_NEAR(p[4].item<double>(), 0.5, 1e-12);    // the top repaid
  double end[5] = {-0.5 + 0.5, 0.0 + 0.55 - 0.5, 1.2 - 0.55 - 0.65,
                   0.0 + 0.65 - 0.5, -0.5 + 0.5};
  double got[5] = {
      held.cpu().flatten()[0].item<double>() - p[1].item<double>(),
      held.cpu().flatten()[1].item<double>() + p[1].item<double>() -
          p[2].item<double>(),
      held.cpu().flatten()[2].item<double>() + p[2].item<double>() -
          p[3].item<double>(),
      held.cpu().flatten()[3].item<double>() + p[3].item<double>() -
          p[4].item<double>(),
      held.cpu().flatten()[4].item<double>() + p[4].item<double>()};
  for (int i = 0; i < 5; ++i) {
    EXPECT_NEAR(got[i], end[i], 1e-12);
    EXPECT_GE(got[i], -1e-12);
  }
}

void upward_starts_from_the_cut_content(torch::Device dev) {
  auto opt = torch::dtype(torch::kFloat64).device(dev);
  auto held = torch::tensor({-0.1, 0.2, 1.0}, opt).view({1, 1, 1, 3});
  auto P = torch::tensor({0.0, 0.15, 0.15}, opt).view({1, 1, 1, 3});
  at::native::donor_cap(dev.type(), P, held, 0, 2);
  auto p = P.cpu().flatten();
  EXPECT_NEAR(p[1].item<double>(), 0.0,
              1e-12);  // a short cell sends nothing up
  EXPECT_NEAR(p[2].item<double>(), 0.15, 1e-12);  // cell 1 holds 0.2
}

// The same through the caller, carry_implicit_transfer, which is where the
// fault lived at 9e9dd11f (it cut the content at zero before donor_cap saw
// it): a cell short by 0.5 receives 1 from below and is asked for 1 upward,
// so only 0.5 may leave; the three cells end at 0, 0 and 0.7. At 9e9dd11f they
// ended at 0, -0.5 and 1.2. The dry transfer is written into the IVY slot of
// the implicit mass correction in mass units after one short stage has sized
// the buffers; the signed contents go in through ds; tracer ratio 1.
void upward_send_through_the_caller(torch::Device dev) {
  auto op = MeshOptionsImpl::from_yaml("test_tracer_dry_convention.yaml");
  auto lo = op->block()->layout();
  lo->device(dev.is_cuda() ? "cuda" : "cpu").backend("gloo");
  if (dev.is_cuda()) lo->device_id(0);
  auto mesh = Mesh(op);
  if (dev.is_cuda()) mesh->to(dev, torch::kFloat64);
  auto block = mesh->blocks.front();
  auto co = block->pcoord->options;
  int nc1 = co->nc1(), nc2 = co->nc2(), nc3 = co->nc3(), ng = co->nghost();

  // a resting isothermal column, only to size the implicit buffers with one
  // short stage
  MeshVariables state(1);
  auto w = torch::zeros({ICY + 2, nc3, nc2, nc1},
                        torch::kFloat64);  // dry + vapor + cloud
  auto z = block->pcoord->x1v.cpu().to(torch::kFloat64).view({1, 1, -1});
  auto p = 1.e5 * torch::exp(-9.8 * z / (287. * 300.));
  w[IDN].copy_(p / (287. * 300.));
  w[IPR].copy_(p);
  state[0]["hydro_w"] = w.to(dev);
  state[0]["scalar_r"] =
      torch::ones({1, nc3, nc2, nc1}, torch::kFloat64).to(dev);
  mesh->initialize(state);
  mesh->forward(state, 1.e-3, 0);

  auto hydro = block->phydro;
  auto mc = hydro->implicit_mass_correction();
  ASSERT_GT(mc.numel(), 0);
  mc.zero_();
  auto vol = block->pcoord->cell_volume().to(torch::kFloat64);
  // the deck has nx3 = 1: that axis carries no ghost cells
  int k = nc3 > 1 ? ng : 0, j = nc2 > 1 ? ng : 0, i0 = block->pcoord->il() + 5;
  double v0 = vol.index({k, j, i0}).item<double>();
  double v1 = vol.index({k, j, i0 + 1}).item<double>();
  double v2 = vol.index({k, j, i0 + 2}).item<double>();
  // M through the face below cell i (slot IVY): +1 up into i0+1 and into i0+2
  mc.index_put_({IVY, k, j, i0 + 1}, 1.0);
  mc.index_put_({IVY, k, j, i0 + 2}, 1.0);

  auto s = torch::zeros_like(state[0]["scalar_r"]);
  s.index_put_({0, k, j, i0}, 1.0 / v0);
  s.index_put_({0, k, j, i0 + 1}, -0.5 / v1);
  s.index_put_({0, k, j, i0 + 2}, 0.2 / v2);
  Variables vars{{"scalar_r", torch::ones_like(s)}, {"scalar_s", s}};
  auto ds = torch::zeros_like(s);
  hydro->carry_implicit_transfer(vars, ds);
  auto end = ((s + ds) * vol).cpu();
  EXPECT_NEAR(end.index({0, k, j, i0}).item<double>(), 0.0, 1e-12);
  EXPECT_NEAR(end.index({0, k, j, i0 + 1}).item<double>(), 0.0, 1e-12);
  EXPECT_NEAR(end.index({0, k, j, i0 + 2}).item<double>(), 0.7, 1e-12);
  // nothing else moved
  auto rest = (ds * vol).cpu().abs();
  rest.index_put_({0, k, j, torch::indexing::Slice(i0, i0 + 3)}, 0.0);
  EXPECT_LT(rest.max().item<double>(), 1e-12);
}

}  // namespace

TEST(donor_cap, downward_fills_the_shortfall_first_cpu) {
  downward_fills_the_shortfall_first(torch::kCPU);
}

TEST(donor_cap, upward_starts_from_the_cut_content_cpu) {
  upward_starts_from_the_cut_content(torch::kCPU);
}

TEST(donor_cap, downward_fills_the_shortfall_first_cuda) {
  if (!snapy_cuda_test_enabled()) GTEST_SKIP() << "CPU build or no CUDA device";
  downward_fills_the_shortfall_first(torch::kCUDA);
}

TEST(donor_cap, upward_starts_from_the_cut_content_cuda) {
  if (!snapy_cuda_test_enabled()) GTEST_SKIP() << "CPU build or no CUDA device";
  upward_starts_from_the_cut_content(torch::kCUDA);
}

TEST(donor_cap, relay_passes_the_need_on_cpu) {
  relay_passes_the_need_on(torch::kCPU);
}

TEST(donor_cap, relay_passes_the_need_on_cuda) {
  if (!snapy_cuda_test_enabled()) GTEST_SKIP() << "CPU build or no CUDA device";
  relay_passes_the_need_on(torch::kCUDA);
}

TEST(donor_cap, two_sided_and_passed_on_cpu) {
  two_sided_and_passed_on(torch::kCPU);
}

TEST(donor_cap, two_sided_and_passed_on_cuda) {
  if (!snapy_cuda_test_enabled()) GTEST_SKIP() << "CPU build or no CUDA device";
  two_sided_and_passed_on(torch::kCUDA);
}

TEST(donor_cap, five_cells_reserve_both_ends_cpu) {
  five_cells_reserve_both_ends(torch::kCPU);
}

TEST(donor_cap, five_cells_reserve_both_ends_cuda) {
  if (!snapy_cuda_test_enabled()) GTEST_SKIP() << "CPU build or no CUDA device";
  five_cells_reserve_both_ends(torch::kCUDA);
}

TEST(donor_cap, upward_send_nets_the_shortfall) {
  upward_send_through_the_caller(torch::kCPU);
}

TEST(donor_cap, upward_send_nets_the_shortfall_cuda) {
  if (!snapy_cuda_test_enabled()) GTEST_SKIP() << "CPU build or no CUDA device";
  upward_send_through_the_caller(torch::kCUDA);
}
