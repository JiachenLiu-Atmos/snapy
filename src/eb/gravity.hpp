#pragma once

#include <torch/types.h>

#include <array>
#include <memory>

#include "topography.hpp"

namespace snap {
class MeshBlockImpl;

// Dry isothermal reference, sampled at fluid-volume and open-face centroids.
// E denotes gas energy; the conservative transport variable is E + rho*phi.
struct EBGravity {
  explicit EBGravity(MeshBlockImpl const& block);
  torch::Tensor normalized(torch::Tensor const& w,
                           MeshBlockImpl const& b) const;
  void restore(torch::Tensor lr, int d) const;
  void add(torch::Tensor du, torch::Tensor const& rho,
           const std::array<torch::Tensor, 3>& flux, double dt) const;

  double g, pref, rt;
  std::shared_ptr<HeightGraphPressure> topography;
  std::shared_ptr<HeightGraphVelocity> terrain_velocity;
  torch::Tensor sigma, rho0, energy0, phi, wall_sigma, force0;
  std::array<torch::Tensor, 3> face_sigma, work_low, work_high;
};
}  // namespace snap
