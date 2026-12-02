#pragma once

#include <torch/types.h>

#include <utility>

namespace snap {
class MeshBlockImpl;
class CutCellReconstruction;
struct EBGravity;

// Two fluid-volume means and the slip-wall normal pressure gradient determine
// a quadratic pressure profile in s = x1 - height(x2,x3).
class HeightGraphPressure {
 public:
  explicit HeightGraphPressure(const MeshBlockImpl &block);
  void apply(torch::Tensor wall, const torch::Tensor &w,
             const CutCellReconstruction &cut, const EBGravity &ref) const;

 private:
  torch::Tensor cells_, weights_;
};

// q = w - u H_x vanishes on a stationary 2-D ridge. Fit q = b s + c s^2
// to the two lowest fluid-volume means, where s = x1 - H(x2).
class HeightGraphVelocity {
 public:
  using Coefficients = std::pair<torch::Tensor, torch::Tensor>;
  explicit HeightGraphVelocity(const MeshBlockImpl &block);
  Coefficients fit(const torch::Tensor &w) const;
  void top_face(torch::Tensor faces, const Coefficients &coeff) const;
  void side_faces(torch::Tensor faces, const Coefficients &coeff) const;

 private:
  int row_;
  torch::Tensor slope_, face_slope_, depth_, depth2_, face_depth_;
  torch::Tensor s1_, t1_, s2_, t2_, det_;
};
}  // namespace snap
