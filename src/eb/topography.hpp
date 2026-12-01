#pragma once

#include <torch/types.h>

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
}  // namespace snap
