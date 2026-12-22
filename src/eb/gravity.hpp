#pragma once

#include <torch/types.h>

#include <array>
#include <memory>

#include "redistribution.hpp"
#include "topography.hpp"

namespace snap {
class EquationOfStateImpl;
class MeshBlockImpl;

// Temperature of the dry isothermal background: dynamics
// eb-background-temperature, or reference-state Tref when that key is 0.
double eb_background_temperature(MeshBlockImpl const& block);

// Dry isothermal reference, sampled at fluid-volume and open-face centroids.
// E denotes gas energy; the conservative transport variable is E + rho*phi,
// with rho the total density (dry density IDN plus the species rows ICY..).
// Vapor and condensates are departures from a reference that has none.
struct EBGravity {
  explicit EBGravity(MeshBlockImpl const& block);
  torch::Tensor normalized(torch::Tensor const& w,
                           MeshBlockImpl const& b) const;
  void restore(torch::Tensor lr, int d) const;
  void add(torch::Tensor du, torch::Tensor const& rho,
           const std::array<torch::Tensor, 3>& flux, double dt) const;

  //! moist reference rows [nvar + 1, ...] of states u on the cells of rho0
  //! and phi: rho0 split by the vapor mass fractions Y of u (condensates 0),
  //! the EOS energy at (rho0, pref * sigma, Y), then phi. A column at rest
  //! with the dry reference's total density and pressure departs by zero.
  torch::Tensor moist_reference(torch::Tensor const& u,
                                torch::Tensor const& rho0,
                                torch::Tensor const& phi,
                                EquationOfStateImpl& eos, int vapors) const;
  //! #405: set cpe_cells from the cells state redistribution can write
  //! (block layout, ghosts included)
  void book_corrected_pe(MeshBlockImpl const& b, torch::Tensor writable);

  double g, pref, rt;
  int nvar;  // hydro rows; ICY when dry
  std::shared_ptr<HeightGraphPressure> topography;
  std::shared_ptr<HeightGraphVelocity> terrain_velocity;
  torch::Tensor sigma, rho0, energy0, phi, wall_sigma, force0;
  //! #405: cells that book the corrected-PE gravity work when
  //! flux-covariance is on: no input of the cell's own x1 slope (the
  //! stencil corrected_pe_works uses) lies within one cell of a cut or
  //! covered cell, diagonals included (the reach of state redistribution,
  //! taken on the geometry redistribution sees across seams, so it does
  //! not depend on the ghost depth). Geometry and the block's seams only.
  torch::Tensor cpe_cells;
  std::array<torch::Tensor, 3> face_sigma, work_low, work_high;
  //! per reflecting x1 wall (lower, upper): the cubic continuation weights
  //! of q - q_wall_cell, (nghost, 3, nc3, nc2), and the columns whose four
  //! wall cells hold fluid at distinct heights; undefined: mirror only
  std::array<torch::Tensor, 2> wall_coeff, wall_open;

 private:
  //! continue q's density and pressure rows into the ghosts of x1 wall side
  void continue_wall(torch::Tensor q, int side) const;
};
}  // namespace snap
