#pragma once

// C/C++
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

// torch
#include <torch/torch.h>

// yaml
#include <yaml-cpp/yaml.h>

namespace snap {

struct CoordinateOptionsImpl;

//! The static reference of `dynamics.perturbation` (CANOE-77): a bubble-free
//! 1-D hydrostatic column, given by the deck's `dynamics/reference-column`
//! or set by a problem setup on the same options (an environment column).
//! The T or theta profile is the natural cubic spline through the table
//! (piecewise linear with two heights), mass fractions are piecewise linear;
//! all are held constant past the ends, and no height means a constant.
struct ReferenceColumnOptionsImpl {
  static std::shared_ptr<ReferenceColumnOptionsImpl> from_yaml(
      YAML::Node const& node);

  double pressure = 0.;             //!< p at the global x1min face [Pa]
  double reference_pressure = 0.;   //!< p0 of theta [Pa] (0: pressure)
  std::vector<double> height;       //!< x1 of the table rows [m]
  std::vector<double> temperature;  //!< T [K], or ...
  //! ... the dry potential temperature [K]: dry kappa = (gamma_d - 1) /
  //! gamma_d and p0 = reference_pressure (CANOE-82 A3)
  std::vector<double> theta;
  //! species mass fractions of the total density, by species name, as in
  //! snapy's primitive species rows (CANOE-82 A4; not mixing ratios)
  std::map<std::string, std::vector<double>> mass_fractions;
};
using ReferenceColumnOptions = std::shared_ptr<ReferenceColumnOptionsImpl>;

//! The column on n cells (n + 1 faces), all FP64
struct ReferenceColumn {
  torch::Tensor rho_c;   //!< (n) total density at cells
  torch::Tensor pres_c;  //!< (n) pressure at the cell centres
  torch::Tensor temp_c;  //!< (n) temperature at cells
  torch::Tensor yfrac;   //!< (ny, n) species mass fractions at cells
  torch::Tensor pres_f;  //!< (n + 1) pressure at faces
};

//! the EOS's 1 / (Rd f_eps(y)): the temperature of rho = p = 1 with the
//! species mass fractions y (ny values)
using ColumnThermo = std::function<double(std::vector<double> const&)>;

//! Build the column on the faces x1f (FP64, ghosts included) with the
//! pressure `opts->pressure` at face k0 (the global x1min face) and gravity
//! grav1 (< 0, along x1): the exact solution of dp/dz = grav1 rho of the
//! profile, integrated to rounding, as point values at the faces and the
//! cell centres; rho_c and T_c are the profile's at the centre's p_c.
//! `species` lists the names of the species rows in order.
ReferenceColumn build_reference_column(ReferenceColumnOptions const& opts,
                                       torch::Tensor const& x1f, int k0,
                                       double grav1, ColumnThermo const& inv_rf,
                                       double kappa,
                                       std::vector<std::string> const& species);

//! this block's x1 slice of a column built on co.global_x1f(): cells
//! (3 + ny, nc1) rows rho, p, T, mass fractions, and faces (nc1 + 1)
std::pair<torch::Tensor, torch::Tensor> column_slice(
    ReferenceColumn const& col, CoordinateOptionsImpl const& co);

}  // namespace snap
