#pragma once

// torch
#include <ATen/native/DispatchStub.h>
#include <torch/torch.h>

// kintera
#include <kintera/constants.h>

namespace snap {

//! The scalars of the one sedimentation kernel (EF.rst D8)
struct SedParams {
  int il = -1, iu = 0;  //!< faces at or below il and above iu are sealed
  double grav = 0.;     //!< the signed x1 acceleration
  double gas_diameter = 0., gas_epsilon_lj = 0., gas_mass = 0.;
  double upper_limit = 0., pi = M_PI, kboltz = kintera::constants::KBoltz;
  bool cell_speeds_only = false;
};

class SedHydroImpl;
//! Maximum absolute terminal velocity over species in each cell, before
//! upwinding. Leaves the stage's face fluxes and velocities untouched.
torch::Tensor settling_speed_bound(SedHydroImpl& sed, torch::Tensor w);

//! Adds the settling flux of particles hydro_ids onto the x1 faces of flux and
//! their face velocities into vsed (nparticle, nc3, nc2, nc1). temp and energy
//! (rows ICY..: rho y e) come from the EOS, "W->T" and "W->E". With an
//! embedded boundary, open1 (nc3, nc2, nc1: the open fraction of the lower x1
//! face of each cell) seals closed faces and flags (nc3, nc2, nc1, uint8)
//! keeps covered cells (2) from donating; both undefined otherwise.
void sedimentation_flux(torch::Tensor w, torch::Tensor temp,
                        torch::Tensor energy, torch::Tensor flux,
                        torch::Tensor vsed, torch::Tensor cosine_cell_kj,
                        torch::Tensor radius, torch::Tensor density,
                        torch::Tensor const_vsed, torch::Tensor hydro_ids,
                        torch::Tensor open1, torch::Tensor flags, SedParams p);
using sedimentation_flux_fn = decltype(&sedimentation_flux);

}  // namespace snap

namespace at::native {
DECLARE_DISPATCH(snap::sedimentation_flux_fn, call_sedimentation_flux);
}  // namespace at::native
