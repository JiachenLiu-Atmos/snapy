#pragma once

// torch
#include <torch/torch.h>

// snap
#include "x1_rows.hpp"

namespace snap {

class EquationOfStateImpl;

//! conversion-order 4's per-cell fallback test (lane-c-notes.md)
torch::Tensor conv4_admissible(torch::Tensor const& a, bool prim,
                               EquationOfStateImpl* eos, bool limiter);

//! Cell averages to primitives along x1 at conversion order 4, shared by
//! the solver and balance_column (lane-c-notes.md)
class Conversion {
 public:
  Conversion() = default;
  //! x1f: the nc1 + 1 faces of the arrays converted; is, iu: the first and
  //! last owned cell; ng: ghost cells per side; walls: the reflecting x1 walls
  //! that get key-4 ghosts; nvar: rows of the state; options: its dtype and
  //! device
  Conversion(torch::Tensor const& x1f, int is, int iu, int ng,
             bool const walls[2], int nvar,
             torch::TensorOptions const& options);

  //! the x1 rows' cache key at construction
  X1RowsKey key;

  bool wall(int s) const { return walls_[s]; }
  bool any_wall() const { return walls_[0] || walls_[1]; }

  //! the ghosts of `a` at the flagged walls from E[side][c] . (4 owned
  //! cells), c the wall4_rows constraint; with pos, a ghost whose total
  //! (ref + ghost) is not positive keeps the mirror (only on the `rows` mask
  //! if given) and is added to `trips`
  void fill_walls(torch::Tensor a, int c, bool pos, torch::Tensor ref,
                  torch::Tensor rows = {}, torch::Tensor trips = {}) const;

  //! L a = h^2/24 q'' on cells 1..nc1-2, zero on the two end cells; reads the
  //! end cells as they are
  torch::Tensor lap(torch::Tensor const& a) const;
  //! the point-value operator on the width-jump cells (conv4_corr rows 5-9)
  torch::Tensor lap_point(torch::Tensor const& a) const;

  //! averages: the total cell averages, ghosts filled; w: W(u) in, the
  //! converted primitives out (ghosts included, for the caller to refill).
  //! The fallback cells hand u to the EOS; that call's limiter marks and vapor
  //! failures are dropped. trips (if defined) counts the fallback cells and
  //! the guarded wall ghosts
  void forward(torch::Tensor averages, torch::Tensor const& w,
               EquationOfStateImpl& eos, bool limiter,
               torch::Tensor const& trips) const;

  //! x2/x3 face input: w with W(u)'s Favre rows (u, q), as #289 assumes
  torch::Tensor horizontal_input(torch::Tensor const& w) const;
  //! the cells of the last forward that kept W(u) (fallback), ghosts included
  torch::Tensor const& fallback() const { return fallback_; }

 private:
  int is_ = 0, iu_ = -1;
  bool walls_[2] = {false, false};
  //! {kp, km} of L; the wall ghost weights; the rows with a positivity guard
  torch::Tensor kp_, km_, E_, pos_;
  //! conv4_corr's five-cell weights; undefined on a grid without width jumps
  torch::Tensor kc_, kpt_, jump_;
  //! W(u) of the last forward, ghosts included
  mutable torch::Tensor wu_, fallback_;
};

}  // namespace snap
