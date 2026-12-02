#pragma once

// Adapted from AthenaK's src/reconstruct/wenoz.hpp by James M. Stone and the
// Athena code team. WENO-Z weights follow Borges et al., JCP 227 (2008).
//
// Copyright (c) 2020, Institute for Advanced Study / High-Performance Computing
// / jmstone / Athena-Parthenon All rights reserved.
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are met:
//
// * Redistributions of source code must retain the above copyright notice, this
//   list of conditions and the following disclaimer.
//
// * Redistributions in binary form must reproduce the above copyright notice,
//   this list of conditions and the following disclaimer in the documentation
//   and/or other materials provided with the distribution.
//
// * Neither the name of the copyright holder nor the names of its
//   contributors may be used to endorse or promote products derived from
//   this software without specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
// AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
// IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
// ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
// LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
// CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
// SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
// INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
// CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
// ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
// POSSIBILITY OF SUCH DAMAGE.

#include <configure.h>
#include <snap/utils/sqr.h>

#include <cmath>

namespace snap {

// The nonlinear multipliers 1 + (tau / (beta + eps))^2 are homogeneous
// in the subsequent weight normalization. When tau exceeds the smallest
// denominator, multiply all three by (smallest / tau)^2 before squaring.
// A flat substencil next to a shock otherwise produces infinity in FP32.
template <typename T>
DISPATCH_MACRO inline void wenoz_indicators(T b0, T b1, T b2, T& z0, T& z1,
                                            T& z2) {
  const T tau = std::fabs(b0 - b2);
  if (tau == T(0)) {
    z0 = z1 = z2 = T(1);
    return;
  }
  const T eps = T(1e-42);
  const T h0 = b0 + eps, h1 = b1 + eps, h2 = b2 + eps;
  const T min01 = h0 < h1 ? h0 : h1;
  const T hmin = min01 < h2 ? min01 : h2;
  if (tau <= hmin) {
    z0 = T(1) + SNAP_SQR(tau / h0);
    z1 = T(1) + SNAP_SQR(tau / h1);
    z2 = T(1) + SNAP_SQR(tau / h2);
  } else {
    const T base = SNAP_SQR(hmin / tau);
    // The equality case also handles hardware that flushes eps to zero.
    z0 = base + (hmin == h0 ? T(1) : SNAP_SQR(hmin / h0));
    z1 = base + (hmin == h1 ? T(1) : SNAP_SQR(hmin / h1));
    z2 = base + (hmin == h2 ? T(1) : SNAP_SQR(hmin / h2));
  }
}

// Take the unsquared second/first derivative terms so a float stencil near
// sqrt(epsilon), or one whose squared gradients overflow, can retain its
// relative smoothness. Inputs in the normal range use native arithmetic.
template <typename T>
DISPATCH_MACRO inline void wenoz_smoothness(T s0, T f0, T s1, T f1, T s2, T f2,
                                            T& z0, T& z1, T& z2) {
  const T b0 = T(13. / 12.) * (s0 * s0) + T(.25) * (f0 * f0);
  const T b1 = T(13. / 12.) * (s1 * s1) + T(.25) * (f1 * f1);
  const T b2 = T(13. / 12.) * (s2 * s2) + T(.25) * (f2 * f2);
  if constexpr (sizeof(T) == sizeof(float)) {
    const T total = b0 + b1 + b2;
    if (total < T(1e-30) || total > T(1e30)) {
      double w0, w1, w2;
      wenoz_smoothness(double(s0), double(f0), double(s1), double(f1),
                       double(s2), double(f2), w0, w1, w2);
      z0 = T(w0);
      z1 = T(w1);
      z2 = T(w2);
      return;
    }
  }
  wenoz_indicators(b0, b1, b2, z0, z1, z2);
}

// The five samples start two cells before the center. Reuse their three
// smoothness measurements for both faces. Express the candidate polynomials
// relative to the center so constant data reconstruct exactly.
template <typename T>
DISPATCH_MACRO inline void wenoz_faces(const T* first, int stride, bool scale,
                                       T& minus, T& plus) {
  const T a = first[0], b = first[stride], c = first[2 * stride];
  const T d = first[3 * stride], e = first[4 * stride];
  const T dm = b - a, dl = c - b, dr = d - c, dp = e - d;
  if (dm == T(0) && dl == T(0) && dr == T(0) && dp == T(0)) {
    minus = plus = c;
    return;
  }

  T sm = dm, sl = dl, sr = dr, sp = dp;
  if (scale) {
    // Scaling changes only the smoothness indicators. The candidates remain
    // in physical units and the face sums need no conversion back.
    const T mean = (std::fabs(a) + std::fabs(b) + std::fabs(c) + std::fabs(d) +
                    std::fabs(e)) /
                   T(5);
    if (mean != T(0)) {
      sm /= mean;
      sl /= mean;
      sr /= mean;
      sp /= mean;
    }
  }
  T z0, z1, z2;
  wenoz_smoothness(sl - sm, 3 * sl - sm, sr - sl, sl + sr, sp - sr, sp - 3 * sr,
                   z0, z1, z2);

  // Common factors of 1/10 in the linear weights cancel. The two sixes
  // come from the finite-volume candidate polynomials.
  const T mid = 6 * z1, p2 = 3 * z2, m2 = 3 * z0;
  plus =
      c + (z0 * (5 * dl - 2 * dm) + mid * (dl + 2 * dr) + p2 * (4 * dr - dp)) /
              (6 * (z0 + mid + p2));
  minus =
      c + (z2 * (2 * dp - 5 * dr) - mid * (dr + 2 * dl) + m2 * (dm - 4 * dl)) /
              (6 * (z2 + mid + m2));
}

}  // namespace snap
