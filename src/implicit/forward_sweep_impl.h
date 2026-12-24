#pragma once

// C/C++
#include <cmath>
#include <type_traits>

// eigen
#include <Eigen/Dense>

// base
#include <configure.h>

// snap
#include <snap/math/lubksb.h>
#include <snap/math/ludcmp.h>
#include <snap/snap.h>

#include "vic_solve_failure.h"

#define DU(n, i) du[(n) * stride1 + (i) * stride2]
#define W(n, i) w[(n) * stride1 + (i) * stride2]
#define VOL(n) vol[(n) * stride2]

// one compiled copy on a CPU, so every caller gets the same rounding
#ifdef __CUDACC__
#define VIC_SHARED_CODE DISPATCH_MACRO
#else
#define VIC_SHARED_CODE __attribute__((noinline))
#endif

namespace snap {

// The forward elimination of one cell's right-hand side: solve the pivoted
// factors A for x = rhs - b * above (above = nullptr in the first cell), the
// rows scaled by s (nullptr: unscaled). ForwardSweep and ResolveSweep both call
// it, out of line: with fused multiply-add a compiler contracts the same
// expression differently at two places, and a solve on kept factors would then
// differ from a rebuild by round-off.
template <typename T, int N>
VIC_SHARED_CODE void vic_eliminate_rhs(
    Eigen::Matrix<T, N, N, Eigen::RowMajor> const& A, int const* indx,
    T const* s, Eigen::Matrix<T, N, 1> const& rhs,
    Eigen::Matrix<T, N, N> const& b, Eigen::Matrix<T, N, 1> const* above,
    Eigen::Matrix<T, N, 1>& x) {
  // the second column is idle: it selects the row-wise lubksb
  Eigen::Matrix<T, N, 2, Eigen::RowMajor> solved;
  if (above)
    solved.col(0) = rhs - b * *above;
  else
    solved.col(0) = rhs;
  solved.col(1).setZero();
  if (s)
    for (int n = 0; n < N; ++n) solved(n, 0) *= s[n];
  lubksb(A, indx, solved);
  x = solved.col(0);
}

// K = 2 (Woodbury): the same factorisation also sweeps two unit right-hand
// sides, e_E at cells k0 and k1, into z0 and z1 (forward-eliminated; the
// caller back-substitutes them with a, as for delta)
//
// With pivot set (N = 5; 2 N values per cell), the factors stay for
// ResolveSweep: a[i] holds the eliminated upper block as always, c[i] the LU
// factors of the pivoted diagonal block, pivot its row permutation and row
// scales. They depend on the matrix alone: a right-hand side that fails does
// not stop the factorisation. pivot[0] < 0 marks a matrix that failed.
template <int K = 0, typename T, int N>
bool DISPATCH_MACRO ForwardSweep(
    Eigen::Matrix<T, N, N>* a, Eigen::Matrix<T, N, N>* b,
    Eigen::Matrix<T, N, N>* c, Eigen::Matrix<T, N, 1>* delta, T* du, double dt,
    int il, int iu, int dir, int ny, int stride1, int stride2, bool first_block,
    bool last_block, bool rhs_in_delta = false,
    Eigen::Matrix<T, N, 1>* z0 = nullptr, Eigen::Matrix<T, N, 1>* z1 = nullptr,
    int k0 = 0, int k1 = 0, T* pivot = nullptr) {
  Eigen::Matrix<T, N, 1> rhs;
  auto unit = [&](int i, int k) {
    Eigen::Matrix<T, N, 1> e = Eigen::Matrix<T, N, 1>::Zero();
    if (i == k) e(N - 1) = 1;
    return e;
  };
  int indx[N];
  bool rhs_ok = true;
  auto fail = [&] {
    if (pivot) pivot[2 * N * il] = -1;
    return vic_fail_column(delta, il, iu);
  };
  Eigen::Matrix<T, N, N, Eigen::RowMajor> A;
  // [c, idle, z0, z1]: the idle column fills the vectors of a row
  Eigen::Matrix<T, N, N + 1 + K, Eigen::RowMajor> solved;

  // one elimination step per cell; the first cell has no row above it
  // FP32: scale each block row by a power of two of its [B A C] max, then
  // pivot on those rows (FP64 keeps ludcmp's implicit diagonal-block scaling)
  constexpr bool rowscale = std::is_same_v<T, float> && N > 4;
  Eigen::Matrix<T, N, 1> s;
  for (int i = il; i <= iu; ++i) {
    if constexpr (rowscale)
      for (int r = 0; r < N; ++r)
        s(r) = std::exp2(-std::round(std::log2(std::fmax(
            std::fmax(a[i].row(r).cwiseAbs().maxCoeff(),
                      b[i].row(r).cwiseAbs().maxCoeff()),
            std::fmax(c[i].row(r).cwiseAbs().maxCoeff(), T(1e-30))))));
    rhs(0) = DU(IDN, i);
    for (int n = 0; n < ny; ++n) rhs(0) += DU(ICY + n, i);
    rhs(0) /= dt;
    rhs(1) = DU(IVX + dir, i) / dt;
    if constexpr (N == 3) {  // partial matrix
      rhs(2) = DU(IPR, i) / dt;
      // the assembly left the m_t right-hand-side correction in delta[i]
      // (vic_assemble_partial_impl); read it before delta[i] is solved
      if (rhs_in_delta)
        for (int row = 0; row < N; ++row)
          if (delta[i](row) != 0) rhs(row) -= delta[i](row);
    } else {  // full matrix
      rhs(2) = DU(IVX + (IVY - IVX + dir) % 3, i) / dt;
      rhs(3) = DU(IVX + (IVZ - IVX + dir) % 3, i) / dt;
      rhs(4) = DU(IPR, i) / dt;
    }

    if (i > il) a[i] -= b[i] * a[i - 1];

    A = a[i];
    if constexpr (N > 4) {
      for (int n = 0; n < N; ++n) indx[n] = n;
      if constexpr (rowscale) A = s.asDiagonal() * A;
      if (ludcmp<T, N, !rowscale>(A, indx) == 0) return fail();
      solved.template leftCols<N>() = c[i];
      solved.col(N).setZero();
      if constexpr (K == 2) {
        if (i > il) {
          solved.col(N + 1) = unit(i, k0) - b[i] * z0[i - 1];
          solved.col(N + 2) = unit(i, k1) - b[i] * z1[i - 1];
        } else {
          solved.col(N + 1) = unit(i, k0);
          solved.col(N + 2) = unit(i, k1);
        }
      }
      if constexpr (rowscale) solved = s.asDiagonal() * solved;
      lubksb(A, indx, solved);
      for (int row = 0; row < N; ++row)
        for (int col = 0; col < N + 1 + K; ++col)
          if (!std::isfinite(solved(row, col))) return fail();
      a[i] = solved.template leftCols<N>();
      if constexpr (K == 2)
        z0[i] = solved.col(N + 1), z1[i] = solved.col(N + 2);
      vic_eliminate_rhs<T, N>(A, indx, rowscale ? s.data() : nullptr, rhs, b[i],
                              i > il ? &delta[i - 1] : nullptr, delta[i]);
      for (int row = 0; row < N; ++row)
        if (!std::isfinite(delta[i](row))) {
          if (!pivot) return fail();
          rhs_ok = false;
        }
      if (pivot) {
        c[i] = A;
        for (int n = 0; n < N; ++n) {
          pivot[2 * N * i + n] = T(indx[n]);
          if constexpr (rowscale) pivot[2 * N * i + N + n] = s(n);
        }
      }
    } else {  // retain the nonsingular small-matrix arithmetic
      if (ludcmp(A, indx) == 0) return vic_fail_column(delta, il, iu);
      a[i] = a[i].inverse().eval();
      if (i > il) {
        delta[i] = a[i] * (rhs - b[i] * delta[i - 1]);
        if constexpr (K == 2) {
          z0[i] = a[i] * (unit(i, k0) - b[i] * z0[i - 1]);
          z1[i] = a[i] * (unit(i, k1) - b[i] * z1[i - 1]);
        }
      } else {
        delta[i] = a[i] * rhs;
        if constexpr (K == 2)
          z0[i] = a[i] * unit(i, k0), z1[i] = a[i] * unit(i, k1);
      }
      a[i] = a[i] * c[i];
    }
    for (int row = 0; row < N; ++row) {
      if (!pivot && !std::isfinite(delta[i](row)))
        return vic_fail_column(delta, il, iu);
      for (int col = 0; col < N; ++col)
        if (!std::isfinite(a[i](row, col))) return fail();
    }
  }
  return rhs_ok || vic_fail_column(delta, il, iu);
}

// The forward sweep of another right-hand side with the factors that
// ForwardSweep kept. Full matrix only.
template <typename T, int N>
bool DISPATCH_MACRO ResolveSweep(Eigen::Matrix<T, N, N> const* b,
                                 Eigen::Matrix<T, N, N> const* lu,
                                 Eigen::Matrix<T, N, 1>* delta, T const* du,
                                 double dt, int il, int iu, int dir, int ny,
                                 int stride1, int stride2, T const* pivot) {
  static_assert(N == 5, "only the full matrix keeps its factors");
  if (pivot[2 * N * il] < 0) return vic_fail_column(delta, il, iu);
  int indx[N];
  Eigen::Matrix<T, N, N, Eigen::RowMajor> A;
  for (int i = il; i <= iu; ++i) {
    Eigen::Matrix<T, N, 1> rhs;
    rhs(0) = DU(IDN, i);
    for (int n = 0; n < ny; ++n) rhs(0) += DU(ICY + n, i);
    rhs(0) /= dt;
    rhs(1) = DU(IVX + dir, i) / dt;
    rhs(2) = DU(IVX + (IVY - IVX + dir) % 3, i) / dt;
    rhs(3) = DU(IVX + (IVZ - IVX + dir) % 3, i) / dt;
    rhs(4) = DU(IPR, i) / dt;
    A = lu[i];
    for (int n = 0; n < N; ++n)
      indx[n] = static_cast<int>(pivot[2 * N * i + n]);
    vic_eliminate_rhs<T, N>(
        A, indx, std::is_same_v<T, float> ? pivot + 2 * N * i + N : nullptr,
        rhs, b[i], i > il ? &delta[i - 1] : nullptr, delta[i]);
    for (int r = 0; r < N; ++r)
      if (!std::isfinite(delta[i](r))) return vic_fail_column(delta, il, iu);
  }
  return true;
}

}  // namespace snap

#undef VIC_SHARED_CODE
#undef VOL
#undef DU
#undef W
