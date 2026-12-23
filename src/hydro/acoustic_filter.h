#pragma once

#include <snap/snap.h>

#include <limits>

namespace snap {

// Exchange r = dp/c^2, global velocity, H and Y in the primitive slots,
// followed by available mass, cell volume, potential and tracer ratios.
template <typename Real>
struct AcousticFilter {
  enum Pass { project, smooth, transfer };
  const Real *w, *du, *cv, *gas, *offset;
  Real *fields, *change, *mass, *next;
  const Real *base;
  int nz, nx, ny, ng, nvar, pitch, layer, cells;
  Real strength;
  bool horizontal_only = false;
  int ntracer = 0;
  Real *ds = nullptr;
  enum Region { whole, interior, boundary, halo };
  Region region = whole;
  // First four sides are x2-/+, x3-/+ in the seam table. The last two
  // are x1-/+. Physical walls and local wraps are filled by halo copies.
  int peer_side[6] = {-1, -1, -1, -1, -1, -1};
  bool reversed[4] = {}, vertex[4] = {};
  bool split_column = false;

  DISPATCH_MACRO int count() const {
    if (region == halo)
      return 2 * ((nx + ny) * nz + (split_column ? nx * ny : 0));
    return owned_count();
  }
  DISPATCH_MACRO int owned_count() const {
    int cells = nx * ny * nz;
    if (region == whole) return cells;
    int inner = (nx - 2) * (ny - 2) * (nz - 2 * int(split_column));
    return region == interior ? inner : cells - inner;
  }

  DISPATCH_MACRO int inner_column(int col) const {
    return (1 + col / (nx - 2)) * nx + 1 + col % (nx - 2);
  }

  DISPATCH_MACRO int index(int k) const {
    int z = k % nz, col = k / nz;
    if (region == interior) {
      int height = nz - 2 * int(split_column);
      z = k % height + int(split_column);
      col = inner_column(k / height);
    } else if (region == boundary) {
      // Two rows, then the two columns without their corners. If the
      // vertical axis is split, append its caps over the inner columns.
      int perimeter = 2 * (nx + ny - 2);
      if (col >= perimeter) {
        int cap = k - perimeter * nz;
        z = (cap % 2) * (nz - 1);
        col = inner_column(cap / 2);
      } else if (col >= 2 * nx) {
        col -= 2 * nx;
        col = (1 + col / 2) * nx + (col % 2) * (nx - 1);
      } else if (col >= nx) {
        col += (ny - 2) * nx;
      }
    }
    return (col / nx + (ny > 1 ? ng : 0)) * layer +
           (col % nx + (nx > 1 ? ng : 0)) * pitch + ng + z;
  }
  DISPATCH_MACRO Real &field(int v, int i) const {
    return fields[v * cells + i];
  }

  // Project the conservative increment onto dp/c^2, freezing the phase
  // partition for this derivative only. Include all energy offsets.
  DISPATCH_MACRO void prepare(int i) const {
    Real C = cv[0], R = gas[0], b = offset[0];
    Real drho = du[i], dC = cv[0] * drho, dR = gas[0] * drho;
    Real dI = du[IPR * cells + i] - offset[0] * drho;
    Real available = w[i], dry = 1;
    for (int s = ICY; s < nvar; ++s) {
      int k = s - ICY + 1;
      Real y = w[s * cells + i], d = du[s * cells + i];
      field(s, i) = y;
      C += y * (cv[k] - cv[0]);
      R += y * (gas[k] - gas[0]);
      b += y * (offset[k] - offset[0]);
      dry -= y;
      if (y > 0 && d < 0) {
        // A species below the FP64 rounding level of the cell's mass must
        // not hold back the others. It gives only what the cell still has.
        // Both precisions share the threshold, so both limit the same cells.
        constexpr Real tiny = Real(std::numeric_limits<double>::epsilon());
        if (y < tiny) {
          Real left = y + d / w[i];
          field(s, i) = left > 0 ? left : 0;
        }
        Real remaining = w[i] + d / (y < tiny ? tiny : y);
        if (remaining < available) available = remaining;
      }
      drho += d;
      dC += cv[k] * d;
      dR += gas[k] * d;
      dI -= offset[k] * d;
    }
    if (dry > 0 && du[i] < 0) {
      Real remaining = w[i] + du[i] / dry;
      if (remaining < available) available = remaining;
    }
    field(nvar, i) = available > 0 ? available : 0;
    Real K = 0;
    for (int v = IVX; v <= IVZ; ++v) {
      Real u = field(v, i);
      K += Real(.5) * u * u;
      // Use the local contravariant velocity and covariant momentum.
      dI -= w[v * cells + i] * du[v * cells + i];
    }
    Real T = w[IPR * cells + i] / (w[i] * R);
    Real cpT = (C + R) * T;
    field(IPR, i) = cpT + b + K;
    Real composition = nvar == ICY ? 0 : T * (C / R * dR - dC);
    field(IDN, i) = (dI + K * drho + composition) / cpT;
  }

  // Both endpoints use the smaller volume for a conservative transfer.
  DISPATCH_MACRO Real fraction(int i, int j) const {
    Real vi = field(nvar + 1, i), vj = field(nvar + 1, j);
    return vi <= vj ? 1 : vj / vi;
  }

  // Form (I + Q + Q^2 + Q^3)r by Horner's rule.
  // The final conservative transfer supplies (Q - I).
  static constexpr Real mu = Real(9) / 64;
  DISPATCH_MACRO int adjacent(int i, int d) const {
    int stride = d < 2 ? 1 : d < 4 ? pitch : layer;
    return i + (d % 2 == 0 ? -stride : stride);
  }
  DISPATCH_MACRO void accumulate(int i, const int *neighbors = nullptr) const {
    Real sum = 0;
    for (int d = horizontal_only ? 2 : 0; d < 6; ++d) {
      int j = neighbors ? neighbors[d] : adjacent(i, d);
      sum += fraction(i, j) * (field(IDN, j) - field(IDN, i));
    }
    next[i] = base[i] + (field(IDN, i) + mu * sum);
  }

  // Reproduce the peer's accumulation order on just its first layer.
  // The packet already contains the perpendicular and diagonal inputs.
  DISPATCH_MACRO void smooth_halo(int k) const {
    int origin = ng * (layer + pitch + 1);
    int cap = k - 2 * (nx + ny) * nz;
    if (cap >= 0) {
      int side = cap / (nx * ny);
      if (peer_side[4 + side] < 0) return;
      int col = cap % (nx * ny);
      accumulate(origin + col / nx * layer + col % nx * pitch +
                 (side ? nz : -1));
      return;
    }
    int col = k / nz, z = k % nz;
    bool x2 = col < 2 * ny;
    int n = x2 ? ny : nx;
    int side = x2 ? col / n : 2 + (col - 2 * ny) / n;
    int peer = peer_side[side];
    if (peer < 0) return;
    int t = (x2 ? col : col - 2 * ny) % n;
    int tangent = x2 ? layer : pitch;
    int normal = x2 ? pitch : layer;
    int out = (side & 1) ? normal : -normal;
    int a = origin + t * tangent + z;
    if (side & 1) a += ((x2 ? nx : ny) - 1) * normal;
    int i = a + out;
    int neighbors[6] = {i - 1, i + 1};
    neighbors[2 + peer] = a;
    neighbors[2 + (peer ^ 1)] = i + out;
    int along = peer < 2 ? 4 : 2;
    // Only at a cube vertex does the next cell come from the third
    // panel's perpendicular strip rather than from a diagonal block.
    int lo = x2 ? side : 2 * (side - 2);
    int hi = lo + (x2 ? 2 : 1);
    neighbors[along + reversed[side]] =
        (t == 0 && vertex[lo] ? a : i) - tangent;
    neighbors[along + !reversed[side]] =
        (t + 1 == n && vertex[hi] ? a : i) + tangent;
    accumulate(i, neighbors);
  }

  // Select a common donor after taking the weight's sign. The absolute
  // outgoing weights sum to at most 109/128 in 2D and 6*0.9*mu in 3D.
  DISPATCH_MACRO void pair(int i, int j, Real weight) const {
    Real delta = field(IDN, j) - field(IDN, i);
    if (weight < 0) {
      weight = -weight;
      delta = -delta;
    }
    int donor = delta > 0 ? j : i;
    if (delta > field(nvar, j)) delta = field(nvar, j);
    if (delta < -field(nvar, i)) delta = -field(nvar, i);
    Real f = strength * weight * delta * fraction(i, j);
    Real dry = f;
    for (int s = ICY; s < nvar; ++s) {
      Real amount = f * field(s, donor);
      change[s * cells + i] += amount;
      dry -= amount;
    }
    // Use the same signed dry transfer and donor at both endpoints.
    // The packet holds each provisional tracer per unit of dry air.
    for (int t = 0; t < ntracer; ++t)
      ds[t * cells + i] += dry * field(nvar + 3 + t, donor);
    for (int v = IVX; v <= IVZ; ++v)
      change[v * cells + i] += Real(.5) * f * (field(v, i) + field(v, j));
    Real h = nvar == ICY ? Real(.5) * (field(IPR, i) + field(IPR, j))
                         : field(IPR, donor);
    Real dphi = field(nvar + 2, j) - field(nvar + 2, i);
    mass[i] += f;
    change[i] += dry;
    change[IPR * cells + i] += f * (h + Real(.5) * dphi);
  }

  DISPATCH_MACRO void exchange(int i) const {
    if (nx > 1 && ny > 1) {
      for (int d = horizontal_only ? 2 : 0; d < 6; ++d)
        pair(i, adjacent(i, d), Real(.9) * mu);
      return;
    }
    // Four axial or diagonal points per orbit, eight for (2,1).
    // The centre coefficient is implicit in the differences.
    int stride = nx > 1 ? pitch : ny > 1 ? layer : 0;
    for (int sign = -1; sign <= 1; sign += 2) {
      int x = sign * stride;
      if (horizontal_only) {
        // Sum the plane stencil over the implicit coordinate (theta_1=0).
        pair(i, i + x, Real(82) / 512);
        pair(i, i + 2 * x, Real(47) / 512);
        pair(i, i + 3 * x, -Real(30) / 512);
        continue;
      }
      pair(i, i + sign, Real(30) / 512);
      pair(i, i + x, Real(30) / 512);
      pair(i, i + 2 * sign, Real(29) / 512);
      pair(i, i + 2 * x, Real(29) / 512);
      for (int z = -1; z <= 1; z += 2) {
        pair(i, i + x + z, Real(17) / 512);
        pair(i, i + 2 * x + z, Real(18) / 1024);
        pair(i, i + x + 2 * z, Real(18) / 1024);
        pair(i, i + 3 * (x + z), -Real(15) / 512);
      }
    }
  }

  DISPATCH_MACRO void apply_owned(int k, Pass pass) const {
    int i = index(k);
    if (pass == project)
      prepare(i);
    else if (pass == smooth)
      accumulate(i);
    else
      exchange(i);
  }

  DISPATCH_MACRO void operator()(int k, Pass pass) const {
    if (region == halo)
      smooth_halo(k);
    else
      apply_owned(k, pass);
  }
};
}  // namespace snap
