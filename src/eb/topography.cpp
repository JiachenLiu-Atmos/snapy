#include "topography.hpp"

#include <snap/hydro/sweep.hpp>
#include <snap/mesh/meshblock.hpp>

#include "geometry_internal.hpp"
#include "gravity.hpp"

namespace snap {
namespace {
using namespace eb_detail;

// In each geometry simplex, (z,x,y) -> (s,x,y) is an affine shear with
// unit determinant. Integrate the first two powers of s on the clipped tet.
struct DistanceMoments {
  double volume{}, first{}, second{};
  void tet(const Vec &a, const Vec &b, const Vec &c, const Vec &d) {
    const double v = std::abs(dot(b - a, cross(c - a, d - a))) / 6;
    const double sum = a[0] + b[0] + c[0] + d[0];
    const double squares =
        a[0] * a[0] + b[0] * b[0] + c[0] * c[0] + d[0] * d[0];
    volume += v;
    first += v * sum / 4;
    second += v * (sum * sum + squares) / 20;
  }
};

DistanceMoments moments(const Grid &grid, const Index &i, const double *h) {
  std::array<Vertex, 8> v;
  const Vec origin = grid.lower(i);
  for (int n = 0; n < 8; ++n) {
    Index j{i[0] + (n & 1), i[1] + ((n >> 1) & 1), i[2] + (n >> 2)};
    auto point = grid.lower(j);
    double s = point[0] - h[j[2] * (grid.shape[1] + 1) + j[1]];
    v[n] = {{s, point[1] - origin[1], point[2] - origin[2]}, s};
  }
  DistanceMoments result;
  Moments wall;
  for (int a = 0; a < 3; ++a)
    for (int b = 0; b < 3; ++b)
      if (a != b)
        clip_tet({v[0], v[1 << a], v[(1 << a) | (1 << b)], v[7]}, result, wall);
  return result;
}

double second_difference(const double *axis, const double *heights,
                         int64_t stride, int64_t node, int64_t last) {
  if (last < 2) return 0.;
  auto mid = std::clamp<int64_t>(node, 1, last - 1);
  const double *h = heights + stride * mid;
  return 2. *
         ((h[stride] - h[0]) / (axis[mid + 1] - axis[mid]) -
          (h[0] - h[-stride]) / (axis[mid] - axis[mid - 1])) /
         (axis[mid + 1] - axis[mid - 1]);
}

enum Weight {
  HX,
  HY,
  HXX,
  HXY,
  HYY,
  WP,
  WR,
  LENGTH,
  DX1,
  DY1,
  DX2,
  DY2,
  COUNT
};
}  // namespace

HeightGraphPressure::HeightGraphPressure(const MeshBlockImpl &block) {
  using namespace eb_detail;
  const auto &eb = *block.eb_geometry();
  auto coord = block.pcoord;
  Grid grid(coord->x1f, coord->x2f, coord->x3f);
  auto height = host(eb.height), areas = host(eb.wall_area_vector),
       centers = host(eb.cell_centroid), walls = host(eb.wall_centroid);
  const auto *h = height.const_data_ptr<double>();
  const auto *x = grid.axis[1].const_data_ptr<double>();
  const auto *y = grid.axis[2].const_data_ptr<double>();
  int64_t stride = grid.shape[1] + 1;
  std::vector<int64_t> cells;
  std::vector<double> weights;
  each(grid.shape, [&](Index i) {
    auto id = offset(i, grid.shape);
    auto area = read_vec(areas, id);
    if (area[0] >= 0. || i[0] + 1 >= grid.shape[0]) return;
    Index upper{i[0] + 1, i[1], i[2]};
    if (grid.lower(upper)[0] >= coord->options->global_x1max()) return;
    auto lower_m = moments(grid, i, h), upper_m = moments(grid, upper, h);
    if (lower_m.volume <= 0. || upper_m.volume <= 0.) return;
    double m1 = lower_m.first / lower_m.volume,
           n1 = lower_m.second / lower_m.volume;
    double m2 = upper_m.first / upper_m.volume,
           n2 = upper_m.second / upper_m.volume;
    if (!(m2 > m1 && n2 > n1)) return;

    auto wall = read_vec(walls, id);
    auto d1 = read_vec(centers, id) - wall,
         d2 = read_vec(centers, id + 1) - wall;
    auto j = i[1], k = i[2];
    double dx = x[j + 1] - x[j], dy = y[k + 1] - y[k];
    double fx = (wall[1] - x[j]) / dx, fy = (wall[2] - y[k]) / dy;
    double hxx = 0., hyy = 0.;
    for (int v = 0; v < 2; ++v)
      for (int u = 0; u < 2; ++u) {
        double weight = (u ? fx : 1. - fx) * (v ? fy : 1. - fy);
        hxx += weight * second_difference(x, h + (k + v) * stride, 1, j + u,
                                          grid.shape[1]);
        hyy += weight *
               second_difference(y, h + j + u, stride, k + v, grid.shape[2]);
      }
    const auto *corner = h + k * stride + j;
    double hxy =
        ((corner[stride + 1] - corner[stride]) - (corner[1] - corner[0])) /
        (dx * dy);
    cells.push_back(id);
    weights.insert(weights.end(), {-area[1] / area[0], -area[2] / area[0], hxx,
                                   hxy, hyy, n1 / (n2 - n1), m1 / (m2 - m1),
                                   (n2 * m1 - n1 * m2) / (n2 - n1), d1[1],
                                   d1[2], d2[1], d2[2]});
  });
  cells_ = torch::tensor(cells, torch::kInt64).to(eb.height.device());
  weights_ = torch::tensor(weights, torch::kFloat64)
                 .reshape({static_cast<int64_t>(cells.size()), COUNT})
                 .transpose(0, 1)
                 .contiguous()
                 .to(eb.volume_fraction.options());
}

void HeightGraphPressure::apply(torch::Tensor wall, const torch::Tensor &w,
                                const CutCellReconstruction &cut,
                                const EBGravity &ref) const {
  if (!cells_.numel()) return;
  auto a = weights_.to(w.options());
  auto first = w.flatten(1).index_select(1, cells_);
  auto second = w.flatten(1).index_select(1, cells_ + 1);
  auto trace = wall.flatten(1).index_select(1, cells_);
  auto sigma1 = ref.sigma.flatten().index_select(0, cells_).to(w.options());
  auto sigma2 = ref.sigma.flatten().index_select(0, cells_ + 1).to(w.options());
  auto sigmaw =
      ref.wall_sigma.flatten().index_select(0, cells_).to(w.options());

  // Differentiate the hydrostatically normalized reconstruction, then shift
  // both volume means horizontally to the wall centroid at fixed s.
  auto aligned = [&](int row, double base) {
    auto grad = cut.wall_gradient(row, cells_) * sigmaw;
    auto dz = grad[0] + (ref.g / ref.rt) * (trace[row] - base * sigmaw);
    auto tx = grad[1] + a[HX] * dz, ty = grad[2] + a[HY] * dz;
    auto q1 = first[row] - base * sigma1 - a[DX1] * tx - a[DY1] * ty;
    auto q2 = second[row] - base * sigma2 - a[DX2] * tx - a[DY2] * ty;
    return std::array<torch::Tensor, 4>{q1, q2, tx, ty};
  };
  auto [r1, r2, rx, ry] = aligned(IDN, ref.pref / ref.rt);
  auto drho = r1 + a[WR] * (r1 - r2);
  auto rho = (ref.pref / ref.rt) * sigmaw + drho;
  auto [p1, p2, px, py] = aligned(IPR, ref.pref);
  auto u = trace[IVY], v = trace[IVZ];
  auto bend = a[HXX] * u.square() + 2 * a[HXY] * u * v + a[HYY] * v.square();
  auto b = (ref.g * drho - rho * bend + a[HX] * px + a[HY] * py) /
           (1 + a[HX].square() + a[HY].square());
  auto pressure = ref.pref * sigmaw + p1 + a[WP] * (p1 - p2) - a[LENGTH] * b;
  auto valid =
      rho.isfinite() & (rho > 0) & pressure.isfinite() & (pressure > 0);
  wall[IPR].flatten().index_copy_(0, cells_,
                                  torch::where(valid, pressure, trace[IPR]));
}

HeightGraphVelocity::HeightGraphVelocity(const MeshBlockImpl &block) {
  auto coord = block.pcoord;
  row_ = coord->il();
  const auto &height = block.eb_geometry()->height;
  auto h = height[0];
  auto top = coord->x1f[row_ + 1];
  TORCH_CHECK(torch::equal(h, height[1]) &&
                  ((h >= coord->x1f[row_]) & (h < top)).all().item<bool>(),
              "level-set-velocity requires terrain independent of x3 with "
              "all nodal heights in the first x1 cell (below its top face)");
  const auto &dx = coord->dx2f;
  TORCH_CHECK(torch::allclose(dx, dx[0].expand_as(dx), 1.e-10, 0.),
              "level-set-velocity requires uniform x2 spacing");
  auto left = h.slice(0, 0, -1), right = h.slice(0, 1);
  auto rise = right - left;
  slope_ = rise / dx;
  face_slope_ = 0.5 * (slope_ + slope_.roll(1, -1));
  face_depth_ = top - left;
  depth_ = top - 0.5 * (left + right);
  auto variance = rise.square() / 12.;
  depth2_ = depth_.square() + variance;

  // Column averages of s and s^2 in the clipped row and full row above.
  auto dz = coord->dx1f[row_ + 1];
  s1_ = 0.5 * depth2_ / depth_;
  t1_ = (depth_.square() + 3. * variance) / 3.;
  s2_ = depth_ + 0.5 * dz;
  t2_ = depth2_ + depth_ * dz + dz.square() / 3.;
  det_ = s1_ * t2_ - s2_ * t1_;
}

HeightGraphVelocity::Coefficients HeightGraphVelocity::fit(
    const torch::Tensor &w) const {
  auto q = [&](int i) {
    return w[IVX].select(-1, i) - slope_ * w[IVY].select(-1, i);
  };
  auto q1 = q(row_), q2 = q(row_ + 1);
  return {(q1 * t2_ - q2 * t1_) / det_, (s1_ * q2 - s2_ * q1) / det_};
}

void HeightGraphVelocity::top_face(torch::Tensor faces,
                                   const Coefficients &coeff) const {
  const auto &[b, c] = coeff;
  // Only the lower donor at the top of the terrain row uses this fit.
  auto vel = faces[ILT].select(-1, row_ + 1);
  vel[IVX].copy_(slope_ * vel[IVY] + b * depth_ + c * depth2_);
}

void HeightGraphVelocity::side_faces(torch::Tensor faces,
                                     const Coefficients &coeff) const {
  const auto &[b, c] = coeff;
  for (int side : {ILT, IRT}) {
    auto at_face = [&](const torch::Tensor &v) {
      auto half = 0.25 * (v.roll(-1, -1) - v.roll(1, -1));
      return side == ILT ? (v + half).roll(1, -1) : v - half;
    };
    // Average q over the open vertical segment of this x2 face.
    auto vel = faces[side].select(-1, row_);
    vel[IVX].copy_(face_slope_ * vel[IVY] + 0.5 * face_depth_ * at_face(b) +
                   face_depth_.square() * at_face(c) / 3.);
  }
}
}  // namespace snap
