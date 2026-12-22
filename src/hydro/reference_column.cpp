// C/C++
#include <algorithm>
#include <cmath>

// snap
#include <snap/coord/coordinate.hpp>
#include <snap/input/check_keys.hpp>

#include "reference_column.hpp"

namespace snap {

ReferenceColumnOptions ReferenceColumnOptionsImpl::from_yaml(
    YAML::Node const& node) {
  if (!node) return nullptr;
  std::string path = "dynamics/reference-column";
  TORCH_CHECK(node.IsMap(), path, " must be a map");
  check_keys(node, path,
             {"pressure", "reference-pressure", "height", "temperature",
              "potential-temperature", "mass-fractions"});
  auto op = std::make_shared<ReferenceColumnOptionsImpl>();
  op->pressure = node["pressure"].as<double>(0.);
  op->reference_pressure = node["reference-pressure"].as<double>(0.);
  auto vec = [&](char const* key) {
    return node[key] ? node[key].as<std::vector<double>>()
                     : std::vector<double>{};
  };
  op->height = vec("height");
  op->temperature = vec("temperature");
  op->theta = vec("potential-temperature");
  if (node["mass-fractions"])
    op->mass_fractions =
        node["mass-fractions"].as<std::map<std::string, std::vector<double>>>();
  return op;
}

namespace {
//! the profile f at z: piecewise linear in h, constant past the ends; no
//! heights means one constant value
double profile(std::vector<double> const& h, std::vector<double> const& f,
               double z) {
  if (h.empty() || f.size() == 1) return f[0];
  if (z <= h.front()) return f.front();
  if (z >= h.back()) return f.back();
  auto i = std::upper_bound(h.begin(), h.end(), z) - h.begin();
  double w = (z - h[i - 1]) / (h[i] - h[i - 1]);
  return f[i - 1] + w * (f[i] - f[i - 1]);
}

//! the natural cubic spline through (h, f), constant past the ends: the T or
//! theta profile of the column (a smooth profile sampled at a few heights is
//! recovered to O(dh^4) inside, against O(dh^2) for the linear profile; with
//! two rows it is the linear profile, with one a constant)
struct Spline {
  std::vector<double> h, f, m;  // m: the second derivatives at the rows
  Spline(std::vector<double> const& h_, std::vector<double> const& f_)
      : h(h_), f(f_), m(f_.size(), 0.) {
    int n = h.size();
    if (n < 3) return;
    std::vector<double> c(n, 0.), d(n, 0.);  // Thomas sweep, m0 = m_n-1 = 0
    for (int i = 1; i < n - 1; ++i) {
      double a = h[i] - h[i - 1], e = h[i + 1] - h[i];
      double r = 6. * ((f[i + 1] - f[i]) / e - (f[i] - f[i - 1]) / a);
      double w = 2. * (a + e) - a * c[i - 1];
      c[i] = e / w, d[i] = (r - a * d[i - 1]) / w;
    }
    for (int i = n - 2; i > 0; --i) m[i] = d[i] - c[i] * m[i + 1];
  }
  double operator()(double z) const {
    if (h.empty() || f.size() == 1) return f[0];
    if (z <= h.front()) return f.front();
    if (z >= h.back()) return f.back();
    auto i = std::upper_bound(h.begin(), h.end(), z) - h.begin();
    double t = h[i] - h[i - 1], A = (h[i] - z) / t, B = 1. - A;
    return A * f[i - 1] + B * f[i] +
           ((A * A * A - A) * m[i - 1] + (B * B * B - B) * m[i]) * t * t / 6.;
  }
};
}  // namespace

ReferenceColumn build_reference_column(ReferenceColumnOptions const& op,
                                       torch::Tensor const& x1f, int k0,
                                       double grav1, ColumnThermo const& inv_rf,
                                       double kappa,
                                       std::vector<std::string> const& names) {
  std::string path = "dynamics/reference-column";
  TORCH_CHECK(op && op->pressure > 0., path, ": 'pressure' (at the global ",
              "x1min face) must be positive");
  TORCH_CHECK(
      op->temperature.empty() != op->theta.empty(), path,
      ": give exactly one of 'temperature' and 'potential-temperature'");
  bool use_theta = !op->theta.empty();
  auto const& prof = use_theta ? op->theta : op->temperature;
  size_t nh = op->height.empty() ? 1 : op->height.size();
  TORCH_CHECK(prof.size() == nh, path, ": the profile has ", prof.size(),
              " values for ", nh, " heights");
  TORCH_CHECK(std::is_sorted(op->height.begin(), op->height.end()), path,
              ": 'height' must increase");
  for (auto const& [name, f] : op->mass_fractions) {
    TORCH_CHECK(std::find(names.begin(), names.end(), name) != names.end(),
                path, ": mass fraction of '", name, "', not a species row");
    TORCH_CHECK(f.size() == nh, path, ": '", name, "' has ", f.size(),
                " values for ", nh, " heights");
  }
  double p0 =
      op->reference_pressure > 0. ? op->reference_pressure : op->pressure;
  TORCH_CHECK(grav1 < 0., path, ": needs gravity along -x1 (grav1 < 0)");

  auto zf = x1f.to(torch::kFloat64).contiguous();
  auto const* f = zf.data_ptr<double>();
  int n = zf.size(0) - 1, ny = names.size();
  TORCH_CHECK(k0 >= 0 && k0 <= n, path, ": bottom face out of range");
  std::vector<double> rho(n), pc(n), tc(n), yv(ny * n), pf(n + 1);
  std::vector<double> y(ny);

  // the inverse gas constant a = 1 / (Rd f_eps(y)) and the profile q (T or
  // theta) at z; mass fractions stay piecewise linear (no overshoot below 0)
  Spline const tq(op->height, prof);
  auto at = [&](double z, double& q) {
    for (int k = 0; k < ny; ++k) {
      auto it = op->mass_fractions.find(names[k]);
      y[k] = it == op->mass_fractions.end()
                 ? 0.
                 : profile(op->height, it->second, z);
    }
    q = tq(z);
    return inv_rf(y);
  };
  // the column is the exact hydrostatic solution of the profile, dp/dz =
  // grav1 rho with rho = p a / T: s = ln p for a T profile, s = p^kappa for
  // a theta profile (T = theta (p / p0)^kappa), so ds/dz = grav1 a / T or
  // kappa grav1 a p0^kappa / theta is a function of z alone and s is its
  // integral from the bottom face. The profiles are piecewise polynomial, so
  // the integral splits at the table heights and takes 8-point Gauss-Legendre
  // on each smooth piece: exact to rounding for the tested profile, at faces
  // and cell centres alike.
  double const gx[4] = {0.1834346424956498, 0.5255324099163290,
                        0.7966664774136267, 0.9602898564975363};
  double const gw[4] = {0.3626837833783620, 0.3137066458778873,
                        0.2223810344533745, 0.1012285362903763};
  double const pk = use_theta ? std::pow(p0, kappa) : 1.;
  auto rate = [&](double z) {
    double q, a = at(z, q);
    return use_theta ? kappa * grav1 * a * pk / q : grav1 * a / q;
  };
  auto integral = [&](double za, double zb) {
    std::vector<double> br{std::min(za, zb)};
    for (double h : op->height)
      if (h > br.front() && h < std::max(za, zb)) br.push_back(h);
    br.push_back(std::max(za, zb));
    double sum = 0.;
    for (size_t j = 0; j + 1 < br.size(); ++j) {
      double m = 0.5 * (br[j] + br[j + 1]), r = 0.5 * (br[j + 1] - br[j]);
      for (int k = 0; k < 4; ++k)
        sum += r * gw[k] * (rate(m - r * gx[k]) + rate(m + r * gx[k]));
    }
    return zb >= za ? sum : -sum;
  };
  auto pressure = [&](double s, double z) {
    double p =
        use_theta ? (s > 0. ? std::pow(s, 1. / kappa) : 0.) : std::exp(s);
    TORCH_CHECK(p > 0. && std::isfinite(p), path,
                ": the column reaches p <= 0 at x1 = ", z,
                "; lower the domain top or raise 'pressure'");
    return p;
  };
  double s0 =
      use_theta ? std::pow(op->pressure, kappa) : std::log(op->pressure);
  // faces outward from the bottom face k0, each cell centre from its face
  // nearer k0
  std::vector<double> sf(n + 1);
  sf[k0] = s0, pf[k0] = op->pressure;
  for (int i = k0; i < n; ++i)
    sf[i + 1] = sf[i] + integral(f[i], f[i + 1]),
           pf[i + 1] = pressure(sf[i + 1], f[i + 1]);
  for (int i = k0 - 1; i >= 0; --i)
    sf[i] = sf[i + 1] + integral(f[i + 1], f[i]), pf[i] = pressure(sf[i], f[i]);
  for (int i = 0; i < n; ++i) {
    double zc = 0.5 * (f[i] + f[i + 1]), q;
    int b = i >= k0 ? i : i + 1;
    double p = pressure(sf[b] + integral(f[b], zc), zc), a = at(zc, q);
    for (int k = 0; k < ny; ++k) yv[k * n + i] = y[k];
    tc[i] = use_theta ? q * std::pow(p / p0, kappa) : q;
    pc[i] = p, rho[i] = p * a / tc[i];
  }

  auto t = [](std::vector<double> const& v) {
    return torch::tensor(v, torch::kFloat64);
  };
  return {t(rho), t(pc), t(tc), t(yv).view({ny, n}), t(pf)};
}

std::pair<torch::Tensor, torch::Tensor> column_slice(
    ReferenceColumn const& col, CoordinateOptionsImpl const& co) {
  TORCH_CHECK(co.nx1() > 1, "reference column: needs more than one x1 cell");
  int f0 = co.ix1() - co.nghost() + co.x1f_ghosts(), nc1 = co.nc1();
  auto cells = torch::cat(
      {torch::stack({col.rho_c, col.pres_c, col.temp_c}), col.yfrac});
  return {cells.narrow(1, f0, nc1).clone(),
          col.pres_f.narrow(0, f0, nc1 + 1).clone()};
}

}  // namespace snap
