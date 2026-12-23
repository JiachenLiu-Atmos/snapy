// Standalone CPU regression. Supply configure.h on the include path.
#include <snap/hydro/acoustic_filter.h>

#include <array>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <string_view>
#include <vector>

namespace {
using namespace snap;
using Filter = AcousticFilter<float>;
constexpr int nx = 13, nz = 11, pitch = nz + 6, plane = (nx + 6) * pitch;
constexpr int rows = ICY + 2;
constexpr float cv[] = {717.5f, 1423.f, 4186.f}, gas[] = {287.f, 462.f, 0.f};
constexpr float offset[] = {0.f, 24000.f, -3.1e6f};

void check(const char *name, double value, double target, double tol) {
  if (!(std::abs(value - target) <= tol)) {
    std::cerr << name << ": got " << value << ", expected " << target
              << " within " << tol << '\n';
    std::exit(1);
  }
}

template <typename F>
void cells(F f) {
  for (int x = 0; x < nx; ++x)
    for (int z = 0; z < nz; ++z) f(x, z, (x + 3) * pitch + z + 3);
}

struct Box {
  std::array<float, rows * plane> w{}, du{};
  float packet[(rows + 5) * plane]{}, change[rows * plane]{}, mass[plane]{};

  Filter kernel(int count, float gdz, float a) {
    cells([&](int, int z, int i) {
      packet[(count + 1) * plane + i] = 1.f;
      packet[(count + 2) * plane + i] = -gdz * (z + .5f);
    });
    return {w.data(), du.data(), cv,      gas,   offset, packet, change,
            mass,     nullptr,   nullptr, nz,    nx,     1,      3,
            count,    pitch,     plane,   plane, a};
  }

  // Repeat the cell-centred even extension independently of the mesh code.
  void apply(Filter &op) {
    auto mirror = [](int j, int n) {
      return j < 0 ? -1 - j : j >= n ? 2 * n - 1 - j : j;
    };
    for (int i = 0; i < plane; ++i) {
      int x = mirror(i / pitch - 3, nx), z = mirror(i % pitch - 3, nz);
      for (int k = 0; k < op.nvar + 3 + op.ntracer; ++k)
        op.field(k, i) = op.field(k, (x + 3) * pitch + z + 3);
    }
    for (int k = 0; k < nx * nz; ++k) op(k, Filter::transfer);
    for (int k = 0; k < op.nvar * plane; ++k) du[k] += change[k];
  }
};

// Independent EOS evaluation in double precision for the pressure Jacobian.
double pressure(const double *u, int count) {
  double rho = 0, C = 0, R = 0, thermal = u[IPR], m2 = 0;
  for (int s = 0; s <= count - ICY; ++s) {
    double density = u[s ? ICY + s - 1 : IDN];
    rho += density;
    C += cv[s] * density;
    R += gas[s] * density;
    thermal -= offset[s] * density;
  }
  for (int k = IVX; k <= IVZ; ++k) m2 += u[k] * u[k];
  return (thermal - .5 * m2 / rho) * R / C;
}

void prepare(Box &b, Filter &op, bool rest) {
  cells([&](int x, int z, int i) {
    b.w[i] = 1.2f - .025f * z;
    b.w[IPR * plane + i] = 1.e5f - 1000.f * z;
    for (int k = ICY; k < op.nvar; ++k) {
      int s = k - ICY + 1;
      b.w[k * plane + i] = .016f / s + .002f * std::sin(i * s);
    }
    for (int k = IVX; k <= IVZ; ++k) {
      b.w[k * plane + i] = 5 * k + std::cos(.31 * i * k);
      op.field(k, i) = b.w[k * plane + i];
    }
    if (!rest) {
      b.du[i] = .001 * std::sin(.37 * i);
      b.du[IPR * plane + i] = 50 * z - 20 * x + 250 * std::cos(.52 * i);
      for (int k = IVX; k <= IVZ; ++k)
        b.du[k * plane + i] = .25 * std::sin(.43 * i * k);
      for (int k = ICY; k < op.nvar; ++k)
        b.du[k * plane + i] = .00012 * std::cos(.21 * i * k);
    }
    op.prepare(i);
  });
}

void jacobian(int count, bool rest) {
  Box b;
  auto op = b.kernel(count, 0.f, 1.f);
  prepare(b, op, rest);
  cells([&](int, int, int i) {
    double rho = b.w[i], p = b.w[IPR * plane + i];
    double u[rows]{};
    u[IDN] = rho;
    double cvd = cv[0], rd = gas[0];
    for (int k = ICY; k < count; ++k) {
      int s = k - ICY + 1;
      double y = b.w[k * plane + i];
      u[k] = y * rho;
      u[IDN] -= u[k];
      cvd += (cv[s] - cv[0]) * y;
      rd += (gas[s] - gas[0]) * y;
      u[IPR] += u[k] * offset[s];
    }
    u[IPR] += p * cvd / rd;
    for (int k = IVX; k <= IVZ; ++k) {
      double v = b.w[k * plane + i];
      u[k] = rho * v;
      u[IPR] += .5 * u[k] * v;
    }
    auto perturbed = [&](double t) {
      double state[rows]{};
      for (int k = 0; k < count; ++k) state[k] = u[k] + t * b.du[k * plane + i];
      return pressure(state, count);
    };
    double dp = (perturbed(.01) - perturbed(-.01)) / .02;
    double c2 = (1 + rd / cvd) * p / rho;
    check("pressure Jacobian", op.field(IDN, i) * c2, dp, 2.e-4);
    check("total enthalpy", op.field(IPR, i), (u[IPR] + p) / rho, .15);
  });
}

void conservation(int count, bool rest) {
  Box b;
  constexpr float gdz = -980.f;
  auto op = b.kernel(count, gdz, 1.f);
  prepare(b, op, rest);
  auto before = b.du;
  b.apply(op);
  double sum[rows]{}, scale[rows]{}, exchange = 0;
  cells([&](int, int z, int i) {
    double delta[rows]{};
    for (int k = 0; k < count; ++k) {
      int j = k * plane + i;
      delta[k] = double(b.du[j]) - before[j];
      if (rest) check("zero increment", delta[k], 0, 0);
    }
    // Track total mass alongside each minor species. The energy row is
    // gas energy plus potential energy at the physical cell center.
    for (int k = ICY; k < count; ++k) delta[IDN] += delta[k];
    exchange += delta[IPR];
    delta[IPR] -= gdz * (z + .5) * delta[IDN];
    for (int k = 0; k < count; ++k) {
      sum[k] += delta[k];
      scale[k] += std::abs(delta[k]);
    }
  });
  for (int k = 0; k < count; ++k) {
    if (!rest && !(scale[k] > 0)) {
      std::cerr << "Missing correction in row " << k << '\n';
      std::exit(1);
    }
    check("closed domain conservation", sum[k], 0, 2.e-6 * scale[k]);
  }
  if (!rest && !(std::abs(exchange) > .01)) {
    std::cerr << "Expected a nonzero gas/potential energy exchange\n";
    std::exit(1);
  }
}

// A liquid-free donor must not export liquid. A donor whose raw Euler
// step nearly exhausted the liquid must retain a positive balance.
void cloud_edge() {
  Box b;
  auto op = b.kernel(rows, 0.f, 1.f);
  constexpr int liquid = (ICY + 1) * plane;
  cells([&](int x, int, int i) {
    b.w[i] = 1.f;
    b.w[IPR * plane + i] = 1.e5f;
    if (x % 3) b.w[liquid + i] = .01f;
    if (x % 3 == 1) b.du[liquid + i] = -.0099999f;
    b.du[IPR * plane + i] = x % 3 == 2 ? -2.e4f : 4.e4f;
    op.prepare(i);
  });
  b.apply(op);
  cells([&](int x, int z, int i) {
    float remaining = b.w[liquid + i] + b.du[liquid + i];
    if (!(x % 3 == 1 ? remaining > 0.f : remaining >= 0.f)) {
      std::cerr << "Cloud edge liquid at (" << x << ", " << z << ") is "
                << remaining << '\n';
      std::exit(1);
    }
  });
}

// A rounding-level residue of an evaporated cloud must not decide whether
// its cell can donate dry air and vapor (#469). A real cloud still must.
template <typename Real>
void trace_donor() {
  constexpr int n = 2, donor = 0, receiver = 1, liquid = (ICY + 1) * n;
  constexpr Real eps = std::numeric_limits<Real>::epsilon();
  constexpr Real heat[] = {717.5, 1423., 4186.}, gasc[] = {287., 462., 0.};
  constexpr Real energy[] = {0., 24000., -3.1e6};
  struct Result {
    Real available, mass, vapor, energy, before, after;
  };
  // One pair whose donor holds cloud y with increment d. The requested
  // transfer is the pressure excess r, as a fraction of the donor's mass.
  auto run = [&](Real y, Real d, Real r) {
    Real w[rows * n]{}, du[rows * n]{}, packet[(rows + 3) * n]{};
    Real change[rows * n]{}, mass[n]{};
    AcousticFilter<Real> op{
        w, du, heat, gasc, energy, packet, change, mass, nullptr, nullptr,
        1, 1,  1,    0,    rows,   1,      1,      n,    1};
    for (int i : {donor, receiver}) {
      w[i] = 1;
      w[IPR * n + i] = 1.e5;
      w[ICY * n + i] = Real(.01);
      op.field(rows + 1, i) = 1;
    }
    w[liquid + donor] = y;
    du[liquid + donor] = d;
    for (int i : {donor, receiver}) op.prepare(i);
    op.field(IDN, donor) = r;
    op.field(IDN, receiver) = 0;
    op.pair(donor, receiver, Real(.5));
    return Result{op.field(rows, donor),   mass[donor],
                  change[ICY * n + donor], change[IPR * n + donor],
                  w[donor] * y + d,        change[liquid + donor]};
  };
  const Real r = Real(1.e-3), d = Real(-1.e-18);
  auto empty = run(0, d, r), trace = run(Real(2.e-19), d, r);
  std::cout << "available: no cloud " << empty.available << ", residue "
            << trace.available << '\n';
  check("no cloud", empty.available, 1., 0.);
  check("residue leaves the donor open", trace.available, 1., .01);
  check("residue mass transfer", trace.mass, empty.mass,
        4 * eps * std::abs(empty.mass));
  check("residue vapor transfer", trace.vapor, empty.vapor,
        4 * eps * std::abs(empty.vapor));
  check("residue energy transfer", trace.energy, empty.energy,
        4 * eps * std::abs(empty.energy));

  // Below and above the fixed threshold, a nearly drained species that is
  // asked for the whole cell must not go negative.
  constexpr Real tiny = Real(std::numeric_limits<double>::epsilon());
  for (Real y : {tiny / 1024, tiny / 2, tiny, 4 * tiny, Real(.01)}) {
    auto drained = run(y, -y * Real(.9999), 1);
    if (!(drained.mass < 0 && drained.before > 0 &&
          drained.before + drained.after >= 0)) {
      std::cerr << "Donor cloud " << y << " has " << drained.before
                << " left and gives " << -drained.after << '\n';
      std::exit(1);
    }
  }
  // The limit on a real cloud is unchanged: 1 + d / y. That includes a thin
  // one below the FP32 epsilon, which limits its cell in both precisions.
  check("real cloud limit", run(Real(.01), Real(-.009), 1).available, .1,
        16 * eps);
  check("thin cloud limit", run(Real(5.e-10), Real(-4.5e-10), 1).available, .1,
        16 * eps);
}

void tracer_pair() {
  Box b;
  auto op = b.kernel(rows, 0.f, 1.f);
  float ds[2 * plane]{};
  op.ntracer = 2;
  op.ds = ds;
  // Negative coefficient: the high-pressure endpoint receives from
  // the low-pressure one. Limit by the latter's remaining mass.
  int i = op.index(0), j = op.index(3 * nz);
  op.field(IDN, i) = 1.f;
  op.field(IDN, j) = 0.f;
  op.field(rows, i) = 1.f;
  op.field(rows, j) = .25f;
  op.field(ICY, j) = .125f;
  op.field(ICY + 1, j) = .25f;
  op.field(rows + 3, i) = 1.f;
  op.field(rows + 3, j) = .5f;
  op.field(rows + 4, i) = .25f;
  op.field(rows + 4, j) = 0.f;
  op.pair(i, j, -30.f / 512);
  op.pair(j, i, -30.f / 512);
  check("limited dry carrier", b.change[i], .25 * 30 / 512 * .625, 0.);
  check("donor concentration", ds[i], .5 * b.change[i], 0.);
  check("tracer conservation", ds[i] + ds[j], 0., 0.);
  check("empty donor", ds[plane + i], 0., 0.);
}

void cosine(int mx, int mz, float a, bool vic = false) {
  Box b;
  auto op = b.kernel(ICY, 0.f, a);
  op.horizontal_only = vic;
  double tx = std::acos(-1.) * mx / nx, tz = std::acos(-1.) * mz / nz;
  auto wave = [&](int x, int z) {
    return std::cos(tx * (x + .5)) * std::cos(tz * (z + .5));
  };
  cells([&](int x, int z, int i) {
    b.w[i] = 1;
    b.w[IPR * plane + i] = 1.e5f;
    b.du[IPR * plane + i] = 350.f * wave(x, z);
    op.prepare(i);
  });
  b.apply(op);
  // With VIC the multiplier is the plane symbol at zero vertical angle,
  // even if this test wave varies rapidly in the vertical.
  double zangle = vic ? 0. : tz;
  auto orbit = [&](int l, int m) {
    return .5 * (std::cos(l * tx) * std::cos(m * zangle) +
                 std::cos(m * tx) * std::cos(l * zangle));
  };
  double full = (49 + 30 * orbit(1, 0) + 17 * orbit(1, 1) + 29 * orbit(2, 0) +
                 18 * orbit(2, 1) - 15 * orbit(3, 3)) /
                128.;
  double gain = 1. + a * (full - 1.);
  cells([&](int x, int z, int i) {
    check("cosine pressure", b.du[IPR * plane + i], 350 * wave(x, z) * gain,
          3.e-4);
    check("isentropic mass", b.du[i], .001 * wave(x, z) * (gain - 1), 1.e-9);
  });
}

void cosine_response() {
  for (float a : {0.f, .5f, 1.f}) {
    cosine(0, 0, a);
    cosine(3, 0, a);
    cosine(0, 4, a);
    cosine(3, 4, a);
    cosine(nx - 1, nz - 1, a);
    cosine(0, nz - 1, a, true);
    cosine(3, 4, a, true);
  }
}

// Two increments whose projections round to the same FP32 value. Losing
// the low bits in the EOS, the smooth pass or the transfer fails this test.
void double_precision() {
  constexpr int n = 27, i = 13;
  constexpr double cv = 717.5, gas = 287., b = 0., eps = 0x1p-36;
  constexpr double h = (cv + gas) * 300.;
  double w[ICY * n]{}, du[ICY * n]{}, packet[(ICY + 3) * n]{};
  double change[ICY * n]{}, mass[n]{}, next[n]{};
  AcousticFilter<double> op{w,    du,   &cv,    &gas, &b, packet, change,
                            mass, next, packet, 3,    3,  3,      0,
                            ICY,  3,    9,      n,    1.};
  for (int j = 0; j < n; ++j) {
    w[j] = 1.;
    w[IPR * n + j] = 300. * gas;
    du[IPR * n + j] = h * (j == i + 1 ? 1. + eps : 1.);
    op.field(ICY + 1, j) = 1.;
    op.prepare(j);
  }
  check("double projection", op.field(IDN, i + 1) - op.field(IDN, i), eps, 0.);
  op.accumulate(i);
  check("double smoothing", next[i] - 2., eps * 9. / 64., 0.);
  op.exchange(i);
  check("double transfer", mass[i], eps * .9 * 9. / 64., 1.e-26);
  check("double energy", change[IPR * n + i], mass[i] * h, 1.e-21);
}

// The incoming halo is only required by the one-cell perimeter. Every
// column, including a corner and the 3x3 panel's single interior column,
// must be visited exactly once in the two launches.
void panel_regions() {
  for (int width : {3, 4, 13, 48})
    for (int height : {3, 5, 16, 48})
      for (bool split : {false, true}) {
        Filter op{};
        op.split_column = split;
        op.nx = width;
        op.ny = height;
        op.nz = nz;
        op.ng = 3;
        op.pitch = pitch;
        op.layer = (width + 6) * pitch;
        std::vector<int> visits((height + 6) * op.layer);
        for (auto region : {Filter::interior, Filter::boundary}) {
          op.region = region;
          for (int k = 0; k < op.count(); ++k) {
            int i = op.index(k);
            int x = i % op.layer / pitch - 3, y = i / op.layer - 3;
            bool inner = x > 0 && x < width - 1 && y > 0 && y < height - 1;
            if (split) inner = inner && i % pitch > 3 && i % pitch < nz + 2;
            check("interior", inner, region == Filter::interior, 0.);
            ++visits.at(i);
          }
        }
        op.region = Filter::whole;
        for (int k = 0; k < op.count(); ++k)
          check("panel coverage", visits.at(op.index(k)), 1., 0.);
      }
}

void dry_and_moist(void (*test)(int, bool)) {
  for (int count : {int(ICY), rows}) {
    test(count, true);
    test(count, false);
  }
}
}  // namespace

int main(int argc, char **argv) {
  struct Case {
    std::string_view name;
    void (*run)();
  };
  const Case cases[] = {
      {"jacobian",
       [] {
         dry_and_moist(jacobian);
         double_precision();
       }},
      {"conservation", [] { dry_and_moist(conservation); }},
      {"cloud_edge", cloud_edge},
      {"trace_donor",
       [] {
         trace_donor<double>();
         trace_donor<float>();
       }},
      {"tracer_pair", tracer_pair},
      {"cosine", cosine_response},
      {"panel_regions", panel_regions},
  };
  if (argc == 1 || (argc == 3 && std::string_view(argv[1]) == "--case")) {
    for (const auto &test : cases) {
      if (argc == 3 && test.name != argv[2]) continue;
      std::cout << "Running " << test.name << std::endl;
      test.run();
      std::cout << "PASS " << test.name << '\n';
      if (argc == 3) return 0;
    }
    if (argc == 1) return 0;
  }
  std::cerr << "Usage: " << argv[0] << " [--case NAME]\nCases:";
  for (const auto &test : cases) std::cerr << ' ' << test.name;
  std::cerr << '\n';
  return 2;
}
