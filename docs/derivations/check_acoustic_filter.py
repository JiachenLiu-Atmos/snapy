"""Compare main and filtered RK3 limits on periodic square and cubic grids.

Run with python docs/derivations/check_acoustic_filter.py (NumPy only).
Each wind component is M times the sound speed. The axis CFL is
(1+M)c dt/dx. Use frozen thermodynamics, CP5 traces and linear optimal
WENO weights. The main LMARS symbol represents the unfiltered equations,
available in FP64 on main. These are sampled stability estimates. Gravity,
walls, mesh seams, nonlinear weights, limiting and phase changes are absent.

The separate vertical implicit correction (VIC) check uses a dry fluid
at rest, with explicit horizontal directions and a vertically implicit
column. It omits diffusion, settling, tracers and background shear.
"""

from functools import lru_cache
from itertools import combinations_with_replacement

import numpy as np

MACH = (0.0, 0.05, 0.10, 0.15)
GAMMA = 1.4
TARGET = 1.8
BASE = {2: 0.9, 3: 0.7}


def derivative(theta):
    """Dimensionless smooth-limit derivative r + i k for positive speed."""
    x = np.sin(theta / 2) ** 2
    k = np.sin(theta) * (1 + 2 * x / 3 + 8 * x**2 / 15)
    return k, 16 * x**3 / 15


def strength(d, cfl):
    return max(0, 1 - (BASE[d] / cfl) ** 2) / (1 - (BASE[d] / TARGET) ** 2)


@lru_cache(None)
def grid(d, n):
    # The equal-component wind permits axis permutations. Simultaneous wave
    # reversal conjugates every eigenvalue. Retain both signs of oblique waves.
    j = np.array(list(combinations_with_replacement(range(-n, n + 1), d)))
    theta = np.pi * j[j[:, 0] + j[:, -1] >= 0].T / n
    k, r = derivative(theta)
    if d == 3:
        x = np.sin(theta / 2) ** 2
        transfer = 0.10 + 0.90 * (1 - (9 / 16) * x.sum(axis=0)) ** 4
    else:
        u, v = theta

        def orbit(l, m):
            # Mean over distinct signed permutations of the offset (l,m).
            return (np.cos(l * u) * np.cos(m * v) + np.cos(m * u) * np.cos(l * v)) / 2

        transfer = (
            49
            + 30 * orbit(1, 0)
            + 17 * orbit(1, 1)
            + 29 * orbit(2, 0)
            + 18 * orbit(2, 1)
            - 15 * orbit(3, 3)
        ) / 128
    assert np.all(transfer > 0) and transfer.max() <= 1 + 1e-12
    return k, r, transfer


def ceiling(d, n, solver, mach, strength):
    """Hold the filter fixed while varying the RK3 step."""
    k, r, transfer = grid(d, n)
    adv = 1j * mach * k.sum(axis=0)
    diss = mach * r.sum(axis=0)
    lmars = solver == "lmars"
    # Variables are p'/(rho c), u'_1, ..., u'_d. In LMARS the upwind
    # enthalpy advects gamma*p' and momentum subtracts (gamma-1)*p_star.
    # This yields a nonsymmetric pressure/normal-velocity coupling.
    mat = np.zeros((k.shape[1], d + 1, d + 1), dtype=complex)
    mat[:, 0, 0] = adv + r.sum(axis=0) + (GAMMA * diss if lmars else 0)
    for j in range(d):
        diag = adv + diss + r[j] * (1 if lmars else 1 - mach)
        mat[:, j + 1, j + 1] = diag
        mat[:, 0, j + 1] = 1j * k[j] + mach * r[j] * (1 - GAMMA if lmars else 1)
        mat[:, j + 1, 0] = 1j * k[j] + (0 if lmars else mach * r[j])
    mat[:, 0, :] *= (1 + strength * (transfer - 1))[:, None]
    # The remaining entropy and composition eigenvalues are contact modes.
    modes = -np.r_[np.linalg.eigvals(mat).ravel(), adv + diss] / (1 + mach)
    lo, hi = 0.0, 3.0
    for _ in range(24):
        c = (lo + hi) / 2
        z = c * modes
        if np.abs(1 + z * (1 + z * (0.5 + z / 6))).max() <= 1 + 1e-12:
            lo = c
        else:
            hi = c
    return lo


def compare(d, n):
    base = BASE[d]
    print(f"{d}D, angles in multiples of pi/{n}, Mach components {MACH}")
    for solver in ("hllc", "lmars"):
        margins = []
        for name, a, c in (("main", 0, base), ("filtered", 1, TARGET)):
            limits = [ceiling(d, n, solver, m, a) for m in MACH]
            print(f"{solver:5} {name:8}", np.round(limits, 5))
            margins.append(min(limits) - c)
        # The configured CFL also sets the filter strength. Test intermediate
        # settings on a coarser angle grid as well as the two endpoints above.
        for c in np.linspace(base, TARGET, round(10 * (TARGET - base)) + 1)[1:-1]:
            a = strength(d, c)
            margins.extend(ceiling(d, n // 2, solver, m, a) - c for m in MACH)
        print(f"{solver:5} minimum sampled CFL margin along ramp {min(margins):.5f}")
        assert min(margins) > 0


def vic_step(theta, aspect, cfl, fraction=1.0):
    """RK3 map for (p'/(rho c), u'_1, ...), with x1 vertical.

    Units are horizontal cell width and sound speed. The partial and full
    VIC matrices have the same acoustic block at rest. HLLC and LMARS
    likewise share the explicit linearization in this limit.
    """
    d, count = theta.shape
    k, r = derivative(theta)
    k[0] *= aspect
    r[0] *= aspect
    op = np.zeros((count, d + 1, d + 1), dtype=complex)
    op[:, 0, 0] = r.sum(axis=0)
    # Only horizontal momentum sees the reduced velocity-jump stress.
    # The Mach and pressure-jump guards are inactive at rest.
    beta = min(1.0, 1.2 / cfl)
    for j in range(d):
        op[:, j + 1, j + 1] = r[j] if j == 0 else beta * r[j]
        op[:, 0, j + 1] = op[:, j + 1, 0] = 1j * k[j]

    # First-order vertical Roe Jacobian in vic_assemble_impl.h. Retain
    # vertical dependence in both operators. Only the filter ignores x1.
    jac = np.zeros_like(op)
    jac[:, 0, 0] = jac[:, 1, 1] = aspect * (1 - np.cos(theta[0]))
    jac[:, 0, 1] = jac[:, 1, 0] = 1j * aspect * np.sin(theta[0])
    if d == 2:
        t = theta[1]
        full = (314 + 164 * np.cos(t) + 94 * np.cos(2 * t) - 60 * np.cos(3 * t)) / 512
    else:
        q = 1 - (9 / 16) * (np.sin(theta[1:] / 2) ** 2).sum(axis=0)
        full = 0.1 + 0.9 * q**4
    gain = 1 + strength(d, cfl) * (full - 1)
    assert np.all(gain[(theta[1:] == 0).all(axis=0)] == 1)  # purely vertical waves

    # Each solve sees b*dt in the Jacobian and dt on the RHS. Apply
    # the horizontal pressure correction before blending the RK stage.
    # Clipping the step changes dt in both operators. The filter strength
    # and stress coefficient above keep their configured CFL.
    dt = fraction * cfl
    identity = np.eye(d + 1)
    step = identity
    for b in (1, 1 / 4, 2 / 3):
        change = np.linalg.solve(identity + b * dt * jac, -dt * op)
        change[:, 0, :] *= gain[:, None]
        step = (1 - b) * identity + b * (identity + change) @ step

    # With no vertical variation the stage weights must recover explicit RK3.
    z = -dt * op[theta[0] == 0]
    z[:, 0, :] *= gain[theta[0] == 0, None]
    rk3 = identity + z + z @ z / 2 + z @ z @ z / 6
    np.testing.assert_allclose(step[theta[0] == 0], rk3, atol=1e-13, rtol=1e-13)
    return step


def check_vic(d, n=12):
    """Scan the rest-state amplification radius, including oblique waves."""
    # At rest, reversing a component simply reverses its velocity basis.
    # Include long vertical waves on thin cells and purely vertical modes.
    angles = np.linspace(0, np.pi, n + 1)
    vertical = np.r_[angles, np.geomspace(1e-3, 0.1, 5)]
    horizontal = list(combinations_with_replacement(angles, d - 1))
    theta = np.array([(z, *h) for z in vertical for h in horizontal]).T
    aspects = (0.1, 0.5, 1, 2, 5, 10, 30, 100)
    print(f"VIC {d}D at rest, {theta.shape[1]} angles, dx_h/dx1 {aspects}")
    for cfl in (BASE[d], 1.2, 1.35, 1.5, TARGET):
        fractions = (1.0,)
        if cfl > 1.2:
            fractions = (1 / 8, 1 / 4, 1 / 2, 2 / 3, 3 / 4, 0.9, 0.95, 1.0)
        worst = 0
        for aspect in aspects:
            for fraction in fractions:
                step = vic_step(theta, aspect, cfl, fraction)
                radius = np.abs(np.linalg.eigvals(step)).max(axis=1)
                i = radius.argmax()
                assert radius[i] <= 1 + 1e-11, (
                    d, aspect, cfl, fraction, theta[:, i], radius[i]
                )
                worst = max(worst, radius[i])
        # Constant states and transverse modes have unit amplification.
        print(
            f"  configured CFL {cfl:g}, step fractions {fractions}, "
            f"max spectral radius {worst:.12f}"
        )


if __name__ == "__main__":
    compare(2, 96)
    compare(3, 40)
    check_vic(2)
    check_vic(3)
