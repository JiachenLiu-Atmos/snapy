#!/usr/bin/env python3
"""dynamics/x1-mass-covariance at conversion-order 4: the correction acts only on cells that still hold W(u).

The option subtracts dx1^2/12 rho_1 w_1 / rho from the x1 velocity before the x1 well-balanced
reconstruction (gravity on): it turns W(u)'s density-weighted w into a volume mean. At conversion-order 4 the
converted cells already hold volume means, so only the conversion's fallback cells take it.
Fields vary along x1 only (reflecting walls, w = 1e-4 sin(pi x), x2 periodic); exact x1 cell averages go into
hydro_u and the stored x1 flux F1 is compared with the exact point flux at faces 4 clear of the walls.
  1. key 4, option on: the energy row converges at order >= 4.5 on nx1 32, 64, 128, error <= 2e-9 at 128
     (applied twice it falls to order 2.7, 8.1e-9);
  2. key 2, option on: the x1 mass and energy errors equal the values recorded before this change to 1e-13 of
     the row's acoustic flux scale, max rho c (mass) and max (E + p) c (energy) over the checked faces: the
     round-off of an x1 flux is set by rho c (the solver's interface velocity comes from p jumps over rho c),
     not by the small error itself, so this is platform-robust and still catches any change above 1e-13.

  python test_x1_mass_covariance_key4.py
"""
import math
import os
import sys
import tempfile

import numpy as np
import torch
import yaml

NG, SKIP, EPS = 3, 4, 1.e-4
NX1 = (32, 64, 128)
MIN_ORDER, MAX_ERR = 4.5, 2.e-9
# key 2, option on: (mass, energy) errors at nx1 32, 64, 128, recorded at b0f4568c
KEY2 = {32: (3.5662005420946893e-07, 1.181152887927417e-06),
        64: (1.1224457572520672e-08, 3.9494598527502786e-08),
        128: (2.596517338790893e-09, 1.239150204904063e-09)}
KEY2_TOL = 1.e-13  # times the row's acoustic flux scale (see 2. above)
TWO_PI = 2. * math.pi


def rho(x): return 1. + 0.2 * np.sin(TWO_PI * x)
def pres(x): return 1. + 0.1 * np.sin(TWO_PI * x + 0.7)
def wvel(x): return EPS * np.sin(np.pi * x)


def config(n1, key):
    return {
        "reference-state": {"Tref": 0., "Pref": 1.},
        "species": [{"name": "dry", "composition": {"H": 1.64813, "He": 0.17591}, "cv_R": 2.5}],
        "geometry": {"type": "cartesian",
                     "bounds": {"x1min": 0., "x1max": 1., "x2min": 0., "x2max": 1.,
                                "x3min": 0., "x3max": 1.},
                     "cells": {"nx1": n1, "nx2": 8, "nx3": 1, "nghost": NG}},
        "dynamics": {
            "equation-of-state": {"type": "ideal-gas", "gammad": 1.4, "weight": 8.31446,
                                  "density-floor": 1.e-20, "pressure-floor": 1.e-20,
                                  "limiter": False},
            "reconstruct": {"vertical": {"type": "weno5", "scale": True, "shock": False},
                            "horizontal": {"type": "weno5", "scale": True, "shock": False}},
            "riemann-solver": {"type": "lmars"},
            "conversion-order": key, "x1-mass-covariance": True},
        "boundary-condition": {"external": {"x1-inner": "reflecting", "x1-outer": "reflecting",
                                            "x2-inner": "periodic", "x2-outer": "periodic"}},
        "forcing": {"const-gravity": {"grav1": -1.0}},
        "integration": {"type": "rk3", "cfl": 0.4, "implicit-scheme": 0, "nlim": -1,
                        "tlim": 1.e12},
    }


def errors(n1, key):
    """max over interior x1 faces of |F1 - exact point flux|, rows mass and energy"""
    from snapy import MeshBlock, MeshBlockOptions, kIDN, kIPR
    IVX = 1
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False, dir=os.getcwd()) as f:
        yaml.safe_dump(config(n1, key), f)
        tmp = f.name
    try:
        block = MeshBlock(MeshBlockOptions.from_yaml(tmp))
    finally:
        os.unlink(tmp)
    block.to(torch.device("cpu"), torch.float64)
    x1f = block.module("coord").buffer("x1f").double().numpy()
    nc1 = x1f.size - 1
    gx, gw = np.polynomial.legendre.leggauss(10)
    lo, hi = x1f[:-1, None], x1f[1:, None]
    xs = 0.5 * (lo + hi) + 0.5 * (hi - lo) * gx[None, :]
    avg = lambda f: (f * gw[None, :]).sum(1) * 0.5
    r, p, w = rho(xs), pres(xs), wvel(xs)
    cons = {kIDN: r, IVX: r * w, kIPR: p / 0.4 + 0.5 * r * w * w}
    w0 = block.module("hydro").buffer("D").double().clone().zero_()
    w0[kIDN], w0[kIPR] = 1., 1.
    bv, _ = block.initialize({"hydro_w": w0})
    u = bv["hydro_u"]
    u.zero_()
    for row, a in cons.items():
        u[row] = torch.from_numpy(avg(a)).view(1, 1, -1).expand_as(u[row])
    block.forward(bv, 1.e-12, 0)
    F1 = block.module("hydro").buffer("F1").double()[:, 0, NG + 2, :].numpy()  # face i = x1f[i]
    xf = x1f[:-1]
    rf, pf, wf = rho(xf), pres(xf), wvel(xf)
    exact_mass, exact_energy = rf * wf, (pf / 0.4 + 0.5 * rf * wf * wf + pf) * wf
    faces = slice(NG + SKIP, nc1 - NG - SKIP + 1)
    c = np.sqrt(1.4 * pf / rf)
    return (float(np.abs(F1[kIDN][faces] - exact_mass[faces]).max()),
            float(np.abs(F1[kIPR][faces] - exact_energy[faces]).max()),
            float((rf * c)[faces].max()), float(((pf / 0.4 + pf) * c)[faces].max()))


def main():
    failures = []
    e4 = [errors(n, 4)[1] for n in NX1]
    orders = [math.log2(a / b) for a, b in zip(e4, e4[1:])]
    print("key 4, x1-mass-covariance on: energy error", ["%.3e" % e for e in e4],
          "orders", ["%.2f" % o for o in orders], flush=True)
    if min(orders) < MIN_ORDER or e4[-1] > MAX_ERR:
        failures.append("key 4: energy order %.2f (>= %.1f) and error %.3e (<= %.0e) at nx1 %d"
                        % (min(orders), MIN_ORDER, e4[-1], MAX_ERR, NX1[-1]))
    for n in NX1:
        got, ref = errors(n, 2), KEY2[n]
        dev = max(abs(g - r) / (KEY2_TOL * s) for g, r, s in zip(got[:2], ref, got[2:]))
        print("key 2, nx1 %d: mass %.16e energy %.16e (deviation / bound %.1e)" % (n, got[0], got[1], dev),
              flush=True)
        if dev > 1.:
            failures.append("key 2, nx1 %d: x1 errors moved by %.1e of the bound from the recorded values"
                            % (n, dev))
    for f in failures:
        print("FAIL:", f)
    if failures:
        return 1
    print("OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
