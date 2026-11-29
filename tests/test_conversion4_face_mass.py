#!/usr/bin/env python3
"""conversion-order 4: the x2 face mass flux is fourth order or better (#289's density-weighted face states).

The fields vary along x1 only (x1 and x2 periodic, x2 uniform), so the x2 reconstruction is exact, wl = wr and
LMARS returns rho u_n of the face state. With exact x1 cell averages in hydro_u, the stored x2 mass flux must
equal the exact x1 face average of rho u_n to fourth order or to round-off: the covariance (dynamics/flux-covariance,
on by default) carries no mass term because it assumes density-weighted face states, for which it is exact. Volume means of u instead leave
the flux short by dx1^2/12 rho_1 u_1, second order.

  python test_conversion4_face_mass.py
"""
import math
import os
import sys
import tempfile

import numpy as np
import torch
import yaml

NG, NX1 = 3, (32, 64, 128)
MIN_ORDER = 3.5
ROUND_OFF = 1.e-13  # the flux is ~1.5e-4: exact to round-off passes too
TWO_PI = 2. * math.pi


def rho(x): return 1. + 0.2 * np.sin(TWO_PI * x)
def pres(x): return 1. + 0.1 * np.sin(TWO_PI * x + 0.7)
def vel(x): return 1.e-4 * (1. + 0.5 * np.cos(TWO_PI * x + 0.3))


def config(n1):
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
            "conversion-order": 4},
        "boundary-condition": {"external": {"x1-inner": "periodic", "x1-outer": "periodic",
                                            "x2-inner": "periodic", "x2-outer": "periodic"}},
        "integration": {"type": "rk3", "cfl": 0.4, "implicit-scheme": 0, "nlim": -1,
                        "tlim": 1.e12},
    }


def mass_error(n1):
    """max over interior rows of |stored x2 mass flux - exact x1 face average of rho u_n|"""
    from snapy import MeshBlock, MeshBlockOptions, kIDN, kIPR
    IVY = 2
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False, dir=os.getcwd()) as f:
        yaml.safe_dump(config(n1), f)
        tmp = f.name
    try:
        block = MeshBlock(MeshBlockOptions.from_yaml(tmp))
    finally:
        os.unlink(tmp)
    block.to(torch.device("cpu"), torch.float64)
    x1f = block.module("coord").buffer("x1f").double().numpy()
    gx, gw = np.polynomial.legendre.leggauss(10)
    lo, hi = x1f[:-1, None], x1f[1:, None]
    xs = 0.5 * (lo + hi) + 0.5 * (hi - lo) * gx[None, :]
    avg = lambda f: (f * gw[None, :]).sum(1) * 0.5
    r, p, v = rho(xs), pres(xs), vel(xs)
    cons = {kIDN: r, IVY: r * v, kIPR: p / 0.4 + 0.5 * r * v * v}
    w0 = block.module("hydro").buffer("D").double().clone().zero_()
    w0[kIDN], w0[kIPR] = 1., 1.
    bv, _ = block.initialize({"hydro_w": w0})
    u = bv["hydro_u"]
    u.zero_()
    for row, a in cons.items():
        u[row] = torch.from_numpy(avg(a)).view(1, 1, -1).expand_as(u[row])
    block.forward(bv, 1.e-12, 0)
    flux = block.module("hydro").buffer("F2").double()[kIDN, 0, NG + 2, :].numpy()
    inner = slice(NG, x1f.size - 1 - NG)
    return float(np.abs(flux[inner] - avg(r * v)[inner]).max())


def main():
    errs = [mass_error(n) for n in NX1]
    orders = [math.log2(a / b) for a, b in zip(errs, errs[1:])]
    print("nx1", NX1, "mass error", ["%.3e" % e for e in errs], "orders", ["%.2f" % o for o in orders],
          flush=True)
    if max(errs) > ROUND_OFF and min(orders) < MIN_ORDER:
        print("FAIL: conversion-order 4 x2 mass flux converges at order %.2f < %.1f" % (min(orders), MIN_ORDER))
        return 1
    print("OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
