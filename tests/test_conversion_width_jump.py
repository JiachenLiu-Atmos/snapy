#!/usr/bin/env python3
"""dynamics/conversion-order 4 across an abrupt cell-width jump: fourth order in the two cells that touch it.

One x1 grid with a single 1.5x width jump at x1 = 0.5 (3N/5 cells of width h, then 2N/5 of width 1.5 h), the
smooth state of test_conversion_order's radial arm in Cartesian, exact cell averages; one stage of 1e-12 and the
converted velocity average (hydro_w row 1) against the exact one. Checked, N = 80 ... 1280:
  1. the two jump cells: the observed order of each cell's error between successive N past 256 is >= 3.8
     (L of the three-cell quadratic carries an O(h) error in q'' where the neighbours' widths differ);
  2. the global L1 error over the interior (2 nghost clear of the walls) converges at order >= 3.8.

  python test_conversion_width_jump.py [--device cpu|cuda]
"""
import argparse
import math
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_conversion_order import NG, averages, mesh, start  # noqa: E402

NS = (80, 160, 320, 640, 1280)
MIN_ORDER = 3.8
RHO = lambda r: 1. + .5 * torch.sin(4 * r) * torch.exp(-r / 2)
VEL = lambda r: .1 * torch.cos(3 * r)
PRE = lambda r: 1. + .2 * torch.sin(2 * r)


def faces(n):
    nl, h = 3 * n // 5, 1. / (1.2 * n)
    left = np.arange(nl + 1) * h
    return np.concatenate([left, left[-1] + 1.5 * h * np.arange(1, n - nl + 1)]), nl


def errors(n, device):
    """|converted - exact| velocity average in the two jump cells, and the interior L1 mean"""
    x1f, nl = faces(n)
    m = mesh(4, n, x1f=x1f.tolist())
    exact = {}

    def init(xf, *_):
        w, exact["v"] = averages(xf, RHO, VEL, PRE)
        return w

    state, _ = start(m, init, device)
    m.set_cycle(1)
    m.forward(state, 1.e-12, 0)
    err = (state[0]["hydro_w"][1, 0, 0].cpu() - exact["v"]).abs()
    jl, jr = NG + nl - 1, NG + nl  # the owned cells left and right of the jump
    inner = slice(3 * NG, NG + n - 2 * NG)
    return float(err[jl]), float(err[jr]), float(err[inner].mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    a = ap.parse_args()
    if a.device == "cuda" and not torch.cuda.is_available():
        return 125
    rows = [errors(n, a.device) for n in NS]
    order = lambda k, i: math.log2(rows[i - 1][k] / rows[i][k])
    fails = []
    for i, n in enumerate(NS):
        tail = "" if i == 0 else "  orders %.2f %.2f %.2f" % (order(0, i), order(1, i), order(2, i))
        print("N %5d  jump-left %.3e  jump-right %.3e  interior L1 %.3e%s" % ((n,) + rows[i] + (tail,)), flush=True)
        if n > 256:
            for k, name in ((0, "jump-left"), (1, "jump-right"), (2, "interior L1")):
                if order(k, i) < MIN_ORDER:
                    fails.append("N %d: %s order %.2f < %.1f" % (n, name, order(k, i), MIN_ORDER))
    for f in fails:
        print("FAIL:", f)
    if fails:
        return 1
    print("OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
