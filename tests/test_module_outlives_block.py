#!/usr/bin/env python3
"""A submodule handle keeps its block alive: U->W on block.module("hydro.eos") after `del block`.

The EOS reaches its Hydro through a raw pointer, so before module() kept its block alive this read
freed memory (SIGSEGV). The child runs in a subprocess so a crash fails the test instead of the runner.
It must exit 0 with W equal to the w it started from, bit for bit.

  python test_module_outlives_block.py
"""
import os
import subprocess
import sys
import tempfile

DECK = """
reference-state: {Tref: 0., Pref: 1.}
species:
  - {name: dry, composition: {O: 0.42, N: 1.56, Ar: 0.01}, cv_R: 2.5}
dynamics:
  equation-of-state: {type: ideal-gas, weight: 8.31446, gammad: 1.4}
  reconstruct:
    vertical: {type: weno5, scale: true, shock: false}
    horizontal: {type: weno5, scale: true, shock: false}
  riemann-solver: {type: lmars}
geometry:
  type: cartesian
  cells: {nx1: 16, nx2: 8, nx3: 1, nghost: 3}
  bounds: {x1min: 0., x1max: 1., x2min: 0., x2max: 0.5, x3min: 0., x3max: 1.}
boundary-condition:
  external: {x1-inner: reflecting, x1-outer: reflecting, x2-inner: periodic, x2-outer: periodic}
forcing:
  const-gravity: {grav1: -1.0}
integration: {type: rk3, cfl: 0.4}
"""

CHILD = """
import faulthandler, gc, sys; faulthandler.enable()
import torch; from snapy import MeshBlock, MeshBlockOptions, kIDN, kIPR
block = MeshBlock(MeshBlockOptions.from_yaml(sys.argv[1]))
w = block.module("hydro").buffer("D").double().clone().zero_(); w[kIDN] = 1.0; w[kIPR] = 10.0
u = block.initialize({"hydro_w": w})[0]["hydro_u"].clone()
eos = block.module("hydro.eos")
del block; gc.collect()
out = eos.compute("U->W", [u, torch.empty_like(u)])
print("max|W-w|", (out - w).abs().max().item(), flush=True)
"""


def main():
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
        f.write(DECK)
        deck = f.name
    try:
        child = subprocess.run([sys.executable, "-c", CHILD, deck], capture_output=True, text=True)
    finally:
        os.unlink(deck)
    lines = [l for l in child.stdout.splitlines() if l.startswith("max|W-w|")]
    print("child return code", child.returncode, lines, flush=True)
    if child.returncode != 0:
        print(child.stderr[-2000:], file=sys.stderr)
        return 1
    if lines != ["max|W-w| 0.0"]:
        print("FAIL: W differs from w after the block was dropped", file=sys.stderr)
        return 1
    print("OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
