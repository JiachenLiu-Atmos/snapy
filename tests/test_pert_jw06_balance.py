#!/usr/bin/env python3
"""Lane 5 (#436): the key-on JW06 state starts as balanced as the key-off one.

JW06 (examples/jw06.py) at C24 with 26 levels, FP64, eager, on CPU. Key off is
the stock deck; key on switches `dynamics.perturbation: true` with the static
column of the signed JW06 runs: the cos(lat)-weighted mean temperature of the
balanced JW06 state at 33 heights from the bottom to the top, and the mean
bottom pressure. One RK3 stage 0 (u1 = u0 + dt L(u0)) gives the t = 0
tendency L of the same initial state under each operator.

The key-on x1 operator is the key-off one minus that operator applied to the
column (the departures carry the rest, the column's balance is taken as
exact), so the key-on tendency exceeds the key-off one by the column's own
discrete residual. A column that is the point-value hydrostatic solution of
its profile leaves a residual at the key-off truncation level; the
face-mean column (p_c the mean of its faces, an O(dz^2) offset) does not.

Pass, two gates:
- interior: on the cells clear of the x1-wall stencils (levels 3 to 22,
  nghost from either wall), the volume-weighted rms of the key-on radial-
  momentum tendency is at or below the key-off one; the excess
  rms(L_on - L_off) is printed. RED with the face-mean column: 4.5e-3
  against 6.4e-5 there (70x).
- bottom wall cell: its key-on rms is at most WALL_BOUND = 5 times the
  key-off rms of the same cell. RED with even-parity departure ghosts at the
  reflecting wall (rho' mirrored, so its vertical gradient is forced to zero
  at the wall): 4.17e-2 against 1.35e-3 (30.8x). rho' continued linearly and
  p' hydrostatically through the ghosts gives 2.9e-3 (2.2x). The remainder
  is a local wall-cell flux/source error that does not converge with dz, so
  the bound is a fixed multiple, not an order. The other wall levels are
  printed only.

  python test_pert_jw06_balance.py
"""
import math
import os
import sys
from types import SimpleNamespace

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "examples"))
import jw06  # noqa: E402

NG, DT, RES, LEVELS = 3, 1.6357368, 24, 26
WALL_BOUND = 5.0


def reference_column(x1min, x1max):
    heights = torch.linspace(x1min - jw06.A, x1max - jw06.A, 33, dtype=torch.float64)
    lat = torch.linspace(-math.pi / 2 + 1e-3, math.pi / 2 - 1e-3, 181, dtype=torch.float64)
    p, rho, _ = jw06.initial_fields(torch.zeros_like(lat)[:, None], lat[:, None],
                                    heights[None, :], False)
    temp = p / (jw06.RD * rho)
    wt = lat.cos()[:, None]
    return {"pressure": float((p[:, 0] * wt[:, 0]).sum() / wt.sum()),
            "height": (heights + jw06.A).tolist(),
            "temperature": ((temp * wt).sum(0) / wt.sum()).tolist()}


YAML = jw06.yaml


class KeyOn:
    """jw06.yaml with the key switched on before the deck is written"""
    safe_load = staticmethod(YAML.safe_load)

    @staticmethod
    def safe_dump(cfg, stream=None, **kw):
        d = cfg["dynamics"]
        d.update(anomaly=False, perturbation=True, precision="float64")
        d.pop("perturbation-flux", None)
        b = cfg["geometry"]["bounds"]
        d["reference-column"] = reference_column(b["x1min"], b["x1max"])
        return YAML.safe_dump(cfg, stream, **kw)


def tendency(key_on):
    if key_on:
        jw06.yaml = KeyOn
    try:
        mesh, states = jw06.make(SimpleNamespace(
            resolution=RES, levels=LEVELS, subdivide=1, mode="fp64",
            execution="eager", device="cpu", balanced=False))
    finally:
        jw06.yaml = YAML
    assert states[0]["hydro_u"].dtype == torch.float64
    u0 = [s["hydro_u"].clone() for s in states]
    mesh.set_cycle(1)
    mesh.forward(states, DT, 0)
    sl = (slice(None), slice(NG, -NG), slice(NG, -NG), slice(NG, -NG))
    L = [((s["hydro_u"] - u) / DT)[sl] for s, u in zip(states, u0)]
    vol = [b.module("coord").cell_volume()[sl[1:]].double().expand_as(l[0])
           for b, l in zip(mesh.blocks, L)]
    return L, vol


def rms(rows, vol, sl=slice(None)):
    return math.sqrt(sum((v[..., sl] * r[..., sl] ** 2).sum().item()
                         for r, v in zip(rows, vol)) /
                     sum(v[..., sl].sum().item() for v in vol))


def main():
    torch.set_num_threads(min(8, os.cpu_count() or 1))
    off, vol = tendency(False)
    on, _ = tendency(True)
    inner = slice(NG, LEVELS - NG)
    stats = {}
    for name, sl in (("all levels", slice(None)), ("levels 3-22", inner)):
        r_off = rms([l[1] for l in off], vol, sl)
        r_on = rms([l[1] for l in on], vol, sl)
        excess = rms([a[1] - b[1] for a, b in zip(on, off)], vol, sl)
        stats[name] = (r_off, r_on, excess)
        print(f"t = 0 radial-momentum tendency, C{RES} {LEVELS} levels, {name}: "
              f"key off {r_off:.4e}, key on {r_on:.4e} N/m^3 (ratio "
              f"{r_on / r_off:.3f}); excess rms(on - off) {excess:.4e} "
              f"({excess / r_off:.3f} of key off)", flush=True)
    r_off, r_on, excess = stats["levels 3-22"]
    ok = r_on <= r_off
    if not ok:
        print("RED: the key-on JW06 state starts out of balance (the column's "
              "own residual exceeds the key-off truncation)", flush=True)
    wall = {}
    for k in (0, 1, 2, LEVELS - 3, LEVELS - 2, LEVELS - 1):
        sl = slice(k, k + 1)
        wall[k] = (rms([l[1] for l in off], vol, sl), rms([l[1] for l in on], vol, sl))
        print(f"wall level {k}: key off {wall[k][0]:.4e}, key on {wall[k][1]:.4e} "
              f"N/m^3 (ratio {wall[k][1] / wall[k][0]:.3f})", flush=True)
    if wall[0][1] > WALL_BOUND * wall[0][0]:
        ok = False
        print(f"RED: the bottom wall cell is {wall[0][1] / wall[0][0]:.1f}x key off "
              f"(bound {WALL_BOUND:g}x): the departure ghosts at the reflecting "
              "wall are out of balance", flush=True)
    if ok:
        print("PASS", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
