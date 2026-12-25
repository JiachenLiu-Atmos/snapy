"""A resting stratified column must stay at rest with the acoustic filter and
the vertical implicit solve both on (#470).

rest:  12 x 12 x 26 periodic box, isothermal 250 K, filter at cfl 1.5, 1e-7 K
       noise. The rms of w (each level's mean removed) at step 200 must stay
       below twice its value at step 20.
band:  48 x 48 x 26, a stably stratified Earth-like column, same scheme. w in
       waves of 2-2.5 cells at 20 km and above must stay below 1e-9 m/s at
       step 300. Longer waves that grow feed this band, so w at 2.5-4 and
       4-6 cells must also stay below twice its value at step 20.
quiet: as band, with the start noise in the 2-2.5 cell waves only, at step 318.
thin:  12 x 12 x 26, cells 20 times wider than high, isothermal 250 K, N dt
       about 0.2. At the largest accepted cfl, 1.5, w must not grow. At cfl 1.8
       a wave of 3 cells along x2 and along x3 grows by 6 % per step. The
       filter refuses that cfl, so to show that the box holds the growing wave
       the case also takes steps of cfl 1.8 length with cfl 1.5 configured.
       This grows faster, as the filter and the stress limit stay at 1.5.
"""

import argparse
import os
import tempfile

import torch
import yaml
from cuda_build import build_has_cuda
from snapy import Mesh, MeshOptions, kIDN, kIPR, kIV1

RD, GRAV, NOISE = 287.0, 9.80616, 1.0e-7
NZ, LZ, DX = 26, 29887.0, 193000.0
BANDS = {"2-2.5": (2.0, 2.5), "2.5-4": (2.5, 4.0), "4-6": (4.0, 6.0)}
# Pressure (Pa) and density (kg/m^3) at the 26 level centres.
P = """
91919.53143749751 79921.74724536641 69344.41526523625 60013.86468780319
51783.8107559253 44534.328493637506 38162.94556243217 32579.71367229209
27703.648201332606 23460.712310627827 19782.788637379348 16607.496021314502
13879.653656968936 11553.755840852147 9592.406946631527 7959.687281289562
6615.889549582646 5517.702195848796 4622.079292513013 3890.121370079731
3289.0594882889313 2792.468590437941 2379.526380020789 2033.9816824596453
1743.150183037664 1497.1004790031975"""
RHO = """
1.1329561722851789 0.9986407837782107 0.8806569708381476 0.777012819433569
0.685000902047233 0.6027756286625607 0.5290185650306763 0.46280455030935974
0.4034455819047445 0.3503828456313791 0.3031128899602204 0.2610949537091441
0.2235743476747343 0.18965316929735815 0.15887212886882715 0.13140680538088123
0.10766696992113421 0.08782500372872855 0.07166269830707445 0.058693052703889345
0.04834265993581162 0.04007348055670406 0.03343332122859582 0.028062691991135643
0.023685003361162783 0.020086929042255154"""


def make_mesh(n, device, cfl=1.5, dx=DX, lz=LZ):
    os.environ.update(DEVICE=device, DEVICE_ID="0")
    sides = ("x2-inner", "x2-outer", "x3-inner", "x3-outer")
    cfg = {
        "reference-state": {"Tref": 0.0, "Pref": 1.0e5},
        "species": [
            {
                "name": "dry",
                # R = 287 J/(kg K)
                "composition": {"O": 0.4200039819342909, "N": 1.560014790041652, "Ar": 0.01},
                "cv_R": 2.5,
            }
        ],
        "geometry": {
            "type": "cartesian",
            "bounds": {
                "x1min": 0.0,
                "x1max": lz,
                "x2min": 0.0,
                "x2max": n * dx,
                "x3min": 0.0,
                "x3max": n * dx,
            },
            "cells": {"nx1": NZ, "nx2": n, "nx3": n, "nghost": 3},
        },
        "distribute": {"layout": "slab", "verbose": False},
        "dynamics": {
            "precision": "float64",
            "acoustic-filter": True,
            "equation-of-state": {"type": "ideal-moist", "limiter": False},
            "reconstruct": {
                d: {"type": "weno5", "scale": False, "shock": False}
                for d in ("vertical", "horizontal")
            },
            "riemann-solver": {"type": "hllc"},
        },
        "boundary-condition": {
            "external": {"x1-inner": "reflecting", "x1-outer": "reflecting"}
            | {s: "periodic" for s in sides}
        },
        "integration": {
            "type": "rk3",
            "cfl": cfl,
            "implicit-scheme": 9,
            "ncycle_out": 0,
            "execution": "eager",
        },
        "forcing": {"const-gravity": {"grav1": -GRAV}},
    }
    with tempfile.NamedTemporaryFile("w", suffix=".yaml") as f:
        yaml.safe_dump(cfg, f)
        f.flush()
        mesh = Mesh(MeshOptions.from_yaml(f.name))
    mesh.blocks[0].to(torch.device(device))
    return mesh


def wavelengths(n):
    k = torch.fft.fftfreq(n, dtype=torch.float64)
    k = torch.hypot(k[:, None], k[None, :])
    return torch.where(k > 0, 1.0 / k.clamp_min(1e-12), 1e9)


def run(
    n, steps, watch, device, column=None, only=None, bottom=2.0e4, stretch=1.0, **box
):
    """rms of w at the steps in watch: total, and per band from bottom up"""
    mesh = make_mesh(n, device, **box)
    block = mesh.blocks[0]
    z = block.module("coord").buffer("x1v").double().cpu()
    if column:
        inner = [
            torch.tensor([float(x) for x in c.split()], dtype=torch.float64)
            for c in column
        ]
        p, rho = (torch.nn.functional.pad(c.double(), (3, 3)) for c in inner)
        for c in (p, rho):  # the walls refill the ghosts
            c[:3], c[-3:] = c[3], c[-4]
    else:
        p = 1.0e5 * torch.exp(-GRAV * z / (RD * 250.0))
        rho = p / (RD * 250.0)
    w = torch.zeros(block.module("hydro").buffer("D").shape, dtype=torch.float64)
    gen = torch.Generator().manual_seed(0)
    dT = NOISE * torch.randn(w[kIDN].shape, generator=gen, dtype=torch.float64)
    lam = wavelengths(n)
    if only:
        lo, hi = BANDS[only]
        inner = dT[3:-3, 3:-3]
        spec = torch.fft.fft2(inner, dim=(0, 1))
        keep = ((lam >= lo) & (lam < hi))[..., None]
        inner.copy_(torch.fft.ifft2(spec * keep, dim=(0, 1)).real)
    w[kIPR] = p
    w[kIDN] = rho * (1.0 - dT * rho * RD / p)
    states, _ = mesh.initialize([{"hydro_w": w.to(device)}])
    high = z[3:-3] >= bottom

    out = {}
    for step in range(1, steps + 1):
        dt = stretch * mesh.max_time_step(states)
        mesh.set_cycle(step)
        for stage in range(3):
            mesh.forward(states, dt, stage)
        assert mesh.check_redo(states) == 0, f"retry at step {step}"
        if step not in watch:
            continue
        u = states[0]["hydro_u"][:, 3:-3, 3:-3, 3:-3].cpu()
        v = u[kIV1] / u[kIDN]
        v = v - v.mean((0, 1))
        power = (torch.fft.fft2(v[..., high], dim=(0, 1)).abs() / n**2) ** 2
        out[step] = {"all": v.square().mean().sqrt().item()} | {
            b: power[(lam >= lo) & (lam < hi)].sum(0).mean().sqrt().item()
            for b, (lo, hi) in BANDS.items()
        }
        row = " ".join(f"{b}: {x:.3e}" for b, x in out[step].items())
        print(f"step {step} dt {dt:.1f} s, w rms m/s, {row}", flush=True)
    return out


def rest(device):
    w = run(12, 200, (20, 200), device)
    ratio = w[200]["all"] / w[20]["all"]
    print(f"W(200) / W(20) = {ratio:.4g}, limit 2")
    assert ratio < 2.0


def band(device, steps=300, only=None):
    w = run(48, steps, (20, 192, steps), device, column=(P, RHO), only=only)
    for b in BANDS:
        rate = (w[steps][b] / w[192][b]) ** (1 / (steps - 192)) - 1
        print(f"{b} cells: {100 * rate:.3f} % per step over 192-{steps}")
    print(f"2-2.5 cell w = {w[steps]['2-2.5']:.3e} m/s, limit 1e-9")
    assert w[steps]["2-2.5"] < 1.0e-9
    if only is None:  # else the longer waves hold round-off alone
        for b in ("2.5-4", "4-6"):
            assert w[steps][b] < 2.0 * w[20][b], b


def thin(device):
    # N dt = 0.2 at cfl 1.8. The growing wave is 26 levels high.
    dx, watch = 1800.0, (40, 100, 200)
    box = {"cfl": 1.5, "dx": dx, "lz": NZ * dx / 20, "bottom": 0.0}
    w = run(12, 200, watch, device, **box)
    print(f"cfl 1.5: W(200) / W(40) = {w[200]['all'] / w[40]['all']:.3g}, limit 1")
    assert w[200]["all"] < w[40]["all"]
    assert w[200]["2-2.5"] < w[40]["2-2.5"]
    w = run(12, 100, watch, device, stretch=1.8 / 1.5, **box)
    growth = (w[100]["2-2.5"] / w[40]["2-2.5"]) ** (1 / 60) - 1
    print(f"steps of cfl 1.8 length: 2-2.5 cells grow {100 * growth:.1f} % per step")
    assert growth > 0.03


CASES = {
    "rest": rest,
    "band": band,
    "quiet": lambda device: band(device, 318, "2-2.5"),
    "thin": thin,
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES, required=True)
    case = parser.parse_args().case
    for device in ["cpu"] + (["cuda"] if build_has_cuda() else []):
        CASES[case](device)
        print(f"PASS {device} {case}", flush=True)
