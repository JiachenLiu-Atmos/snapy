"""Hydrostatic balance and conservative gravitational work on dry cut cells."""

import math
from pathlib import Path
from tempfile import TemporaryDirectory

import snapy
import torch
import yaml


def check(directory, moving):
    cfg = {
        "reference-state": {"Tref": 250.0, "Pref": 100000.0},
        "species": [{"name": "dry", "composition": {"N": 2}, "cv_R": 2.5}],
        "geometry": {
            "type": "cartesian",
            "bounds": {
                "x1min": 0.0,
                "x1max": 2400.0,
                "x2min": -2400.0,
                "x2max": 2400.0,
                "x3min": 0.0,
                "x3max": 1.0,
            },
            "cells": {"nx1": 24, "nx2": 32, "nx3": 1, "nghost": 3},
        },
        "forcing": {"const-gravity": {"grav1": -9.81}},
        "dynamics": {
            "conversion-order": 2,
            "flux-covariance": False,
            "x1-mass-covariance": False,
            "riemann-solver": {"type": "hllc"},
            "reconstruct": {
                d: {"type": "weno5", "shock": False, "scale": False}
                for d in ("vertical", "horizontal")
            },
            "equation-of-state": {
                "type": "ideal-gas",
                "limiter": False,
                "gammad": 1.4,
                "weight": 0.02897025,
            },
        },
        "boundary-condition": {
            "external": {
                f"x{i}-{s}": "reflecting"
                for i in range(1, 4)
                for s in ("inner", "outer")
            }
        },
        "integration": {"type": "rk3", "implicit-scheme": 0, "cfl": 0.45},
    }
    path = directory / "gravity.yaml"
    path.write_text(yaml.safe_dump(cfg))
    block = snapy.MeshBlock(snapy.MeshBlockOptions.from_yaml(str(path)))
    coord = block.module("coord")
    z, x, y = [coord.buffer(f"x{i}f") for i in (1, 2, 3)]
    _, xx, zz = torch.meshgrid(y, x, z, indexing="ij")
    surface = 215.0 + 137.0 * torch.cos(math.pi * xx / 2400.0)
    eb = snapy.EmbeddedBoundaryGeometry.from_level_set(zz - surface, z, x, y)
    block.set_embedded_boundary(eb)
    interior = block.part((0, 0, 0), False)[1:]
    alpha = eb.volume_fraction[interior]
    assert 0 < alpha[alpha > 0].min() < 0.2
    rd = 8.31446261815324 / block.module("hydro.eos").species_weight()
    potential = 9.81 * eb.cell_centroid[0]
    w = torch.zeros_like(block.buffer("hydro.D"))
    w[snapy.kIPR] = 1.0e5 * torch.exp(-potential / (rd * 250.0))
    w[snapy.kIDN] = w[snapy.kIPR] / (rd * 250.0)
    if moving:
        w[snapy.kIV1] = 2.0 * torch.sin(math.pi * eb.cell_centroid[0] / 2400.0)
    fields, time = block.initialize({"hydro_w": w})

    def totals():
        u = fields["hydro_u"]
        mass = u[snapy.kIDN][interior] * alpha
        # Uniform background volume is a constant factor in these ratios.
        pe = (mass * potential[interior]).sum()
        return torch.stack(
            [mass.sum(), (u[snapy.kIPR][interior] * alpha).sum() + pe, pe]
        )

    initial = totals()
    for _ in range(30):
        dt = block.max_time_step(fields)
        for stage in range(len(block.module("intg").stages)):
            block.forward(fields, dt, stage)
        assert block.check_redo(fields) == 0
        time += dt
        block.inc_cycle()
    final = totals()
    error = (final - initial) / initial
    u = fields["hydro_u"]
    speed = (
        (u[1:4, ...] / u[snapy.kIDN])
        .abs()[(slice(None), *interior)][:, alpha > 0]
        .max()
    )
    print(
        f"moving={moving}, min fluid fraction={alpha[alpha > 0].min():.4g}, "
        f"mass, total energy, PE relative changes={error.tolist()}, max speed={speed:.6g}"
    )
    if moving:
        assert abs(error[2]) > 1.0e-4
    else:
        assert speed < 1.0e-9
    assert error[:2].abs().max() < 2.0e-12


if __name__ == "__main__":
    with TemporaryDirectory() as directory:
        for moving in (False, True):
            check(Path(directory), moving)
