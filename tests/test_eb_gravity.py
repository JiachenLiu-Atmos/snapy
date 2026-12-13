"""Hydrostatic balance and conservative gravitational work on dry cut cells."""

import math
from pathlib import Path
from tempfile import TemporaryDirectory

import snapy
import torch
import yaml


def make_block(
    directory, nx3=1, *, scheme=0, half_width=2400.0, solver="hllc", nx1=24, nx2=32
):
    cfg = {
        "reference-state": {"Tref": 250.0, "Pref": 100000.0},
        "species": [{"name": "dry", "composition": {"N": 2}, "cv_R": 2.5}],
        "geometry": {
            "type": "cartesian",
            "bounds": {
                "x1min": 0.0,
                "x1max": 2400.0,
                "x2min": -half_width,
                "x2max": half_width,
                "x3min": 0.0,
                "x3max": 150.0 * nx3 if nx3 > 1 else 1.0,
            },
            "cells": {"nx1": nx1, "nx2": nx2, "nx3": nx3, "nghost": 3},
        },
        "forcing": {"const-gravity": {"grav1": -9.81}},
        "dynamics": {
            "conversion-order": 2,
            "flux-covariance": False,
            "x1-mass-covariance": False,
            "riemann-solver": {"type": solver},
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
        "integration": {"type": "rk3", "implicit-scheme": scheme, "cfl": 0.45},
    }
    path = directory / "gravity.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return snapy.MeshBlock(snapy.MeshBlockOptions.from_yaml(str(path)))


def check(directory, moving, height_field=False, *, scheme=0, solver="hllc"):
    # The wider columns admit a vertical acoustic Courant number above one.
    half_width = 24000.0 if scheme else 2400.0
    block = make_block(directory, scheme=scheme, half_width=half_width, solver=solver)
    coord = block.module("coord")
    z, x, y = [coord.buffer(f"x{i}f") for i in (1, 2, 3)]
    _, xx = torch.meshgrid(y, x, indexing="ij")
    surface = 215.0 + 137.0 * torch.cos(math.pi * xx / half_width)
    geometry = snapy.EmbeddedBoundaryGeometry
    if height_field:
        eb = geometry.from_height_field(surface, z, x, y)
    else:
        eb = geometry.from_level_set(z - surface.unsqueeze(-1), z, x, y)
    block.set_embedded_boundary(eb)
    interior = block.part((0, 0, 0), False)[1:]
    alpha = eb.volume_fraction[interior]
    assert (alpha == 0).any()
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
    for _ in range(3 if scheme else 30):
        dt = 1.5 if scheme else block.max_time_step(fields)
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
        f"scheme={scheme}, solver={solver}, moving={moving}, "
        f"min fluid fraction={alpha[alpha > 0].min():.4g}, "
        f"mass, total energy, PE relative changes={error.tolist()}, max speed={speed:.6g}"
    )
    if moving:
        assert abs(error[2]) > 1.0e-4
    else:
        assert speed < 1.0e-9
    assert error[:2].abs().max() < 2.0e-12


def open_column_residual(directory, nx1, lapse):
    """Largest first-stage vertical acceleration over g of a column at rest.

    Every cell is open (the height field lies below the lowest ghost face),
    and the temperature falls by lapse K/m from Tref at the floor.
    """
    block = make_block(directory, nx1=nx1, nx2=4)
    z, x, y = [block.module("coord").buffer(f"x{i}f") for i in (1, 2, 3)]
    floor = (z[0] - (z[1] - z[0])).item()
    height = torch.full((y.numel(), x.numel()), floor, dtype=z.dtype)
    eb = snapy.EmbeddedBoundaryGeometry.from_height_field(height, z, x, y)
    block.set_embedded_boundary(eb)
    rd = 8.31446261815324 / block.module("hydro.eos").species_weight()
    height = eb.cell_centroid[0]
    w = torch.zeros_like(block.buffer("hydro.D"))
    if lapse:
        temperature = 250.0 - lapse * height
        w[snapy.kIPR] = 1.0e5 * (temperature / 250.0) ** (9.81 / (rd * lapse))
    else:
        temperature = torch.full_like(height, 250.0)
        w[snapy.kIPR] = 1.0e5 * torch.exp(-9.81 * height / (rd * 250.0))
    w[snapy.kIDN] = w[snapy.kIPR] / (rd * temperature)
    fields, _ = block.initialize({"hydro_w": w})
    interior = block.part((0, 0, 0), False)[1:]
    before = fields["hydro_u"][snapy.kIV1].clone()
    dt = 0.1
    block.forward(fields, dt, 0)
    change = (fields["hydro_u"][snapy.kIV1] - before)[interior]
    density = fields["hydro_u"][snapy.kIDN][interior]
    return (change / (dt * 9.81 * density)).abs().max().item()


def check_open_column(directory):
    """Reflecting walls continue the normalized state of a stratified column.

    The reference is isothermal, so q = w/sigma of a column with a lapse rate
    varies with height. Mirrored wall ghosts put an O(1) acceleration on the
    wall rows; continued ghosts leave the interior's truncation error, which
    falls at second order. The isothermal reference stays at rest.
    """
    isothermal = open_column_residual(directory, 16, 0.0)
    coarse = open_column_residual(directory, 16, 0.0098)
    fine = open_column_residual(directory, 32, 0.0098)
    print(
        f"open column at rest: isothermal {isothermal:.3e}, "
        f"lapse nx1 16 {coarse:.3e}, nx1 32 {fine:.3e}, ratio {coarse / fine:.2f}"
    )
    assert isothermal < 1.0e-12
    assert coarse < 1.0e-4
    assert fine < coarse / 3.5


def check_wall_pressure(directory, curvature):
    """Recover the wall pressure from the first-stage vertical momentum budget."""
    block = make_block(directory)
    z, x, y = [block.module("coord").buffer(f"x{i}f") for i in (1, 2, 3)]
    j = x.numel() // 2
    xm = 0.5 * (x[j] + x[j + 1])
    # This column has a horizontal facet but a nonzero prescribed curvature.
    # Its two minimum-height vertices give exact slab moments independently.
    height = 37.0 + 0.5 * curvature * ((x - xm).square() - (x[j] - xm).square())
    eb = snapy.EmbeddedBoundaryGeometry.from_height_field(
        height.expand(y.numel(), -1), z, x, y
    )
    block.set_embedded_boundary(eb)
    rd = 8.31446261815324 / block.module("hydro.eos").species_weight()
    rt = rd * 250.0
    wind, drho, wall_pi = 20.0, 0.03, 12.0
    rho_wall = 1e5 * math.exp(-9.81 * 37.0 / rt) / rt + drho
    b = -9.81 * drho - rho_wall * wind**2 * curvature
    lo, hi = (z[:-1] - 37.0).clamp_min(0), (z[1:] - 37.0).clamp_min(0)
    s1, s2 = (lo + hi) / 2, (lo.square() + lo * hi + hi.square()) / 3
    base = 1e5 * torch.exp(-9.81 * eb.cell_centroid[0] / rt)
    w = torch.zeros_like(block.buffer("hydro.D"))
    w[snapy.kIDN] = base / rt + drho
    w[snapy.kIV2] = wind
    w[snapy.kIPR] = base + wall_pi + b * s1 + 0.0001 * s2
    fields, _ = block.initialize({"hydro_w": w})
    recovered = wall_pressure_from_budget(block, fields, z, rt, 0, j, 37.0, drho)
    print(f"curvature={curvature:g}, recovered wall perturbation={recovered:.10f} Pa")
    assert abs(recovered - wall_pi) < 1.0e-7


def wall_pressure_from_budget(block, fields, z, rt, k, j, mean_height, drho=0.0):
    i = int(torch.searchsorted(z, mean_height)) - 1
    dt = 0.01
    before = fields["hydro_u"][snapy.kIV1, k, j, i].item()
    block.forward(fields, dt, 0)
    after = fields["hydro_u"][snapy.kIV1, k, j, i].item()
    flux = block.buffer("hydro.F1")[snapy.kIV1, k, j, i + 1].item()
    depth = z[i + 1].item() - mean_height
    p0top = 1e5 * math.exp(-9.81 * z[i + 1].item() / rt)
    return depth * ((after - before) / dt + 9.81 * drho) + flux - p0top


def check_saddle(directory):
    """Mixed curvature with two horizontal wind components on a triangulated saddle."""
    block = make_block(directory, nx3=8)
    z, x, y = [block.module("coord").buffer(f"x{i}f") for i in (1, 2, 3)]
    k, j = y.numel() // 2, x.numel() // 2
    xm, ym = 0.5 * (x[j] + x[j + 1]), 0.5 * (y[k] + y[k + 1])
    hxy = 1e-5
    height = 37.0 + hxy * (x - xm) * (y - ym)[:, None]
    eb = snapy.EmbeddedBoundaryGeometry.from_height_field(height, z, x, y)
    block.set_embedded_boundary(eb)
    rt = 250.0 * 8.31446261815324 / block.module("hydro.eos").species_weight()
    base = 1e5 * torch.exp(-9.81 * eb.cell_centroid[0] / rt)
    u, v, pi = 11.0, -7.0, 12.0
    w = torch.zeros_like(block.buffer("hydro.D"))
    w[snapy.kIDN], w[snapy.kIPR] = base / rt, base + pi
    w[snapy.kIV2], w[snapy.kIV3] = u, v
    fields, _ = block.initialize({"hydro_w": w})

    # Each horizontal triangle has two equal shallow depths a and a deeper
    # vertex a+d. The deep vertex's barycentric coordinate has moments
    # E[lambda^k] = 2/((k+1)(k+2)).
    i = int(torch.searchsorted(z, 37.0)) - 1
    a = (z[i + 1] - height[k, j]).item()
    d = (height[k, j] - height[k, j + 1]).item()
    depth = a + d / 3
    depth2 = a**2 + 2 * a * d / 3 + d**2 / 6
    depth3 = a**3 + a**2 * d + a * d**2 / 2 + d**3 / 10
    dz = (z[i + 2] - z[i + 1]).item()
    m1, n1 = depth2 / (2 * depth), depth3 / (3 * depth)
    m2, n2 = depth + dz / 2, depth2 + dz * depth + dz**2 / 3
    length = (n2 * m1 - n1 * m2) / (n2 - n1)
    mean_height = z[i + 1].item() - depth
    rho = 1e5 * math.exp(-9.81 * mean_height / rt) / rt
    expected = pi + length * rho * 2 * u * v * hxy
    recovered = wall_pressure_from_budget(block, fields, z, rt, k, j, mean_height)
    print(f"saddle wall perturbation={recovered:.10f} Pa, expected={expected:.10f} Pa")
    assert abs(recovered - expected) < 1e-7


if __name__ == "__main__":
    with TemporaryDirectory() as directory:
        check_open_column(Path(directory))
        for moving in (False, True):
            check(Path(directory), moving)
            check(Path(directory), moving, height_field=True)
            for scheme in (1, 9):
                for solver in ("hllc", "lmars"):
                    check(
                        Path(directory),
                        moving,
                        height_field=True,
                        scheme=scheme,
                        solver=solver,
                    )
        for curvature in (0.0, 0.00002):
            check_wall_pressure(Path(directory), curvature)
        check_saddle(Path(directory))
