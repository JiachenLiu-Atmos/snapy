"""Sedimentation over embedded terrain: sealed at the surface, conservative,
covered cells untouched (chengcli/snapy issue: sedimentation on cut cells).

The decks need embedded gravity with species rows (the moist embedded-gravity
issue), so the cases are skipped on a build whose guard still rejects it.
"""

import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import snapy
import torch
import yaml

TREF, PREF, GRAV = 250.0, 1.0e5, -9.81


def gas_constant(block):
    return 8.31446261815324 / block.module("hydro.eos").species_weight()


def make_block(directory, *, x1min=0.0, x1max=2400.0, nx1=24, nx2=8, scheme=0,
               vsed=-2.0, moist=True, sed=True, pref=PREF):
    cfg = {
        "reference-state": {"Tref": TREF, "Pref": pref},
        "species": [
            {"name": "dry", "composition": {"N": 2}, "cv_R": 2.5},
            {"name": "vapor", "composition": {"H": 2, "O": 1}, "cv_R": 2.5, "u0_R": 0.0},
            {"name": "cloud", "composition": {"H": 2, "O": 1}, "cv_R": 9.0, "u0_R": -3430.0},
        ],
        "reactions": [{"equation": "vapor <=> cloud", "type": "nucleation",
                       "rate-constant": {"formula": "h2o_ideal"}}],
        "sedimentation": {"radius": {}, "density": {}, "const-vsed": {"cloud": vsed}},
        "geometry": {
            "type": "cartesian",
            "bounds": {"x1min": x1min, "x1max": x1max, "x2min": -2400.0,
                       "x2max": 2400.0, "x3min": 0.0, "x3max": 1.0},
            "cells": {"nx1": nx1, "nx2": nx2, "nx3": 1, "nghost": 3},
        },
        "forcing": {"const-gravity": {"grav1": GRAV}},
        "dynamics": {
            "conversion-order": 2,
            "flux-covariance": False,
            "x1-mass-covariance": False,
            "riemann-solver": {"type": "hllc"},
            "reconstruct": {d: {"type": "weno5", "shock": False, "scale": False}
                            for d in ("vertical", "horizontal")},
            "equation-of-state": {"type": "ideal-moist" if moist else "ideal-gas",
                                  "limiter": False},
        },
        "boundary-condition": {"external": {f"x{i}-{s}": "reflecting"
                                            for i in range(1, 4) for s in ("inner", "outer")}},
        "integration": {"type": "rk3", "implicit-scheme": scheme, "cfl": 0.45},
    }
    if not moist:  # a dry ideal-gas deck: no species rows, reactions or settling
        cfg["species"] = cfg["species"][:1]
        cfg.pop("reactions")
        sed = False
    if not sed:
        cfg.pop("sedimentation")
    path = Path(directory) / "eb_sedimentation.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return snapy.MeshBlock(snapy.MeshBlockOptions.from_yaml(str(path)))


def hydrostatic_state(block, eb, cloud=1.0e-3, vapor=0.0):
    """The dry isothermal column with PREF at x1 = 0 and TREF, plus a uniform
    cloud (and vapor) mass fraction. It is the embedded gravity's own
    reference when the deck's Pref is this column's pressure at the block's
    lower boundary, so a block whose floor is raised gets that Pref."""
    centroid = eb.cell_centroid[0] if eb is not None else block.module("coord").buffer("x1v")
    rd = gas_constant(block)
    w = torch.zeros_like(block.buffer("hydro.D"))
    w[snapy.kIPR] = PREF * torch.exp(GRAV * centroid / (rd * TREF))
    w[snapy.kIDN] = w[snapy.kIPR] / (rd * TREF)
    if w.size(0) > snapy.kICY:  # a dry deck has no species rows
        w[snapy.kICY] = vapor
        w[snapy.kICY + 1] = cloud
    return w


def run(block, fields, steps, dt=None):
    for _ in range(steps):
        step = dt if dt is not None else block.max_time_step(fields)
        for stage in range(len(block.module("intg").stages)):
            block.forward(fields, step, stage)
        assert block.check_redo(fields) == 0
        block.inc_cycle()


def flat_floor(block, x1min):
    """The block's own lower boundary as a height field: no cut or covered
    cell, so the embedded path runs on a regular grid."""
    coord = block.module("coord")
    z, x, y = [coord.buffer(f"x{i}f") for i in (1, 2, 3)]
    return snapy.EmbeddedBoundaryGeometry.from_height_field(
        torch.full((y.numel(), x.numel()), float(x1min), dtype=z.dtype), z, x, y)


def relative_difference(a, b, rho_scale):
    """Per-row max |a - b| over a row scale: the row's own max for density,
    species and energy, rho times the isothermal sound speed for momentum."""
    scale = b.abs().amax(dim=(1, 2, 3))
    scale[1:4] = rho_scale
    return ((a - b).abs().amax(dim=(1, 2, 3)) / scale.clamp_min(1e-300)).max().item()


def try_install(block, eb):
    try:
        block.set_embedded_boundary(eb)
    except RuntimeError as e:  # the dry-only embedded-gravity guard
        if "embedded gravity" in str(e):
            raise unittest.SkipTest(f"embedded gravity rejects species rows here: {e}")
        raise


class RaisedFloor(unittest.TestCase):
    """A grid-aligned raised floor built from a height field matches the same
    column on a shorter domain with a reflecting floor, to round-off."""

    def check(self, scheme):
        with TemporaryDirectory() as d:
            k0 = 6  # the floor sits on face k0 of the tall grid
            tall = make_block(d, scheme=scheme)
            coord = tall.module("coord")
            z, x, y = [coord.buffer(f"x{i}f") for i in (1, 2, 3)]
            il = int((z <= 0.0).sum()) - 1  # index of the physical lower face
            floor = z[il + k0].item()
            height = torch.full((y.numel(), x.numel()), floor, dtype=z.dtype)
            eb = snapy.EmbeddedBoundaryGeometry.from_height_field(height, z, x, y)
            try_install(tall, eb)
            # the shorter domain: its reflecting floor is the raised floor,
            # installed as a flat height field so both runs take the embedded
            # path and differ only by the covered cells and the closed face
            pref = PREF * math.exp(GRAV * floor / (gas_constant(tall) * TREF))
            short = make_block(d, x1min=floor, nx1=24 - k0, scheme=scheme, pref=pref)
            eb_short = flat_floor(short, floor)
            try_install(short, eb_short)
            w_tall = hydrostatic_state(tall, eb)
            w_short = hydrostatic_state(short, eb_short)
            # the same raised floor without settling: the deck's saturation
            # adjustment evaporates part of the cloud in both, so the settled
            # mass is read as the difference between the two
            still = make_block(d, scheme=scheme, sed=False)
            try_install(still, eb)
            ft, _ = tall.initialize({"hydro_w": w_tall})
            fs, _ = short.initialize({"hydro_w": w_short})
            fn, _ = still.initialize({"hydro_w": w_tall.clone()})
            it = tall.part((0, 0, 0), False)[1:]
            ish = short.part((0, 0, 0), False)[1:]
            dt = 0.5 * min(tall.max_time_step(ft), short.max_time_step(fs))
            run(tall, ft, 20, dt)
            run(short, fs, 20, dt)
            run(still, fn, 20, dt)
            ut = ft["hydro_u"][(slice(None), *it)][..., k0:]
            us = fs["hydro_u"][(slice(None), *ish)]
            un = fn["hydro_u"][(slice(None), *it)][..., k0:]
            rho_c = (us[snapy.kIDN] * math.sqrt(gas_constant(short) * TREF)).max().item()
            err = relative_difference(ut, us, rho_c)
            # the sealed floor keeps what settles: 20 dt of 2 m/s into a
            # 100 m cell is a few per cent of its cloud mass
            gain = ut[snapy.kICY + 1][..., 0].mean().item() / un[snapy.kICY + 1][..., 0].mean().item() - 1.0
            expected = 2.0 * 20 * dt / 100.0
            print(f"raised floor, scheme={scheme}: max relative difference {err:.3e}, "
                  f"cloud gained by the lowest fluid cell {gain:.4f} (uniform settling {expected:.4f})")
            self.assertLess(err, 1.0e-10)
            self.assertGreater(gain, 0.5 * expected)

    def test_schemes(self):
        for scheme in (0, 1, 9):
            with self.subTest(scheme=scheme):
                self.check(scheme)


class SlopedTerrain(unittest.TestCase):
    """Over a ridge, each settling species' mass and the total energy including
    potential energy are conserved to round-off, and covered cells stay put."""

    def check(self, scheme):
        with TemporaryDirectory() as d:
            block = make_block(d, nx2=32, scheme=scheme)
            coord = block.module("coord")
            z, x, y = [coord.buffer(f"x{i}f") for i in (1, 2, 3)]
            _, xx = torch.meshgrid(y, x, indexing="ij")
            surface = 215.0 + 137.0 * torch.cos(math.pi * xx / 2400.0)
            eb = snapy.EmbeddedBoundaryGeometry.from_height_field(surface, z, x, y)
            try_install(block, eb)
            interior = block.part((0, 0, 0), False)[1:]
            alpha = eb.volume_fraction[interior]
            covered = (eb.flags == 2)[interior]
            w = hydrostatic_state(block, eb, cloud=2.0e-3, vapor=1.0e-3)
            w[:, eb.flags == 2] = math.nan
            fields, _ = block.initialize({"hydro_w": w})
            u0 = fields["hydro_u"][(slice(None), *interior)].clone()
            potential = -GRAV * eb.cell_centroid[0][interior]

            def totals():
                # the deck's nucleation reaction moves mass between vapor and
                # cloud, so the conserved species budget is total water
                u = fields["hydro_u"][(slice(None), *interior)]
                dry = u[snapy.kIDN] * alpha
                species = u[snapy.kICY:] * alpha
                mass = dry + species.sum(0)
                pe = (mass * potential).sum()
                return torch.stack([dry.sum(), species.sum(),
                                    (u[snapy.kIPR] * alpha).sum() + pe])

            before = totals()
            run(block, fields, 3 if scheme else 30, 1.5 if scheme else None)
            after = totals()
            u = fields["hydro_u"][(slice(None), *interior)]
            self.assertTrue(torch.equal(u[:, covered], u0[:, covered]))
            # The kernel's own trace: the settling velocity it adds at each
            # face. A closed face (the terrain surface, faces between covered
            # cells) carries none, and a covered placeholder never reaches it.
            # The prognostic state above is safe on either kernel, because a
            # closed face has zero open area; this is what the kernel change
            # itself does.
            vsed = block.buffer("hydro.sed.vsed")
            closed = eb.face_fraction[0][..., : vsed.shape[-1]] <= 0.0
            self.assertGreater(int(closed.sum()), 0)
            self.assertTrue(torch.isfinite(vsed).all())
            self.assertEqual(vsed[:, closed].abs().max().item(), 0.0)
            self.assertEqual(vsed[:, ~closed & (eb.flags != 2)].abs().max().item(), 2.0)
            err = ((after - before) / before.abs().clamp_min(1e-300)).abs()
            print(f"ridge, scheme={scheme}: dry, water, energy+PE relative "
                  f"changes {err.tolist()}")
            self.assertLess(err.max().item(), 2.0e-12)

    def test_schemes(self):
        for scheme in (0, 1, 9):
            with self.subTest(scheme=scheme):
                self.check(scheme)


class ReinstalledGeometry(unittest.TestCase):
    """Installing another geometry on a block rebuilds the kernel's open-face
    and flag tables. The block allocates the new geometry before it frees the
    replaced one, so a few installs between steps can put the last one at the
    address the tables were built from: a cache keyed on the address alone
    then keeps the old tables (the new terrain's closed faces carry settling,
    or open faces are sealed), which Jiheng's review saw in 8 of 40 swaps
    and this sweep reproduces in a few of its 120."""

    def settle(self, block, eb, where=""):
        """One step on the installed geometry eb; the closed-face count."""
        w = hydrostatic_state(block, eb)
        w[:, eb.flags == 2] = math.nan
        fields, _ = block.initialize({"hydro_w": w})
        run(block, fields, 1, 0.5 * block.max_time_step(fields))
        vsed = block.buffer("hydro.sed.vsed")
        nc1 = vsed.shape[-1]
        closed = eb.face_fraction[0][..., :nc1] <= 0.0
        self.assertTrue(torch.isfinite(vsed).all())
        # every closed face is sealed, every open face above the first
        # interior cell carries the settling velocity
        self.assertEqual(vsed[:, closed].abs().max().item(), 0.0, where)
        z, y, x = block.part((0, 0, 0), False)[1:]
        inner = (slice(None), z, y, slice(x.start + 1, x.stop))
        open_inner = (~closed & (eb.flags != 2))[inner[1:]]
        self.assertEqual(vsed[inner][:, open_inner].abs().min().item(), 2.0, where)
        return int(closed.sum())

    def test_swap(self):
        with TemporaryDirectory() as d:
            for trial in range(10):
                block = make_block(d)
                coord = block.module("coord")
                z, x, y = [coord.buffer(f"x{i}f") for i in (1, 2, 3)]
                _, xx = torch.meshgrid(y, x, indexing="ij")
                surface = 215.0 + 137.0 * torch.cos(math.pi * xx / 2400.0)
                ridge = snapy.EmbeddedBoundaryGeometry.from_height_field(surface, z, x, y)
                flat = flat_floor(block, 0.0)
                try_install(block, flat)
                floor = self.settle(block, flat)
                for installs in range(1, 7):
                    for name, geometry, closed in (("ridge", ridge, None),
                                                   ("flat", flat, floor)):
                        for _ in range(installs):
                            block.set_embedded_boundary(geometry)
                        n = self.settle(block, geometry,
                                        f"trial {trial}, {name} x{installs}")
                        # the ridge closes faces beyond those below the floor
                        if closed is None:
                            self.assertGreater(n, floor)
                        else:
                            self.assertEqual(n, closed)


class CoveredStorage(unittest.TestCase):
    """A fully covered block and a block with NaN in covered cells pass
    check_redo with sedimentation on."""

    def test_covered(self):
        with TemporaryDirectory() as d:
            for all_covered in (False, True):
                with self.subTest(all_covered=all_covered):
                    block = make_block(d)
                    coord = block.module("coord")
                    z, x, y = [coord.buffer(f"x{i}f") for i in (1, 2, 3)]
                    top = z[-1] + 1.0 if all_covered else z[z.numel() // 2]
                    height = torch.full((y.numel(), x.numel()), float(top), dtype=z.dtype)
                    eb = snapy.EmbeddedBoundaryGeometry.from_height_field(height, z, x, y)
                    try_install(block, eb)
                    w = hydrostatic_state(block, eb)
                    w[:, eb.flags == 2] = math.nan
                    fields, _ = block.initialize({"hydro_w": w})
                    interior = block.part((0, 0, 0), False)[1:]
                    covered = (eb.flags == 2)[interior]
                    u0 = fields["hydro_u"][(slice(None), *interior)].clone()
                    dt = 0.5 if all_covered else 0.5 * block.max_time_step(fields)
                    run(block, fields, 3, dt)
                    u = fields["hydro_u"][(slice(None), *interior)]
                    self.assertTrue(torch.equal(u[:, covered], u0[:, covered]))
                    fields["hydro_u"][:, eb.flags == 2] = math.nan
                    self.assertEqual(block.check_redo(fields), 0)


class EarthCrmRidge(unittest.TestCase):
    """The examples/earth_crm.yaml physics (nucleation, coagulation,
    evaporation, constant settling of the precipitate) over the Agnesi ridge:
    the run completes with no limiter redo, conserves dry mass and total
    water, and leaves covered storage alone."""

    def test_ridge(self):
        import kintera as kt
        here = Path(__file__).resolve().parent
        with open(here / "../examples/earth_crm.yaml") as f:
            cfg = yaml.safe_load(f)
        cfg["geometry"] = {
            "type": "cartesian",
            "bounds": {"x1min": 0.0, "x1max": 10.0e3, "x2min": -10.0e3,
                       "x2max": 10.0e3, "x3min": -0.5, "x3max": 0.5},
            "cells": {"nx1": 40, "nx2": 32, "nx3": 1, "nghost": 3},
        }
        cfg["dynamics"].update({"flux-covariance": False, "x1-mass-covariance": False,
                                "conversion-order": 2, "eb-background-temperature": 290.0})
        cfg["integration"].update({"cfl": 0.45, "ncycle_out": 0})
        cfg["boundary-condition"]["external"].update({"x3-inner": "reflecting",
                                                      "x3-outer": "reflecting"})
        cfg.pop("outputs", None)
        cfg.pop("problem", None)
        with TemporaryDirectory() as d:
            path = Path(d) / "earth_crm_ridge.yaml"
            path.write_text(yaml.safe_dump(cfg))
            block = snapy.MeshBlock(snapy.MeshBlockOptions.from_yaml(str(path)))
            block.set_chemistry(kt.KineticsOptions.from_yaml(str(path)))
            coord = block.module("coord")
            z, x, y = [coord.buffer(f"x{i}f") for i in (1, 2, 3)]
            _, xx = torch.meshgrid(y, x, indexing="ij")
            surface = 600.0 * 2000.0**2 / (xx**2 + 2000.0**2)  # Agnesi ridge
            eb = snapy.EmbeddedBoundaryGeometry.from_height_field(surface, z, x, y)
            try_install(block, eb)
            interior = block.part((0, 0, 0), False)[1:]
            alpha = eb.volume_fraction[interior]
            covered = (eb.flags == 2)[interior]
            # the embedded gravity's reference (dry, 290 K, Pref at x1 = 0)
            # with supersaturated vapor near the ground: the physics make
            # cloud, precipitation and rain within the run
            rd = gas_constant(block)
            w = torch.zeros_like(block.buffer("hydro.D"))
            w[snapy.kIPR] = PREF * torch.exp(GRAV * eb.cell_centroid[0] / (rd * 290.0))
            w[snapy.kIDN] = w[snapy.kIPR] / (rd * 290.0)
            w[snapy.kICY] = 0.015
            w[snapy.kICY + 1] = 1.0e-4
            w[snapy.kICY + 2] = 1.0e-5
            w[:, eb.flags == 2] = math.nan
            fields, _ = block.initialize({"hydro_w": w})
            u0 = fields["hydro_u"][(slice(None), *interior)].clone()

            def budget():
                u = fields["hydro_u"][(slice(None), *interior)]
                return torch.stack([(u[snapy.kIDN] * alpha).sum(),
                                    (u[snapy.kICY:] * alpha).sum()])

            before = budget()
            redo = 0
            for step in range(200):
                dt = block.max_time_step(fields)
                for stage in range(len(block.module("intg").stages)):
                    block.forward(fields, dt, stage)
                redo += block.check_redo(fields) != 0
                block.inc_cycle()
                u = fields["hydro_u"][(slice(None), *interior)]
                self.assertTrue(torch.isfinite(u[:, ~covered]).all(), f"step {step}")
            after = budget()
            u = fields["hydro_u"][(slice(None), *interior)]
            err = ((after - before) / before).abs()
            rain = (u[snapy.kICY + 2] * alpha).sum().item() / (u[snapy.kICY:] * alpha).sum().item()
            print(f"earth_crm ridge: redo steps {redo}, dry mass and total water relative "
                  f"changes {err.tolist()}, precipitation share of water {rain:.3e}")
            self.assertEqual(redo, 0)
            self.assertTrue(torch.equal(u[:, covered], u0[:, covered]))
            self.assertGreater(rain, 1.0e-3)  # the physics made precipitation
            # The deck's conserved limiter patches the sliver cells of the ridge
            # at a few 1e-9 per step; the drift is the same without settling
            # (and without chemistry), so it is not a settling leak. The
            # limiter-free budget is the ridge case above.
            self.assertLess(err.max().item(), 1.0e-6)


if __name__ == "__main__":
    unittest.main()
