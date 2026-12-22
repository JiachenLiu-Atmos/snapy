"""Covered storage, Kintera adjustment and kinetics on a Cartesian block,
without gravity and with embedded gravity over sloped terrain."""

import math
import tempfile
import unittest
from pathlib import Path

import kintera as kt
import torch
import yaml

from snapy import EmbeddedBoundaryGeometry, MeshBlock, MeshBlockOptions, kICY, kIDN, kIPR, kIV1
from test_sk4_chemistry_source import config


def check_moist_covered_cells(tmp_path: Path, all_covered: bool):
    cfg = config("float64")
    cfg["dynamics"].update({"anomaly": False, "perturbation-flux": False})
    cfg["integration"]["implicit-scheme"] = 0
    cfg.pop("forcing")
    cfg.pop("sedimentation")
    cfg["scalar"] = {"names": ["tracer"], "reconstruct": {"type": "dc"}}
    path = tmp_path / "chemistry.yaml"
    path.write_text(yaml.safe_dump(cfg))

    block = MeshBlock(MeshBlockOptions.from_yaml(str(path)))
    block.set_chemistry(kt.KineticsOptions.from_yaml(str(path)))
    coord = block.module("coord")
    x, y, z = [coord.buffer(name) for name in ("x1f", "x2f", "x3f")]
    phi = (x - (x[-1] + 1 if all_covered else x[x.numel() // 2]))
    phi = phi.expand(z.numel(), y.numel(), -1)
    geom = EmbeddedBoundaryGeometry.from_level_set(phi, x, y, z)
    block.set_embedded_boundary(geom)

    w = block.module("hydro").buffer("D").clone().zero_()
    thermo = block.module("hydro.eos.thermo")
    w[kIPR] = 1.0e6
    w[kIDN] = w[kIPR] / (8.31446261815324 * thermo.buffer("inv_mu")[0] * 300)
    w[kICY] = 0.01
    w[kICY + 1] = 0.001
    w[kICY + 3] = 1.0e-5
    w[kICY + 5] = 1.0e-6
    solid = geom.flags == 2
    w[:, solid] = math.nan
    v, _ = block.initialize({"hydro_w": w, "scalar_r": torch.full_like(w[:1], 0.1)})
    sl = block.part((0, 0, 0), False)
    owned_solid = solid[sl[1:]]
    nfluid = int((~owned_solid).sum())
    u0 = v["hydro_u"][sl].clone()
    s0 = v["scalar_s"][sl].clone()
    assert torch.isfinite(v["hydro_w"]).all()
    dt = min(0.001, block.max_time_step(v))
    assert math.isfinite(dt) and dt > 0
    for stage in range(len(block.module("intg").stages)):
        block.forward(v, dt, stage)
        assert torch.equal(v["hydro_u"][sl][:, owned_solid], u0[:, owned_solid])
        assert torch.equal(v["scalar_s"][sl][:, owned_solid], s0[:, owned_solid])
    assert thermo.make_active_set_storage()[1].shape == (1, 1, nfluid)
    assert block.check_redo(v) == 0
    if nfluid:
        assert not torch.equal(v["hydro_u"][sl][kICY:, ~owned_solid], u0[kICY:, ~owned_solid])
    # An invalid inactive value must have no vote in the EOS floor or redo.
    v["hydro_u"][:, solid] = math.nan
    assert block.check_redo(v) == 0

def check_moist_gravity_conservation(tmp_path: Path, eos: str, scheme: int):
    """Gravity over sloped terrain: species, mass and total energy budgets.

    Transport and weighted state redistribution conserve the mass of every
    species; the last stage's saturation adjustment and kinetics move mass
    between a vapor and its condensates only, at fixed total energy. Total
    energy includes the potential energy of the total density.
    """
    cfg = config("float64")
    cfg["dynamics"].update({
        "anomaly": False, "perturbation-flux": False, "flux-covariance": False,
        "x1-mass-covariance": False, "conversion-order": 2,
        "eb-background-temperature": 300.0,
    })
    cfg["dynamics"]["equation-of-state"]["type"] = eos
    cfg["integration"]["implicit-scheme"] = scheme
    cfg["forcing"] = {"const-gravity": {"grav1": -24.79}}
    cfg.pop("sedimentation")
    cfg["geometry"]["bounds"].update({"x1max": 6.0e4})
    cfg["geometry"]["cells"].update({"nx1": 12, "nx2": 8, "nx3": 1})
    cfg["geometry"]["bounds"]["x3max"] = 1.0
    # wide columns: the implicit schemes run at a vertical Courant number > 1
    cfg["geometry"]["bounds"]["x2max"] = 2.0e5 if scheme else 2.0e4
    path = tmp_path / "gravity.yaml"
    path.write_text(yaml.safe_dump(cfg))

    block = MeshBlock(MeshBlockOptions.from_yaml(str(path)))
    block.set_chemistry(kt.KineticsOptions.from_yaml(str(path)))
    coord = block.module("coord")
    x, y, z = [coord.buffer(name) for name in ("x1f", "x2f", "x3f")]
    # a slope across the first three x1 rows: cut, covered and regular cells
    height = (2.0e3 + 1.5e4 * y / y[-1]).expand(z.numel(), -1)
    geom = EmbeddedBoundaryGeometry.from_height_field(height, x, y, z)
    block.set_embedded_boundary(geom)
    sl = block.part((0, 0, 0), False)
    alpha = geom.volume_fraction[sl[1:]]
    assert (alpha == 0).any() and ((alpha > 0) & (alpha < 0.5)).any()

    thermo = block.module("hydro.eos.thermo")
    inv_mu = thermo.buffer("inv_mu")
    rd = 8.31446261815324 * inv_mu[0]
    zc = geom.cell_centroid[0]
    temp = (320.0 - 1.0e-3 * zc).clamp_min(150.0)
    w = block.module("hydro").buffer("D").clone().zero_()
    w[kIPR] = 1.0e6 * torch.exp(-24.79 * zc / (rd * 300.0))
    w[kIDN] = w[kIPR] / (rd * temp)
    w[kICY] = 0.01
    w[kICY + 1] = 0.001
    w[kICY + 3] = 1.0e-5
    w[kICY + 5] = 1.0e-6
    w[kIV1] = 0.5 * torch.sin(torch.pi * zc / 6.0e4)
    solid = geom.flags == 2
    w[:, solid] = math.nan
    v, _ = block.initialize({"hydro_w": w})
    owned_solid = solid[sl[1:]]
    fluid = ~owned_solid
    u0 = v["hydro_u"][sl].clone()
    names = [s["name"] for s in cfg["species"]][1:]
    families = [[i for i, n in enumerate(names) if n.split("(")[0] == base]
                for base in ("H2O", "NH3")]
    phi = 24.79 * zc[sl[1:]]

    def totals(u):
        a = alpha[fluid]
        rho = u[kIDN] + u[kICY:].sum(0)
        species = (u[kICY:][:, fluid] * a).sum(-1)
        energy = ((u[kIPR] + rho * phi)[fluid] * a).sum()
        return (u[kIDN][fluid] * a).sum(), species, energy

    m0, s0, e0 = totals(u0)
    courant = []
    f0 = torch.stack([s0[f].sum() for f in families])
    species_start = s0.clone()
    nstage = len(block.module("intg").stages)
    worst = {"dry": 0.0, "species": 0.0, "family": 0.0, "energy": 0.0}
    for _ in range(3):
        dt = block.max_time_step(v)
        cs = torch.sqrt(1.4 * v["hydro_w"][kIPR] / v["hydro_w"][kIDN])[sl[1:]][fluid]
        courant.append((cs.max() * dt / (x[1] - x[0])).item())
        for stage in range(nstage):
            block.forward(v, dt, stage)
            u = v["hydro_u"][sl]
            assert torch.equal(u[:, owned_solid], u0[:, owned_solid])
            m, s, e = totals(u)
            worst["dry"] = max(worst["dry"], abs((m / m0 - 1).item()))
            worst["energy"] = max(worst["energy"], abs((e / e0 - 1).item()))
            if stage < nstage - 1:
                # transport and redistribution only: every species row
                err = ((s - s0).abs() / s0.abs().clamp_min(1e-300)).max().item()
                worst["species"] = max(worst["species"], err)
        assert block.check_redo(v) == 0
        block.inc_cycle()
        m0, s0, e0 = totals(v["hydro_u"][sl])
        f = torch.stack([s0[g].sum() for g in families])
        worst["family"] = max(worst["family"], ((f - f0).abs() / f0).max().item())
        f0 = f
    # mass moved between phases: the condensate totals changed
    condensates = [i for f in families for i in f[1:]]
    moved = ((s0 - species_start)[condensates].abs() / f0.sum()).max().item()
    print(f"gravity {eos} scheme={scheme}: vertical acoustic Courant ~"
          f"{max(courant):.2f}, relative budget errors {worst}, "
          f"condensate mass moved by kinetics/adjustment {moved:.3e}")
    assert moved > 1e-8, moved
    if scheme:
        assert max(courant) > 1.0, courant
    assert worst["dry"] < 1e-12 and worst["energy"] < 1e-12, worst
    assert worst["species"] < 1e-12 and worst["family"] < 1e-12, worst
    return worst


class CoveredMoistTest(unittest.TestCase):
    def test_gravity_conserves_species_and_energy(self):
        with tempfile.TemporaryDirectory() as directory:
            for eos in ("ideal-moist", "moist-mixture"):
                for scheme in (0, 1, 9):
                    with self.subTest(eos=eos, scheme=scheme):
                        check_moist_gravity_conservation(Path(directory), eos, scheme)

    def test_partial_and_fully_covered_blocks(self):
        with tempfile.TemporaryDirectory() as directory:
            for all_covered in (False, True):
                with self.subTest(all_covered=all_covered):
                    check_moist_covered_cells(Path(directory), all_covered)


if __name__ == "__main__":
    unittest.main()
