"""Check coupled acoustic transport or select a regression with --case NAME."""

import argparse
import math
import os
import tempfile
from functools import partial
from pathlib import Path

import torch
import yaml
from cuda_build import build_has_cuda
from snapy import MeshBlock, MeshBlockOptions, kICY, kIDN, kIPR, kIV1, kIV2

HERE = Path(__file__).resolve().parent
INNER = (..., slice(3, -3), slice(3, -3))
R0 = 0.25
MAX_CFL = 1.5  # kMaxCfl in src/hydro/acoustic_filter.cpp


def make_case(
    device,
    active,
    scheme,
    diffusion,
    sedimentation,
    *,
    cfl=1.2,
    viscosity=100.0,
    particles=None,
    precision="auto",
    hydro_precision="float32",
    stratified_dye=False,
):
    os.environ.update(DEVICE=device, DEVICE_ID="0")
    cfg = yaml.safe_load((HERE / "test_reference_column.yaml").read_text())
    cfg["geometry"]["cells"]["nx2"] = 16
    cfg["dynamics"].update(
        {
            "precision": hydro_precision,
            "riemann-solver": {"type": "hllc"},
            "acoustic-filter": active,
            # R2-1: key-on tracers are FP64 by default; this deck keeps the
            # FP32 tracer rows it asserts on
            "tracer-precision": "float32",
        }
    )
    cfg["integration"].update(
        {"execution": "eager", "implicit-scheme": scheme, "cfl": cfl, "redo": True}
    )
    if scheme:
        cfg["integration"]["implicit-precision"] = precision
    cfg["scalar"] = {"nvar": 2, "names": ["uniform", "dye"]}
    cfg["outputs"] = []
    if diffusion:
        cfg["forcing"]["diffusion"] = {"nu_iso": viscosity, "kappa_iso": 100.0}
    if sedimentation:
        cfg["sedimentation"] = particles or {
            "radius": {},
            "density": {},
            "const-vsed": {"H2O(l)": -2.0},
        }
    with tempfile.NamedTemporaryFile("w", suffix=".yaml") as f:
        yaml.safe_dump(cfg, f)
        f.flush()
        block = MeshBlock(MeshBlockOptions.from_yaml(f.name))
    block.to(torch.device(device))

    # A closed periodic strip. Short pressure waves and horizontal shear
    # exercise both the filter and diffusion. Start with liquid to settle.
    z = block.module("coord").buffer("x1v").view(1, 1, -1)
    x = block.module("coord").buffer("x2v").view(1, -1, 1)
    phase = 2.0 * torch.pi * x / 1600.0
    wave = (4 * phase).sin() * (torch.pi * z / 800.0).cos()
    exner = 1.0 - 9.8 * z / (1004.5 * 300.0)
    w = torch.zeros_like(block.module("hydro").buffer("D"), dtype=torch.float64)
    w[kIPR] = 1.0e5 * exner**3.5 + 200.0 * wave
    w[kIDN] = w[kIPR] / (287.0 * (300.0 * exner + wave))
    w[kIV1] = 0.5 * (torch.pi * z / 1600.0).sin()
    w[kIV2] = 2.0 * (4 * phase).cos()
    w[kICY] = 0.01
    w[kICY + 1] = 0.003 + 0.001 * wave
    r = torch.full_like(w[:2], R0)
    r[1] = 0.15 + 0.1 * phase.sin()
    if stratified_dye:
        r[1] += 0.05 * z / 6400.0
    state, _ = block.initialize({"hydro_w": w, "scalar_r": r})
    return block, state


def run(device, active, scheme, diffusion, sedimentation, *, steps=1, **options):
    block, state = make_case(
        device, active, scheme, diffusion, sedimentation, **options
    )
    vol = block.module("coord").cell_volume()[INNER].double()

    def budgets():
        # The stored hydro rows are departures. Each tracer rides on total
        # dry air. Vapor and liquid may interconvert at the last RK stage.
        u = block.total_u(state)[INNER].double()
        s = state["scalar_s"][INNER].double()
        dry = u[kIDN]
        water = u[kICY:].sum(0)
        assert u.isfinite().all() and (dry > 0).all() and (water > 0).all()
        assert s.isfinite().all() and (s >= 0).all()
        error = (s[0] / dry / R0 - 1).abs().max().item()
        assert error < 2e-6, (device, active, scheme, diffusion, sedimentation, error)
        assert (state["scalar_r"][0][INNER] / R0 - 1).abs().max() < 2e-6
        return (torch.stack([dry, water, s[0], s[1]]) * vol).flatten(1).sum(1), error

    initial, _ = budgets()
    drift = ratio_error = 0.0
    assert len(block.intg.stages) == 3
    for cycle in range(steps):
        # Compare single steps at fixed dt. Exercise the automatic limits
        # and the reflecting-wall mixing ratios in the longer integrations.
        dt = 0.15 if steps == 1 else block.max_time_step(state)
        for stage in range(3):
            block.forward(state, dt, stage)
            if cycle == stage == 0:
                first = (
                    state["hydro_u"][INNER].clone(),
                    state["scalar_s"][INNER].clone(),
                )
            if steps == 1 or stage == 2:
                now, error = budgets()
                torch.testing.assert_close(now, initial, rtol=2e-6, atol=0.0)
                drift = max(drift, (now / initial - 1).abs().max().item())
                ratio_error = max(ratio_error, error)
        assert block.check_redo(state) == 0
        block.inc_cycle()
    if steps > 1:
        print(
            f"{device} VIC={scheme} CFL={options['cfl']} {steps} steps "
            f"max relative drift={drift:.3g} uniform ratio error={ratio_error:.3g}",
            flush=True,
        )
    for name in ("hydro_u", "scalar_r", "scalar_s"):
        assert state[name].dtype == torch.float32
    return first


def diffusion_limit(device):
    # dx=100 m. Raising the acoustic CFL must preserve the diffusive limit.
    for cfl in (0.9, MAX_CFL):
        block, state = make_case(
            device,
            True,
            9,
            True,
            False,
            cfl=cfl,
            viscosity=50000.0,
        )
        dt = block.max_time_step(state)
        assert abs(dt - 0.9 * 100**2 / (4 * 50000)) < 1.0e-6, dt


def cfl_limit(device):
    # The filter runs at a configured CFL of MAX_CFL and refuses the next double.
    run(device, True, 9, False, False, cfl=MAX_CFL)
    above = math.nextafter(MAX_CFL, 2.0)
    try:
        run(device, True, 9, False, False, cfl=above)
    except RuntimeError as exc:
        assert f"configured CFL in (0, {MAX_CFL}]" in str(exc), exc
        assert "aspect ratio of 1.25 or more" in str(exc), exc
    else:
        raise AssertionError(f"the filter accepted CFL {above!r}")


def settling_limit(device, *, stokes):
    if stokes:
        sed = {
            "radius": {"H2O(l)": 0.01},
            "density": {"H2O(l)": 1000.0},
            "const-vsed": {},
            "upper-limit": 1000.0,
        }
    else:
        sed = {"radius": {}, "density": {}, "const-vsed": {"H2O(l)": -1000.0}}
    for cfl in (0.9, MAX_CFL):
        block, state = make_case(device, True, 1, False, True, cfl=cfl, particles=sed)
        dt = block.max_time_step(state)
        # dz=200 m. The maximum |w| in the test is at most 0.5 m/s.
        assert 0.9 * 200 / 1000.51 <= dt <= 0.9 * 200 / 1000.0, dt


def stage_transfer(device, *, scheme=0, diffusion=False, sedimentation=False):
    args = (scheme, diffusion, sedimentation)
    u, s = run(device, True, *args)
    plain, tracer = run(device, False, *args)
    # The correction has to move both dry air and nonuniform tracer.
    assert (u[kIDN] - plain[kIDN]).abs().max() > 1e-5, args
    assert (s[1] - tracer[1]).abs().max() > 1e-7, args
    if not any(args):
        return
    # Build the control in this case so it also runs independently.
    base, _ = run(device, True, 0, False, False)
    if scheme:
        assert (u[kIV1] - base[kIV1]).abs().max() > 1e-5, args
    if diffusion:
        assert (u[kIV2] - base[kIV2]).abs().max() > 1e-5, args
    if sedimentation:
        assert (u[kICY + 1] - base[kICY + 1]).abs().max() > 1e-7, args


def bypass_2d(device):
    # At fixed dt the first stage must move dry air and dye only above 0.9.
    for cfl in (0.8, 0.9, 0.91):
        off = run(device, False, 9, True, True, cfl=cfl)
        on = run(device, True, 9, True, True, cfl=cfl)
        if cfl <= 0.9:
            assert all(torch.equal(a, b) for a, b in zip(off, on)), cfl
        else:
            assert (on[0][kIDN] - off[0][kIDN]).abs().max() > 1e-6, cfl
            assert (on[1][1] - off[1][1]).abs().max() > 1e-7, cfl


def tracer_walls(device, precision):
    # The reference continues through the walls, so a mirrored dry departure
    # and a mirrored total tracer mass would give different mixing ratios.
    block, state = make_case(
        device,
        False,
        0,
        False,
        False,
        cfl=0.8,
        hydro_precision=precision,
        stratified_dye=True,
    )
    dtype = getattr(torch, precision)
    assert state["scalar_s"].dtype == state["hydro_u"].dtype == dtype
    eps = torch.finfo(dtype).eps

    def check_walls():
        dry = block.total_u(state)[kIDN][:, 3:-3, :]
        ratio = state["scalar_s"][:, :, 3:-3, :] / dry
        for dst, src in (
            (slice(0, 3), slice(3, 6)),
            (slice(-3, None), slice(-6, -3)),
        ):
            # Exercise all ghost layers at both walls with a varying dye.
            assert (dry[..., dst] - dry[..., src].flip(-1)).abs().max() > 1e-3
            torch.testing.assert_close(
                ratio[..., dst], ratio[..., src].flip(-1), rtol=4 * eps, atol=0
            )
        torch.testing.assert_close(
            ratio[0], torch.full_like(ratio[0], R0), rtol=20 * eps, atol=0
        )

    check_walls()
    for _ in range(5):
        for stage in range(3):
            block.forward(state, 0.15, stage)
            check_walls()
        assert block.check_redo(state) == 0
        block.inc_cycle()
    print(f"PASS {device} {precision} reflecting walls with filtering off", flush=True)


CASES = {
    "cfl_limit": cfl_limit,
    "diffusion_limit": diffusion_limit,
    "constant_settling_limit": partial(settling_limit, stokes=False),
    "stokes_limit": partial(settling_limit, stokes=True),
    "tracer_transfer": stage_transfer,
    "partial_vic": partial(stage_transfer, scheme=1),
    "diffusion": partial(stage_transfer, diffusion=True),
    "sedimentation": partial(stage_transfer, sedimentation=True),
    "coupled_stage": partial(
        stage_transfer, scheme=9, diffusion=True, sedimentation=True
    ),
    "wide_vic": lambda device: run(device, True, 9, True, True, precision="float64"),
    "bypass_2d": bypass_2d,
}
for scheme in (1, 9):
    for cfl in (1.2, MAX_CFL):
        CASES[f"adaptive_vic{scheme}_cfl{cfl}"] = partial(
            run,
            active=True,
            scheme=scheme,
            diffusion=True,
            sedimentation=True,
            steps=20,
            cfl=cfl,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=[*CASES, "tracer_walls"])
    selected = parser.parse_args().case
    for device in ["cpu"] + (["cuda"] if build_has_cuda() else []):
        if selected == "tracer_walls":
            for precision in ("float32", "float64"):
                tracer_walls(device, precision)
            continue
        for name in [selected] if selected else CASES:
            print(f"RUN {device} {name}", flush=True)
            try:
                CASES[name](device)
            except Exception as exc:
                raise RuntimeError(f"FAIL {device} {name}") from exc
            print(f"PASS {device} {name}", flush=True)
