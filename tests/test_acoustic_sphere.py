"""Exercise opt-in filtering separately from the default sphere regressions."""

import argparse
import itertools
from pathlib import Path

import torch
import yaml
from cuda_build import build_has_cuda, skip
from snapy import kICY, kIDN, kIPR
from test_pert_sphere import (
    analytic_state,
    build,
    build_or_red,
    deck,
    interior,
    rest_state,
    step,
)


def start(
    device,
    solver,
    recon,
    active,
    pulse,
    scheme,
    precision="auto",
    execution="eager",
    split=1,
    hydro_precision="float32",
    perturbation=True,
):
    cfg = deck(
        **{
            "dynamics/precision": hydro_precision,
            "dynamics/acoustic-filter": active,
            "dynamics/riemann-solver/type": solver,
            "dynamics/reconstruct/vertical/type": recon,
            "dynamics/reconstruct/horizontal/type": recon,
            "integration/execution": execution,
            "integration/execution-strict": execution == "cuda-graph",
            "geometry/cells/nx2": 8 * split,
            "geometry/cells/nx3": 8 * split,
            "distribute/nb2": split,
            "distribute/nb3": split,
            "distribute/blocks_per_process": 6 * split**2,
            "integration/cfl": 1.2,
            "integration/implicit-scheme": scheme,
        }
    )
    if scheme:
        cfg["integration"]["implicit-precision"] = precision
    if not perturbation:
        cfg["dynamics"].pop("perturbation")
        cfg["dynamics"].pop("reference-column")
    mesh = build_or_red(cfg, device)
    if not perturbation:
        state = analytic_state(mesh)
        if pulse:
            interior(mesh.blocks[1], state[1]["hydro_w"][kIPR])[0, 2, 4] += 100.0
        state, _ = mesh.initialize(state)
        return mesh, state

    # rest_state visits the blocks in panel order.
    panels = iter(range(len(mesh.blocks)))

    def excite(block, w):
        if next(panels) == 1:
            interior(block, w[kIPR])[0, 2, 4] += 100.0

    return mesh, rest_state(mesh, excite if pulse else None)


def evolve(*args, **kwargs):
    mesh, state = start(*args, **kwargs)
    # The same small physical dt isolates the effect of the configured filter.
    for cycle in range(1, 4):
        mesh.set_cycle(cycle)
        step(mesh, state, 1.0)
    u = torch.stack([interior(b, v["hydro_u"]) for b, v in zip(mesh.blocks, state)])
    assert u.dtype == getattr(torch, kwargs.get("hydro_precision", "float32"))
    assert torch.isfinite(u).all()
    return u


def graph():
    # Vary dt to distinguish a correct replay from a frozen capture. Compare
    # every owned cell after every step, including a reversed panel seam.
    timesteps = (1.0, 0.5, 1.25, 0.75)

    def run(active, execution, solver, scheme, split, precision, perturbation):
        mesh, state = start(
            "cuda",
            solver,
            "wenoz",
            active,
            True,
            scheme,
            execution=execution,
            split=split,
            hydro_precision=precision,
            perturbation=perturbation,
        )
        assert state[0]["hydro_u"].dtype == getattr(torch, precision)
        frames = []
        for cycle, dt in enumerate(timesteps, 1):
            mesh.set_cycle(cycle)
            step(mesh, state, dt)
            frames.append(
                torch.stack(
                    [
                        interior(b, v[key])
                        for b, v in zip(mesh.blocks, state)
                        for key in ("hydro_u", "hydro_w")
                    ]
                )
            )
        report = dict(mesh.execution_report())
        n = len(mesh.blocks) * 3
        if execution == "cuda-graph":
            assert report["eager"] == 0, report
            assert report["captures"] == n, report
            assert report["replays"] == n * len(timesteps), report
        return torch.stack(frames), report

    for args in (
        ("hllc", 0, 1, "float32", True),
        ("lmars", 1, 1, "float32", True),
        ("hllc", 9, 1, "float32", True),
        ("hllc", 0, 2, "float32", True),
        ("hllc", 0, 1, "float64", False),
        ("lmars", 9, 1, "float64", True),
    ):
        reference, _ = run(True, "eager", *args)
        replay, report = run(True, "cuda-graph", *args)
        plain, off = run(False, "cuda-graph", *args)
        assert torch.isfinite(replay).all()
        torch.testing.assert_close(replay, reference, rtol=0, atol=0)
        assert not torch.equal(replay, plain)
        # Each stage exchanges one packet and three smoothing iterates.
        assert report["cuts"] - off["cuts"] == 4 * report["captures"], (report, off)
        print(f"PASS filtered graph {args} {report}", flush=True)


def coupled_sphere(device, precision):
    moist = yaml.safe_load(
        Path(__file__).with_name("test_reference_column.yaml").read_text()
    )
    cfg = deck(
        **{
            "species": moist["species"],
            "reactions": moist["reactions"],
            "dynamics/precision": precision,
            "dynamics/acoustic-filter": True,
            "dynamics/riemann-solver/type": "lmars",
            "dynamics/equation-of-state/limiter": True,
            "dynamics/reference-column/mass-fractions": {"H2O": [0.001, 0.001]},
            "integration/execution": "eager",
            "integration/cfl": 1.2,
            "integration/implicit-scheme": 9,
            "forcing/diffusion": {"nu_iso": 2.0, "kappa_iso": 1.0},
            "sedimentation": {
                "radius": {},
                "density": {},
                "const-vsed": {"H2O(l)": -2.0},
            },
            "scalar": {"names": ["uniform", "dye"]},
        }
    )
    mesh = build(cfg, device)
    state = analytic_state(mesh)
    for panel, v in enumerate(state):
        w = v["hydro_w"]
        w[kICY] = 0.001
        w[kICY + 1] = 0.0002
        v["scalar_r"] = torch.full_like(w[:2], 0.25)
        v["scalar_r"][1] = 0.01 * (panel + 1)
    interior(mesh.blocks[1], state[1]["hydro_w"][kIPR])[0, 2, 4] += 100.0
    state, _ = mesh.initialize(state)
    assert state[0]["hydro_u"].dtype == getattr(torch, precision)
    tol = 2e-6 if precision == "float32" else 2e-12

    def totals():
        integrals = []
        for block, v in zip(mesh.blocks, state):
            u = interior(block, block.total_u(v)).double()
            s = interior(block, v["scalar_s"]).double()
            vol = interior(block, block.module("coord").cell_volume()).double()
            assert (s >= 0).all() and torch.isfinite(u).all()
            assert (s[0] / u[kIDN] / 0.25 - 1).abs().max() < tol
            rows = torch.stack([u[kIDN], u[kICY:].sum(0), *s])
            integrals.append((rows * vol).flatten(1).sum(1))
        return torch.stack(integrals).sum(0)

    initial = totals()
    for cycle in range(1, 4):
        mesh.set_cycle(cycle)
        step(mesh, state, 1.0)
        torch.testing.assert_close(totals(), initial, rtol=tol, atol=0)
    print(f"PASS {device} {precision} coupled moist six-panel budgets", flush=True)


def check(device, case):
    if case == "coupled":
        for precision in ("float32", "float64"):
            coupled_sphere(device, precision)
        return
    if case == "vic_precision":
        # Filter-independent regression for the automatic wide solve and
        # conversion of the FP32 primitive input to the solve dtype.
        for scheme in (1, 9):
            args = (device, "hllc", "wenoz", False, True, scheme)
            auto = evolve(*args)
            wide = evolve(*args, precision="float64")
            assert torch.count_nonzero(wide) > 0
            assert torch.equal(auto, wide), (device, scheme)
            print(
                f"PASS {device} VIC={scheme} auto matches FP64 with filter off",
                flush=True,
            )
        return
    cases = list(itertools.product(("hllc", "lmars"), ("weno5", "wenoz"), (0,)))
    cases.extend([("hllc", "wenoz", 9), ("lmars", "weno5", 1)])
    for (solver, recon, scheme), precision in itertools.product(
        cases, ("float32", "float64")
    ):
        args = (device, solver, recon)
        if case == "rest":
            rest = evolve(*args, True, False, scheme, hydro_precision=precision)
            assert torch.count_nonzero(rest) == 0
        else:
            plain = evolve(*args, False, True, scheme, hydro_precision=precision)
            filtered = evolve(*args, True, True, scheme, hydro_precision=precision)
            assert (filtered[5] - plain[5]).abs().max() > 0
        print(
            f"PASS {device} {precision} {solver} {recon} VIC={scheme} {case}",
            flush=True,
        )


if __name__ == "__main__":
    names = ("rest", "pulse", "coupled", "vic_precision")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=(*names, "graph"))
    selected = parser.parse_args().case
    if selected == "graph":
        if not build_has_cuda():
            skip("filter capture requires a CUDA build and device")
        graph()
        raise SystemExit(0)
    for device in ["cpu"] + (["cuda"] if build_has_cuda() else []):
        for case in [selected] if selected else names:
            check(device, case)
