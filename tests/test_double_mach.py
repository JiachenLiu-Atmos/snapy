"""Check the moving shock, the strip interface and the production RK2 and RK3 controls."""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import yaml


def check(binary, deck, device):
    ny = 32
    nx = 4 * ny
    with tempfile.TemporaryDirectory() as tmp:

        def evolve(mode, strip=ny, *, eager=False, redo=True, split=False, wenoz=False):
            run_deck = deck
            if eager or not redo or split or wenoz:
                config = yaml.safe_load(deck.read_text())
                config["integration"]["redo"] = redo
                config["dynamics"]["perturbation-flux"] = split
                if eager:
                    config["integration"]["execution"] = "eager"
                if wenoz:
                    config["integration"]["type"] = "rk3"
                    for interp in config["dynamics"]["reconstruct"].values():
                        interp.update(type="wenoz", shock=True)
                    config["dynamics"]["equation-of-state"].update(
                        limiter=True,
                        **{"density-floor": 1e-6, "pressure-floor": 1e-3, "temperature-floor": 1e-8},
                    )
                run_deck = Path(tmp) / "case.yaml"
                run_deck.write_text(yaml.safe_dump(config))
            field = Path(tmp) / (mode + ".f64")
            cmd = [
                str(binary), str(run_deck), device, mode,
                str(ny), "0", "0", str(strip), str(field),
            ]
            result = subprocess.run(cmd, check=True, text=True, stdout=subprocess.PIPE)
            (report,) = (
                json.loads(row) for row in result.stdout.splitlines() if row.startswith("{")
            )
            assert report["steps"] == 205 and report["time"] == 0.2
            assert report["p_min"] > 0 and report["rho_min"] > 0
            if mode.startswith("mesh-"):
                graph = device == "cuda" and not eager
                assert report["redo"] == redo, report
                assert report["perturbation_flux"] == (split and mode == "mesh-fp32"), report
                assert report["graph_captures"] == (2 if graph else 0), report
                assert report["graph_replays"] == (2 * report["steps"] if graph else 0), report
            return np.fromfile(field, dtype=np.float64).reshape(ny, nx)

        def check_shock(density):
            # The incident shock near the top advances at 20/sqrt(3) along x.
            assert np.isfinite(density).all() and density.min() > 0
            for j in (ny - 5, ny - 3):
                y = (j + 0.5) / ny
                front = (np.flatnonzero(density[j] > (1.4 + 8) / 2)[-1] + 1) / ny
                assert abs(front - (1 / 6 + (y + 4) / np.sqrt(3))) < 2 / ny
            assert density[: ny // 4].max() > 14
            np.testing.assert_allclose(density[:, -4:], 1.4, rtol=1e-8)

        base = evolve("fp64")
        check_shock(base)
        check_shock(evolve("mesh-fp32", eager=True, redo=False, wenoz=True))
        production64 = evolve("mesh-fp64")
        np.testing.assert_allclose(production64, base, rtol=1e-10)
        mixed = evolve("mixed")
        np.testing.assert_allclose(evolve("mixed", 8), mixed, rtol=1e-10)
        total = evolve("mesh-fp32")
        split = evolve("mesh-fp32", split=True)
        for density in (mixed, evolve("fp32"), total, split):
            np.testing.assert_allclose(density, base, rtol=2e-4)
        # The full RK trajectory exposes rounding in the conserved carry that
        # the pointwise shock tolerance alone would miss.
        for pressure, density in (("total", total), ("split", split)):
            error = np.abs(density - production64).sum() / production64.sum()
            print(f"{pressure} pressure relative L1 density error {error:.3e}")
            assert error < 1.5e-7
        np.testing.assert_array_equal(evolve("mesh-fp32", redo=False), total)
        np.testing.assert_array_equal(evolve("mesh-fp32", redo=False, split=True), split)
        if device == "cuda":
            np.testing.assert_array_equal(evolve("mesh-fp64", eager=True), production64)
            np.testing.assert_array_equal(evolve("mesh-fp32", eager=True, redo=False), total)
            np.testing.assert_array_equal(evolve("mesh-fp32", eager=True, split=True), split)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("deck", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if args.device == "cuda":
        from cuda_build import build_has_cuda, skip

        if not build_has_cuda():
            skip("Double Mach CUDA graph test needs a CUDA device")
    check(args.binary.resolve(), args.deck.resolve(), args.device)
    print("Double Mach reflection checks passed")
