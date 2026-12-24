#!/usr/bin/env python3
"""R2-1: with dynamics.perturbation and precision: float32 the tracer state and
its stage tendency are FP64 while hydro stays FP32, so a key-on tracer total
holds to FP64 rounding. Plain FP32 tracers are the opt-in
dynamics.tracer-precision: float32.

The deck is the reference-column fixture (dry + H2O + H2O(l)) with one tracer
and a warm bubble, integrated STEPS steps. The promise is on the TOTAL tracer
mass, the sum of scalar_s (the conserved rho_dry * r) over the owned cells; the
grid is uniform, so the cell volume is a constant factor of that sum. A
conservative update keeps the total to rounding: every face flux is one stored
value that both neighbours read, so the divergence telescopes. FP32 tracer
arithmetic rounds each cell's flux divergence and each cell's delta-form
combine, which does not telescope, and the total moves by ~1e-8 relative.

  default  dynamics.tracer-precision unset: hydro_u FP32, scalar_s FP64 and
           |dM|/M <= TOL
  opt-in   dynamics.tracer-precision: float32: scalar_s FP32, and the total
           does not hold (the defect the remedy removes): max |dM|/M over the
           steps > TOL. The rounding can cancel at any one step, so the last
           step alone does not show it

  python test_perturbation_tracer_precision.py
"""
import os
import sys
import tempfile
from pathlib import Path

import torch
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from snapy import MeshBlock, MeshBlockOptions, kICY, kIDN, kIPR  # noqa: E402

TOL = 1.0e-12
STEPS = 10


def make_case(tracer_precision=None):
    os.environ["DEVICE"] = "cpu"
    os.environ["DEVICE_ID"] = "0"
    cfg = yaml.safe_load(Path(HERE, "test_reference_column.yaml").read_text())
    cfg["dynamics"].update({"precision": "float32",
                            "riemann-solver": {"type": "hllc"}})
    if tracer_precision is not None:
        cfg["dynamics"]["tracer-precision"] = tracer_precision
    cfg["scalar"] = {"nvar": 1, "names": ["tracer"]}
    cfg["outputs"] = []
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
        yaml.safe_dump(cfg, f)
    try:
        block = MeshBlock(MeshBlockOptions.from_yaml(f.name))
    finally:
        os.unlink(f.name)
    block.to(torch.device("cpu"))
    z = block.module("coord").buffer("x1v").view(1, 1, -1)
    x = block.module("coord").buffer("x2v").view(1, -1, 1)
    w = block.module("hydro").buffer("D").double().clone().zero_()
    rd, cp, g = 287.0, 1004.5, 9.8
    exner = 1.0 - g * z / (cp * 300.0)
    temp = (300.0 + 12.0 * (z / 6.4e3).clamp(0, 1)) * exner
    r = (((x - 800.0) / 600.0) ** 2 + ((z - 1500.0) / 600.0) ** 2).sqrt()
    bubble = torch.where(r <= 1, torch.cos(0.5 * torch.pi * r) ** 2, 0.0)
    w[kIPR] = 1.0e5 * exner ** (cp / rd)
    w[kIDN] = w[kIPR] / (rd * (temp + bubble))
    w[kICY] = (1.0e-2 - 9.0e-3 * (z / 6.4e3).clamp(0, 1)) * (1.0 + 0.3 * bubble)
    height = (z / 6.4e3).clamp(0, 1)
    tracer = torch.zeros_like(w[:1]) + (1.0e-3 + 5.0e-4 * height) * (
        1.0 + 0.4 * torch.cos(2.0 * torch.pi * x / 1.6e3))
    state, _ = block.initialize({"hydro_w": w, "scalar_r": tracer})
    return block, state, cfg


def total(state, cfg):
    ng = cfg["geometry"]["cells"]["nghost"]
    s = state["scalar_s"]
    owned = [slice(None)] + [slice(ng, n - ng) if n > 2 * ng else slice(None)
                             for n in s.shape[1:]]
    return float(s[tuple(owned)].double().sum())


def run(label, tracer_precision=None):
    block, state, cfg = make_case(tracer_precision)
    before = total(state, cfg)
    worst = 0.0
    nst = len(block.intg.stages)
    for _ in range(STEPS):
        dt = block.max_time_step(state)
        for s in range(nst):
            block.forward(state, dt, s)
        assert block.check_redo(state) == 0
        defect = abs(total(state, cfg) - before) / abs(before)
        worst = max(worst, defect)
    print(f"{label}: hydro_u {state['hydro_u'].dtype}, "
          f"scalar_s {state['scalar_s'].dtype}, {STEPS} steps, "
          f"|dM|/M = {defect:.3e}, max {worst:.3e}", flush=True)
    return state, defect, worst


def main():
    state, defect, _ = run("default")
    assert defect <= TOL, f"default tracers: |dM|/M = {defect:.3e} > {TOL:.1e}"
    assert state["hydro_u"].dtype == torch.float32, state["hydro_u"].dtype
    assert state["scalar_s"].dtype == torch.float64, state["scalar_s"].dtype

    state, _, worst = run("opt-in ", tracer_precision="float32")
    assert state["scalar_s"].dtype == torch.float32, state["scalar_s"].dtype
    assert worst > TOL, (
        f"opt-in FP32 tracers held the total to {worst:.3e}; the FP32 "
        "divergence and delta-form combine no longer telescope")


if __name__ == "__main__":
    main()
