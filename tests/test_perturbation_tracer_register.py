#!/usr/bin/env python3
"""Lane 4 (a): under dynamics.perturbation with precision: float32 the tracer
face-flux register keeps the tracer dtype (FP64 by R2-1), so the positivity-
limited tracer flux is not rounded to FP32 and the limiter's donor protection
holds: the tracer state stays >= 0 after every RK stage.

Before (a) the register took kFlux (FP32). The limiter stopped each donor
4096 FP64 ulps short of empty, then the limited flux was rounded to FP32,
which overdraws a nearly empty donor by up to ~2^-24 of its outflow.

The deck is the reference-column fixture (dry + H2O + H2O(l), 32x4) with the
R2-1 warm bubble, HLLC, the EOS limiter on, and a compact tracer pulse
r = b * bubble. The bubble centre lies between cell centres, so the largest
cell value is 0.75 b: the upper bound b is set but not reached at the start.
Gate 3 of the lane-4 gates on this geometry: no negative tracer cell after
any stage of STEPS steps.

  python test_perturbation_tracer_register.py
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

STEPS = 10
BOUND = 2.0e-3


def make_case():
    os.environ["DEVICE"] = "cpu"
    os.environ["DEVICE_ID"] = "0"
    cfg = yaml.safe_load(Path(HERE, "test_reference_column.yaml").read_text())
    cfg["dynamics"].update({"precision": "float32",
                            "riemann-solver": {"type": "hllc"}})
    cfg["scalar"] = {"nvar": 1, "names": ["pulse"], "upper-bound": BOUND}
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
    pulse = torch.zeros_like(w[:1]) + BOUND * bubble
    state, _ = block.initialize({"hydro_w": w, "scalar_r": pulse})
    return block, state, cfg


def main():
    block, state, cfg = make_case()
    ng = cfg["geometry"]["cells"]["nghost"]
    nst = len(block.intg.stages)
    neg, smin = 0, float("inf")
    for _ in range(STEPS):
        dt = block.max_time_step(state)
        for st in range(nst):
            block.forward(state, dt, st)
            s = state["scalar_s"][..., ng:-ng, ng:-ng]
            assert bool(torch.isfinite(s).all())
            neg += int((s < 0).sum())
            smin = min(smin, float(s.min()))
        assert block.check_redo(state) == 0
    reg = dict(block.named_buffers())["scalar.F1"].dtype
    print(f"key-on FP32: hydro_u {state['hydro_u'].dtype}, scalar_s "
          f"{state['scalar_s'].dtype}, tracer register {reg}, {STEPS} steps: "
          f"negative cell-stages {neg}, min s {smin:.3e}", flush=True)
    assert state["hydro_u"].dtype == torch.float32, state["hydro_u"].dtype
    assert state["scalar_s"].dtype == torch.float64, state["scalar_s"].dtype
    assert neg == 0, (
        f"{neg} negative tracer cell-stages (min s {smin:.3e}): the limited "
        f"tracer flux was rounded in a {reg} register below the FP64 tracer")


if __name__ == "__main__":
    main()
