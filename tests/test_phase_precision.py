#!/usr/bin/env python3
"""dynamics.phase-precision: float32 (R2-3, #463): the phase step of
dynamics.perturbation solved in FP32 by kintera's departure form (option B of
docs/derivations/perturbation-form.md). One case per promise; no dtype
conversion and CUDA capture are in test_perturbation_moist_no_cast.py, exact
moist rest, fresh and resumed, in test_perturbation_moist.cpp.

  refusals  a deck the FP32 solve does not cover is refused at setup, by name
  accuracy  from the same state, a whole step differs from the one with the
            FP64 solve only in the species rows, by at most TOL. float32 also
            turns off the water-pair conservation (R2-5), whose rounding
            reaches the other rows within a step, so the FP64 run has it off
            too (MeshBlock.water_pair); its own checks are in
            test_perturbation_moist_no_cast.py and test_rk_stage_eager.cpp
  restart   a run resumed from its restart file is bitwise the uninterrupted one

  python test_phase_precision.py --case refusals|accuracy|restart
"""
import argparse
import glob
import os
import sys
import tempfile
from pathlib import Path

import torch
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from snapy import MeshBlock, MeshBlockOptions, kICY  # noqa: E402
from cuda_build import build_has_cuda  # noqa: E402
from test_perturbation_moist_no_cast import make_case  # noqa: E402

DEVICES = ["cpu"] + (["cuda"] if build_has_cuda() else [])
# kg/m^3: twice the design note's estimate of the FP32 round-off of one
# adjustment (5e-10, section 3.5)
TOL = 1.0e-9

VAPOR2 = [{"name": "NH3", "composition": {"N": 1, "H": 3}, "cv_R": 3.0, "u0_R": 0.0},
          {"name": "NH3(l)", "composition": {"N": 1, "H": 3}, "cv_R": 9.0, "u0_R": -5000.0}]


def refusals():
    def case(name, message, edit):
        cfg = yaml.safe_load(Path(HERE, "test_reference_column.yaml").read_text())
        cfg["dynamics"].update({"precision": "float32", "phase-precision": "float32"})
        cfg["outputs"] = []
        edit(cfg)
        os.environ["DEVICE"] = "cpu"
        with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
            yaml.safe_dump(cfg, f)
        try:
            block = MeshBlock(MeshBlockOptions.from_yaml(f.name))
            w = block.module("hydro").buffer("D").double().clone().zero_()
            w[0], w[4] = 1.0, 1.0e5
            block.initialize({"hydro_w": w})
        except (RuntimeError, ValueError) as err:
            text = str(err)
            assert "phase-precision" in text and message in text, (name, text[:600])
            print(f"{name}: refused, {message!r}", flush=True)
        else:
            raise AssertionError(f"{name}: not refused")
        finally:
            os.unlink(f.name)

    def two_pairs(c):
        c["species"] = [c["species"][0], c["species"][1], VAPOR2[0], c["species"][2], VAPOR2[1]]
        c["reactions"].append({"equation": "NH3 <=> NH3(l)", "type": "nucleation",
                               "rate-constant": {"formula": "nh3_ideal"}})

    def curve(c):
        c["reactions"][0]["rate-constant"]["formula"] = "h2o_ideal"

    def no_perturbation(c):
        c["dynamics"].update(perturbation=False, precision="float64")
        c["dynamics"].pop("reference-column")

    case("a value that is neither", "must be auto or float32",
         lambda c: c["dynamics"].update({"phase-precision": "float16"}))
    case("FP64 storage", "precision: float32", lambda c: c["dynamics"].update(precision="float64"))
    # FP32 storage without perturbation is refused before this key is read
    case("no perturbation", "dynamics.perturbation", no_perturbation)
    case("no phase change", "one vapor-cloud reaction", lambda c: c.pop("reactions"))
    case("two pairs", "one vapor-cloud reaction", two_pairs)
    case("two-branch curve", "no departure form for h2o_ideal", curve)


def step(block, state, dt=0.4):
    for s in range(len(block.intg.stages)):
        block.forward(state, dt, s)
    assert block.check_redo(state) == 0


def accuracy():
    for name in DEVICES:
        dev = torch.device(name)
        a, sa = make_case(dev, tracer=False)
        a.water_pair(False)  # as phase-precision: float32 has it
        b, sb = make_case(dev, tracer=False, phase="float32")
        worst = moved = 0.0
        for n in range(50):
            before = sa["hydro_u"][kICY:].clone()
            for k in ("hydro_u", "hydro_w"):
                sb[k].copy_(sa[k])
            step(a, sa), step(b, sb)
            ua, ub = sa["hydro_u"].double(), sb["hydro_u"].double()
            assert torch.equal(ua[:kICY], ub[:kICY]), (name, n)
            worst = max(worst, (ua - ub)[kICY:].abs().max().item())
            moved = max(moved, (sa["hydro_u"][kICY + 1] - before[1]).abs().max().item())
        print(f"{name}: 50 steps, largest species difference in one step "
              f"{worst:.2e} kg/m^3 (cloud changes by up to {moved:.2e})", flush=True)
        assert moved > 1.0e-6 and 0.0 < worst <= TOL, (moved, worst)


def restart():
    for name in DEVICES:
        dev = torch.device(name)
        old = os.getcwd()
        with tempfile.TemporaryDirectory() as tmp:
            os.chdir(tmp)
            try:
                a, sa = make_case(dev, tracer=False, phase="float32", outputs=[{"type": "restart", "dt": 1.0e9}])
                for _ in range(5):
                    step(a, sa)
                a.make_outputs(sa, 2.0, final_write=True)
                (path,) = glob.glob("*final.restart")
                b, _ = make_case(dev, tracer=False, phase="float32")
                out = b.initialize_from_restart(path)
                sb = out[0] if isinstance(out, tuple) else out
                assert torch.equal(sa["hydro_u"], sb["hydro_u"]), name
                for _ in range(5):
                    step(a, sa), step(b, sb)
                assert torch.equal(sa["hydro_u"], sb["hydro_u"]), name
            finally:
                os.chdir(old)
        print(f"{name}: five steps after the restart are bitwise", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--case", required=True, choices=["refusals", "accuracy", "restart"])
    globals()[p.parse_args().case]()
