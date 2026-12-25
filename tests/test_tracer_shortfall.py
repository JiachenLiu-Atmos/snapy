"""A passive tracer that varies with height must not end negative in an accepted step
(the checks read the mixing ratios scalar_r, per dry mass; the densities scalar_s give
different numbers for the same step).

The implicit column transfer moves tracers with the clamped dry-gas transfer and
caps each donor at what it holds plus what it receives (donor_cap). Two things
that cap must do, and a uniform tracer cannot see:
  upper_half   a cell the explicit update left short fills its shortfall from the
               inflow delivered from above before it passes anything on;
  alternating  a cell asked to send both down and up shares its content between
               the two requests, so the downward send cannot take everything and
               leave the cell above unrepaid;
  pairs        a cell asked to send both ways repays a short neighbour first and
               shares only the rest (tracer high on levels 2, 3, 6 and 7, a -200 Pa
               pulse and a 7000 s step).
And one thing the cap cannot do (#489): when the inflow into a short cell is far
smaller than its shortfall the tracer ends clearly negative, and check_redo must
then reject the step so that it is redone at a smaller dt:
  low_inflow   tracer high on levels 0, 5, 6 and 7, a +300 Pa pulse and a 3500 s
               step (jihenghu, review of #488): level 6 ends near -1.25 and the
               step is rejected (cause "tracer"); the retry at half the step is
               accepted with no ratio below -1e-2 times the largest ratio at the
               step's start (FP32 and FP64).
  zero_tracer  the pairs flow with a tracer that is zero everywhere: a tracer
               whose largest starting ratio is not above zero is not checked, the
               step is accepted and the tracer stays exactly zero.
  negative_start
               a column at rest with the tracer at 1 everywhere except one cell at
               -0.02 (gitlinffff, review 6501752256), one 100 s step in FP64: the
               check allows for the negative a tracer already carries at the start,
               so the step is accepted (before that it was rejected at every step
               size) and the lowest ratio stays within -0.02 - 1e-2.
  negative_start_rejected
               the low_inflow flow with the same -0.02 cell present (FP64): the
               allowance covers only the negative already there, so the step that
               drives level 6 to about -1.25 is still rejected, and the retry at
               half the step is accepted within the limit.
  nan_tracer   the pairs flow with a NaN in one cell of the first block and a
               -0.02 cell in the second: the NaN entry rejects the step at the
               first attempt (CPU and CUDA); the test stops there.
  positive_start_drop
               a decision test: the upper_half flow with a tracer between 0.5
               and 1 is run, then one cell is set to 0.4 and check_redo must
               accept (the limit for a tracer with no negative start is
               -1e-2 x its maximum), then the cell is set to -0.011 and
               check_redo must reject.
  relay        a short cell behind a relaying neighbour (XinyueWang05, review
               6501678664): pulses of +330, +264 and -403 Pa on levels 7, 0 and 1,
               an 8825 s step, tracer 1.001 on levels 2, 4, 5, 6 and 7; the column
               holds enough within the requested transfers, so the step must be
               accepted with no negative ratio (before the relay rule level 6
               ended at -0.948 and the step was rejected by the tracer check).
Setup (jihenghu, PR #488 review): the reference column of test_pert_sphere.py at
rest, FP32 key, acoustic filter off, implicit-scheme 9, implicit-precision auto,
cfl 1.2, +200 Pa on one cell (second block, interior k 0, j 2, level 4), one step
of 5215 s. Each case also carries a uniform tracer, which must stay uniform.

  python test_tracer_shortfall.py [--device cuda]
"""
import argparse
import copy
import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_pert_sphere as T  # noqa: E402
from snapy import kIDN, kIPR  # noqa: E402

TOL = 1.0e-4  # the FP32 key rounds the hydro state; a uniform ratio holds to ~1e-5 there
REJECT_FRACTION = 1.0e-2  # check_redo's tracer limit (kTracerNegativeFraction, meshblock_redo.cpp)
CASES = {  # pulse (Pa), step (s), levels carrying 1.001 (the others 0.001)
    "upper_half": (200.0, 5215.0, lambda lev, nx1: lev >= nx1 // 2),
    "alternating": (200.0, 5215.0, lambda lev, nx1: lev % 2 == 0),
    "pairs": (-200.0, 7000.0, lambda lev, nx1: (lev % 4 == 2) | (lev % 4 == 3)),
    "low_inflow": (300.0, 3500.0, lambda lev, nx1: (lev == 0) | (lev >= 5)),
    "zero_tracer": (-200.0, 7000.0, None),
    "relay": (((7, 330.0), (0, 264.0), (1, -403.0)), 8825.0, lambda lev, nx1: (lev == 2) | (lev >= 4)),
    "negative_start": (0.0, 100.0, "ones"),
    "negative_start_rejected": (300.0, 3500.0, "low_inflow_neg"),
    "nan_tracer": (-200.0, 7000.0, "pairs_nan"),
    "positive_start_drop": (200.0, 5215.0, "upper_half_pos"),
}


def run_case(case, device, prec="float32"):
    pulse, dt, high = CASES[case]
    cfg0 = T.deck(**{"dynamics/precision": prec, "integration/implicit-scheme": 9,
                     "integration/implicit-precision": "auto", "integration/cfl": 1.2})
    cfg = copy.deepcopy(cfg0)
    cfg["scalar"] = {"nvar": 2, "names": ["tracer", "uniform"],
                     "reconstruct": {"type": "weno5", "shock": False}}
    mesh = T.build(cfg, device)
    T.DECKS[id(mesh)] = (cfg0, device)  # the reference column comes from the scalar-free deck
    ng, nx1 = T.NG, cfg["geometry"]["cells"]["nx1"]
    state = []
    for bi, (block, (cells, _)) in enumerate(zip(mesh.blocks, T.column_of(cfg0, device))):
        cells = cells.double()
        w = T.buf(block, "hydro.D").double().clone().zero_()
        w[kIDN] = cells[0].view(1, 1, -1)
        w[kIPR] = cells[1].view(1, 1, -1)
        if bi == 1:
            for level, amount in ((4, pulse),) if isinstance(pulse, float) else pulse:
                w[kIPR, ng + 0, ng + 2, ng + level] += amount
        lev = torch.arange(w.size(-1), device=w.device) - ng
        if high is None:
            r = torch.zeros_like(lev, dtype=torch.float64)
        elif high == "ones":
            r = torch.ones_like(lev, dtype=torch.float64)
        elif high == "low_inflow_neg":
            r = torch.where(CASES["low_inflow"][2](lev, nx1), 1.001, 0.001)
        elif high == "pairs_nan":
            r = torch.where(CASES["pairs"][2](lev, nx1), 1.001, 0.001)
        elif high == "upper_half_pos":
            r = torch.where(CASES["upper_half"][2](lev, nx1), 1.0, 0.5)
        else:
            r = torch.where(high(lev, nx1), 1.001, 0.001)
        r = torch.stack([r.double(), torch.full_like(r, 0.5, dtype=torch.float64)])
        r = r.view(2, 1, 1, -1).expand(2, w.size(1), w.size(2), w.size(3)).clone()
        if high in ("ones", "low_inflow_neg", "pairs_nan") and bi == 1:
            r[0, ng + 0, ng + 2, ng + 3] = -0.02  # one negative cell already present
        if high == "pairs_nan" and bi == 0:
            r[0, ng + 1, ng + 1, ng + 2] = float("nan")  # a NaN in another block
        state.append({"hydro_w": w, "scalar_r": r})
    state, _ = mesh.initialize(state)
    mesh.set_cycle(1)
    I = (slice(ng, -ng), slice(ng, -ng), slice(ng, -ng))
    total0 = sum(float(s["scalar_s"][0][I].sum()) for s in state)
    start_max, start_min = {"negative_start": (1.0, -0.02), "negative_start_rejected": (1.001, -0.02),
                            "positive_start_drop": (1.0, 0.5)}.get(case, (1.001, 0.001))
    limit = min(start_min, 0.0) - REJECT_FRACTION * start_max  # the check's limit for this tracer
    failures = []
    # a rejected step is redone at half the dt, as the drivers do (at most four times)
    for attempt in range(5):
        s_min, u_dev = math.inf, 0.0
        for stage in range(len(mesh.blocks[0].module("intg").stages)):
            mesh.forward(state, dt, stage)
            for s in state:
                # the mixing ratios the code maintains (per dry mass), as in the review
                s_min = min(s_min, float(s["scalar_r"][0][I].min()))
                u_dev = max(u_dev, float((s["scalar_r"][1][I] / 0.5 - 1.0).abs().max()))
        end_min = min(float(s["scalar_r"][0][I].min()) for s in state)
        redo = int(mesh.check_redo(state))
        total = sum(float(s["scalar_s"][0][I].sum()) for s in state)
        change = abs(total / total0 - 1.0) if total0 != 0.0 else abs(total)  # the zero tracer has no total to divide by
        print(f"{case:12s} {prec} dt={dt:g}: redo={redo} min scalar_r={s_min:+.4e} (end of step {end_min:+.4e}) "
              f"uniform scalar_r departs by {u_dev:.3e} |total change|={change:.1e}", flush=True)
        if case == "nan_tracer":
            if redo == 0:
                failures.append(f"{case} {prec}: the step with a NaN tracer cell was accepted")
            return failures  # a NaN cannot be retried away: the test stops at the first decision
        if case == "positive_start_drop":
            if redo != 0:
                failures.append(f"{case} {prec}: the step was rejected (redo {redo})")
                return failures
            # the decision test: one interior cell set to 0.4 (accepted), then to -0.011 (rejected)
            s1 = state[1]
            cell = (0, ng + 0, ng + 2, ng + 3)
            ratio = s1["scalar_s"][cell] / s1["scalar_r"][cell]  # dry density, so s stays consistent with r
            for value, expect in ((0.4, 0), (-0.011, 1)):
                s1["scalar_r"][cell] = value
                s1["scalar_s"][cell] = value * ratio
                got = int(mesh.check_redo(state))
                print(f"{case:12s} {prec}: cell set to {value:+.3f} -> redo={got} (expected {expect})", flush=True)
                if (got != 0) != (expect != 0):
                    failures.append(f"{case} {prec}: a final cell at {value:+.3f} gave redo {got}, expected {expect}")
                if got != 0:
                    break  # the rejected attempt restored the state
            return failures
        if case in ("low_inflow", "negative_start_rejected") and attempt == 0:
            # the step that ends clearly negative must be rejected by the tracer check
            if end_min >= limit:
                failures.append(f"{case} {prec}: expected a ratio below {limit:.4e} at the end of the "
                                f"first step, got {end_min:+.4e}")
            if redo == 0:
                failures.append(f"{case} {prec}: the step ending at {end_min:+.4e} was accepted")
        elif redo != 0:
            failures.append(f"{case} {prec}: the step of {dt:g} s was rejected (redo {redo})")
        if redo == 0:
            break
        dt *= 0.5
    else:
        failures.append(f"{case} {prec}: no step accepted after four halvings")
        return failures
    # the accepted step
    if case in ("low_inflow", "negative_start_rejected"):
        if end_min < limit:
            failures.append(f"{case} {prec}: the accepted step of {dt:g} s ends at {end_min:+.4e}, below {limit:.4e}")
    elif case == "zero_tracer":
        z_max = max(float(s["scalar_r"][0][I].abs().max()) for s in state)
        if z_max != 0.0:
            failures.append(f"{case} {prec}: the zero tracer moved, max |scalar_r| {z_max:.3e}")
    elif case == "negative_start":
        if end_min < limit:
            failures.append(f"{case} {prec}: the step ends at {end_min:+.4e}, below {limit:.4e}")
    elif s_min < 0.0:
        failures.append(f"{case} {prec}: a tracer ratio ended negative, min {s_min:.4e}")
    if u_dev > TOL:
        failures.append(f"{case} {prec}: the uniform tracer departed by {u_dev:.3e}")
    return failures


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    parser.add_argument("--all-float64", action="store_true", help="run every case in float64 as well")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        print("Skipping test_tracer_shortfall: no CUDA device")
        return 0
    failures = []
    for case in ("upper_half", "alternating", "pairs", "zero_tracer", "relay", "nan_tracer", "positive_start_drop"):
        failures += run_case(case, args.device)
    for case in ("negative_start", "negative_start_rejected"):
        failures += run_case(case, args.device, "float64")
    if args.all_float64:
        for case in ("upper_half", "alternating", "pairs", "zero_tracer", "relay", "nan_tracer", "positive_start_drop"):
            failures += run_case(case, args.device, "float64")
    for prec in ("float32", "float64"):
        failures += run_case("low_inflow", args.device, prec)
    for f in failures:
        print("FAIL:", f)
    print("PASS" if not failures else f"{len(failures)} failure(s)")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
