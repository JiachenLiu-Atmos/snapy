#!/usr/bin/env python3
"""Recompute the CANOE-145 numbers from raw/*.jsonl alone (standard library only).
Writes totals.csv (every saved time, full precision) and prints the results table and the checks."""
import csv, json
from pathlib import Path
H = Path(__file__).resolve().parent
RUNS = ["c24-fp32tr", "c24-fp32tr-family", "c24-fp32tr-nolimiter", "c24-default", "c24-keyoff64", "c48-fp32tr", "c48-default"]
NAMES = ["u1", "u1e-3", "u1e-6", "u1e-9", "u1e-12", "u1e-15", "u1e-20", "zero", "pulse"]
data = {}
with open(H / "totals.csv", "w", newline="") as f:
    out = csv.writer(f, lineterminator="\n"); out.writerow(["run", "step", "time_s", "floor_hits"] + ["total_" + n for n in NAMES])
    for r in RUNS:
        L = [json.loads(l) for l in open(H / "raw" / (r + ".jsonl"))]; data[r] = L
        rows = [(0, 0.0, L[0]["hits0"], L[0]["tot0"])] + [(q["step"], q["t"], q["hits"], q["tot"]) for q in L[1:]]
        for step, t, hits, tot in rows:
            out.writerow([r, step, repr(t), int(hits["scalar.positivity_hits"])] + [repr(v) for v in tot] + [""] * (9 - len(tot)))
print("| run | steps | hours | gain of the 7 uniform tracers, smallest to largest size | floor hits | net of all limited fluxes, largest | rounding / gain - 1, largest | pulse gain |")
print("|---|---:|---:|---|---:|---:|---:|---:|")
for r in RUNS:
    L = data[r]; t0, q = L[0]["tot0"], L[-1]
    g = [(q["tot"][i] - t0[i]) / t0[i] for i in range(7)]; a = sorted(g, key=abs)
    net = lambda q: max(abs(q["pred_wall"][i] + q["pred_seam"][i]) / t0[i] for i in range(7))
    ratio = max(abs(q["pred_combine_rounding"][i] / (q["tot"][i] - t0[i]) - 1) for i in range(7))
    pulse = "%.4e" % ((q["tot"][8] - t0[8]) / t0[8]) if len(t0) > 8 else "no pulse"
    print("| %s | %d | %.3f | %.4e to %.4e | %d | %.1e | %.1e | %s |" % (r, q["step"], q["t"] / 3600, a[0], a[-1], q["hits"]["scalar.positivity_hits"], net(q), ratio, pulse))
    print("<!-- %s: net of limited fluxes over all saved times %.1e; zero tracer stays 0: %s; smallest stored value %.3g -->" % (r, max(net(x) for x in L[1:]), all(x["tot"][7] == 0 for x in L[1:]), min(min(x["smin"]) for x in L[1:])))
a, b = data["c24-fp32tr"], data["c24-fp32tr-family"]
print("totals of the 7 uniform tracers bitwise equal with and without the pulse:", a[0]["tot0"][:7] == b[0]["tot0"][:7] and all(x["tot"][:7] == y["tot"][:7] and x["t"] == y["t"] for x, y in zip(a[1:], b[1:])), "at", len(a) - 1, "saved times")
