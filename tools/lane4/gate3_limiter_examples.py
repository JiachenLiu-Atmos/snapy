#!/usr/bin/env python3
"""Two one-cell examples for the gate 3 derivation, run through snapy's own tracer transport (Scalar.forward: reconstruction,
upwind flux, bound limiter, donor limiter, divergence). Only the dry mass fluxes are set by hand, in the register the tracer
reads (mass.dry.limited). b = V = dt = 1, uniform Cartesian cells, cp3 or cp5 tracer reconstruction. CPU or CUDA. Not a gate.
  full  : a cell at the bound (s = b rho = 1), dry outflow 0.3, face ratio 0 (cp5 undershoot, clamped at zero)
  donor : s = 0.5, rho = 1, dry inflow 0.5 at face ratio 2b, dry outflow 0.6 at face ratio b (cp3): breaks C + C_s <= 1
  python gate3_limiter_examples.py --snapy TREE --arm keyoff64|keyon64|keyon32 --device cpu|cuda [--out FILE]"""
import argparse, json, os, tempfile
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument("--snapy", required=True); ap.add_argument("--device", default="cpu"); ap.add_argument("--arm", default="keyoff64", choices=["keyoff64", "keyon64", "keyon32"]); ap.add_argument("--out")
a = ap.parse_args(); os.environ["DEVICE"] = a.device; os.environ["DEVICE_ID"] = "0"
import torch, yaml, snapy
from snapy import MeshBlock, MeshBlockOptions, kIDN, kIPR
key = a.arm != "keyoff64"; ng, I1, I2 = 3, 3 + 4, 3 + 4  # the examined cell


def example(name, scheme, cells, faces):
    c = yaml.safe_load(Path(a.snapy, "tests", "test_reference_column.yaml").read_text()); d = c["dynamics"]
    c["species"] = [s for s in c["species"] if s["name"] == "dry"]; c.pop("reactions", None); c["outputs"] = []
    d.update({"perturbation": key, "precision": "float32" if a.arm == "keyon32" else "float64", "riemann-solver": {"type": "hllc"}}); d["reference-column"].pop("mass-fractions", None)
    if not key: d.pop("reference-column")
    c["geometry"]["cells"].update(nx1=8, nx2=8, nx3=1); c["geometry"]["bounds"].update(x1min=0., x1max=8., x2min=0., x2max=8., x3min=0., x3max=1.)
    c["scalar"] = {"nvar": 1, "names": ["q"], "upper-bound": 1.0, "reconstruct": {"type": scheme, "shock": False}}
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f: yaml.safe_dump(c, f)
    q = MeshBlock(MeshBlockOptions.from_yaml(f.name)); os.unlink(f.name); q.to(torch.device(a.device))
    w = q.module("hydro").buffer("D").double().clone().zero_(); w[kIDN] = 1.; w[kIPR] = 1.e5
    v, _ = q.initialize({"hydro_w": w, "scalar_r": torch.zeros_like(w[:1])})
    ref = q.total_u(torch.zeros_like(v["hydro_u"])).double()[kIDN] if key else torch.zeros_like(w[kIDN])
    rho, s = torch.ones_like(w[kIDN]), torch.zeros_like(w[kIDN])
    for (o1, o2), (r_, s_) in cells.items(): rho[0, I2 + o2, I1 + o1], s[0, I2 + o2, I1 + o1] = r_, s_
    v["hydro_u"][kIDN].copy_(rho - ref); v["scalar_s"][0].copy_(s)
    m = [q.buffer("hydro.K_mass_dry_limited_%d" % k)[kIDN] for k in (1, 2)]; [t.zero_() for t in m]
    for (k, o), f_ in faces.items(): m[k - 1][0, I2 + (o if k == 2 else 0), I1 + (o if k == 1 else 0)] = f_
    faces = {(k, o): float(m[k - 1][0, I2 + (o if k == 2 else 0), I1 + (o if k == 1 else 0)]) for k, o in faces}  # as stored in the hydro dtype
    zin = {k: v[k] for k in ("hydro_u", "scalar_s")}; S = q.module("scalar"); at = lambda n: float(q.buffer("scalar.F%d" % n[0]).double()[0, 0, I2 + (n[1] if n[0] == 2 else 0), I1 + (n[1] if n[0] == 1 else 0)])
    S.forward(0., v["scalar_s"], zin); pre = {n: at(n) for n in faces}  # dt = 0: nothing drains, both limiters idle
    ds = S.forward(1., v["scalar_s"], zin); post = {n: at(n) for n in faces}
    r0 = float((v["hydro_u"][kIDN].double() + ref)[0, I2, I1]); s0 = float(v["scalar_s"].double()[0, 0, I2, I1]); s1 = s0 + float(ds.double()[0, 0, I2, I1])
    div = sum(x if o == 0 else -x for (k, o), x in faces.items()); r1 = r0 + div; C = sum(map(abs, faces.values())) / r0
    return {"example": name, "arm": a.arm, "flux_dry": {f"x{k} {'lower' if o == 0 else 'upper'}": x for (k, o), x in faces.items()}, "tracer_flux_before": list(pre.values()), "tracer_flux_after": list(post.values()),
            "C": C, "C_s_before": sum(map(abs, pre.values())) / r0, "X": sum(max(abs(pre[n]), abs(x)) for n, x in faces.items()) / r0, "C_s_after": sum(map(abs, post.values())) / r0,
            "C_plus_C_s_after": C + sum(map(abs, post.values())) / r0, "rho_start": r0, "s_start": s0, "s_end": s1, "rho_end": r1, "s_over_b_rho_end_minus_1": s1 / r1 - 1.}


out = [example("full", "cp5", {(-1, 0): (4., 4.), (0, 0): (1., 1.), (1, 0): (4., 0.)}, {(1, 1): 0.3}),
       example("donor", "cp3", {(-2, 0): (4., 0.), (-1, 0): (1., 1.), (0, 0): (1., .5), (0, -1): (2.5, 0.), (0, 1): (1., 1.)}, {(1, 0): 0.5, (2, 1): 0.6})]
print(json.dumps(out, indent=1))
if a.out: Path(a.out).write_text(json.dumps(out, indent=1))
