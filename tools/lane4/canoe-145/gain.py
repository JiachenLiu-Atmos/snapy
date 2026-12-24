#!/usr/bin/env python3
"""JW06 cubed sphere with passive tracers, with a conservation audit.

Deck: examples/jw06.yaml (gnomonic cubed sphere, C48 by default, 26 levels)
plus a `scalar:` block, optionally under the perturbation key.

Two things are measured, in FP64, per accepted step:

* the tracer inventories sum(V*s) and their change since t=0, per tracer,
  per block and per x1 layer;
* a flux audit: the mass change predicted by the tracer flux register's own
  boundary faces (x1 walls and x2/x3 panel seams, weighted with the
  integrator's stage weights), against the change actually taken by the
  state. A mismatch is a non-flux term; agreement with a nonzero predicted
  change is a leak in the fluxes themselves, split into wall and seam.

Tracers: `u:<r>` uniform mixing ratio, `z` exactly zero (a creation
canary), `p:<r>` a hard-edged compact pulse, `g:<r>` a smooth one.

  python run_jw06_tracers.py --arm key-on-fp32 --resolution 48 --hours 6
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import torch
import yaml

SRC = Path(os.environ["SNAPY_SRC"])
sys.path.insert(0, str(SRC / "examples"))
import jw06  # noqa: E402

DEFAULT_TRACERS = ("u:1,u:1e-3,u:1e-6,u:1e-9,u:1e-12,u:1e-15,u:1e-20,"
                   "z,p:1e-12,g:1e-6")
PULSE = dict(lon=0.3, lat=0.2, height=5000.0, dlon=0.25, dlat=0.15, dz=2000.0)


S0 = {}


def parse_tracers(spec):
    out = []
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        if item == "z":
            out.append(("z", 0.0))
        else:
            kind, _, val = item.partition(":")
            out.append((kind, float(val)))
    return out


def reference_column(x1min, x1max):
    """the cos(lat)-weighted mean balanced JW06 column, as the lane-5 test"""
    heights = torch.linspace(x1min - jw06.A, x1max - jw06.A, 33, dtype=torch.float64)
    lat = torch.linspace(-math.pi / 2 + 1e-3, math.pi / 2 - 1e-3, 181, dtype=torch.float64)
    p, rho, _ = jw06.initial_fields(torch.zeros_like(lat)[:, None], lat[:, None],
                                    heights[None, :], False)
    temp = p / (jw06.RD * rho)
    wt = lat.cos()[:, None]
    return {"pressure": float((p[:, 0] * wt[:, 0]).sum() / wt.sum()),
            "height": (heights + jw06.A).tolist(),
            "temperature": ((temp * wt).sum(0) / wt.sum()).tolist()}


def make(arm, resolution, levels, subdivide, balanced, tracers, upper_bound=None,
         eos_limiter=False, no_cov=False):
    import snapy

    key_on = arm.startswith("key-on")
    fp32 = "-fp32" in arm
    cfg = yaml.safe_load((SRC / "examples" / "jw06.yaml").read_text())
    n, m = resolution, subdivide
    bottom = jw06.bottom_height()
    cfg["geometry"]["bounds"].update(x1min=jw06.A + bottom)
    cfg["geometry"]["cells"].update(nx1=levels, nx2=n // m, nx3=n // m)
    cfg["distribute"].update(nb2=m, nb3=m, blocks_per_process=6 * m * m)
    d = cfg["dynamics"]
    d.pop("perturbation-flux", None)
    d.update(anomaly=False, perturbation=key_on,
             precision="float32" if fp32 else "float64")
    if arm.endswith("tr32"):
        d["tracer-precision"] = "float32"
    if no_cov:
        d["flux-covariance"] = False
    if key_on:
        b = cfg["geometry"]["bounds"]
        d["reference-column"] = reference_column(b["x1min"], b["x1max"])
    cfg["integration"].update(execution="eager", nlim=-1, tlim=-1, ncycle_out=0)
    cfg["scalar"] = {
        "nvar": len(tracers),
        "names": [f"t{i}_{k}" for i, (k, _) in enumerate(tracers)],
        "reconstruct": {"type": "weno5", "shock": True},
        "riemann-solver": {"type": "upwind"},
    }
    if upper_bound is not None:
        cfg["scalar"]["upper-bound"] = upper_bound
        cfg["dynamics"]["equation-of-state"]["limiter"] = True
    if eos_limiter:
        cfg["dynamics"]["equation-of-state"]["limiter"] = True

    deck = Path(os.getcwd()) / f"deck_{arm}.yaml"
    deck.write_text(yaml.safe_dump(cfg))
    opts = snapy.MeshOptions.from_yaml(str(deck))
    opts.blocks_per_process(6 * m * m)
    opts.set_local_horizontal_cells(n // m, n // m)
    mesh = snapy.Mesh(opts)

    states = []
    for rank, block in enumerate(mesh.blocks):
        coord = block.module("coord")
        beta, alpha = torch.meshgrid(
            coord.buffer("x3v").double(), coord.buffer("x2v").double(), indexing="ij")
        face = block.get_layout().loc_of(rank)[2]
        lon, lat = snapy.coord.cs_ab_to_lonlat(snapy.coord.get_cs_face_name(face), alpha, beta)
        height = (coord.buffer("x1v").double() - jw06.A).clamp(bottom, 30000)
        p, rho, wind = jw06.initial_fields(lon[..., None], lat[..., None], height,
                                           not balanced)
        east = torch.zeros((3, *alpha.shape), dtype=alpha.dtype)
        east[2].fill_(1)
        snapy.coord.cs_sph_to_contra_(east, alpha, beta, face)
        w = torch.zeros_like(dict(block.named_buffers())["hydro.D"], dtype=torch.float64)
        w[snapy.kIPR], w[snapy.kIDN] = p, rho
        w[snapy.kIV1:snapy.kIV3 + 1] = east[..., None] * wind
        r = torch.zeros_like(dict(block.named_buffers())["scalar.D"], dtype=torch.float64)
        dlon = (lon - PULSE["lon"] + math.pi) % (2 * math.pi) - math.pi
        dlat = lat - PULSE["lat"]
        dz = height - PULSE["height"]
        dlon, dlat, dz = dlon[..., None], dlat[..., None], dz[None, None, :]
        box = ((dlon.abs() <= PULSE["dlon"]) & (dlat.abs() <= PULSE["dlat"])
               & (dz.abs() <= PULSE["dz"]))
        gauss = torch.exp(-((dlon / (0.5 * PULSE["dlon"])) ** 2
                            + (dlat / (0.5 * PULSE["dlat"])) ** 2
                            + (dz / (0.5 * PULSE["dz"])) ** 2))
        for i, (kind, ratio) in enumerate(tracers):
            if kind == "u":
                r[i] = ratio
            elif kind == "z":
                r[i] = 0.0
            elif kind == "p":
                r[i] = ratio * box.to(r.dtype)
            elif kind == "g":
                r[i] = ratio * gauss
            else:
                raise ValueError(f"unknown tracer kind {kind}")
        states.append({"hydro_w": w, "scalar_r": r})
    states, _ = mesh.initialize(states)
    return mesh, states


def _interior(block):
    return block.part((0, 0, 0), False)[1:]  # (x3, x2, x1) slices


def census(mesh, states, nvar):
    """FP64 tracer inventories: total, per block, per x1 layer; dry mass; hits"""
    tot = torch.zeros(nvar, dtype=torch.float64)
    per_block = torch.zeros((len(mesh.blocks), nvar), dtype=torch.float64)
    layers = None
    dry = 0.0
    smin = [float("inf")] * nvar
    smax = [-float("inf")] * nvar
    for b, (block, state) in enumerate(zip(mesh.blocks, states)):
        sl = _interior(block)
        vol = block.module("coord").cell_volume()[sl].double()
        s = state["scalar_s"][(slice(None),) + tuple(sl)].double()
        m = s * vol
        tot += m.sum(dim=(1, 2, 3))
        per_block[b] = m.sum(dim=(1, 2, 3))
        lay = m.sum(dim=(1, 2))  # per x1 layer
        layers = lay if layers is None else layers + lay
        r = state["scalar_r"][(slice(None),) + tuple(sl)].double()
        rho = torch.where(r[0] > 0, s[0] / r[0], torch.zeros_like(s[0]))
        dry += float((rho * vol).sum())
        for i in range(nvar):
            smin[i] = min(smin[i], float(s[i].min()))
            smax[i] = max(smax[i], float(s[i].max()))
    hits = {}
    for name in ("hydro.positivity_hits", "hydro.positivity_severe",
                 "scalar.positivity_hits", "hydro.lim_cut", "hydro.lim_flux"):
        total = 0.0
        for block in mesh.blocks:
            buf = dict(block.named_buffers()).get(name)
            if buf is not None:
                total += float(buf.double().sum())
        hits[name] = total
    pmin = None
    for block in mesh.blocks:
        buf = dict(block.named_buffers()).get("hydro.positivity_min")
        if buf is not None:
            v = float(buf.double().min())
            pmin = v if pmin is None else min(pmin, v)
    hits["hydro.positivity_min"] = pmin
    diag = {}
    for name in ("scalar.pos_hits_by_var", "scalar.pos_withheld"):
        acc = None
        for block in mesh.blocks:
            buf = dict(block.named_buffers()).get(name)
            if buf is None:
                acc = None
                break
            v = buf.double()
            acc = v.clone() if acc is None else acc + v
        if acc is not None:
            diag[name] = acc.tolist()
    cells = None
    for block in mesh.blocks:
        buf = dict(block.named_buffers()).get("scalar.pos_hits_by_cell")
        if buf is None:
            cells = None
            break
        c = buf.double()
        if cells is None:
            cells = [c]
        else:
            cells.append(c)
    cell_hits = None
    if cells is not None:
        cell_hits = [c[tuple(_interior(block))].tolist()
                     for c, block in zip(cells, mesh.blocks)]
    return dict(tot=tot, per_block=per_block, layers=layers, dry=dry,
                smin=smin, smax=smax, hits=hits, diag=diag, cell_hits=cell_hits)


def boundary_flux(block):
    """net outward tracer flux through the block's boundary faces, per tracer:
    (wall, seam2, seam3), each summed over the interior transverse cells"""
    bufs = dict(block.named_buffers())
    coord = block.module("coord")
    il, iu, jl, ju, kl, ku = (coord.il(), coord.iu(), coord.jl(), coord.ju(),
                              coord.kl(), coord.ku())
    s3, s2, s1 = _interior(block)
    f1, f2, f3 = bufs["scalar.F1"], bufs["scalar.F2"], bufs["scalar.F3"]
    # the areas in the fluxes' own dtype, as the divergence casts them
    a1, a2, a3 = (coord.face_area1().to(f1.dtype), coord.face_area2().to(f2.dtype),
                  coord.face_area3().to(f3.dtype))

    def face1(i):
        return (a1[s3, s2, i] * f1[..., i][:, s3, s2]).double().sum(dim=(1, 2))

    def face2(j):
        return (a2[s3, j, s1] * f2[:, :, j, :][:, s3, s1]).double().sum(dim=(1, 2))

    def face3(k):
        return (a3[k, s2, s1] * f3[:, k, :, :][:, s2, s1]).double().sum(dim=(1, 2))

    wall = -face1(il) + face1(iu + 1)
    seam2 = -face2(jl) + face2(ju + 1)
    seam3 = -face3(kl) + face3(ku + 1)
    return wall, seam2, seam3


def stage_audit(mesh, states, olds, w1, w2, nvar, dt):
    """per stage, in FP64: the actual change, the w1 (old - s0) part, the w2
    tendency part and the difference between the state and the same update
    evaluated in FP64 (the combine's own rounding). None without stage_ds"""
    dM = torch.zeros(nvar, dtype=torch.float64)
    base = torch.zeros(nvar, dtype=torch.float64)
    flux = torch.zeros(nvar, dtype=torch.float64)
    rnd = torch.zeros(nvar, dtype=torch.float64)
    req = torch.zeros(nvar, dtype=torch.float64)
    absrnd = torch.zeros(nvar, dtype=torch.float64)
    stag = torch.zeros(nvar, dtype=torch.float64)
    for block, state, old in zip(mesh.blocks, states, olds):
        bufs = dict(block.named_buffers())
        sl = _interior(block)
        idx = (slice(None),) + tuple(sl)
        vol = block.module("coord").cell_volume()[sl].double()
        s0 = S0[id(block)][idx].double()
        o = old[idx].double()
        n = state["scalar_s"][idx].double()
        t = (bufs["scalar.D"][idx] * (-dt)).double()
        exact = s0 + (o - s0) * w1 + t * w2
        dM += ((n - o) * vol).sum(dim=(1, 2, 3))
        base += ((o - s0) * w1 * vol).sum(dim=(1, 2, 3))
        flux += (t * w2 * vol).sum(dim=(1, 2, 3))
        rnd += ((n - exact) * vol).sum(dim=(1, 2, 3))
        req += ((t * w2).abs() * vol).sum(dim=(1, 2, 3))
        absrnd += ((n - exact).abs() * vol).sum(dim=(1, 2, 3))
        stag += (n == o).to(torch.float64).sum(dim=(1, 2, 3))
    return dM, base, flux, rnd, req, absrnd, stag


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="key-on-fp32",
                    choices=("key-on-fp32", "key-on-fp32tr32", "key-on-fp64", "key-off-fp32",
                             "key-off-fp64"))
    ap.add_argument("--tracers", default=DEFAULT_TRACERS)
    ap.add_argument("--resolution", type=int, default=48)
    ap.add_argument("--levels", type=int, default=26)
    ap.add_argument("--subdivide", type=int, default=1)
    ap.add_argument("--balanced", action="store_true")
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--hours", type=float, default=0.0)
    ap.add_argument("--dt", type=float, default=None)
    ap.add_argument("--upper-bound", type=float, default=None)
    ap.add_argument("--eos-limiter", action="store_true")
    ap.add_argument("--no-cov", action="store_true")
    ap.add_argument("--every", type=int, default=10)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    tracers = parse_tracers(args.tracers)
    nvar = len(tracers)
    mesh, states = make(args.arm, args.resolution, args.levels, args.subdivide,
                        args.balanced, tracers, args.upper_bound, args.eos_limiter, args.no_cov)
    c0 = census(mesh, states, nvar)
    intg = mesh.blocks[0].module("intg")
    stages = intg.stages
    nstage = len(stages)
    # the combine is state <- initial + w1 (state - initial) + w2 tendency
    coef = []
    crnd = []
    for s in range(nstage):
        c = stages[s].wght2()
        k = 1.0
        for t in range(s + 1, nstage):
            c *= stages[t].wght1()
            k *= stages[t].wght1()
        coef.append(c)
        crnd.append(k)
    t_model, step = 0.0, 0
    t_wall = time.perf_counter()
    out = args.out or f"jw06_tracers_{args.arm}{args.tag}.jsonl"
    pred_wall = torch.zeros(nvar, dtype=torch.float64)
    pred_seam = torch.zeros(nvar, dtype=torch.float64)
    pred_rnd = torch.zeros(nvar, dtype=torch.float64)
    pred_req = torch.zeros(nvar, dtype=torch.float64)
    pred_absrnd = torch.zeros(nvar, dtype=torch.float64)
    last_stag = None
    last_cell_hits = None
    with open(out, "w") as fh:
        fh.write(json.dumps({
            "event": "start", "arm": args.arm, "resolution": args.resolution,
            "levels": args.levels, "tracers": tracers, "stage_coef": coef,
            "tot0": c0["tot"].tolist(), "dry0": c0["dry"], "hits0": c0["hits"],
            "layers0": c0["layers"].tolist(),
            "per_block0": c0["per_block"].tolist()}) + "\n")
        while (step < args.steps) if not args.hours else (t_model < args.hours * 3600):
            dt = mesh.max_time_step(states) if args.dt is None else args.dt
            if args.hours:
                dt = min(dt, args.hours * 3600 - t_model)
            mesh.set_cycle(step + 1)
            for s in range(nstage):
                olds = [st["scalar_s"].clone() for st in states]
                if s == 0:
                    S0.update({id(b): o for b, o in zip(mesh.blocks, olds)})
                mesh.forward(states, dt, s)
                for block in mesh.blocks:
                    wall, seam2, seam3 = boundary_flux(block)
                    pred_wall -= coef[s] * dt * wall
                    pred_seam -= coef[s] * dt * (seam2 + seam3)
                sa = stage_audit(mesh, states, olds, stages[s].wght1(),
                                 stages[s].wght2(), nvar, dt)
                if sa is not None:
                    pred_rnd += crnd[s] * sa[3]
                    pred_req += crnd[s] * sa[4]
                    pred_absrnd += crnd[s] * sa[5]
                    last_stag = sa[6]
            redo = mesh.check_redo(states)
            if redo:
                raise RuntimeError(f"step {step + 1} rejected (redo {redo})")
            step += 1
            t_model += dt
            if step % args.every == 0 or step == 1:
                c = census(mesh, states, nvar)
                last_cell_hits = c["cell_hits"]
                dmeas = c["tot"] - c0["tot"]
                row = {"step": step, "t": t_model, "dt": dt,
                       "tot": c["tot"].tolist(),
                       "abs_gain": dmeas.tolist(),
                       "gain": [(float(d) / float(t0)) if float(t0) != 0.0 else None
                                for d, t0 in zip(dmeas, c0["tot"])],
                       "dry_gain": (c["dry"] - c0["dry"]) / c0["dry"],
                       "pred_wall": pred_wall.tolist(),
                       "pred_seam": pred_seam.tolist(),
                       "pred_total": (pred_wall + pred_seam).tolist(),
                       "pred_combine_rounding": pred_rnd.tolist(),
                       "pred_requested_update": pred_req.tolist(),
                       "pred_abs_rounding": pred_absrnd.tolist(),
                       "stagnant_cells_last_stage": (last_stag.tolist()
                                                     if last_stag is not None else None),
                       "residual": (dmeas - pred_wall - pred_seam - pred_rnd).tolist(),
                       "per_block_gain": ((c["per_block"] - c0["per_block"])
                                          / c0["per_block"].clamp_min(1e-300)).tolist(),
                       "layer_gain": ((c["layers"] - c0["layers"])
                                      / c0["layers"].clamp_min(1e-300)).tolist(),
                       "smin": c["smin"], "smax": c["smax"],
                       "hits": c["hits"], "diag": c["diag"],
                       "wall": time.perf_counter() - t_wall}
                fh.write(json.dumps(row) + "\n")
                fh.flush()
                print(json.dumps({k: row[k] for k in
                                  ("step", "t", "dt", "gain", "dry_gain",
                                   "hits", "wall")}), flush=True)
    print(json.dumps({"event": "done", "arm": args.arm, "steps": step,
                      "t": t_model, "wall": time.perf_counter() - t_wall,
                      "cell_hits": last_cell_hits}), flush=True)


if __name__ == "__main__":
    main()
