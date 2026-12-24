#!/usr/bin/env python3
"""Score the tracer gates of chengcli/snapy#419, L4.3 "Carrier, donor and inventory", with #419's own quantities and limits.
Deck construction follows bb_l4.py (Sihe, cshsgy/snapy 60299dfd): tests/test_reference_column.yaml as dry air, ideal-moist/HLLC,
32x8 cells, x2 periodic 0..3.2 km, x1 reflecting, uniform x2 wind, explicit rk3, one or two blocks in x2.
  --fixture inventory : tracer 1 uniform r0; tracer 2 compact cos^2 pulse beside the block face (gates 1, 2, 3)
  --fixture bound     : tracer 2 = b over a rectangle, 0 outside: cells start AT the upper bound (gate 3, limiter hit required)
  --fixture jump      : as bound, tracer 2 = b in one x1 layer and pressure doubled in the layer below it
                        (tests/test_scalar_upper_bound_donor.py adapted to explicit transport)
u_p, k_p, ulp_p follow the TRACER dtype. #419 predates FP64 tracers on an FP32 hydro state (#448) and does not say which
dtype p is in that mix, so the drift is also compared with the FP32 limit. Nothing here changes a #419 limit.
v2 only ADDS recorded quantities; every v1 field is computed as before. Added:
  "gate2_rule": the settled gate-2 rule (JiachenLiu-Atmos/snapy 1071c122, tools/lane4/lane-4-code-proposal.md:57-65):
      per-cell drift from each cell's own N=0 value, D at step ends over 0..N and 1..N, limit, margin, N=0 offset, N100/N1 ratio
  "gate3_inputs": what the derived upper-bound allowance reads, over all cells and RK stages: D, gross dry Courant number C,
      density range R, largest limited tracer flux relative to b times the dry flux. No allowance is evaluated here.
v3 = gates_419_v2.py plus "face_flux": the tracer flux BEFORE the bound and donor limiters, and the face ratio, tracer 2.
  The scored mesh is not touched. A one-block "shadow" of the same deck takes the same time steps (eager), and every stage
  is checked to be bitwise equal to the scored mesh ("shadow_equal"). After each stage the shadow's own compiled
  Scalar.forward is called again on that stage's input state (references: snapy 6f3a89f1):
  (a) with dt = 0 nothing drains, both limiters have factor exactly 1, and scalar.F1/F2 hold the code's pre-limiter flux
      F_pre (src/hydro/flux_positivity.cpp:67-79, src/scalar/scalar.cpp:203-232);
  (b) with the stage's own dt it must return the stage's limited fluxes bit for bit ("replay_exact").
  r_face is not stored by the model. It is RECOMPUTED with the shadow's own scalar.recon module, as in
  src/scalar/scalar.cpp:105-125, and checked in x1, which has no covariance term: r_up * F_dry must equal F_pre bit for
  bit ("x1_recomputed_exact"). The covariance part in x2 is F_pre - r_up * F_dry.
  Fluxes are divided by b * M, M = the largest |F_dry| over all faces of both directions in that stage, so the ratios stay
  finite where F_dry is 0 on a face. x1 wall faces are left out of the x1 check only (their flux is prescribed).
v4 = gates_419_v3.py plus "gate3_record": what the gate 3 derivation (lane4-gate3-allowance-derivation.md) reads. Raw numbers
  only: no allowance is evaluated and no gate 3 pass or fail is printed. Every v3 field is computed as before.
  Each flux sum is a max over tracers, owned cells and stages of dt / (V b rho_in) * sum over the cell's faces of A * (...),
  with the full step dt and rho_in = density entering the stage:
  X          : max(|F_s|, b|F_dry|), F_s the replayed flux before both limiters, covariance term included. Used in K
  C_s_before : |F_s| before both limiters. Information only: it can be smaller than C_s_after
  C_s_after  : |F_s| after both limiters, from the scored mesh. Used in the run condition C + C_s_after <= 1 - 4096 eps_t
  condition_met says only whether the formula may be used for this run; it is not a gate result.
  E_n      : in step n, max over tracers and owned cells of the increase from step start to step end of max(s - b rho, 0),
             divided by b * (that cell's largest rho at the step start and after its three stages); working reference, FP64
  excess   : max over tracers and owned cells of s / (b rho) - 1, working reference
  X and C_s_before are valid only where "face_flux" shows shadow_equal = replay_exact = stages.
  python gates_419_v4.py --snapy TREE --arm keyon32 --device cpu|cuda --wind 10 [--fixture inventory] [--no-bound]"""
import argparse, json, math, os, tempfile
from pathlib import Path
ap = argparse.ArgumentParser()
ap.add_argument("--snapy", required=True); ap.add_argument("--arm", required=True, choices=["keyon32", "keyon32tr32", "keyon64", "keyoff64"])
ap.add_argument("--fixture", default="inventory", choices=["inventory", "bound", "jump"])
ap.add_argument("--device", default="cpu"); ap.add_argument("--steps", type=int, default=100); ap.add_argument("--wind", type=float, default=10.)
ap.add_argument("--nb2", type=int, default=2); ap.add_argument("--no-bound", action="store_true"); ap.add_argument("--out")
a = ap.parse_args(); os.environ["DEVICE"] = a.device; os.environ["DEVICE_ID"] = "0"
import torch, yaml, snapy, kintera
from snapy import kIDN, kIPR, kIV2
b, r0, ng = 2.0e-3, 1.0e-3, 3
c = yaml.safe_load(Path(a.snapy, "tests", "test_reference_column.yaml").read_text())
c["species"] = [s for s in c["species"] if s["name"] == "dry"]; c.pop("reactions", None)
d = c["dynamics"]; d["riemann-solver"] = {"type": "hllc"}; d["reference-column"].pop("mass-fractions", None)
d["perturbation"] = a.arm != "keyoff64"; d["precision"] = "float64" if a.arm.endswith("64") else "float32"
if a.arm == "keyoff64": d.pop("reference-column")
if a.arm == "keyon32tr32": d["tracer-precision"] = "float32"
c["scalar"] = {"nvar": 2, "names": ["uniform", "pulse"]}
if not a.no_bound: c["scalar"]["upper-bound"] = b
c["outputs"] = []; c["integration"]["nlim"] = a.steps
c["geometry"]["cells"].update(nx1=32, nx2=8, nx3=1); c["geometry"]["bounds"].update(x2min=0., x2max=3.2e3)
c["distribute"].update(nb2=a.nb2, nb3=1, blocks_per_process=a.nb2)
with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f: yaml.safe_dump(c, f)
o = snapy.MeshOptions.from_yaml(f.name); o.blocks_per_process(a.nb2); mesh = snapy.Mesh(o); os.unlink(f.name)
B = list(mesh.blocks); [q.to(torch.device(a.device)) for q in B]; init = []
for q in B:
    z = q.module("coord").buffer("x1v").view(1, 1, -1); x = q.module("coord").buffer("x2v").view(1, -1, 1)
    w = q.module("hydro").buffer("D").double().clone().zero_(); ex = 1. - 9.8 * z / (1004.5 * 300.)
    w[kIPR] = 1e5 * ex ** (1004.5 / 287.); w[kIDN] = w[kIPR] / (287. * (300. + 12. * (z / 6.4e3).clamp(0, 1)) * ex); w[kIV2] = a.wind
    tr = torch.zeros((2,) + tuple(w.shape[1:]), dtype=w.dtype, device=w.device); tr[0] = r0
    if a.fixture == "inventory":
        xc = 1.6e3 - math.copysign(600., a.wind); R = (((x - xc) / 600.) ** 2 + ((z - 1500.) / 600.) ** 2).sqrt()
        tr[1] = b * torch.where(R <= 1, torch.cos(.5 * torch.pi * R) ** 2, torch.zeros_like(R))
    elif a.fixture == "bound":
        tr[1] = torch.where((x > 800.) & (x < 2400.) & (z > 1000.) & (z < 3000.), b, 0.).expand_as(tr[1])
    else:
        w[kIPR][..., ng + 14] *= 2.; tr[1][..., ng + 15] = b
    init.append({"hydro_w": w, "scalar_r": tr})
S, _ = mesh.initialize(init)
own = lambda t: t[(slice(None),) + tuple(slice(ng, n - ng) if n > 2 * ng else slice(None) for n in t.shape[1:])]
cat = lambda ts: torch.cat(ts, -2)
vol = cat([own(q.module("coord").cell_volume().double().unsqueeze(0))[0] for q in B])
# rho_d in FP64: stored departure + the WORKING reference (total_u of a zero state in the stored dtype), and + the FP64 master
wref = [q.total_u(torch.zeros_like(s["hydro_u"])).double() for q, s in zip(B, S)]
rho_w = lambda: cat([own(s["hydro_u"].double() + r)[kIDN] for s, r in zip(S, wref)])
rho_m = lambda: cat([own(q.total_u(s["hydro_u"].double()))[kIDN] for q, s in zip(B, S)])
s_ = lambda: cat([own(s["scalar_s"]) for s in S])
T = S[0]["scalar_s"].dtype; f32 = T == torch.float32; u, k = (2. ** -24, 8) if f32 else (2. ** -53, 2); u32 = 2. ** -24
def ulp(v): v = v.to(T); return (torch.nextafter(v, torch.full_like(v, math.inf)) - v).double()
I = lambda: (s_().double() * vol).sum((1, 2, 3)); I0 = I(); rc = s_()[0].double() / rho_w()
bd = {n: {"max_s_minus_B": -math.inf, "max_s_over_B_minus_1": -math.inf, "worst_excess_ulp": -math.inf, "violations": 0, "violations_at_8_ulp32": 0} for n in ("working_ref", "master_ref")}
mins, neg, fin, R = math.inf, 0, True, {}
# --- added in v2: recorded only
key = a.arm != "keyoff64"; u64 = 2. ** -53
depf = lambda rh: float((cat([own(s["hydro_u"].double())[kIDN] for s in S]).abs() / rh).max()) if key else 0.
rm0 = rho_m(); rcm = s_()[0].double() / rm0; D_end = [depf(rm0)]; D_stage = D_end[0]; Cmax = Csum_ratio = 0.; rlo, rhi = rm0.clone(), rm0.clone()
dx1 = float(B[0].module("coord").buffer("x1f")[ng + 1] - B[0].module("coord").buffer("x1f")[ng]); dx2 = float(B[0].module("coord").buffer("x2f")[ng + 1] - B[0].module("coord").buffer("x2f")[ng])
def gross(name, row):  # sum over a cell's faces of |flux| / dx (uniform Cartesian cells: A / V = 1 / dx)
    out = []
    for q in B:
        f1 = q.buffer(name % 1).double()[row].abs(); f2 = q.buffer(name % 2).double()[row].abs()
        n1, n2 = 32, 8 // a.nb2
        out.append((f1[..., ng:ng + n2, ng:ng + n1] + f1[..., ng:ng + n2, ng + 1:ng + n1 + 1]) / dx1 + (f2[..., ng:ng + n2, ng:ng + n1] + f2[..., ng + 1:ng + n2 + 1, ng:ng + n1]) / dx2)
    return cat(out)
rule, g3 = {}, {}
# --- added in v3: the shadow and the replay
c1 = json.loads(json.dumps(c)); c1["distribute"].update(nb2=1, blocks_per_process=1); c1["integration"]["execution"] = "eager"
with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f: yaml.safe_dump(c1, f)
o1 = snapy.MeshOptions.from_yaml(f.name); o1.blocks_per_process(1); shadow = snapy.Mesh(o1); os.unlink(f.name); Q = list(shadow.blocks)[0]; Q.to(torch.device(a.device))
def widen(k):  # the blocks' initial fields as one block: ghosts of the first and last block, owned cells of all
    t = [x[k] for x in init]
    return t[0].clone() if len(t) == 1 else torch.cat([t[0][..., :-ng, :], *[u_[..., ng:-ng, :] for u_ in t[1:-1]], t[-1][..., ng:, :]], -2)
Z, _ = shadow.initialize([{k: widen(k) for k in ("hydro_w", "scalar_r")}])
FX = ("scalar.F1", "scalar.F2"); MX = ("hydro.K_mass_dry_limited_1", "hydro.K_mass_dry_limited_2")
def inner(t, d):  # owned faces lo..hi+1 of direction d + 1
    return t[..., ng:ng + 8, ng:ng + 33] if d == 0 else t[..., ng:ng + 9, ng:ng + 32]
def replay(zin, dt): Q.module("scalar").forward(dt, zin["scalar_s"], zin); return [Q.buffer(n).clone() for n in FX]
def face_ratio(zin):  # both sides of the faces of both directions, scalar.cpp:105-125
    fd = torch.float32 if d["precision"] == "float32" else torch.float64; hu = zin["hydro_u"]
    rho = (Q.total_u(hu)[kIDN] if key else hu[kIDN]).to(T).unsqueeze(0); fu, fr = zin["scalar_s"].to(fd), rho.to(fd); rec, o = Q.module("scalar.recon"), []
    for dim in (3, 2):
        rf, rr = rec.forward(fr, dim, False), fu / fr
        o.append(torch.where(rf > 0., rec.forward(fu, dim, False) / rf, torch.stack([rr.roll(1, dim), rr])))
    return o
same = lambda: all(torch.equal(cat([own(x[k]) for x in S]), own(Z[0][k])) for k in ("hydro_u", "scalar_s"))
ff = {"stages": 0, "shadow_equal": 0, "replay_exact": 0, "x1_recomputed_exact": 0, "shadow_equal_at_start": same(), "r_face_max_over_b": [0., 0.], "r_upwind_max_over_b": [0., 0.],
      "r_face_min": math.inf, "Fpre_minus_2b_Fdry_max": [-math.inf] * 2, "faces_above_2b_Fdry": [0, 0], "Fpre_max": [0., 0.], "covariance_x2_max": 0., "M_min": math.inf}
ffn = {}
def record_faces(zin, dt):
    ff["stages"] += 1; ff["shadow_equal"] += same(); stage = [Q.buffer(n).clone() for n in FX]
    lim, pre = replay(zin, dt), replay(zin, 0.); ff["replay_exact"] += all(torch.equal(inner(lim[i], i), inner(stage[i], i)) for i in (0, 1))
    m0 = [Q.buffer(n)[kIDN] for n in MX]; M = max(float(inner(m, i).abs().max()) for i, m in enumerate(m0)); ff["M_min"] = min(ff["M_min"], M); lr = face_ratio(zin)
    for i in (0, 1):
        ui = (m0[i] > 0).to(torch.int32); up = ui * lr[i][0] + (1 - ui) * lr[i][1]; prod = inner(m0[i] * up, i)[1]; Fp = inner(pre[i], i)[1]; m = inner(m0[i], i).double()
        rl = inner(lr[i], i)[:, 1]; ff["r_face_max_over_b"][i] = max(ff["r_face_max_over_b"][i], float(rl.max()) / b); ff["r_face_min"] = min(ff["r_face_min"], float(rl.min()))
        ff["r_upwind_max_over_b"][i] = max(ff["r_upwind_max_over_b"][i], float(inner(up, i)[1].max()) / b)
        e = Fp.double().abs() - 2 * b * m.abs(); ff["Fpre_minus_2b_Fdry_max"][i] = max(ff["Fpre_minus_2b_Fdry_max"][i], float(e.max()) / (b * M)); ff["faces_above_2b_Fdry"][i] += int((e > 0).sum())
        ff["Fpre_max"][i] = max(ff["Fpre_max"][i], float(Fp.double().abs().max()) / (b * M))
        if i == 0: ff["x1_recomputed_exact"] += bool(torch.equal(prod[..., 1:-1].to(Fp.dtype), Fp[..., 1:-1]))
        else: ff["covariance_x2_max"] = max(ff["covariance_x2_max"], float((Fp.double() - prod.double()).abs().max()) / (b * M))
# --- added in v4: the gate 3 record
g4 = {"X": 0., "C_s_before": 0., "C_s_after": 0., "max_form_after": 0., "C_plus_C_s_after_cell": 0., "limited_over_max_form_face": 0.}; g4n, E_step, X_step = {}, [], []
def cell_sum(f):  # f = [x1, x2] fluxes on owned faces, FP64, one block: sum over a cell's faces of |flux| * A / V
    return (f[0][..., :-1] + f[0][..., 1:]) / dx1 + (f[1][..., :-1, :] + f[1][..., 1:, :]) / dx2
def record_g3(zin, dt, rin, gm, stage):  # stage: the shadow's own fluxes of this stage, copied before any replay
    lim = [inner(t, i).double().abs() for i, t in enumerate(stage)]; pre = [inner(t, i).double().abs() for i, t in enumerate(replay(zin, 0.))]
    bm = [(b * inner(Q.buffer(n), i)[kIDN].double().abs()).unsqueeze(0) for i, n in enumerate(MX)]
    top = [torch.maximum(p, m) for p, m in zip(pre, bm)]; norm = lambda x: dt * x / (b * rin); up = lambda k_, v_: g4.__setitem__(k_, max(g4[k_], float(v_.max())))
    after = torch.cat([norm(gross("scalar.F%d", t)) for t in (0, 1)])
    up("X", norm(cell_sum(top))); up("C_s_before", norm(cell_sum(pre))); up("C_s_after", after); up("C_plus_C_s_after_cell", after + dt * gm / rin)
    up("max_form_after", norm(cell_sum([torch.maximum(p, m) for p, m in zip(lim, bm)])))
    for l, t in zip(lim, top): up("limited_over_max_form_face", torch.where(t > 0, l / t.clamp_min(1e-300), 0.))
over = lambda rh: (s_().double() - b * rh).clamp_min(0.)
hits = lambda: sum(int(q.buffer("scalar.positivity_hits").sum()) for q in B); nhit = 0
for n in range(1, a.steps + 1):
    dt = mesh.max_time_step(S); rtop = rho_w(); e0 = over(rtop)  # v4: e0 and rtop
    for st in range(3):
        rin = rho_m()  # v2: the stage's input density
        mesh.forward(S, dt, st)
        zin = {k: Z[0][k].clone() for k in ("hydro_u", "scalar_s")}; shadow.forward(Z, dt, st)  # v3
        fst = [Q.buffer(n_).clone() for n_ in FX]; record_faces(zin, float(dt))  # v4 (copy), v3
        record_g3(zin, float(dt), rin, gross("hydro.K_mass_dry_limited_%d", kIDN), fst); rtop = torch.maximum(rtop, rho_w())  # v4
        gm = gross("hydro.K_mass_dry_limited_%d", kIDN); gs = gross("scalar.F%d", 1); rn = rho_m()  # v2
        Cmax = max(Cmax, float((float(dt) * gm / rin).max())); Csum_ratio = max(Csum_ratio, float((float(dt) * gs / (b * rin)).max()))
        D_stage = max(D_stage, depf(rn)); rlo = torch.minimum(rlo, rn); rhi = torch.maximum(rhi, rn)
        s = s_(); sd = s.double(); mins = min(mins, float(s.min())); neg += int((s < 0).sum())
        for nm, rh in (("working_ref", rho_w()), ("master_ref", rho_m())):
            fin &= bool(torch.isfinite(sd / rh).all()); Bi = b * rh; e = sd - Bi; m = bd[nm]
            m["max_s_minus_B"] = max(m["max_s_minus_B"], float(e.max())); m["max_s_over_B_minus_1"] = max(m["max_s_over_B_minus_1"], float((e / Bi).max()))
            m["worst_excess_ulp"] = max(m["worst_excess_ulp"], float((e / ulp(Bi)).max())); m["violations"] += int((e > k * ulp(Bi)).sum())
            v = Bi.float(); m["violations_at_8_ulp32"] += int((e > 8 * (torch.nextafter(v, torch.full_like(v, math.inf)) - v).double()).sum())
    assert mesh.check_redo(S) == 0, n
    assert shadow.check_redo(Z) == 0, n  # v3
    rw = rho_w(); E_step.append(float(((over(rw) - e0) / (b * rtop)).max())); X_step.append(float((s_().double() / (b * rw) - 1.).max()))  # v4
    D_end.append(depf(rho_m()))  # v2: D at the end of step n
    if n in (1, a.steps):
        f = 1 if n == 1 else 10; inv = ((I() - I0).abs() / I0).tolist(); r = s_()[0].double() / rho_w()
        R[n] = {"inventory_rel": inv, "inventory_limit_16_160u": 16 * f * u, "inventory_pass": max(inv) <= 16 * f * u,
                "drift_vs_input_r0": float((r / r0 - 1).abs().max()), "drift_vs_own_N0": float((r / rc - 1).abs().max()),
                "drift_master_ref": float((s_()[0].double() / rho_m() / r0 - 1).abs().max()), "drift_limit_64_640u": 64 * f * u, "drift_limit_if_p_FP32": 64 * f * u32}
        kk = 64 * f; dr = float((s_()[0].double() / rho_m() / rcm - 1).abs().max()); D0, D1 = max(D_end), max(D_end[1:])  # v2
        lim = kk * (u64 + u32 * D0) if (key and not f32 and a.arm == "keyon32") else kk * u  # v2
        rule[n] = {"cell_drift": dr, "D_end_of_step": D_end[-1], "D_0_to_N": D0, "D_1_to_N": D1, "limit": lim, "margin": lim / dr if dr else math.inf, "pass": dr <= lim}  # v2
        ffn[n] = json.loads(json.dumps(ff))  # v3
        g3[n] = {"D": D_stage, "C": Cmax, "Cs": Csum_ratio, "R": float((rhi / rlo).max()), "max_s_over_B_minus_1_working_ref": bd["working_ref"]["max_s_over_B_minus_1"]}  # v2
        g4n[n] = {"C": Cmax, **g4, "C_plus_C_s_after": Cmax + g4["C_s_after"], "one_minus_4096_eps_t": 1. - 4096. * 2. * u, "condition_met": Cmax + g4["C_s_after"] <= 1. - 4096. * 2. * u, "D": D_stage, "R": g3[n]["R"], "r_face_max_over_b": max(ff["r_face_max_over_b"]),
                  "Fpre_minus_2b_Fdry_max": max(ff["Fpre_minus_2b_Fdry_max"]), "excess": bd["working_ref"]["max_s_over_B_minus_1"], "E_max": max(E_step), "E_max_step": 1 + E_step.index(max(E_step))}  # v4
        R[n]["drift_pass"] = R[n]["drift_vs_input_r0"] <= 64 * f * u
res = {"arm": a.arm, "fixture": a.fixture, "device": a.device, "wind": a.wind, "nb2": a.nb2, "upper_bound_on": not a.no_bound, "hydro": str(S[0]["hydro_u"].dtype), "tracer": str(T),
       "snapy": snapy.__file__.split("/")[-3], "kintera": kintera.__version__, "drift_at_N0_vs_input": float((rc / r0 - 1).abs().max()), "steps": R,
       "min_s": mins, "negative_cell_stages": neg, "finite": fin, "k_p": k, "bound": bd, "limiter_hits": hits(), "final_sum_s2": float((s_()[1].double() ** 2).sum())}
res["gate3_record"] = {"through_step": g4n, "E_n": E_step, "excess_at_step_end": X_step, "note": "raw numbers; not a score"}  # v4
res["driver"] = "gates_419 v4"; res["face_flux"] = {"normalization": "b * M, M = max |F_dry| over all faces of both directions in the stage", "order": "[x1, x2]", "through_step": ffn}
res["gate2_rule"] = {"steps": rule, "N0_offset_vs_mean_r0": float((rcm / float(rcm.mean()) - 1).abs().max()), "N0_offset_vs_input_r0": float((rcm / r0 - 1).abs().max()),
                     "ratio_last_over_first": rule[a.steps]["cell_drift"] / rule[1]["cell_drift"] if rule[1]["cell_drift"] else None}
res["gate3_inputs"] = {"D_all_stages": D_stage, "C_gross_dry_courant": Cmax, "Cs_gross_tracer_over_b": Csum_ratio, "R_density_range": float((rhi / rlo).max()), "steps": a.steps, "active_dims": 2, "through_step": g3}
print(json.dumps(res, indent=1))
if a.out: Path(a.out).write_text(json.dumps(res, indent=1))
