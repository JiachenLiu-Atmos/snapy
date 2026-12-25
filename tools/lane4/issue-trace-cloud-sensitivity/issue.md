Moist FP64 sphere with perturbation storage is sensitive to trace cloud: energy differs by up to 7.7 J/m³ between main and #488 within 40 steps

On a moist cubed-sphere deck with FP64 dynamics, perturbation storage and the acoustic filter on, main and the head of #488 give different energies: **up to 7.7 J/m³ within 40 steps**. The two codes first differ in cloud amounts far below any physical size. Main alone also reacts strongly when I add trace cloud of 1e-19 to 1e-17 kg/m³.

**This is a follow-up and does not hold #488.** It has no fix owner until the two checks below are in, and I propose no fix here.

| | commit |
|---|---|
| main | `1c65bf958be6d9eb056224c290fd240d528c24d2` |
| #488 | `0071d841983c70aa52d6a975c2909e2c40071575` |

## Measured

arm64 CPU, FP64, 40 steps. Each value is the largest difference from unperturbed main in the stored energy row (`hydro_u[IPR]`), over all owned cells and all steps.

| run compared with main | step 4 | step 10 | step 40 | largest within 40 steps |
|---|---:|---:|---:|---:|
| #488 | 2.16e-2 | 0.791 | 4.23 | **7.72 J/m³** (step 38) |
| main, random cloud up to 1e-19 kg/m³ per step | 1.88e-2 | 1.22 | 0.113 | **2.77 J/m³** (step 34) |
| main, random cloud up to 1e-17 kg/m³ per step | 1.89 | 24.8 | 7.96 | **144 J/m³** (step 25) |

- **Relative size:** 7.72 J/m³ is about 2e-4 of the largest energy departure from the reference column at that step (3.75e4 J/m³).
- **Random cloud:** from step 3 on, after the third RK stage, every cell whose cloud is below 1e-15 kg/m³ gets a random amount between 0 and the stated value. The table shows one seed.
- **No step was rejected** in any of the four runs.

## Reproduce

Script: [`trace_cloud.py`](https://github.com/JiachenLiu-Atmos/snapy/blob/a3cd045965bbfb6765d123b6457525ef7859e048/tools/lane4/issue-trace-cloud-sensitivity/trace_cloud.py). It holds the deck and the start state and needs no other file.

**Deck:** six 8 × 8 × 8 panels in one process, x1 from 4096 to 4896 m, RK3 at cfl 1.2, `implicit-scheme: 9`, LMARS, WENO-Z, `acoustic-filter: true`, `perturbation: true`, `precision: float64`, H2O vapour and cloud with `h2o_bryan`, cloud settling at 2 m/s, two tracers. The start has a 40 m/s wind, 1 % vapour and 0.1 % cloud.

```sh
curl -LO https://raw.githubusercontent.com/JiachenLiu-Atmos/snapy/a3cd045965bbfb6765d123b6457525ef7859e048/tools/lane4/issue-trace-cloud-sensitivity/trace_cloud.py
git clone https://github.com/chengcli/snapy.git && cd snapy
git fetch origin pull/488/head
for c in main:1c65bf958be6d9eb056224c290fd240d528c24d2 pr488:0071d841983c70aa52d6a975c2909e2c40071575; do
  name=${c%%:*}; sha=${c##*:}
  git worktree add ../src-$name $sha
  python -m venv ../env-$name
  (cd ../src-$name && . ../env-$name/bin/activate &&
   python -m pip install numpy pyyaml wheel setuptools-scm cmake 'torch==2.10.0' 'kintera==2.7.8' 'pyharp>=2.7.17' &&
   cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCUDA=OFF -DNETCDF=ON -DBUILD_TESTS=ON &&
   cmake --build build --parallel 3 &&
   python -m pip install --no-build-isolation --no-deps .)
done
cd ..
env-main/bin/python  trace_cloud.py main.pt
env-pr488/bin/python trace_cloud.py pr488.pt
env-main/bin/python  trace_cloud.py n19.pt --noise 1e-19
env-main/bin/python  trace_cloud.py n17.pt --noise 1e-17
for f in pr488 n19 n17; do env-main/bin/python - $f.pt <<'EOF'
import sys, torch
a, b = torch.load("main.pt"), torch.load(sys.argv[1])
d = (a["E"] - b["E"]).abs().flatten(1).amax(1)
n = int(d.argmax())
print(sys.argv[1], *("step %d: %.3g" % (k, d[k - 1]) for k in (4, 10, 40)),
      "max %.3g J/m3 at step %d" % (d[n], n + 1),
      "largest departure there %.3g" % a["E"][n].abs().max())
EOF
done
```

The prerequisites are the ones in the README (CMake, a C++17 compiler, NetCDF). On Linux, also install `commux` and `pinc` as listed there.

**My build:** Apple clang 21.0.0, Release (`-O3 -funroll-loops -fstrict-aliasing -std=c++17`), torch 2.10.0, kintera 2.7.8. I ran the script against my existing builds of the two commits. I have not run the build commands above from a clean clone. Another compiler or CPU may give other digits, because the result depends on rounding-size cloud.

<details><summary>trace_cloud.py, with the full deck and start state</summary>

```python
"""Moist cubed-sphere deck, FP64, perturbation storage, acoustic filter, 40 m/s wind. CPU, one process.
usage: trace_cloud.py OUT.pt [--steps 40] [--noise A] [--seed S]
--noise A: after stage 3 of every step from step 3 on, add A * U[0,1) kg/m3 of cloud to the residue
cells (|cloud| < 1e-15 kg/m3) of the conserved state. OUT.pt holds the energy and cloud rows of the owned cells after each step."""
import argparse, os, tempfile
os.environ.update(DEVICE="cpu", DEVICE_ID="0")
import torch, yaml
from snapy import Mesh, MeshOptions, kICY, kIDN, kIPR, kIV1

DECK = """
reference-state: {Tref: 0., Pref: 1.e5}
species:
  - {name: dry, composition: {O: 0.42, N: 1.56, Ar: 0.01}, cv_R: 2.5}
  - {name: H2O, composition: {H: 2, O: 1}, cv_R: 3.08424, u0_R: 0.}
  - {name: H2O(l), composition: {H: 2, O: 1}, cv_R: 9.070249, u0_R: -6778.6962}
reactions:
  - {equation: H2O <=> H2O(l), type: nucleation, rate-constant: {formula: h2o_bryan}}
geometry:
  type: gnomonic-equiangle
  cells: {nx1: 8, nx2: 8, nx3: 8, nghost: 3}
  bounds: {x1min: 4096., x1max: 4896., x2min_pi: -0.25, x2max_pi: 0.25, x3min_pi: -0.25, x3max_pi: 0.25}
distribute: {layout: cubed-sphere, nb2: 1, nb3: 1, blocks_per_process: 6, verbose: false}
dynamics:
  precision: float64
  perturbation: true
  reference-column: {pressure: 1.e5, temperature: [300.], mass-fractions: {H2O: [0.01]}}
  equation-of-state: {type: ideal-moist, limiter: true, density-floor: 1.e-10, pressure-floor: 1.e-10}
  reconstruct:
    vertical: {type: wenoz, scale: false, shock: false}
    horizontal: {type: wenoz, scale: false, shock: false}
  riemann-solver: {type: lmars}
  acoustic-filter: true
boundary-condition:
  external: {x1-inner: reflecting, x1-outer: reflecting, x2-inner: custom, x2-outer: custom, x3-inner: custom, x3-outer: custom}
integration: {type: rk3, cfl: 1.2, implicit-scheme: 9, ncycle_out: 0, execution: eager, redo: true, nlim: -1, tlim: 1.e6}
scalar: {nvar: 2}
sedimentation: {radius: {}, density: {}, const-vsed: {H2O(l): -2.}}
forcing: {const-gravity: {grav1: -9.8}, diffusion: {nu_iso: 2., kappa_iso: 1.}}
"""


def start(mesh, wind=40.):
    st = []
    for n, b in enumerate(mesh.blocks):
        b.to(torch.device("cpu"))
        w = torch.zeros(b.module("hydro").buffer("D").shape, dtype=torch.float64)
        z = b.module("coord").buffer("x1v").double(); z = z - z[3] + 50.
        n3, n2, n1 = w.shape[1:]
        ph = 1.21 * torch.arange(n2).view(1, -1, 1) - .73 * torch.arange(n3).view(-1, 1, 1) + .59 * n + .007 * z / 1.
        p = 1e5 * torch.exp(-9.8 * z / (289. * 300.))
        w[kIDN] = p / (289. * 300.); w[kIPR] = p + 100. * ph.sin(); w[kIV1] = .4 * ph.cos()
        w[kIV1 + 1] = wind + .5 * (.8 * ph).sin(); w[kIV1 + 2] = .5 * wind + .3 * (.5 * ph).cos()
        w[kICY] = .01 + .0002 * ph.cos(); w[kICY + 1] = .001 + .0001 * ph.sin()
        st.append({"hydro_w": w, "scalar_r": torch.stack([.02 + .01 * ph.sin(), torch.full_like(w[0], .0625)])})
    return mesh.initialize(st)[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--noise", type=float, default=0.); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    with tempfile.NamedTemporaryFile("w", suffix=".yaml") as f:
        yaml.safe_dump(yaml.safe_load(DECK), f); f.flush()
        mesh = Mesh(MeshOptions.from_yaml(f.name))
    st = start(mesh)
    own = lambda q: q[..., 3:-3, 3:-3, 3:-3]
    E, C, dts, redo = [], [], [], []
    for n in range(1, a.steps + 1):
        dt = mesh.max_time_step(st); mesh.set_cycle(n)
        for k in range(3): mesh.forward(st, dt, k)
        if a.noise and n >= 3:
            g = torch.Generator().manual_seed(n + 100000 * a.seed)
            for s in st:
                c = s["hydro_u"][kICY + 1]
                c += a.noise * torch.rand(c.shape, generator=g, dtype=torch.float64) * (c.abs() < 1e-15)
        err = mesh.check_redo(st)
        if err: redo.append((n, err)); raise SystemExit(f"step {n} rejected: {err}")
        dts.append(float(dt))
        E.append(torch.stack([own(s["hydro_u"][kIPR]) for s in st]).clone())
        C.append(torch.stack([own(s["hydro_u"][kICY + 1]) for s in st]).clone())
    torch.save({"E": torch.stack(E), "C": torch.stack(C), "dt": dts}, a.out)
    print(f"{a.steps} steps, dt {dts[0]:.4f} to {dts[-1]:.4f} s, no rejected step")


if __name__ == "__main__": main()
```

</details>

## Trace to the changed species limit

#488 changes how the vertical column solve limits a species transfer to what the donor cell holds:

- **main:** [`vic_redistribute_impl.h:155-175`](https://github.com/chengcli/snapy/blob/1c65bf958be6d9eb056224c290fd240d528c24d2/src/implicit/vic_redistribute_impl.h#L155-L175) limits each transfer in one sweep from the bottom up.
- **#488:** [`vic_redistribute_impl.h:190-227`](https://github.com/chengcli/snapy/blob/0071d841983c70aa52d6a975c2909e2c40071575/src/implicit/vic_redistribute_impl.h#L190-L227) first limits downward transfers from the top down and counts the inflow from above. This limit sets no redo mark, as on main.

**Measured:**

1. **Swapping that block back removes the whole difference.** With main's lines in place of the new ones and nothing else changed, the #488 head matches main to the bit in energy and cloud for all 40 steps.
2. **The difference starts in the cloud row.** It is 9e-39 kg/m³ at step 2 and 2e-25 kg/m³ at step 3, while energy is still identical. Energy first differs at step 4, by 2.2e-2 J/m³.
3. **The acoustic filter is needed for the growth.** With the filter off and cfl 0.6, the two codes stay within 6.1e-9 J/m³.
4. **Changing main's start by rounding has a much smaller effect.** One-bit changes to the starting wind, cloud or pressure move main's energy by at most 3.7e-2 J/m³ within 40 steps.

**Hypotheses, not established:**

- **That main's existing sensitivity to trace cloud explains all of the 7.7 J/m³.** The random-cloud runs show that main has such a sensitivity. They do not show that the new limit changes cloud by a comparable amount. Check 1 tests this.
- **That the growth comes from the filter's donor limit** ([`acoustic_filter.h:93-99`](https://github.com/chengcli/snapy/blob/1c65bf958be6d9eb056224c290fd240d528c24d2/src/hydro/acoustic_filter.h#L93-L99), the same in both commits), where a small falling cloud share can close a cell. I have not recorded that limit in the affected cells.

## Open checks

Both are running. I will post the results as a comment.

- [ ] **1. Size.** How much cloud does the new limit change per step, compared with 1e-19 and 1e-17 kg/m³? Does a change of that size move main by about 7.7 J/m³? If it does not, the difference points to an error from the new limit.
- [ ] **2. Growth.** Does the difference level off or keep growing well past 40 steps? Steady growth would make this more urgent.

## Related

- **#469** (closed): a cloud residue of about 1e-19 closed a cell in the acoustic filter, so builds differing only in rounding drifted apart. Its fix, the 2.2e-16 floor, is in both commits here, and the sensitivity above remains with it.
- **#471** (open): tracks why the saturation write-back leaves small cloud residues instead of exact zero. This issue is about how strongly the result reacts to such residues and to the changed limit.

## Not checked

CUDA, FP32 on this deck, more than one rank, finer grids, and any effect on a production run.
