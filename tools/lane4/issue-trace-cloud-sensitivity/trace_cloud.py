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
