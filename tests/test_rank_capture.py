"""P1: the ranks of a process group run their stages as CUDA graphs, bitwise
to eager ranks.

An exchange inside a stage meets the other ranks at the communicator once per
stage, whether a rank replays, runs eagerly or captures. A capture is five
passes over its segment (three warm-ups, the capture, the replay), so its
first four reach no other rank: their results are thrown away, and an
exchange with another rank fills its receive buffers with this block's own
packed cells instead (in_capture_rehearsal). Only the replay talks. Each rank
therefore captures when it must, and no rank waits for another's capture. A
capture that did talk would leave the ranks waiting on each other at their
exchanges, so every arm runs under a timeout.

Arms, each two ranks under torchrun unless it says otherwise (UCX, the ranks
spread over the CUDA devices), graph against eager, FP64 unless noted, bitwise on every
rank after NSTEPS steps with dt changing every step:

  plume     a periodic Cartesian slab split along x2, one block per rank, with
            a user TorchScript stage forcing (an eager segment between two
            graphs): the layout of the downward compressible plume
  co4       conversion-order 4, strict: the hydro step exchanges primitive
            ghosts across the rank seam inside the stage, a cut whose host
            step is the communicator
  co4x2     the same with two blocks per rank: one cut meets the same-process
            rendezvous and the communicator
  sphere    a six-panel cubed sphere, three panels per rank, strict: the panel
            seam exchanges of the stage across the ranks, with diffusion (its
            seam fluxes) and with rank 0 alone recapturing
  sphere-overlap
            FP32 perturbations with the vertical sweep between panel posts
            and waits, compared to eager with the same automatic placement
  sphere4   the sphere with every panel split in four, on four ranks of six
            blocks. Two ranks each hold half of one panel. The host step
            posts both directions before waiting because one rank's x2
            seam can meet another rank's x3 seam.
  bare      co4 with a bare MeshBlock per rank (no Mesh), whose stage begins
            with its own ghost exchange
  bump      co4 and co4x2, rank 0 alone bumps its configuration generation
            after two steps: it recaptures while rank 1 replays
  mixed     co4, rank 1 runs execution: eager: rank 0 captures and replays
            against an eager rank
  x1        co4 split along x1 as well (layout cubed, nb1 = 2, nb2 = 2, two
            blocks per rank): an x1 split is not cut yet (P2, P3), its relays
            talk to the other rank inside the stage, so every block refuses
            capture with the x1-split reason under cuda-graph and auto, runs
            eager (bitwise to eager), and strict raises. The pz > 1 refusal
            is what keeps those relays out of a rehearsal
  cpu       the plume arm on CPU ranks (Gloo), execution: auto: eager

  python test_rank_capture.py
"""
import argparse
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cuda_build import build_has_cuda, skip  # noqa: E402

NSTEPS = 4
TIMEOUT = 900  # seconds per torchrun: a hang fails here
FORCING = "a user TorchScript stage forcing is set"


class _TopCooling(torch.nn.Module):
    """Removes energy from the top layer, a Gaussian in x2 (plume_down.py)."""

    def forward(
        self, var: Dict[str, torch.Tensor], dt: float, stage: int
    ) -> Dict[str, torch.Tensor]:
        du = torch.zeros_like(var["hydro_u"])
        x2 = var["coord.x2v"].unsqueeze(0)
        flux = 20.0 * torch.exp(-(x2 - 6400.0).square() / (2 * 900.0**2))
        du[4, :, :, -4] = -dt * flux / var["coord.dx1f"][-4]
        return {"hydro_du": du}


def cartesian_deck(case, execution, strict, nb2, nb1=1):
    plume = case == "plume"
    walls = "periodic" if plume else "reflecting"
    d = {
        "geometry": {"type": "cartesian",
                     "bounds": {"x1min": 0.0, "x1max": 6400.0, "x2min": 0.0,
                                "x2max": 12800.0, "x3min": 0.0,
                                "x3max": 3200.0 if plume else 1.0},
                     "cells": {"nx1": 32, "nx2": 64, "nx3": 8 if plume else 1,
                               "nghost": 3}},
        "distribute": {"layout": "cubed" if nb1 > 1 else "slab", "nb1": nb1,
                       "nb2": nb2, "nb3": 1, "verbose": False},
        "boundary-condition": {"external": {
            "x1-inner": "reflecting", "x1-outer": "reflecting",
            "x2-inner": walls, "x2-outer": walls,
            "x3-inner": walls, "x3-outer": walls}},
        "integration": {"type": "rk3", "cfl": 0.45, "implicit-scheme": 0,
                        "nlim": 1, "ncycle_out": 0, "redo": False,
                        "execution": execution, "execution-strict": strict},
        "forcing": {"const-gravity": {"grav1": -9.8}},
    }
    if plume:
        d["dynamics"] = {
            "equation-of-state": {"type": "ideal-gas", "gammad": 1.4,
                                  "weight": 29.0e-3, "limiter": False,
                                  "density-floor": 1.0e-10,
                                  "pressure-floor": 1.0e-10},
            "reconstruct": {
                "vertical": {"type": "wenoz", "scale": True, "shock": True},
                "horizontal": {"type": "wenoz", "scale": True, "shock": True}},
            "riemann-solver": {"type": "lmars"}}
    else:
        d["reference-state"] = {"Tref": 0.0, "Pref": 1.0e5}
        d["species"] = [{"name": "dry", "cv_R": 2.5,
                         "composition": {"O": 0.4200039819342909,
                                         "N": 1.560014790041652, "Ar": 0.01}}]
        d["dynamics"] = {
            "precision": "float64", "anomaly": True, "perturbation-flux": True,
            "conversion-order": 4,
            "equation-of-state": {"type": "ideal-moist", "limiter": False,
                                  "density-floor": 1.0e-10,
                                  "pressure-floor": 1.0e-10},
            "reconstruct": {
                "vertical": {"type": "weno5", "scale": False, "shock": False},
                "horizontal": {"type": "weno5", "scale": False, "shock": False}},
            "riemann-solver": {"type": "hllc"}}
    return d


class _Bare:
    """A bare MeshBlock with the calls of a one-block Mesh."""

    def __init__(self, block):
        self.blocks = [block]

    def to(self, device):
        self.blocks[0].to(device)

    def initialize(self, mvars):
        state, time = self.blocks[0].initialize(mvars[0])
        return [state], time

    def max_time_step(self, mvars):
        return self.blocks[0].max_time_step(mvars[0])

    def forward(self, mvars, dt, stage):
        self.blocks[0].forward(mvars[0], dt, stage)

    def execution_report(self):
        return self.blocks[0].execution_report()


def build(a, execution):
    """This rank's Mesh and variables, on its device."""
    import snapy
    from snapy import Mesh, MeshBlock, MeshBlockOptions, MeshOptions, kIDN, kIPR

    # the ranks spread over the devices; LayoutOptions reads DEVICE_ID
    device = torch.device("cpu")
    if os.environ.get("DEVICE") == "cuda":
        device = torch.device(
            "cuda", int(os.environ["LOCAL_RANK"]) % torch.cuda.device_count())
        os.environ["DEVICE_ID"] = str(device.index)
    sphere = a.case.startswith("sphere")
    if sphere:
        from test_cubed_sphere_capture import NX, deck as sphere_deck
        cfg = sphere_deck(execution, a.strict, False, False)
        cfg["distribute"].update(blocks_per_process=a.bpp, nb2=a.split, nb3=a.split)
        if a.case == "sphere-diffusion":
            cfg["forcing"]["diffusion"] = {"nu_iso": 1.0e5, "kappa_iso": 2.0e5}
        if a.case == "sphere-overlap":
            cfg["dynamics"].update(precision="float32", perturbation=True)
            cfg["dynamics"]["reference-column"] = {
                "pressure": 1.0e5, "temperature": [280.0]}
    else:
        cfg = cartesian_deck(a.case, execution, a.strict,
                             a.nranks * a.bpp // a.nb1, a.nb1)
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
        yaml.safe_dump(cfg, f)
    try:
        if a.bare:
            mesh = _Bare(MeshBlock(MeshBlockOptions.from_yaml(f.name)))
        else:
            opts = MeshOptions.from_yaml(f.name)
            opts.blocks_per_process(a.bpp)
            if sphere:
                opts.set_local_horizontal_cells(NX // a.split, NX // a.split)
            mesh = Mesh(opts)
    finally:
        os.unlink(f.name)
    mesh.to(device)
    mvars = []
    for b in mesh.blocks:
        coord = b.module("coord")
        w = dict(b.named_buffers())["hydro.D"].double().clone().zero_()
        if sphere:
            beta, alpha = torch.meshgrid(coord.buffer("x3v").double(),
                                         coord.buffer("x2v").double(), indexing="ij")
            layout = b.get_layout()
            face = int(layout.loc_of(layout.options.rank())[2])
            lon, lat = snapy.coord.cs_ab_to_lonlat(
                snapy.coord.get_cs_face_name(face), alpha, beta)
            z = coord.buffer("x1v").double().view(1, 1, -1) - 6.371e6
            temp = 280.0 + (2.0 * torch.exp(-(((lon - 0.3) / 0.2) ** 2 + (lat / 0.2) ** 2))
                            ).unsqueeze(-1)
            pres = 1.0e5 * torch.exp(-9.8 * z / (287.0 * 280.0)) + 0.0 * temp
            w[kIDN] = pres / (287.0 * temp)
            w[kIPR] = pres
        else:
            z = coord.buffer("x1v").double().view(1, 1, -1)
            x = coord.buffer("x2v").double().view(1, -1, 1)
            w[kIDN] = 1.2 * torch.exp(-z / 8000.0) + 0.0 * x
            w[kIPR] = 1.0e5 * torch.exp(-z / 8000.0) * (1.0 + 0.02 * torch.exp(
                -((x - 6400.0) ** 2 + (z - 2000.0) ** 2) / 1.0e6))
        mvars.append({"hydro_w": w})
    if a.case == "plume":
        path = os.path.join(a.out, f"cooling_{a.tag}_{execution}_{a.rank}.pt")
        torch.jit.script(_TopCooling().eval()).save(path)
        mesh.set_user_stage_forcings([path])
    mvars, _ = mesh.initialize(mvars)
    return mesh, mvars


def worker(a):
    a.rank = int(os.environ.get("RANK", "0"))
    execution = "eager" if a.rank == a.eager_rank else a.execution
    mesh, mvars = build(a, execution)
    if a.case.startswith("sphere") and a.nranks == 2 and a.split == 1:
        dtype = torch.float32 if a.case == "sphere-overlap" else torch.float64
        assert all(v["hydro_u"].dtype == dtype for v in mvars)
        layouts = [b.get_layout() for b in mesh.blocks]
        panels = [lo.loc_of(lo.options.rank())[2] for lo in layouts]
        assert panels == [[0, 1, 3], [2, 4, 5]][a.rank], (a.rank, panels)
    nstage = len(mesh.blocks[0].module("intg").stages)
    dt0 = mesh.max_time_step(mvars)  # one allreduce: the same on every rank
    for n in range(NSTEPS):
        if n == 2 and a.rank == a.bump_rank:
            mesh.blocks[0].bump_config_generation()
        dt = 0.3 * dt0 * (1.0 + 0.05 * n)
        for s in range(nstage):
            mesh.forward(mvars, dt, s)
    torch.save(
        {"u": [v["hydro_u"].cpu() for v in mvars],
         "report": dict(mesh.execution_report()),
         "reasons": [list(b.execution_capability(v)["eager_reasons"])
                     for b, v in zip(mesh.blocks, mvars)]},
        os.path.join(a.out, f"{a.tag}_{a.rank}.pt"))
    print(f"rank {a.rank} {a.tag}: {dict(mesh.execution_report())}", flush=True)
    return 0


def kill_tree(pid):
    """Kills a process and its descendants (torchrun starts each rank in a
    session of its own, so a process-group kill would miss them)."""
    children = subprocess.run(["pgrep", "-P", str(pid)], text=True,
                              stdout=subprocess.PIPE).stdout.split()
    for child in children:
        kill_tree(int(child))
    try:
        os.kill(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def launch(out, tag, case, execution, strict=False, bpp=1, device="cuda",
           eager_rank=-1, bump_rank=-1, bare=False, nranks=2, split=1,
           nb1=1, timeout=TIMEOUT, refusal=None):
    """Runs one arm on `nranks` ranks; returns each rank's saved result.
    With `refusal`, the ranks must exit with an error that names it (a strict
    refusal) and the torchrun output is returned instead."""
    env = os.environ.copy()
    env["DEVICE"] = device
    env["BACKEND"] = "ucx" if device == "cuda" else "gloo"
    env.pop("DEVICE_ID", None)  # the worker spreads the ranks over the devices
    args = [str(Path(__file__).resolve()),
            "--worker", "--out", out, "--tag", tag, "--case", case,
            "--execution", execution, "--bpp", str(bpp),
            "--nranks", str(nranks), "--split", str(split), "--nb1", str(nb1),
            "--eager-rank", str(eager_rank), "--bump-rank", str(bump_rank)]
    if strict:
        args.append("--strict")
    if bare:
        args.append("--bare")
    print("+", " ".join(args[1:]), flush=True)
    for attempt in range(3):
        # a free port now; another process may take it before torchrun binds
        cmd = [shutil.which("torchrun"), f"--master-port={free_port()}",
               f"--nproc-per-node={nranks}"] + args
        proc = subprocess.Popen(cmd, env=env, text=True,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        try:
            stdout, _ = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            kill_tree(proc.pid)  # torchrun and its ranks, which hold the pipe
            proc.communicate()
            raise AssertionError(
                f"{tag}: the ranks did not finish within {timeout} s: they hung "
                "(their in-stage exchanges never met)") from None
        if proc.returncode == 0 or "EADDRINUSE" not in stdout:
            break
    if refusal is not None:
        assert proc.returncode != 0 and refusal in stdout, (
            tag, "the ranks should have refused:", refusal, proc.returncode,
            stdout[-2000:])
        return stdout
    print("\n".join(line for line in stdout.splitlines()
                    if line.startswith(("rank ", "[W")) or proc.returncode),
          flush=True)
    assert proc.returncode == 0, (tag, "torchrun exited with", proc.returncode)
    return [torch.load(os.path.join(out, f"{tag}_{r}.pt")) for r in range(nranks)]


def assert_bitwise(graph, eager, tag):
    assert len(graph) == len(eager), tag
    for r in range(len(graph)):
        assert len(graph[r]["u"]) == len(eager[r]["u"]), (tag, r)
        for i, (g, e) in enumerate(zip(graph[r]["u"], eager[r]["u"])):
            assert torch.isfinite(e).all(), (tag, "rank", r, "block", i)
            assert torch.equal(g, e), (tag, "rank", r, "block", i,
                                       (g - e).abs().max().item())


def check_sphere_overlap(out):
    # Only rank 0 recaptures. Its rehearsals must never post to rank 1.
    eager = launch(out, "fp32_eager", "sphere-overlap", "eager", bpp=3)
    graph = launch(out, "fp32_graph", "sphere-overlap", "cuda-graph", strict=True,
                   bpp=3, bump_rank=0)
    assert_bitwise(graph, eager, "sphere-overlap")
    for rank, g in enumerate(graph):
        rep = g["report"]
        assert rep["eager"] == 0 and rep["cuts"] > 0, (rank, rep)
        assert rep["captures"] == (18 if rank == 0 else 9), (rank, rep)
        assert rep["replays"] == 9 * NSTEPS, (rank, rep)
    print("sphere-overlap: grouped FP32 with one rank recapturing, bitwise", flush=True)


def check_cuda(out):
    nstages = 3 * NSTEPS

    # plume: graphs around the eager user forcing
    eager = launch(out, "plume_eager", "plume", "eager")
    graph = launch(out, "plume_graph", "plume", "cuda-graph")
    assert_bitwise(graph, eager, "plume")
    for r in range(2):
        rep, why = graph[r]["report"], graph[r]["reasons"]
        assert why == [[FORCING]], (r, why)
        # the two graph segments of each of the three stages, captured once
        assert rep["captures"] == 6 and rep["replays"] == 2 * nstages, (r, rep)
        assert eager[r]["report"]["captures"] == 0, (r, eager[r]["report"])
    print("plume: two ranks capture around the user forcing, bitwise", flush=True)

    # co4: the in-stage exchange across the rank seam is a cut
    co4_eager = launch(out, "co4_eager", "co4", "eager")
    graph = launch(out, "co4_graph", "co4", "cuda-graph", strict=True)
    assert_bitwise(graph, co4_eager, "co4")
    plain = [g["report"] for g in graph]
    for r, rep in enumerate(plain):
        assert graph[r]["reasons"] == [[]], (r, graph[r]["reasons"])
        assert rep["captures"] == 3 and rep["eager"] == 0, (r, rep)
        assert rep["cuts"] > 0 and rep["replays"] == nstages, (r, rep)
    print("co4: the cut at the rank seam replays, bitwise", flush=True)

    # co4x2: same-process rendezvous and communicator in one cut
    eager = launch(out, "co4x2_eager", "co4", "eager", bpp=2)
    graph = launch(out, "co4x2_graph", "co4", "cuda-graph", strict=True, bpp=2)
    assert_bitwise(graph, eager, "co4x2")
    plain2 = [g["report"] for g in graph]
    for r, rep in enumerate(plain2):
        assert rep["captures"] == 6 and rep["eager"] == 0, (r, rep)
        assert rep["cuts"] > 0 and rep["seam_replays"] > 0, (r, rep)
    print("co4x2: two blocks per rank, bitwise", flush=True)

    # sphere: three panels per rank; rank 0 alone recaptures after two steps
    eager = launch(out, "sphere_eager", "sphere", "eager", bpp=3, bump_rank=0)
    graph = launch(out, "sphere_graph", "sphere", "cuda-graph", strict=True,
                   bpp=3, bump_rank=0)
    assert_bitwise(graph, eager, "sphere")
    rep = [g["report"] for g in graph]
    for r in range(2):
        assert rep[r]["eager"] == 0 and rep[r]["cuts"] > 0, (r, rep[r])
    assert rep[1]["captures"] == 9 and rep[0]["captures"] == 18, rep
    print("sphere: a cubed sphere on two ranks, one recapturing, bitwise", flush=True)

    check_sphere_overlap(out)

    # sphere-diffusion: the seam fluxes of the diffusion across the ranks
    eager = launch(out, "sphered_eager", "sphere-diffusion", "eager", bpp=3,
                   bump_rank=0)
    graph = launch(out, "sphered_graph", "sphere-diffusion", "cuda-graph",
                   bpp=3, bump_rank=0)
    assert_bitwise(graph, eager, "sphere-diffusion")
    for r in range(2):
        rep = graph[r]["report"]
        assert rep["captures"] > 0 and rep["eager"] == 0, (r, rep, graph[r]["reasons"])
    print("sphere-diffusion: diffusion seam fluxes across two ranks, bitwise",
          flush=True)

    # sphere4: 24 blocks on four ranks, two of them sharing a panel
    eager = launch(out, "sphere4_eager", "sphere", "eager", bpp=6, nranks=4, split=2)
    graph = launch(out, "sphere4_graph", "sphere", "cuda-graph", strict=True,
                   bpp=6, nranks=4, split=2)
    assert_bitwise(graph, eager, "sphere4")
    for r in range(4):
        rep = graph[r]["report"]
        assert rep["captures"] == 18 and rep["eager"] == 0 and rep["cuts"] > 0, (r, rep)
    print("sphere4: split panels on four ranks, bitwise", flush=True)

    # bare: a MeshBlock per rank
    eager = launch(out, "bare_eager", "co4", "eager", bare=True)
    graph = launch(out, "bare_graph", "co4", "cuda-graph", strict=True, bare=True)
    assert_bitwise(graph, eager, "bare")
    for r in range(2):
        rep = graph[r]["report"]
        assert rep["captures"] == 3 and rep["eager"] == 0, (r, rep)
        assert rep["cuts"] > 0, (r, rep)
    print("bare: a MeshBlock per rank, bitwise", flush=True)

    # bump: rank 0 recaptures its stages while rank 1 replays its own
    eager = launch(out, "bump_eager", "co4", "eager", bump_rank=0)
    graph = launch(out, "bump_graph", "co4", "cuda-graph", strict=True, bump_rank=0)
    assert_bitwise(graph, eager, "bump")
    assert graph[0]["report"]["captures"] == 2 * plain[0]["captures"], graph[0]["report"]
    assert graph[1]["report"]["captures"] == plain[1]["captures"], graph[1]["report"]
    eager = launch(out, "bump2_eager", "co4", "eager", bpp=2, bump_rank=0)
    graph = launch(out, "bump2_graph", "co4", "cuda-graph", strict=True, bpp=2,
                   bump_rank=0)
    assert_bitwise(graph, eager, "bump2")
    assert graph[0]["report"]["captures"] == 2 * plain2[0]["captures"], graph[0]["report"]
    assert graph[1]["report"]["captures"] == plain2[1]["captures"], graph[1]["report"]
    print("bump: one rank recaptures against a replaying rank, bitwise", flush=True)

    # mixed: rank 0 captures and replays against an eager rank 1
    graph = launch(out, "mixed_graph", "co4", "cuda-graph", eager_rank=1)
    assert_bitwise(graph, co4_eager, "mixed")
    rep = [g["report"] for g in graph]
    assert rep[0]["captures"] == 3 and rep[0]["eager"] == 0, rep[0]
    assert rep[1]["captures"] == 0 and rep[1]["eager"] == nstages, rep[1]
    assert graph[0]["reasons"] == [[]], graph[0]["reasons"]
    print("mixed: a capturing rank against an eager rank, bitwise", flush=True)

    # x1: an x1 split is not cut yet; its relays (gather_x1, the anchors) talk
    # to the other rank inside the stage with no rehearsal branch, so the
    # pz > 1 refusal must hold on every block, under cuda-graph and auto
    x1 = "an x1 split (pz > 1)"
    eager = launch(out, "x1_eager", "co4", "eager", bpp=2, nb1=2)
    for execution in ("cuda-graph", "auto"):
        run = launch(out, f"x1_{execution}", "co4", execution, bpp=2, nb1=2)
        assert_bitwise(run, eager, f"x1 {execution}")
        for r in range(2):
            rep, why = run[r]["report"], run[r]["reasons"]
            assert len(why) == 2 and all(
                len(w) == 1 and w[0].startswith(x1) for w in why), (r, why)
            assert rep["captures"] == 0 and rep["replays"] == 0, (r, rep)
            assert rep["eager"] == 2 * nstages, (r, rep)
    launch(out, "x1_strict", "co4", "cuda-graph", strict=True, bpp=2, nb1=2,
           timeout=300, refusal="integration/execution-strict")
    print("x1: an x1 split refuses capture on every rank, eager bitwise, "
          "strict raises", flush=True)


def check_cpu(out):
    auto = launch(out, "cpu_auto", "plume", "auto", device="cpu")
    eager = launch(out, "cpu_eager", "plume", "eager", device="cpu")
    assert_bitwise(auto, eager, "cpu")
    for r in range(2):
        assert auto[r]["report"]["captures"] == 0, (r, auto[r]["report"])
    print("cpu: CPU ranks run eager", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--worker", action="store_true")
    p.add_argument("--out")
    p.add_argument("--tag")
    p.add_argument("--case")
    p.add_argument("--execution")
    p.add_argument("--strict", action="store_true")
    p.add_argument("--bare", action="store_true")
    p.add_argument("--bpp", type=int, default=1)
    p.add_argument("--nranks", type=int, default=2)
    p.add_argument("--split", type=int, default=1)
    p.add_argument("--nb1", type=int, default=1)
    p.add_argument("--eager-rank", type=int, default=-1)
    p.add_argument("--bump-rank", type=int, default=-1)
    p.add_argument("--arms", default="cpu,cuda")
    a = p.parse_args()
    if a.worker:
        return worker(a)

    if shutil.which("torchrun") is None:
        skip("torchrun not found")
    arms = a.arms.split(",")
    cuda = "cuda" in arms and build_has_cuda()
    if cuda:
        from run_exchange_backend import commux_has_cuda_support
        cuda = commux_has_cuda_support()
    with tempfile.TemporaryDirectory() as out:
        if "cpu" in arms:
            check_cpu(out)
        if cuda:
            check_cuda(out)
    if "cuda" in arms and not cuda:
        skip("the CUDA arms need a CUDA build and a commux with CUDA support")
    print("PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
