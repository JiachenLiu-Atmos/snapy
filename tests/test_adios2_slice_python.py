#!/usr/bin/env python3
"""Lane 5 (adios2 output): a slice that spans blocks.

The straka example runs two steps on two processes (gloo) with four blocks in
x2 at two per process and an `x2_slice` whose planes fall in three of the four
blocks (one block holds none), writing `type: adios2` (BP5) and `type: netcdf`
side by side. On a sliced axis the stream's global extent is the number of
planes asked for, every block writes its planes at the offset of the planes
asked for below its lower edge, the block the slice misses writes nothing, and
examples/adios2_reader.py must assemble `rho` and the `x2` coordinate equal,
bitwise, to the combined NetCDF file of the same step. A second pair of entries
asks for planes that fall in process 0's blocks only: process 1 then writes no
stream at all, and the reader assembles the field from the one stream.

    python tests/test_adios2_slice_python.py --build-dir <build> --build-type release

Skips (exit 125) without ADIOS2 or NetCDF in the build, the example binary,
torchrun, or the adios2 / netCDF4 Python bindings.
"""
import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

SKIP = 125
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[0]
# straka x2 spans [0, 25.6e3) in four blocks of 6.4e3: planes in blocks 0, 1,
# 1 and 3; block 2 holds none
PLANES = [3.0e3, 8.0e3, 9.0e3, 21.0e3]
# planes in blocks 0 and 1 only: process 1 contributes nothing
NEAR = [3.0e3, 8.0e3]


def skip(why):
    print("SKIP:", why, flush=True)
    sys.exit(SKIP)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-dir", required=True)
    ap.add_argument("--build-type", default="release")
    args = ap.parse_args()
    build = Path(args.build_dir).resolve()
    cfg_h = build / "configure.h"
    text = cfg_h.read_text() if cfg_h.exists() else ""
    if "#define ADIOS2OUTPUT" not in text:
        skip("the build has no ADIOS2 output (ADIOS2=OFF)")
    if "#define NETCDFOUTPUT" not in text:
        skip("the build has no NetCDF output (NETCDF=OFF)")
    exe = build / "bin" / f"straka.{args.build_type}"
    if not exe.exists():
        skip(f"missing executable {exe} (BUILD_EXAMPLES=ON needed)")
    torchrun = shutil.which("torchrun")
    if torchrun is None:
        skip("torchrun not found in PATH")
    try:
        import adios2  # noqa: F401
        import netCDF4
        import yaml
    except ImportError as exc:
        skip(f"python module missing: {exc}")
    sys.path.insert(0, str(ROOT / "examples"))
    import adios2_reader  # noqa: E402

    work = Path(tempfile.mkdtemp(prefix="adios2_slice_", dir=os.environ.get("TMPDIR", "/tmp")))
    cfg = yaml.safe_load((ROOT / "examples" / "straka.yaml").read_text())
    cfg["distribute"].update({"layout": "slab", "nb2": 4, "nb3": 1,
                              "blocks_per_process": 2, "backend": "gloo"})
    cfg["integration"].update({"nlim": 2, "tlim": 1.0e30, "ncycle_out": 1})
    cfg["outputs"] = [{"type": "adios2", "dt": 1.0e-3, "variables": ["prim"], "x2_slice": PLANES},
                      {"type": "netcdf", "dt": 1.0e-3, "variables": ["prim"], "x2_slice": PLANES},
                      {"type": "adios2", "dt": 1.0e-3, "variables": ["prim"], "x2_slice": NEAR},
                      {"type": "netcdf", "dt": 1.0e-3, "variables": ["prim"], "x2_slice": NEAR}]
    deck = work / "straka.yaml"
    deck.write_text(yaml.safe_dump(cfg))
    cmd = [torchrun, "--standalone", "--no-python", "--nproc-per-node=2", str(exe), str(deck)]
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=work, check=True)

    bad = []
    bps = sorted(glob.glob(str(work / "straka.out0*.bp")))
    names = [Path(b).name for b in bps]
    if names != ["straka.out0.r0.bp", "straka.out0.r1.bp"]:
        bad.append(f"expected one stream per process, found {names}")
    # process 0 holds blocks 0 (one plane at 0) and 1 (two planes at 1);
    # process 1 holds block 2 (no plane: writes nothing) and 3 (one plane at 3)
    want_starts = {0: ["0,0,0", "0,0,1"], 1: ["0,0,3"]}
    want_counts = {0: ["64,1,1", "64,1,2"], 1: ["64,1,1"]}
    steps = {}
    if not bad:
        for bp in bps:
            proc = int(Path(bp).name.split(".r")[1].split(".")[0])
            idx = json.load(open(bp[:-3] + ".index.json"))
            ranks = sorted(b["rank"] for b in idx["blocks"])
            want_ranks = [0, 1] if proc == 0 else [3]
            if idx["process"] != proc or ranks != want_ranks:
                bad.append(f"r{proc}: index process {idx['process']}, block ranks {ranks}")
            if idx["variables"]["rho"]["global_shape"] != [64, 1, len(PLANES)]:
                bad.append(f"r{proc}: index global_shape {idx['variables']['rho']['global_shape']}")
            with adios2.FileReader(bp) as f:
                steps[proc] = int(f.available_variables()["time"]["AvailableStepsCount"])
                info = f.all_blocks_info("rho")[steps[proc] - 1]
                starts = sorted(b["Start"] for b in info)
                counts = sorted(b["Count"] for b in info)
                if starts != want_starts[proc] or counts != want_counts[proc]:
                    bad.append(f"r{proc}: rho blocks in the last step at {starts} counts {counts}")
                if list(f.inquire_variable("rho").shape()) != [64, 1, len(PLANES)]:
                    bad.append(f"r{proc}: rho shape {list(f.inquire_variable('rho').shape())}")
                if list(f.inquire_variable("x2").shape()) != [len(PLANES)]:
                    bad.append(f"r{proc}: x2 shape {list(f.inquire_variable('x2').shape())}")
            print(f"r{proc}: {steps[proc]} steps, blocks at {starts}", flush=True)
        if len(set(steps.values())) != 1:
            bad.append(f"committed steps differ between the processes: {steps}")

    ncs = sorted(glob.glob(str(work / "straka.out1.?????.nc")))
    if not ncs:
        bad.append("no combined netcdf file straka.out1.NNNNN.nc")
    if not bad:
        run = adios2_reader.Run(str(work), "straka", "out0")
        if run.steps != steps[0] or len(run.blocks) != 3 or len(run.streams) != 2:
            bad.append(f"reader: steps {run.steps}, blocks {len(run.blocks)}, streams {len(run.streams)}")
        if len(ncs) != run.steps:
            bad.append(f"{len(ncs)} netcdf files for {run.steps} adios2 steps")
    if not bad:
        last = run.steps - 1
        rho = run.read("rho", last)      # [x1, x3, x2]; raises if a plane is written by no block
        x2 = run.read("x2", last)
        t_bp = run.time(last)
        with netCDF4.Dataset(ncs[-1]) as nc:
            rho_nc = np.asarray(nc.variables["rho"][0])   # (time, x1, x3, x2)
            x2_nc = np.asarray(nc.variables["x2"][:])
            t_nc = float(np.asarray(nc.variables["time"][0]))
        if rho.shape != rho_nc.shape or rho.shape[-1] != len(PLANES):
            bad.append(f"rho shapes adios2 {rho.shape} netcdf {rho_nc.shape}")
        elif not np.array_equal(rho, rho_nc.astype(rho.dtype)):
            d = np.abs(rho - rho_nc).max()
            bad.append(f"rho differs from the combined netcdf by {d:.3e}")
        if x2.shape != x2_nc.shape or not np.array_equal(x2, x2_nc.astype(x2.dtype)):
            bad.append(f"x2 adios2 {x2} netcdf {x2_nc}")
        if abs(t_bp - t_nc) > 1e-6 * max(1.0, abs(t_bp)):
            bad.append(f"step time adios2 {t_bp} netcdf {t_nc}")
        print(f"reader: rho {rho.shape} from three blocks over two streams equals the combined "
              f"netcdf at step {last} (t = {t_bp:g}) bitwise; x2 = {x2.tolist()}", flush=True)

    # the near planes: process 1 holds no plane on any of its blocks and writes
    # no stream; the reader assembles the field from process 0's stream alone
    near_bps = [Path(b).name for b in sorted(glob.glob(str(work / "straka.out2*.bp")))]
    if near_bps != ["straka.out2.r0.bp"]:
        bad.append(f"near planes: expected process 0's stream only, found {near_bps}")
    near_ncs = sorted(glob.glob(str(work / "straka.out3.?????.nc")))
    if not near_ncs:
        bad.append("no combined netcdf file straka.out3.NNNNN.nc")
    if not bad:
        near = adios2_reader.Run(str(work), "straka", "out2")
        if len(near.streams) != 1 or len(near.blocks) != 2 or near.steps != steps[0]:
            bad.append(f"near reader: streams {len(near.streams)}, blocks {len(near.blocks)}, "
                       f"steps {near.steps}")
    if not bad:
        last = near.steps - 1
        rho = near.read("rho", last)
        x2 = near.read("x2", last)
        with netCDF4.Dataset(near_ncs[-1]) as nc:
            rho_nc = np.asarray(nc.variables["rho"][0])
            x2_nc = np.asarray(nc.variables["x2"][:])
        if rho.shape != rho_nc.shape or rho.shape[-1] != len(NEAR):
            bad.append(f"near rho shapes adios2 {rho.shape} netcdf {rho_nc.shape}")
        elif not np.array_equal(rho, rho_nc.astype(rho.dtype)):
            bad.append(f"near rho differs from the combined netcdf by {np.abs(rho - rho_nc).max():.3e}")
        if x2.shape != x2_nc.shape or not np.array_equal(x2, x2_nc.astype(x2.dtype)):
            bad.append(f"near x2 adios2 {x2} netcdf {x2_nc}")
        print(f"reader: rho {rho.shape} from process 0's stream alone (process 1 wrote none) "
              f"equals the combined netcdf bitwise; x2 = {x2.tolist()}", flush=True)
    for b in bad:
        print("FAIL", b, flush=True)
    if not bad:
        shutil.rmtree(work, ignore_errors=True)
        print("adios2 block-spanning slice OK", flush=True)
    else:
        print("work dir kept:", work, flush=True)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
