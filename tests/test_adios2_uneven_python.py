#!/usr/bin/env python3
"""Lane 5 (adios2 output): one stream per process holding several blocks.

The straka example runs two steps on two processes (gloo) with four blocks at
two per process, writing the same fields through `type: adios2` (BP5) and
`type: netcdf` side by side. Every process must write its own stream,
`straka.out0.r<process>.bp`, holding both of its blocks at their global
offsets, with the same number of committed steps on both processes, and
examples/adios2_reader.py must assemble `rho` from the two streams equal,
bitwise, to the combined NetCDF file of the same step.

The tail process of an uneven decomposition (fewer blocks than
blocks_per_process) is not built here: a Mesh always holds blocks_per_process
blocks, and bare blocks built one after another barrier once each in
initialize, so the uneven case needs lane 1's two-process harness. The sink
has no block count of its own; the step completes when lane 1's OutputStream
calls end_step after the process's real local blocks, which that lane gated.

    python tests/test_adios2_uneven_python.py --build-dir <build> --build-type release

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

    work = Path(tempfile.mkdtemp(prefix="adios2_multiblock_", dir=os.environ.get("TMPDIR", "/tmp")))
    cfg = yaml.safe_load((ROOT / "examples" / "straka.yaml").read_text())
    cfg["distribute"].update({"layout": "slab", "nb2": 4, "nb3": 1,
                              "blocks_per_process": 2, "backend": "gloo"})
    cfg["integration"].update({"nlim": 2, "tlim": 1.0e30, "ncycle_out": 1})
    cfg["outputs"] = [{"type": "adios2", "dt": 1.0e-3, "variables": ["prim"]},
                      {"type": "netcdf", "dt": 1.0e-3, "variables": ["prim"]}]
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
    steps = {}
    if not bad:
        for bp in bps:
            proc = int(Path(bp).name.split(".r")[1].split(".")[0])
            idx = json.load(open(bp[:-3] + ".index.json"))
            ranks = sorted(b["rank"] for b in idx["blocks"])
            if idx["process"] != proc or ranks != [2 * proc, 2 * proc + 1]:
                bad.append(f"r{proc}: index process {idx['process']}, block ranks {ranks}")
            with adios2.FileReader(bp) as f:
                steps[proc] = int(f.available_variables()["time"]["AvailableStepsCount"])
                info = f.all_blocks_info("rho")[steps[proc] - 1]
                starts = sorted(b["Start"] for b in info)
                if starts != [f"0,0,{64 * (2 * proc + i)}" for i in range(2)]:
                    bad.append(f"r{proc}: rho blocks in the last step at {starts}")
                if list(f.inquire_variable("rho").shape()) != [64, 1, 256]:
                    bad.append(f"r{proc}: rho shape {list(f.inquire_variable('rho').shape())}")
            print(f"r{proc}: {steps[proc]} steps, two blocks", flush=True)
        if len(set(steps.values())) != 1:
            bad.append(f"committed steps differ between the processes: {steps}")

    ncs = sorted(glob.glob(str(work / "straka.out1.?????.nc")))
    if not ncs:
        bad.append("no combined netcdf file straka.out1.NNNNN.nc")
    if not bad:
        run = adios2_reader.Run(str(work), "straka", "out0")
        if run.steps != steps[0] or len(run.blocks) != 4 or len(run.streams) != 2:
            bad.append(f"reader: steps {run.steps}, blocks {len(run.blocks)}, streams {len(run.streams)}")
        if len(ncs) != run.steps:
            bad.append(f"{len(ncs)} netcdf files for {run.steps} adios2 steps")
    if not bad:
        last = run.steps - 1
        rho = run.read("rho", last)      # [x1, x3, x2]; raises if a cell is written by no block
        t_bp = run.time(last)
        with netCDF4.Dataset(ncs[-1]) as nc:
            rho_nc = np.asarray(nc.variables["rho"][0])   # (time, x1, x3, x2)
            t_nc = float(np.asarray(nc.variables["time"][0]))
        if rho.shape != rho_nc.shape:
            bad.append(f"rho shapes adios2 {rho.shape} netcdf {rho_nc.shape}")
        elif not np.array_equal(rho, rho_nc.astype(rho.dtype)):
            d = np.abs(rho - rho_nc).max()
            bad.append(f"rho differs from the combined netcdf by {d:.3e}")
        if abs(t_bp - t_nc) > 1e-6 * max(1.0, abs(t_bp)):
            bad.append(f"step time adios2 {t_bp} netcdf {t_nc}")
        print(f"reader: rho {rho.shape} from two streams (2 + 2 blocks) equals the combined netcdf "
              f"at step {last} (t = {t_bp:g}) bitwise", flush=True)
    for b in bad:
        print("FAIL", b, flush=True)
    if not bad:
        shutil.rmtree(work, ignore_errors=True)
        print("adios2 per-process multi-block streams OK", flush=True)
    else:
        print("work dir kept:", work, flush=True)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
