#!/usr/bin/env python3
"""Follow a running SNAPy `adios2` output with `engine: SST` (CANOE-114).

The writer opens one SST stream per process, `<basename>.<fileid>[.r<process>].bp`,
with RendezvousReaderCount 0, so a reader may attach late and a slow reader
cannot stall the model (QueueLimit 3, Discard). This reader attaches to every
process stream (listed from the `.index.json` files when the writer has
committed a step, else the stream names themselves), steps them in lockstep
and prints, per step, the time and the min/max of every cell field assembled
over the blocks of every stream (face axis on the cubed sphere). It ends when
the writer closes its streams.

    python examples/adios2_sst_reader.py <dir> <basename> <fileid> [--timeout 60] [--steps N]

The same layout rules as examples/adios2_reader.py apply: the ADIOS2 step is
the time axis, every global variable carries its shape, and each block of a
step carries its own start and count (the step's block metadata, so a late
reader needs no attribute). The reader needs the adios2 Python bindings of the
same ADIOS2 version as the writer: BP5 files read across versions, an SST
stream does not.
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np

try:
    import adios2
except ImportError as exc:  # pragma: no cover
    raise SystemExit("adios2_sst_reader needs the adios2 Python bindings: " + str(exc))


def stream_paths(directory, basename, fileid):
    """the process stream paths: from the index files the writer puts beside
    each stream after its first step, else the stream names themselves (a
    reader attached before the first step committed)"""
    idx = sorted(glob.glob(os.path.join(directory, f"{basename}.{fileid}*.index.json")))
    if idx:
        out = []
        for p in idx:
            with open(p) as f:
                meta = json.load(f)
            s = meta["stream"]
            out.append(s if os.path.isabs(s) else os.path.join(directory, os.path.basename(s)))
        return out
    procs = sorted(glob.glob(os.path.join(directory, f"{basename}.{fileid}.r*.bp.sst")))
    return [r[:-4] for r in procs] or [os.path.join(directory, f"{basename}.{fileid}.bp")]


def ints(seq):
    if isinstance(seq, str):
        return [int(x) for x in seq.strip("{}[] ").replace(",", " ").split()]
    return [int(x) for x in seq]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("directory"); ap.add_argument("basename"); ap.add_argument("fileid")
    ap.add_argument("--timeout", type=float, default=60.0, help="seconds to wait for a step before giving up")
    ap.add_argument("--steps", type=int, default=0, help="stop after this many steps (0: until the writer closes)")
    args = ap.parse_args(argv)

    paths = stream_paths(args.directory, args.basename, args.fileid)
    adios = adios2.Adios()
    streams = []
    for i, p in enumerate(paths):
        io = adios.declare_io(f"sst_reader_{i}")
        io.set_engine("SST")
        streams.append(adios2.Stream(io, p, "r"))
    print(f"attached to {len(streams)} SST stream(s): {[os.path.basename(p) for p in paths]}", flush=True)

    nsteps = 0
    t0 = time.time()
    while True:
        status = [s.begin_step(timeout=args.timeout) for s in streams]
        ok = [st == adios2.bindings.StepStatus.OK for st in status]
        if not all(ok):
            if any(ok):
                print("streams out of lockstep, stopping:", [str(st) for st in status], flush=True)
            break
        # assemble every variable with a global shape from the blocks of every stream
        names = sorted(n for n in streams[0].available_variables()
                       if n not in ("time", "file_number", "x1", "x2", "x3", "lon", "lat"))
        t = float(np.asarray(streams[0].read(streams[0].inquire_variable("time"))).ravel()[0])
        line = [f"step {nsteps} time {t:g}"]
        for name in names:
            full = None
            for s in streams:
                var = s.inquire_variable(name)
                shape = [int(x) for x in var.shape()]
                if not shape:
                    break  # block-local variable
                for b in s.engine.blocks_info(name, s.current_step()):
                    start, count = ints(b["Start"]), ints(b["Count"])
                    data = np.asarray(s.read(var, start, count)).reshape(count)
                    if full is None:
                        full = np.zeros(shape, dtype=data.dtype)
                    full[tuple(slice(a, a + c) for a, c in zip(start, count))] = data
            if full is not None:
                line.append(f"{name} min {full.min():.6g} max {full.max():.6g}")
        for s in streams:
            s.end_step()
        nsteps += 1
        print("  ".join(line) + f"  ({time.time() - t0:.1f} s)", flush=True)
        if args.steps and nsteps >= args.steps:
            break
    for s in streams:
        s.close()
    print(f"SST_READER_DONE steps {nsteps}", flush=True)
    return 0 if nsteps > 0 else 1


if __name__ == "__main__":
    sys.exit(main())
