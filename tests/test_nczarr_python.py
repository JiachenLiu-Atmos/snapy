#!/usr/bin/env python3
"""Lane 2 (nczarr output): per-block Zarr v2 stores, read without netCDF-C.

Each case runs an example with `type: nczarr` and `type: netcdf, combine:
false` side by side at float32, so every block writes one store and one
NetCDF file per step. zarr-python (>= 3) and xarray (engine zarr) open every
store, and every variable, coordinate and the time must equal the block's
NetCDF file bit for bit; the stores are Zarr v2, carry `_ARRAY_DIMENSIONS`
and the units/long_name of the NetCDF variables, and chunk each field as
(1, nx1, <= 256, <= 256) (CANOE-115). A store holds the same variables as its
NetCDF file, no more and no fewer. Nothing is combined (CANOE-118).

  slab     straka, two processes with two blocks each (x2 split in four)
  wide     straka, one block 600 cells wide in x2 (chunks capped at 256)
  sphere   shallow_splash_mesh6, one process with the six panels
  slices   3-D straka, one process with four blocks in x2: x1, x2, x3 and
           x1+x2 slices, one nczarr and one netcdf entry each; a block that
           holds none of the x2 slices writes neither
  split    the same slices with the blocks split in x1 and x2 (two by two), so
           the upper blocks hold none of the x1 slices
  paths    a run directory and a deck name with '%20', '%' and a space write
           as usual; one with '#' is refused by name before anything is
           written, while a netcdf entry still writes there (#466)

A stale store left at the first step's path (a crashed run) is replaced as a
whole, so a reader sees only the new variables.

The runs use the device in DEVICE (cpu when unset) and the process-group
backend of that device: gloo on cpu, ucx on cuda (gloo carries cpu tensors
only). On cuda without ucx (the build's USE_UCX and commux's CUDA library) the
two-process slab case is skipped by name and the test exits 125.

On a machine with one GPU set DEVICE_ID=0: without it each process takes the
GPU of its local rank, and the slab case fails on cuda:1 with "invalid device
ordinal". With it both processes share cuda:0.

    DEVICE=cuda DEVICE_ID=0 ctest -R '^test_nczarr_python$'

    python tests/test_nczarr_python.py --build-dir <build> --build-type release

Skips (exit 125) without NCZarr in the build, the example binaries, torchrun,
or zarr / xarray / netCDF4.
"""
import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

SKIP = 125
ROOT = Path(__file__).resolve().parents[1]


def skip(why):
    print("SKIP:", why, flush=True)
    sys.exit(SKIP)


def commux_has_cuda_support():
    # as tests/run_exchange_backend.py: commux's CUDA library, linked to c10_cuda
    try:
        import commux
    except Exception:
        return False
    lib = Path(commux.__file__).resolve().parent / "lib" / "libcommux_cuda.so"
    if not lib.exists():
        return False
    out = subprocess.run(["readelf", "-d", str(lib)], text=True, check=False,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    return out.returncode == 0 and "libc10_cuda" in out.stdout


def launch(name, exe, torchrun, deck, edit, nproc, work, device, backend,
           selections=({},), types=("nczarr", "netcdf"), dirname=None, stem="case",
           stale=False, **kwargs):
    """Run `deck` for two steps in a directory of its own, with an entry of each of
    `types` for every selection (the slice keys of an output entry)."""
    import yaml

    cfg = yaml.safe_load((ROOT / "examples" / deck).read_text())
    edit(cfg)
    cfg["distribute"]["backend"] = backend
    cfg["integration"].update({"nlim": 2, "tlim": 1.0e30, "ncycle_out": 1})
    cfg["output_dir"] = "."
    cfg["outputs"] = []
    for selection in selections:
        for kind in types:
            entry = {"type": kind, "dt": 1.0e-3, "variables": ["prim"], **selection}
            if kind == "netcdf":
                entry["combine"] = False
            cfg["outputs"].append(entry)
    case = work / (dirname or name)
    case.mkdir()
    (case / f"{stem}.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    if stale:
        # a stale store at the first step's path, as a crashed run would leave it
        old = case / f"{stem}.block0.out0.00000.zarr" / "stale"
        old.mkdir(parents=True)
        (old / ".zarray").write_text("{}")
    cmd = [torchrun, "--standalone", "--no-python", f"--nproc-per-node={nproc}",
           str(exe), f"{stem}.yaml"]
    print(f"+ [{name}: DEVICE={device} BACKEND={backend}]", " ".join(cmd), flush=True)
    run = subprocess.run(cmd, cwd=case, env=dict(os.environ, DEVICE=device, BACKEND=backend),
                         **kwargs)
    return case, run


def outputs_of(case, stem, fid, suffix):
    """{(block, file number): path} of the per-block outputs of entry `fid`."""
    found = {}
    for path in case.iterdir():
        m = re.fullmatch(re.escape(stem) + rf"\.block(\d+)\.out{fid}\.(\d+)\.{suffix}",
                         path.name)
        if m:
            found[int(m.group(1)), int(m.group(2))] = path
    return found


def compare_store(store, nc_path, bad):
    """Append to `bad` every difference between a store and its NetCDF file."""
    import netCDF4
    import xarray as xr
    import zarr

    nvalues = nvars = 0
    group = zarr.open_group(str(store), mode="r")
    with netCDF4.Dataset(nc_path) as nc, \
            xr.open_dataset(str(store), engine="zarr", consolidated=False,
                            mask_and_scale=False, decode_times=False) as ds:
        nc.set_auto_mask(False)
        want_names = set(nc.variables)
        for got_names, who in ((set(group.array_keys()), "zarr"),
                               (set(ds.variables), "xarray")):
            if got_names != want_names:
                bad.append(f"{store} ({who}): variables missing "
                           f"{sorted(want_names - got_names)}, not in {nc_path.name} "
                           f"{sorted(got_names - want_names)}")
        for vname, var in nc.variables.items():
            if vname not in group or vname not in ds.variables:
                continue
            ref = np.asarray(var[:])
            arr = group[vname]
            if arr.metadata.zarr_format != 2:
                bad.append(f"{store}: {vname} is not Zarr v2")
            dims = list(arr.attrs.get("_ARRAY_DIMENSIONS", []))
            if dims != list(var.dimensions):
                bad.append(f"{store}: {vname} dims {dims} != {list(var.dimensions)}")
            for key in ("units", "long_name"):
                if key in var.ncattrs() and arr.attrs.get(key) != var.getncattr(key):
                    bad.append(f"{store}: {vname}.{key} {arr.attrs.get(key)!r}")
            for got, who in ((np.asarray(arr[...]), "zarr"),
                             (ds[vname].values, "xarray")):
                if got.dtype != ref.dtype or got.shape != ref.shape or \
                        not np.array_equal(got.view(np.uint8), ref.view(np.uint8)):
                    bad.append(f"{store}: {vname} ({who}) {got.dtype}{got.shape} "
                               f"differs from {nc_path.name} {ref.dtype}{ref.shape}")
            if var.ndim == 4:  # a field: (time, x1, x3, x2)
                want = (1, ref.shape[1], min(ref.shape[2], 256), min(ref.shape[3], 256))
                if tuple(arr.chunks) != want:
                    bad.append(f"{store}: {vname} chunks {arr.chunks} != {want}")
            nvalues += ref.size
            nvars += 1
    return nvars, nvalues


def run_case(name, exe, torchrun, deck, edit, nproc, work, bad, device, backend,
             selections=({},), blocks=(None,), stem="case", dirname=None):
    """Run and compare; `blocks` lists the blocks each selection must write."""
    case, _ = launch(name, exe, torchrun, deck, edit, nproc, work, device, backend,
                     selections, dirname=dirname, stem=stem, stale=True, check=True)
    if (case / f"{stem}.block0.out0.00000.zarr" / "stale").exists():
        bad.append(f"{name}: the stale store was not replaced")
    for i, (selection, want) in enumerate(zip(selections, blocks)):
        label = " ".join([name, *(f"{k}={v}" for k, v in selection.items())])
        stores = outputs_of(case, stem, 2 * i, "zarr")
        ncs = outputs_of(case, stem, 2 * i + 1, "nc")
        if not stores or set(stores) != set(ncs):
            bad.append(f"{label}: stores {sorted(stores)} for netcdf files {sorted(ncs)}")
            continue
        if want is not None and {block for block, _ in stores} != set(want):
            bad.append(f"{label}: blocks {sorted({b for b, _ in stores})} wrote, not {want}")
        if list(case.glob(f"{stem}.out{2 * i}.*")):
            bad.append(f"{label}: a combined nczarr output exists")
        counts = [compare_store(stores[key], ncs[key], bad) for key in sorted(stores)]
        print(f"{label}: {len(stores)} block stores ({nproc} processes), "
              f"{sum(c[0] for c in counts)} variables, {sum(c[1] for c in counts)} values "
              "compared with the per-block netcdf at float32", flush=True)
    return case


def check_variable_sets(case, work, bad):
    """compare_store must report a variable dropped from either side."""
    store, nc_path = (case / f"case.block0.{tail}" for tail in ("out0.00000.zarr",
                                                                "out1.00000.nc"))
    for what in ("dropped", "extra"):
        copy = work / f"{what}.zarr"
        shutil.copytree(store, copy)
        if what == "dropped":
            shutil.rmtree(copy / "rho")
        else:
            shutil.copytree(copy / "rho", copy / "rho_extra")
        found = []
        compare_store(copy, nc_path, found)
        name = "missing ['rho']" if what == "dropped" else "['rho_extra']"
        if not any(name in f for f in found):
            bad.append(f"variable set: a store with a {what} variable passed: {found}")
        print(f"variable set, {what} variable: {found}", flush=True)


def check_hash_refused(exe, torchrun, edit, work, bad, device, backend):
    """#466: '#' in the directory or the basename, refused before any output."""
    args = (exe, torchrun, "straka.yaml", edit, 1, work, device, backend)
    for name, dirname, stem in (("hash in the directory", "out#dir", "case"),
                                ("hash in the basename", "hash", "ca#se")):
        # the netcdf entry comes first, so a refusal at the first write is late
        case, run = launch(name, *args, types=("netcdf", "nczarr"), dirname=dirname,
                           stem=stem, text=True, stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT)
        want = f"Output type 'nczarr' cannot write to '{case / stem}' (outputs/1)"
        written = sorted(p.name for p in case.iterdir() if p.name != f"{stem}.yaml")
        reason = next((ln.strip() for ln in run.stdout.splitlines() if "what()" in ln), "")
        print(f"{name}: exit {run.returncode}, wrote {written}, {reason}", flush=True)
        if run.returncode == 0 or want not in run.stdout or written:
            bad.append(f"{name}: not refused by name at setup (wrote {written}): {reason}")
        case, _ = launch(name + ", netcdf only", *args, types=("netcdf",),
                         dirname=dirname + "_nc", stem=stem, check=True)
        if len(outputs_of(case, stem, 0, "nc")) != 3:
            bad.append(f"{name}: the netcdf entry did not write its three files")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-dir", required=True)
    ap.add_argument("--build-type", default="release")
    args = ap.parse_args()
    build = Path(args.build_dir).resolve()
    cfg_h = build / "configure.h"
    if not cfg_h.exists() or "#define NCZARROUTPUT" not in cfg_h.read_text():
        skip("the build has no NCZarr output (NCZARR=OFF)")
    torchrun = shutil.which("torchrun")
    if torchrun is None:
        skip("torchrun not found in PATH")
    try:
        import netCDF4  # noqa: F401
        import xarray  # noqa: F401
        import yaml  # noqa: F401
        import zarr
    except ImportError as exc:
        skip(f"python module missing: {exc}")
    if int(zarr.__version__.split(".")[0]) < 3:
        skip(f"zarr {zarr.__version__}: the reader needs zarr >= 3")
    exes = {p: build / "bin" / f"{p}.{args.build_type}" for p in ("straka", "shallow_splash")}
    for exe in exes.values():
        if not exe.exists():
            skip(f"missing executable {exe} (BUILD_EXAMPLES=ON needed)")

    def slab(cfg):
        cfg["distribute"].update({"layout": "slab", "nb2": 4, "nb3": 1,
                                  "blocks_per_process": 2})

    def wide(cfg):
        cfg["geometry"]["cells"].update({"nx1": 16, "nx2": 600})
        cfg["distribute"].update({"layout": "slab", "nb2": 1, "nb3": 1,
                                  "blocks_per_process": 1})

    def sphere(cfg):
        cfg["distribute"].update({"blocks_per_process": 6})

    def small(cfg):  # 3-D, so every axis has planes to select
        cfg["geometry"]["cells"].update({"nx1": 16, "nx2": 64, "nx3": 8})
        cfg["distribute"].update({"layout": "slab", "nb2": 4, "nb3": 1,
                                  "blocks_per_process": 4})

    def split(cfg):
        small(cfg)
        cfg["distribute"].update({"layout": "cubed", "nb1": 2, "nb2": 2})

    def single(cfg):
        cfg["geometry"]["cells"].update({"nx1": 16, "nx2": 32})
        cfg["distribute"].update({"layout": "slab", "nb2": 1, "nb3": 1,
                                  "blocks_per_process": 1})

    # x1 is [0, 6.4e3), x2 and x3 are [0, 25.6e3)
    slices = [{"x1_slice": [1050.0, 3050.0]},
              {"x2_slice": [3000.0, 9000.0, 21000.0]},
              {"x3_slice": [4000.0, 20000.0]},
              {"x1_slice": [1050.0, 3050.0], "x2_slice": [3000.0, 9000.0]}]

    device = os.environ.get("DEVICE", "cpu")
    backend = "ucx" if device == "cuda" else "gloo"
    skipped = []
    if device == "cuda" and ("#define USE_UCX" not in cfg_h.read_text()
                             or not commux_has_cuda_support()):
        # the single-process cases exchange nothing between processes
        skipped.append("slab: two processes on cuda need ucx (the build's USE_UCX "
                       "and commux with CUDA support); gloo carries cpu tensors only")
        backend = "gloo"

    work = Path(tempfile.mkdtemp(prefix="nczarr_", dir=os.environ.get("TMPDIR", "/tmp")))
    bad = []
    if not skipped:
        case = run_case("slab", exes["straka"], torchrun, "straka.yaml", slab, 2, work,
                        bad, device, backend)
        check_variable_sets(case, work, bad)
    run_case("wide", exes["straka"], torchrun, "straka.yaml", wide, 1, work, bad,
             device, backend)
    run_case("sphere", exes["shallow_splash"], torchrun, "shallow_splash_mesh6.yaml",
             sphere, 1, work, bad, device, backend)
    run_case("slices", exes["straka"], torchrun, "straka.yaml", small, 1, work, bad,
             device, backend, slices, [[0, 1, 2, 3], [0, 1, 3], [0, 1, 2, 3], [0, 1]])
    run_case("split", exes["straka"], torchrun, "straka.yaml", split, 1, work, bad,
             device, backend, slices, [[0, 1], [0, 1, 2, 3], [0, 1, 2, 3], [0]])
    run_case("paths", exes["straka"], torchrun, "straka.yaml", single, 1, work, bad,
             device, backend, dirname="out %20 %dir", stem="ca %20 %se")
    check_hash_refused(exes["straka"], torchrun, single, work, bad, device, backend)
    for b in bad[:40]:
        print("FAIL", b, flush=True)
    if bad:
        print(f"{len(bad)} failures; work dir kept: {work}", flush=True)
        sys.exit(1)
    shutil.rmtree(work, ignore_errors=True)
    if skipped:
        for why in skipped:
            print("SKIP", why, flush=True)
        sys.exit(SKIP)
    print("nczarr per-block stores OK", flush=True)


if __name__ == "__main__":
    main()
