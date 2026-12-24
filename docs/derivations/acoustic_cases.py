"""Generate and optionally run a native Cartesian FP32 benchmark.

Examples (build the same Straka and Bryan example drivers in both trees)::

    python docs/derivations/acoustic_cases.py --case straka --cfl 0.9 --output runs/main/straka/straka.yaml --build build-main
    python docs/derivations/acoustic_cases.py --case straka --cfl 1.5 --acoustic-filter --output runs/filtered/straka/straka.yaml --build build
"""

import argparse
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import yaml

EXAMPLES = Path(__file__).resolve().parents[2] / "examples"


def build_case(
    case,
    solver,
    cfl,
    *,
    recon="wenoz",
    acoustic_filter=False,
    tlim=None,
    coarsen=1,
    blocks=1,
    processes=1,
):
    """Keep the original domain and round the coarsened grid to whole cells."""
    if not math.isfinite(cfl) or cfl <= 0:
        raise ValueError("--cfl must be finite and positive")
    if tlim is not None and (not math.isfinite(tlim) or tlim <= 0):
        raise ValueError("--tlim must be finite and positive")
    if coarsen < 1:
        raise ValueError("--coarsen must be positive")

    if processes < 1 or blocks < 1 or blocks % processes:
        raise ValueError("--blocks must be a positive multiple of --processes")

    bryan = yaml.safe_load((EXAMPLES / "bryan_perturbation.yaml").read_text())
    if case == "bryan":
        # The driver replaces the placeholder column with its moist environment.
        cfg = bryan
    else:
        cfg = yaml.safe_load((EXAMPLES / "straka_single.yaml").read_text())
        cfg["reference-state"] = bryan["reference-state"]
        cfg["species"] = bryan["species"][:1]
        if case == "robert":
            # Archived examples/robert.py and robert.yaml at ef23e22a.
            # xr is the core radius and zr is the Gaussian decay length.
            cfg["geometry"]["bounds"].update(
                x1max=1500.0, x2max=1000.0, x3min=-0.5, x3max=0.5
            )
            cfg["geometry"]["cells"].update(nx1=300, nx2=200)
            cfg["integration"]["tlim"] = 1080.0
            cfg["problem"] = {
                "robert": True,
                "p0": 1.0e5,
                "Ts": 303.15,
                "xc": 500.0,
                "zc": 260.0,
                "xr": 50.0,
                "zr": 100.0,
                "dT": 0.5,
            }
        dry = cfg["problem"]
        cfg["dynamics"]["reference-column"] = {
            "pressure": float(dry["p0"]),
            "potential-temperature": [dry["Ts"]],
        }
        eos = cfg["dynamics"]["equation-of-state"]
        eos["type"] = "ideal-moist"
        del eos["gammad"], eos["weight"]

    cfg["distribute"] = {
        "layout": "slab",
        "nb2": blocks,
        "nb3": 1,
        "blocks_per_process": blocks // processes,
    }
    cells = cfg["geometry"]["cells"]
    for axis in ("nx1", "nx2"):
        cells[axis] = round(cells[axis] / coarsen)
        if cells[axis] < 2 * cells["nghost"]:
            raise ValueError(f"--coarsen leaves fewer than six cells on {axis}")
    if cells["nx2"] % blocks or cells["nx2"] // blocks < 2 * cells["nghost"]:
        raise ValueError(
            "Horizontal cells must divide evenly into blocks of at least six"
        )
    dynamics = cfg["dynamics"]
    dynamics.update(precision="float32", perturbation=True)
    dynamics["riemann-solver"]["type"] = solver
    # Leave the new key out entirely when targeting the main executable.
    if acoustic_filter:
        dynamics["acoustic-filter"] = True
    # Both WENO variants use CP5 for pressure and velocity with shock off.
    for direction in ("vertical", "horizontal"):
        dynamics["reconstruct"][direction].update(type=recon, shock=False, scale=False)

    integration = cfg["integration"]
    cfg["problem"]["exact-stop"] = True
    # Use the same execution mode on both sides.
    integration["execution"] = "eager"
    integration["redo"] = True
    integration["ncycle_out"] = 100
    integration["cfl"] = cfl
    if tlim is not None:
        integration["tlim"] = tlim
    # Request conserved components individually because prim and cons together
    # would write both mass fractions and partial densities under the same names.
    fields = ["prim", "D", "m", "E", "uov"]
    if case == "bryan":
        fields.append("thermo")
    cfg["outputs"] = [
        {
            "type": "netcdf",
            "dt": integration["tlim"],
            "precision": "float64",
            "variables": fields,
        }
    ]
    return cfg


def run(args, cfg):
    folder = args.output.resolve().parent
    if any(folder.glob("*.nc")):
        raise FileExistsError(f"Use a fresh output directory for each run ({folder})")
    driver = "bryan" if args.case == "bryan" else "straka"
    build = args.build.resolve()
    binary = build / "bin" / f"{driver}.release"
    env = dict(os.environ, DEVICE=args.device)
    command = [binary, args.output.name]
    if args.processes == 1:
        env.update(
            DEVICE_ID="0",
            BACKEND="gloo",
            RANK="0",
            LOCAL_RANK="0",
            PROCESS_RANK="0",
            WORLD_SIZE="1",
            PROCESS_WORLD_SIZE="1",
        )
    else:
        # Let torchrun assign ranks and CUDA devices. Gloo is CPU-only in SNAPy.
        for key in ("PROCESS_RANK", "PROCESS_WORLD_SIZE", "DEVICE_ID"):
            env.pop(key, None)
        env["BACKEND"] = "ucx" if args.device == "cuda" else "gloo"
        command = [
            "torchrun",
            "--standalone",
            "--no-python",
            f"--nproc-per-node={args.processes}",
            *command,
        ]
    loader = "DYLD_LIBRARY_PATH" if sys.platform == "darwin" else "LD_LIBRARY_PATH"
    env[loader] = os.pathsep.join(filter(None, (str(build / "lib"), env.get(loader))))
    log = folder / "run.log"
    with log.open("w") as out:
        start = time.perf_counter()
        result = subprocess.run(
            command,
            env=env,
            cwd=folder,
            stdout=out,
            stderr=subprocess.STDOUT,
            check=False,
        )
        seconds = time.perf_counter() - start
    text = log.read_text(errors="replace")
    final = re.search(r"\btime=(\S+) cycle=(\d+)\b", text)
    cycles = int(final[2]) if final else None
    stop = cfg["integration"]["tlim"]
    success = (
        result.returncode == 0
        and final is not None
        and "Terminating on time limit" in text
        and float(final[1]) == stop
        and (args.device != "cuda" or "Running on CUDA" in text)
        and bool(list(folder.rglob("*.00001.nc")))
    )
    report = {
        "case": args.case,
        "solver": args.solver,
        "recon": args.recon,
        "acoustic_filter": args.acoustic_filter,
        "blocks": args.blocks,
        "processes": args.processes,
        "cfl": args.cfl,
        "device": args.device,
        "cycles": cycles,
        "retries": text.count("Redoing the step"),
        "time_s": float(final[1]) if final else None,
        "target_s": stop,
        "mean_dt_s": stop / cycles if success and cycles else None,
        "wall_s": seconds,
        "returncode": result.returncode,
        "completed": success,
    }
    (folder / "run.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)
    if not success:
        raise SystemExit(f"Run did not finish with the expected outputs. See {log}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=["straka", "robert", "bryan"], required=True)
    parser.add_argument("--solver", choices=["hllc", "lmars"], default="hllc")
    parser.add_argument("--recon", choices=["wenoz", "weno5"], default="wenoz")
    parser.add_argument("--acoustic-filter", action="store_true")
    parser.add_argument(
        "--blocks", type=int, default=1, help="Total number of horizontal blocks"
    )
    parser.add_argument("--processes", type=int, default=1, help="Ranks on this host")
    parser.add_argument("--cfl", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tlim", type=float, help="Simulation time in seconds")
    parser.add_argument(
        "--build", type=Path, help="Also run using this native release build"
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument(
        "--coarsen", type=int, default=1, help="Horizontal and vertical grid factor"
    )
    args = parser.parse_args()
    try:
        cfg = build_case(
            args.case,
            args.solver,
            args.cfl,
            recon=args.recon,
            acoustic_filter=args.acoustic_filter,
            tlim=args.tlim,
            coarsen=args.coarsen,
            blocks=args.blocks,
            processes=args.processes,
        )
    except ValueError as exc:
        parser.error(str(exc))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists() or (
        args.build
        and (
            any(args.output.parent.glob("*.nc"))
            or (args.output.parent / "run.log").exists()
        )
    ):
        parser.error("Use a new deck and output directory for each run")
    args.output.write_text(yaml.safe_dump(cfg, sort_keys=False))
    if args.build:
        run(args, cfg)


if __name__ == "__main__":
    main()
