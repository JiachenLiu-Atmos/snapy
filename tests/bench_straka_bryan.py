"""Compare accepted production Straka and Bryan RK3 steps in two release builds."""

import argparse
import errno
import json
import math
import os
import pty
import re
import subprocess
import sys
import tempfile
import time
from collections import deque
from pathlib import Path
from statistics import median

import yaml

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
CYCLE = re.compile(r"\bcycle=(\d+) redo=(\d+) time=(\S+) dt=(\S+)")
FINAL = re.compile(r"\btime=(\S+) cycle=(\d+)\b")


def deck(case, scheme, warmup, steps):
    cfg = yaml.safe_load((EXAMPLES / f"{case}.yaml").read_text())
    for axis in ("vertical", "horizontal"):
        cfg["dynamics"]["reconstruct"][axis]["type"] = scheme
    # Keep the stock Straka two-block layout in a single benchmark process.
    if case == "straka":
        cfg["distribute"]["blocks_per_process"] = 2
    cfg["outputs"] = []
    # Print the cycle *after* the timed interval too. The driver computes its
    # CFL step and synchronously reads diagnostic totals before ending the line.
    # The stock PLM cases trigger physical retries. Track every
    # attempt in that case to compare identical retry causes, sizes and work.
    cadence = 1 if scheme == "plm" else math.gcd(warmup, steps)
    cfg["integration"].update(nlim=warmup + steps + 1, ncycle_out=cadence)
    return cfg


def run(build, case, config, device, warmup, steps, cadence):
    binary = build / "bin" / f"{case}.release"
    lib = build / "lib"
    ext = "dylib" if sys.platform == "darwin" else "so"
    host = lib / f"libsnap_release.{ext}"
    gpu = lib / f"libsnap_cuda_release.{ext}"
    libraries = [host] + ([gpu] if device == "cuda" or gpu.exists() else [])
    for path in (binary, *libraries):
        if not path.is_file():
            raise FileNotFoundError(path)
    env = dict(
        os.environ,
        DEVICE=device,
        DEVICE_ID="0",
        BACKEND="gloo",
        RANK="0",
        LOCAL_RANK="0",
        PROCESS_RANK="0",
        WORLD_SIZE="1",
        PROCESS_WORLD_SIZE="1",
    )
    loader = "DYLD_LIBRARY_PATH" if sys.platform == "darwin" else "LD_LIBRARY_PATH"
    env[loader] = os.pathsep.join(filter(None, (str(lib), env.get(loader))))
    if sys.platform.startswith("linux"):
        # CMake builds can have an absolute RPATH to the original library.
        env["LD_PRELOAD"] = os.pathsep.join(str(path) for path in libraries)
    # A pipe block-buffers std::cout. A terminal delivers each completed
    # diagnostic line when the solver emits it, including on macOS.
    master, slave = pty.openpty()
    with os.fdopen(master, "rb") as output:
        try:
            proc = subprocess.Popen(
                [binary, config], cwd=config.parent, env=env, stdout=slave, stderr=slave
            )
        finally:
            os.close(slave)
        log = deque(maxlen=12)
        clocks, boundaries = [], {}
        cuda = False
        retries = []
        final_cycle = None
        reached_limit = False
        try:
            while True:
                try:
                    raw = output.readline()
                except OSError as exc:
                    if exc.errno != errno.EIO:
                        raise
                    break
                if not raw:
                    break
                stamp = time.perf_counter()
                line = raw.decode(errors="replace").strip()
                log.append(line)
                cuda |= line == "Running on CUDA"
                if "Redoing the step" in line:
                    retries.append((clocks[-1][0], line.partition("Redoing the step")[2]))
                reached_limit |= "Terminating on cycle limit" in line
                end = FINAL.search(line)
                if end:
                    final_cycle = int(end[2])
                m = CYCLE.search(line)
                if m:
                    cycle, redo = int(m[1]), int(m[2])
                    sim_time, dt = float(m[3]), float(m[4])
                    if not (math.isfinite(sim_time) and math.isfinite(dt) and dt > 0):
                        raise ValueError(f"invalid cycle line: {line}")
                    clocks.append((cycle, redo, sim_time, dt))
                    boundaries.setdefault(cycle, stamp)
                    if cycle == 0 and sys.platform.startswith("linux"):
                        maps = Path(f"/proc/{proc.pid}/maps").read_text()
                        mapped = {Path(row.split()[-1]) for row in maps.splitlines()}
                        snap = {
                            p
                            for p in mapped
                            if p.name.startswith(("libsnap_release.", "libsnap_cuda_release."))
                        }
                        if snap != {path.resolve() for path in libraries}:
                            raise RuntimeError(f"{binary} loaded unexpected libraries: {snap}")
            status = proc.wait()
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
        stop = warmup + steps
        expected = list(range(0, stop + 1, cadence))
        if (
            status
            or (retries and cadence != 1)
            or not reached_limit
            or final_cycle != stop + 1
            or cuda != (device == "cuda")
            or [cycle for cycle, redo, _, _ in clocks if redo == 0] != expected
        ):
            raise RuntimeError(f"{binary}: incomplete or mismatched run\n" + "\n".join(log))
        seconds = boundaries[stop] - boundaries[warmup]
        if seconds <= 0:
            raise RuntimeError("invalid timing interval")
        return seconds, clocks, retries


def check_work(baseline, candidate):
    base_attempts, base_retries = baseline
    attempts, retries = candidate
    if len(attempts) != len(base_attempts) or retries != base_retries:
        raise ValueError("unequal retry work")
    for (cycle, redo, t, dt), (j, k, base_t, base_dt) in zip(attempts, base_attempts):
        if not (
            (cycle, redo) == (j, k)
            and math.isclose(t, base_t, rel_tol=1e-9)
            and math.isclose(dt, base_dt, rel_tol=1e-9)
        ):
            raise ValueError(f"simulation clocks diverged at cycle {cycle}")


def benchmark(case, scheme, args, builds):
    def report(**values):
        print(json.dumps(dict(case=case, scheme=scheme, device=args.device, **values)), flush=True)

    pairs = []
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        if case == "bryan":
            data = args.nasa9 or builds["baseline"] / "tests" / "nasa9.dat"
            (work / "nasa9.dat").symlink_to(data.resolve(strict=True))
        config = work / f"{case}.yaml"
        cfg = deck(case, scheme, args.warmup, args.steps)
        config.write_text(yaml.safe_dump(cfg))
        cadence = cfg["integration"]["ncycle_out"]
        for i in range(1 if args.smoke else 9):
            times, traces = {}, {}
            for arm in builds if i % 2 == 0 else reversed(builds):
                seconds, clocks, retries = run(
                    builds[arm], case, config, args.device, args.warmup, args.steps, cadence
                )
                times[arm] = 1000 * seconds / args.steps
                traces[arm] = clocks, retries
            check_work(traces["baseline"], traces["candidate"])
            pairs.append(times)
            timed_retries = sum(
                redo > 0
                for cycle, redo, _, _ in clocks
                if args.warmup <= cycle < args.warmup + args.steps
            )
            report(pair=i + 1, ms_per_step=times, timed_retries=timed_retries)

    base = median(pair["baseline"] for pair in pairs)
    candidate = median(pair["candidate"] for pair in pairs)
    wins = sum(pair["candidate"] < pair["baseline"] for pair in pairs)
    success = candidate < base and wins >= 7
    report(
        warmup=args.warmup,
        steps=args.steps,
        wins=wins,
        baseline_ms=base,
        candidate_ms=candidate,
        speedup=base / candidate,
        gate="smoke" if args.smoke else ("pass" if success else "fail"),
    )
    return args.smoke or success


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-build", type=Path, required=True)
    parser.add_argument("--candidate-build", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--case", choices=("straka", "bryan"))
    parser.add_argument("--scheme", choices=("plm", "weno5"))
    parser.add_argument(
        "--nasa9", type=Path, help="Bryan thermochemistry data (default: build/tests/nasa9.dat)"
    )
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--smoke", action="store_true", help="one pair, no speed verdict")
    args = parser.parse_args()
    builds = {
        "baseline": args.baseline_build.resolve(),
        "candidate": args.candidate_build.resolve(),
    }
    if args.warmup < 1 or args.steps < 1 or builds["baseline"] == builds["candidate"]:
        parser.error("use positive warmup and step counts and two separate build directories")

    passed = True
    for case in [args.case] if args.case else ("straka", "bryan"):
        for scheme in [args.scheme] if args.scheme else ("plm", "weno5"):
            passed &= benchmark(case, scheme, args, builds)
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
