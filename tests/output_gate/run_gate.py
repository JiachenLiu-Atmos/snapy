#!/usr/bin/env python3
"""Byte-identity gate for the output writers.

Runs every deck of tests/output_gate/decks with the driver of one build and
records the name, size and SHA-256 of every file the run wrote.  Two builds
are compared file by file: the gate passes only when the two runs wrote the
same file names with the same bytes.

    python tests/output_gate/run_gate.py --build-a <build> --build-b <build>

`--build-a` is the reference (main) and `--build-b` the implementation.  Each
build directory must hold `bin/<driver>.release`.  Decks that write a restart
also run a second pass that resumes from the last numbered restart, so the
resumed file names and records are gated too.

A deck whose type the build does not implement (pnetcdf on a build with
PNETCDF=OFF) is reported as skipped; a build that runs it while the other
cannot is a mismatch.
"""
import argparse
import hashlib
import pathlib
import shutil
import subprocess
import sys
import tempfile

DRIVER = "shallow_xy.release"
SKIP = {".yaml", ".log"}
UNSUPPORTED = "requires PNETCDF=ON"


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def snapshot(root):
    out = {}
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.suffix in SKIP:
            continue
        rel = str(p.relative_to(root))
        out[rel] = (p.stat().st_size, digest(p))
    return out


def run_pass(build, deck, workdir, resume=None):
    workdir.mkdir(parents=True, exist_ok=True)
    shutil.copy(deck, workdir / deck.name)
    cmd = [str((pathlib.Path(build) / "bin" / DRIVER).resolve())]
    if resume is not None:
        shutil.copy(resume, workdir / resume.name)
        cmd += ["-r", resume.name]
    cmd.append(deck.name)
    proc = subprocess.run(cmd, cwd=workdir, capture_output=True, text=True)
    if proc.returncode != 0:
        if UNSUPPORTED in proc.stdout + proc.stderr:
            return None
        raise RuntimeError(f"{deck.name}: driver exited {proc.returncode}\n"
                           f"{proc.stdout[-2000:]}\n{proc.stderr[-2000:]}")
    return snapshot(workdir)


def run_build(build, decks, work):
    files, skipped = {}, []
    for deck in decks:
        name = deck.stem
        first = run_pass(build, deck, work / name / "run")
        if first is None:
            skipped.append(name)
            continue
        files[f"{name}/run"] = first
        restarts = sorted((work / name / "run").glob("*.restart"))
        numbered = [r for r in restarts if not r.name.endswith(".final.restart")]
        if numbered:
            files[f"{name}/resume"] = run_pass(
                build, deck, work / name / "resume", numbered[-1])
    return files, skipped


def compare(a, b):
    rows, bad = [], 0
    for case in sorted(set(a) | set(b)):
        fa, fb = a.get(case, {}), b.get(case, {})
        for name in sorted(set(fa) | set(fb)):
            va, vb = fa.get(name), fb.get(name)
            same = va is not None and vb is not None and va == vb
            bad += 0 if same else 1
            rows.append((case, name, va, vb, same))
    return rows, bad


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--build-a", required=True, help="reference build directory")
    p.add_argument("--build-b", required=True, help="implementation build dir")
    p.add_argument("--decks", default=None, help="deck directory")
    p.add_argument("--work", default=None, help="scratch directory")
    p.add_argument("--quiet", action="store_true")
    args = p.parse_args(argv)

    here = pathlib.Path(__file__).resolve().parent
    decks = sorted(pathlib.Path(args.decks or here / "decks").glob("*.yaml"))
    if not decks:
        print("no decks", file=sys.stderr)
        return 2
    work = pathlib.Path(
        args.work or (pathlib.Path(tempfile.gettempdir()) / "snapy_output_gate"))
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)

    a, skipped_a = run_build(args.build_a, decks, work / "a")
    b, skipped_b = run_build(args.build_b, decks, work / "b")
    rows, bad = compare(a, b)
    bad += len(set(skipped_a) ^ set(skipped_b))

    total_bytes = sum(v[0] for case in a.values() for v in case.values())
    if not args.quiet:
        for case, name, va, vb, same in rows:
            if not same:
                print(f"DIFF {case} {name}: {va} != {vb}")
    for name in sorted(set(skipped_a) | set(skipped_b)):
        print(f"SKIP {name}: the build does not implement it ({UNSUPPORTED})")
    print(f"decks {len(decks)}  files {len(rows)}  "
          f"reference bytes {total_bytes}  mismatches {bad}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
