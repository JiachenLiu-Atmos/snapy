#!/usr/bin/env python3
"""Every torchrun launch in the tests takes a port of its own (#467).

Without a port or --standalone, torchrun listens on 29500, so two launches at
once collide (EADDRINUSE). Three checks, none of which waits for a race:

1. Each distinct set of torchrun options that ctest runs directly starts two or
   three small ranks while torchrun's default port is taken: this script holds a
   port and makes it the default (PET_MASTER_PORT). The ranks must finish on
   another port.
2. Every launch written in tests/ and cmake/, including those in the Python
   runners and those this build does not register, passes --standalone.
3. A rank reports its port in one write, so the reports of two ranks that share
   a pipe cannot mix and hide one.

Exit 125 (skip) when torchrun is missing.
"""
import argparse
import ast
import json
import os
import re
import shutil
import socket
import subprocess
import sys
from pathlib import Path

SKIP_CODE = 125
NPROC = "--nproc-per-node"
RANK = r"""import os
os.write(1, f"rank port {os.environ['MASTER_PORT']}\n".encode())"""


def ctest_launches(ctest, build_dir):
    """{torchrun options: names of the tests that use them}"""
    out = subprocess.run([ctest, "--show-only=json-v1"], cwd=build_dir,
                         stdout=subprocess.PIPE, text=True, check=True).stdout
    launches = {}
    for test in json.loads(out)["tests"]:
        command = test.get("command", [])
        at = [i for i, arg in enumerate(command) if Path(arg).name == "torchrun"]
        if not at:
            continue
        options = []
        for arg in command[at[0] + 1:]:
            if not arg.startswith("--"):
                break
            options.append(arg)
        launches.setdefault(tuple(options), []).append(test["name"])
    return launches


def report_writes():
    """The writes one rank makes to report its port, with Python unbuffered.

    The ranks share one pipe, where only a single write stays whole: a line in
    pieces can mix with another rank's. A datagram socket keeps writes apart.
    """
    ours, theirs = socket.socketpair(socket.AF_UNIX, socket.SOCK_DGRAM)
    with ours, theirs:
        subprocess.run([sys.executable, "-u", "-c", RANK], stdout=theirs,
                       env=dict(os.environ, MASTER_PORT="12345"), check=True,
                       timeout=60)
        ours.setblocking(False)
        writes = []
        while True:
            try:
                writes.append(ours.recv(4096))
            except BlockingIOError:
                return writes


def starts_beside_another(torchrun, options, port):
    """Launches ranks that print their port while `port` is held."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("PET_")}
    env["PET_MASTER_PORT"] = str(port)
    proc = subprocess.run([torchrun, *options, sys.executable, "-c", RANK],
                          env=env, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True, timeout=60)
    ports = re.findall(r"rank port (\d+)", proc.stdout)
    nproc = [int(o.split("=")[1]) for o in options if o.startswith(NPROC)]
    good = (proc.returncode == 0 and [len(ports)] == nproc
            and len(set(ports)) == 1 and str(port) not in ports)
    return good, proc.stdout


def written_launches(path):
    """(line, whether it passes --standalone) for each launch in the file"""
    text = path.read_text()
    if path.suffix == ".py":
        for node in ast.walk(ast.parse(text)):
            if not isinstance(node, ast.List):
                continue
            # an f-string option counts by its leading text
            parts = [e.values[0] if isinstance(e, ast.JoinedStr) else e
                     for e in node.elts]
            args = [p.value for p in parts if isinstance(p, ast.Constant)
                    and isinstance(p.value, str)]
            if any(a.startswith(NPROC) for a in args):
                yield node.lineno, "--standalone" in args
    else:
        code = re.sub(r"#.*", "", text)
        for run in re.finditer(r"(?:\s+--[\w-]+(?:=\S+)?)+", code):
            if NPROC in run[0]:
                line = code.count("\n", 0, run.start() + run[0].index(NPROC)) + 1
                yield line, "--standalone" in run[0].split()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ctest", required=True)
    parser.add_argument("--build-dir", required=True)
    parser.add_argument("--source-dir", required=True)
    args = parser.parse_args()
    torchrun = shutil.which("torchrun")
    if torchrun is None:
        print("Skipping test_launch_port: torchrun not found")
        return SKIP_CODE

    failures = []
    writes = report_writes()
    if writes != [b"rank port 12345\n"]:
        failures.append(f"a rank must report its port in one write: {writes}")
    launches = ctest_launches(args.ctest, args.build_dir)
    if not launches:
        failures.append("ctest lists no torchrun launch: this check is defused")
    with socket.socket() as held:
        held.bind(("0.0.0.0", 0))
        held.listen()
        port = held.getsockname()[1]
        for options, names in launches.items():
            good, output = starts_beside_another(torchrun, options, port)
            print(f"{'ok  ' if good else 'FAIL'} torchrun {' '.join(options)}: "
                  f"{len(names)} tests")
            if not good:
                print(output[-1500:])
                failures.append(f"cannot start beside another launch: {names}")

    source = Path(args.source_dir)
    files = [p for d in ("tests", "cmake") for p in sorted((source / d).rglob("*"))
             if p.suffix in (".py", ".cmake") or p.name == "CMakeLists.txt"]
    count = 0
    for path in files:
        for line, own_port in written_launches(path):
            count += 1
            if not own_port:
                failures.append(f"{path.relative_to(source)}:{line}: "
                                "torchrun without --standalone")
    print(f"{count} launches written in tests/ and cmake/")
    if count == 0:
        failures.append("found no written launch: this check is defused")
    for failure in failures:
        print("FAIL:", failure)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
