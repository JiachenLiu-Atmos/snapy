#!/usr/bin/env python3
"""run_combine_root_throw.py fails when its launch dies, and still skips a build
without NetCDF (#467).

The runner gets a stand-in build directory and a torchrun that exits 1 at once,
as the real one does when it cannot start its ranks.
"""
import os
import subprocess
import sys
import tempfile
from pathlib import Path

RUNNER = Path(__file__).resolve().parent / "run_combine_root_throw.py"
SKIP_CODE = 125

try:
  import yaml  # noqa: F401  the runner needs it
except ImportError as exc:
  print(f"Skipping test_combine_root_throw_launch: {exc}")
  sys.exit(SKIP_CODE)


def run(netcdf_option):
  """Exit code of the runner on a build configured with `netcdf_option`."""
  with tempfile.TemporaryDirectory() as tmp:
    build = Path(tmp)
    (build / "bin").mkdir()
    (build / "bin" / "shallow_xy.release").touch()
    (build / "configure.h").write_text(f"#define {netcdf_option}\n")
    torchrun = build / "torchrun"
    torchrun.write_text("#!/bin/sh\necho 'the launch died'\nexit 1\n")
    torchrun.chmod(0o755)
    env = dict(os.environ, PATH=f"{build}:{os.environ['PATH']}")
    proc = subprocess.run([sys.executable, str(RUNNER), "--build-dir", str(build),
                           "--build-type", "release"], env=env, text=True,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    print(f"---- {netcdf_option}: exit {proc.returncode}\n{proc.stdout}")
    return proc.returncode


def main():
  failures = []
  if run("NETCDFOUTPUT") != 1:
    failures.append("a dead launch must fail (exit 1)")
  if run("NO_NETCDFOUTPUT") != SKIP_CODE:
    failures.append("a build without NetCDF must skip (exit 125)")
  for failure in failures:
    print("FAIL:", failure)
  return 1 if failures else 0


if __name__ == "__main__":
  sys.exit(main())
