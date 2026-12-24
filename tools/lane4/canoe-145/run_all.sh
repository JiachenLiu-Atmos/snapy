#!/bin/bash
# The seven runs of CANOE-145. Set SNAPY_SRC to a checkout of chengcli/snapy 6f3a89f136ff49fcbdbc0216d45adf1d74f04b3b
# and make Python import a snapy built from that commit. Each run writes its deck and OUT/<name>/o.jsonl.
# C24: about 1.3 to 2 hours each with five runs side by side; C48: about 1 hour each for 2000 steps.
set -e
HERE=$(cd "$(dirname "$0")" && pwd); OUT=${OUT:-$PWD/out}; PY=${PY:-python}; : "${SNAPY_SRC:?set SNAPY_SRC}"; export SNAPY_SRC
F="u:1,u:1e-3,u:1e-6,u:1e-9,u:1e-12,u:1e-15,u:1e-20,z"; P="$F,p:1e-12"
run() { n=$1; shift; mkdir -p "$OUT/$n"; (cd "$OUT/$n"; $PY "$HERE/gain.py" --levels 26 --balanced --every 200 --threads 2 --out o.jsonl "$@" > log 2>&1); }
run c24-fp32tr           --resolution 24 --hours 6 --arm key-on-fp32tr32 --tracers "$P"
run c24-fp32tr-family    --resolution 24 --hours 6 --arm key-on-fp32tr32 --tracers "$F"
run c24-fp32tr-nolimiter --resolution 24 --hours 6 --arm key-on-fp32tr32 --no-cov --tracers "$P"
run c24-default          --resolution 24 --hours 6 --arm key-on-fp32 --tracers "$P"
run c24-keyoff64         --resolution 24 --hours 6 --arm key-off-fp64 --tracers "$P"
run c48-fp32tr           --resolution 48 --steps 2000 --arm key-on-fp32tr32 --tracers "$P"
run c48-default          --resolution 48 --steps 2000 --arm key-on-fp32 --tracers "$P"
