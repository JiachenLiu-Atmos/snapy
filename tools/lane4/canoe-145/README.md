# CANOE-145: evidence for the near-zero tracer gain

**Conclusion.** In the rebuilt JW06 deck the gain is FP32 rounding in the Runge-Kutta update of the tracer. It is not the positivity floor. FP64 tracers, the default since #448, remove it.

- **Code under test:** chengcli/snapy `6f3a89f136ff49fcbdbc0216d45adf1d74f04b3b` (same tree as main `1c65bf958be6d9eb056224c290fd240d528c24d2`), unpatched. This branch only adds files here; it is not the code under test.
- **Packages:** snapy 3.2.13.dev17+g6f3a89f1 (built from that commit), kintera 2.7.8, torch 2.10.0, Python 3.11. CPU only, macOS arm64, 2 threads per run.
- **Deck:** rebuilt from `examples/jw06.yaml` and `examples/jw06.py` of that commit. It is not Xi's deck.

## Files

| file | purpose |
|---|---|
| `gain.py` | the driver, byte for byte as run |
| `run_all.sh` | the exact options of the seven runs. It replaces the original shell wrappers, which held local paths |
| `decks/*.yaml` | the deck each run wrote and used |
| `raw/*.jsonl` | the driver's output, byte for byte: first line the start values, then one line per saved time |
| `check.py` | recomputes the table below and `totals.csv` from `raw/` alone |
| `totals.csv` | tracer totals and floor hits at every saved time, full precision |
| `SHA256SUMS` | checksums of all other files |

## Setup

- Six cubed-sphere panels of 24 x 24 (C24) or 48 x 48 (C48) cells, 26 levels, hllc, weno5, rk3, cfl 0.5, time step about 1.64 s.
- **Tracers:** seven uniform mixing ratios (1, 1e-3, 1e-6, 1e-9, 1e-12, 1e-15, 1e-20), one tracer that is exactly zero, and one compact pulse of 1e-12.
- **Gain:** (total - initial total) / initial total, with the total the sum of `scalar_s` times cell volume in FP64 over all interior cells.
- Saved at step 1 and every 200 steps. The C24 runs cover 6 h; the last saved time is step 13,200, at 5.998 h.

## Commands

The options of every run are in `run_all.sh`. For example:

```bash
export SNAPY_SRC=/path/to/snapy   # checkout of 6f3a89f1; Python must import a snapy built from it
python gain.py --arm key-on-fp32tr32 --resolution 24 --levels 26 --balanced --hours 6 --every 200 --threads 2 \
  --tracers "u:1,u:1e-3,u:1e-6,u:1e-9,u:1e-12,u:1e-15,u:1e-20,z,p:1e-12" --out o.jsonl
```

| run | options that differ |
|---|---|
| `c24-fp32tr` | `--arm key-on-fp32tr32` (FP32 hydro and FP32 tracers) |
| `c24-fp32tr-family` | the same without the pulse, `p:1e-12` |
| `c24-fp32tr-nolimiter` | `c24-fp32tr` with `--no-cov` |
| `c24-default` | `--arm key-on-fp32` (FP32 hydro, FP64 tracers) |
| `c24-keyoff64` | `--arm key-off-fp64` |
| `c48-fp32tr`, `c48-default` | `--resolution 48 --steps 2000` in place of `--hours 6` |

`--no-cov` sets `flux-covariance: false`. The EOS limiter is off in this deck, so this switches the tracer's positivity limiter off (`src/scalar/scalar.cpp:222`). It also removes the covariance flux.

## How the quantities are measured

- **Floor hits:** the model's own counter, buffer `scalar.positivity_hits` (`src/scalar/scalar.cpp:210` and `:230`), summed over the panels. The upper-bound limiter shares it, but no upper bound is set here, so every hit is the positivity floor.
- **Net of all limited fluxes:** `boundary_flux` in `gain.py` sums the final tracer fluxes, limiter included, over the walls and panel edges with the rk3 weights. It is all that the fluxes can add to the total. It does not show how much the floor moves between cells.
- **Rounding of the update:** `stage_audit` in `gain.py`. For each stage it computes `s0 + (s - s0) w1 + t w2` in FP64 from the stored fields, with `t = -dt * scalar.D` in the tracer's own precision. It sums (stored result - FP64 result) times volume, and carries each stage to the end of the step with the rk3 weights.

No instrumentation or patch was applied to snapy.

## Results, recomputed from `raw/` by `check.py`

| run | steps | gain of the 7 uniform tracers | floor hits | net of limited fluxes, at the end | rounding / gain - 1 |
|---|---:|---|---:|---:|---:|
| C24, FP32 tracers | 13,200 | -3.6049e-06 to -4.6235e-06 | 54,334,209 | 1.7e-15 | 1.1e-08 |
| C24, FP32 tracers, no pulse | 13,200 | the same | 0 | 1.7e-15 | 1.1e-08 |
| C24, FP32 tracers, limiter off | 13,200 | -3.6035e-06 to -4.6510e-06 | 0 | 1.7e-23 | 1.1e-08 |
| C24, default (FP64 tracers) | 13,200 | 2.3678e-14 to 3.7849e-14 | 47,312,635 | 1.5e-15 | not meaningful at round-off |
| C24, key off, FP64 | 13,200 | 2.3559e-14 to 3.7163e-14 | 1,212,327,400 | 2.1e-21 | not meaningful at round-off |
| C48, FP32 tracers | 2,000 | 1.5798e-09 to -3.8520e-07 | 12,636,780 | 3.4e-16 | 1.2e-05 |
| C48, default (FP64 tracers) | 2,000 | 3.6427e-15 to 5.4853e-15 | 12,111,175 | 3.3e-16 | not meaningful at round-off |

Gains are ordered by size. The last two columns give the largest value among the seven tracers.

- The totals of the seven uniform tracers are bitwise equal with and without the pulse, at all 67 saved times.
- The net of the limited fluxes reaches 2.1e-15 at earlier saved times of the two C24 runs with FP32 tracers and the limiter on.
- For the C48 run with FP32 tracers, the 1.2e-05 comes from the tracer whose gain is only 1.6e-9.
- The pulse tracer reaches one FP32 denormal below zero (-1.4e-45) in the FP32-tracer runs with the limiter on, and -4.9e-324 with the key off. With the limiter off it reaches -3.8e-23.

## Xi Zhang's C48 record: not checked here

From Xi's post (Slack ts 1798156113.068449):

- **Run:** snapy `258acc6f`, JW06 at C48 with 26 levels, 6 h, FP32 key on with FP32 tracers, before #448.
- **Gain:** the relative change of the global total over 6 h, summed as `scalar_s` times cell volume in double precision.
- **The gain of +6.5e-6 to +1.1e-5** came only from thin-layer tracers, with a background of 1e-12 and layers of 1e-9.
- **Uniform and smooth tracers** lost 7e-8 to 7e-7.
- **The FP64 arm** held every tracer to 4.4e-14.

## Limits

- **No thin-layer tracers were run here.** FP32 rounding is therefore the likely cause of Xi's gain; it was not shown directly for those tracers.
- **Our uniform-tracer loss at C24 is larger than Xi's at C48:** 3.6e-6 to 4.6e-6 against 7e-8 to 7e-7. This is unexplained.
- **Not run:** CUDA, and the full 6 h at C48.

## Left out

- The run logs. They repeat a subset of `raw/`.
- Two short timing runs of 20 steps, which are not used in any number.
- Model fields: none were saved.
