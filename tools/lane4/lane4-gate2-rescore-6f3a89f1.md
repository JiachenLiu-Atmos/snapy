# Gate 2 under the settled rule, at `6f3a89f136ff49fcbdbc0216d45adf1d74f04b3b`

**Result: gate 2 passes on every deck.** For the default setting (FP32 hydro, FP64 tracers) the smallest margin is 40x on the moist deck and 42x on the dry deck. These are the CPU values. **CUDA passes too:** its smallest margin for this setting is 45x (dry deck, 100 steps). See "CUDA results".

**The 10x growth check is withdrawn and stays withdrawn.** The request listed drift(100) <= 10 x drift(1), but the settled note had withdrawn it. Xi Zhang confirmed on 2026-12-24 (Slack ts 1798147387.371829) that it stays withdrawn. The ratios are recorded without a pass or fail: 6.5 (moist), 21.5 (dry) and 11.9 (two-block).

Code: chengcli/snapy tree `ac30a1bb29d511f500bf44bf335171403e7aa529`, the same as main `1c65bf958be6d9eb056224c290fd240d528c24d2`. snapy 3.2.13.dev17+g6f3a89f1 imported from the build of that commit, kintera 2.7.8, torch 2.10.0, macOS arm64.

## The rule

Source: JiachenLiu-Atmos/snapy, commit `1071c1220b4d0265c8f4427f8fbf061eded597cb`, [`tools/lane4/lane-4-code-proposal.md:57-65`](https://github.com/JiachenLiu-Atmos/snapy/blob/1071c1220b4d0265c8f4427f8fbf061eded597cb/tools/lane4/lane-4-code-proposal.md#L57-L65), "Gate-2 rule (settled by Jiachen, Sihe and Xinyue)":

> - **keyon32 (FP64 tracer, FP32 density departure):** the uniform-tracer drift, max over owned cells of |r_i(N)/r_i(0) − 1|, is at most k (u₆₄ + u₃₂ D), with k = 64 at N=1 and k = 640 at N=100.
>   - The drift is measured from each cell's own N=0 value.
>   - D is the maximum over steps 0..N, sampled at step ends, of the maximum over owned cells of |ρ′|/ρ_d. Step 0 is the initial state as stored in FP32.
>   - The N=0 seeding offset enters neither the drift, D nor the limit. It is recorded beside the drifts at N=1 and N=100.
>   - u₃₂ = 2⁻²⁴ and u₆₄ = 2⁻⁵³. The u₆₄ term keeps the limit usable when ρ′ is near zero.
> - **keyon32tr32:** keeps the plain #419 limits, 64 u₃₂ = 3.81e-6 at N=1 and 640 u₃₂ = 3.81e-5 at N=100.
> - **keyoff64:** keeps its FP64 limits, 64 u₆₄ and 640 u₆₄.
> - **The ×10 growth check, drift(N=100) ≤ 10 × drift(N=1), is withdrawn.** Sihe withdrew it at ts 1798018952; Xinyue and I agree to drop it. His reason: the ratio measures the offset share of the N=1 drift, not growth.

Differences from the summary in the request:

| point | request | note |
|---|---|---|
| growth check | drift(100) <= 10 x drift(1) required | withdrawn; confirmed by Xi Zhang on 2026-12-24; ratio recorded only |
| D | at the end of each step | maximum over the step ends 0..N, including the initial state |
| k | not stated | 64 at N=1, 640 at N=100 |

## Default setting: FP32 hydro, FP64 tracers

Moist and dry: the branch's own driver, `tools/lane4/gates_l4_rule.py`, unmodified. Block boundary: the inventory deck of the last score.

| deck | N | drift | D | limit | margin | earlier margin | result |
|---|---:|---:|---:|---:|---:|---:|---|
| moist | 1 | 1.313e-9 | 1.386e-2 | 5.286e-8 | **40x** | 40x | PASS |
| moist | 100 | 8.490e-9 | 1.386e-2 | 5.286e-7 | **62x** | 51x | PASS |
| dry | 1 | 5.223e-10 | 1.240e-2 | 4.731e-8 | **91x** | 91x | PASS |
| dry | 100 | 1.124e-8 | 1.240e-2 | 4.731e-7 | **42x** | 42x | PASS |
| block boundary, +10 and -10 m/s | 1 | 5.183e-10 | 1.240e-2 | 4.731e-8 | **91x** | - | PASS |
| block boundary, +10 and -10 m/s | 100 | 6.183e-9 | 1.240e-2 | 4.731e-7 | **77x** | - | PASS |

Recorded only:

| deck | N=0 offset (against the mean) | drift(100) / drift(1) |
|---|---:|---:|
| moist | 5.02e-10 | 6.5 |
| dry | 3.38e-10 | 21.5 |
| block boundary (two blocks) | 3.39e-10 | 11.9 |

- **D over steps 1..N** is 1.369e-2 (moist) and 1.214e-2 (dry and block boundary). Every case passes with it too.
- **Does the rule cover the block-boundary deck?** Its definitions apply unchanged, because they are stated by dtype and per cell. The note does not name this deck: it adopts the moist deck, with a dry run beside it. So treat these rows as supplementary.
- **Why the moist margin moved from 51x to 62x: tested.** The same driver on builds of the commits in between gives 51.4x at `29df4491`, `bb91d9d0`, main `8ae4aab0` and main `ebd8d2ac`, then 62.3x at main `5812a1fa` and at `6f3a89f1`. The step is #482, which changed how the FP32 vapour and cloud rows are combined. The dry deck has no such rows and gives 42.1x on all six builds.

## The other two settings

| deck | setting | drift N=1 / 100 | limit N=1 / 100 | margin | result |
|---|---|---|---|---|---|
| moist | FP32 tracers | 9.81e-8 / 1.17e-6 | 3.81e-6 / 3.81e-5 | 39x / 33x | PASS |
| dry | FP32 tracers | 1.20e-7 / 1.24e-6 | 3.81e-6 / 3.81e-5 | 32x / 31x | PASS |
| moist | key off, FP64 | 4.4e-16 / 3.9e-15 | 7.11e-15 / 7.11e-14 | 16x / 18x | PASS |
| dry | key off, FP64 | 4.4e-16 / 4.9e-15 | 7.11e-15 / 7.11e-14 | 16x / 15x | PASS |

## CUDA results

**Gates 1 and 2 and the lower bound s >= 0 pass on CUDA on every deck and setting run.** For the default setting the smallest gate 2 margin is 45x (dry deck, 100 steps). This agrees with the result Sihe posted on 2026-12-24 (Slack ts 1798147859.433319).

**The upper bound s <= b rho (gate 3) is NOT SCORED**, on CPU or CUDA.

**Data.** Runs by Sihe, one L40S card: cshsgy/snapy, commit `06d1feb793eb451075d1c4a509fb4eb3d97c7609`, [`figs/lane4/pr479/gates-cuda-6f3a89f1/`](https://github.com/cshsgy/snapy/tree/06d1feb793eb451075d1c4a509fb4eb3d97c7609/figs/lane4/pr479/gates-cuda-6f3a89f1). All 28 files listed in its `SHA256SUMS.txt` match.

| item | value | where it is recorded |
|---|---|---|
| snapy | CUDA build of `6f3a89f136ff49fcbdbc0216d45adf1d74f04b3b` | README; the JSONs give only the package folder name |
| driver | `8a34f9e7fb7344095f9a1b9ae2ce04897662cd66` | README |
| kintera | 2.7.8 | the seven `gates_419_v2.py` JSONs |
| card | one L40S | README |
| PyTorch and pyharp versions | **not recorded** | - |

**How the tables were made.** Drift, D, inventory and min s are read from the JSONs. Limits and margins are recomputed from them with the rule above, and equal the limits the drivers wrote. The CPU columns come from the same two drivers and commands at `8a34f9e7`, on the build described at the top. The decks (`deck_sha256`, moist and dry) and D are identical on CPU and CUDA.

The JSON fields `drift_pass` and `all_pass` are `false` for the default setting. They use the original #419 drift limit, which the settled rule replaced for this setting, and are not used here.

### Gate 2, uniform-tracer drift

Files: `moist_*.json`, `dry_*.json`, `inv_p10.json`, `inv_m10.json`.

| deck | setting | N | CUDA drift | D | limit | CUDA margin | CPU drift | CPU margin | CUDA - CPU | result |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| moist | FP32 hydro, FP64 tracers | 1 | 3.803e-10 | 1.386e-2 | 5.286e-8 | **139x** | 1.313e-9 | 40x | -9.3e-10 | PASS |
| moist | FP32 hydro, FP64 tracers | 100 | 9.980e-9 | 1.386e-2 | 5.286e-7 | **53x** | 8.490e-9 | 62x | +1.5e-9 | PASS |
| dry | FP32 hydro, FP64 tracers | 1 | 4.359e-10 | 1.240e-2 | 4.731e-8 | **109x** | 5.223e-10 | 91x | -8.6e-11 | PASS |
| dry | FP32 hydro, FP64 tracers | 100 | 1.049e-8 | 1.240e-2 | 4.731e-7 | **45x** | 1.124e-8 | 42x | -7.5e-10 | PASS |
| block boundary, +10 m/s | FP32 hydro, FP64 tracers | 1 | 4.043e-10 | 1.240e-2 | 4.731e-8 | **117x** | 5.183e-10 | 91x | -1.1e-10 | PASS |
| block boundary, +10 m/s | FP32 hydro, FP64 tracers | 100 | 8.076e-9 | 1.240e-2 | 4.731e-7 | **59x** | 6.183e-9 | 77x | +1.9e-9 | PASS |
| block boundary, -10 m/s | FP32 hydro, FP64 tracers | 1 | 4.043e-10 | 1.240e-2 | 4.731e-8 | **117x** | 5.183e-10 | 91x | -1.1e-10 | PASS |
| block boundary, -10 m/s | FP32 hydro, FP64 tracers | 100 | 8.076e-9 | 1.240e-2 | 4.731e-7 | **59x** | 6.183e-9 | 77x | +1.9e-9 | PASS |
| moist | FP32 tracers | 1 | 6.048e-8 | - | 3.815e-6 | **63x** | 9.806e-8 | 39x | -3.8e-8 | PASS |
| moist | FP32 tracers | 100 | 8.599e-7 | - | 3.815e-5 | **44x** | 1.172e-6 | 33x | -3.1e-7 | PASS |
| dry | FP32 tracers | 1 | 8.062e-8 | - | 3.815e-6 | **47x** | 1.197e-7 | 32x | -3.9e-8 | PASS |
| dry | FP32 tracers | 100 | 7.258e-7 | - | 3.815e-5 | **53x** | 1.238e-6 | 31x | -5.1e-7 | PASS |
| moist | key off, FP64 | 1 | 4.441e-16 | - | 7.105e-15 | **16x** | 4.441e-16 | 16x | 0 | PASS |
| moist | key off, FP64 | 100 | 4.330e-15 | - | 7.105e-14 | **16x** | 3.886e-15 | 18x | +4.4e-16 | PASS |
| dry | key off, FP64 | 1 | 4.441e-16 | - | 7.105e-15 | **16x** | 4.441e-16 | 16x | 0 | PASS |
| dry | key off, FP64 | 100 | 5.107e-15 | - | 7.105e-14 | **14x** | 4.885e-15 | 15x | +2.2e-16 | PASS |

- The largest CPU/CUDA ratio is 3.5, on the moist deck at N = 1, where CPU is the larger. Both are far below the limit.
- The block-boundary rows are supplementary, as on CPU.

Recorded only, without a pass or fail (the 10x growth check is withdrawn):

| deck | setting | CUDA drift(100) / drift(1) | CPU |
|---|---|---:|---:|
| moist | FP32 hydro, FP64 tracers | 26.2 | 6.5 |
| dry | FP32 hydro, FP64 tracers | 24.1 | 21.5 |
| block boundary, +10 m/s | FP32 hydro, FP64 tracers | 20.0 | 11.9 |
| block boundary, -10 m/s | FP32 hydro, FP64 tracers | 20.0 | 11.9 |
| moist | FP32 tracers | 14.2 | 12.0 |
| dry | FP32 tracers | 9.0 | 10.3 |
| moist | key off, FP64 | 9.8 | 8.8 |
| dry | key off, FP64 | 11.5 | 11.0 |

### Gate 1, inventory

Largest |I(N) - I(0)| / I(0) of the two tracers. Limit: 16 u at N = 1 and 160 u at N = 100, with u of the tracer dtype.

| deck | setting | N | CUDA | limit | CUDA margin | CPU | CUDA - CPU | result |
|---|---|---:|---:|---:|---:|---:|---:|---|
| moist | FP32 hydro, FP64 tracers | 1 | 2.0e-16 | 1.78e-15 | 9x | 0 | +2.0e-16 | PASS |
| moist | FP32 hydro, FP64 tracers | 100 | 3.3e-16 | 1.78e-14 | 54x | 2.0e-16 | +1.3e-16 | PASS |
| dry | FP32 hydro, FP64 tracers | 1 | 0 | 1.78e-15 | - | 1.6e-16 | -1.6e-16 | PASS |
| dry | FP32 hydro, FP64 tracers | 100 | 0 | 1.78e-14 | - | 4.9e-16 | -4.9e-16 | PASS |
| block boundary, +10 m/s | FP32 hydro, FP64 tracers | 1 | 1.7e-16 | 1.78e-15 | 11x | 2.0e-16 | -3.4e-17 | PASS |
| block boundary, +10 m/s | FP32 hydro, FP64 tracers | 100 | 1.7e-16 | 1.78e-14 | 105x | 4.1e-16 | -2.4e-16 | PASS |
| block boundary, -10 m/s | FP32 hydro, FP64 tracers | 1 | 0 | 1.78e-15 | - | 2.0e-16 | -2.0e-16 | PASS |
| block boundary, -10 m/s | FP32 hydro, FP64 tracers | 100 | 3.4e-16 | 1.78e-14 | 53x | 4.1e-16 | -6.8e-17 | PASS |
| moist | FP32 tracers | 1 | 1.9e-8 | 9.54e-7 | 49x | 2.6e-8 | -6.8e-9 | PASS |
| moist | FP32 tracers | 100 | 4.3e-7 | 9.54e-6 | 22x | 1.3e-7 | +3.0e-7 | PASS |
| dry | FP32 tracers | 1 | 6.3e-9 | 9.54e-7 | 153x | 1.4e-8 | -7.6e-9 | PASS |
| dry | FP32 tracers | 100 | 4.9e-8 | 9.54e-6 | 195x | 3.2e-7 | -2.7e-7 | PASS |
| moist | key off, FP64 | 1 | 0 | 1.78e-15 | - | 1.7e-16 | -1.7e-16 | PASS |
| moist | key off, FP64 | 100 | 6.1e-16 | 1.78e-14 | 29x | 2.0e-16 | +4.1e-16 | PASS |
| dry | key off, FP64 | 1 | 0 | 1.78e-15 | - | 1.6e-16 | -1.6e-16 | PASS |
| dry | key off, FP64 | 100 | 4.9e-16 | 1.78e-14 | 36x | 4.9e-16 | 0 | PASS |

A dash means that the change is exactly 0. The five bound-deck runs also keep the inventory within these limits.

### Lower bound, s >= 0

Checked after every RK stage of 100 steps. In all 13 CUDA runs the smallest s is exactly 0 and there are 0 negative cells. The CPU runs give the same. **PASS.**

### Upper bound on the bound deck: not scored

`bound_keyon32.json`, `bound_keyon32tr32.json`, `bound_keyon64.json`, `bound_keyoff64.json` and `bound_control.json` were made with `gates_419_v2.py`. They do not contain the flux sum X or the per-step excess that the gate 3 derivation needs. Scoring waits for two things:

1. Both seats accept the [derivation](lane4-gate3-allowance-derivation.md), as it stands at `41775a9735c1e00b6b978191acb1877ac51a1593`.
2. The bound deck is rerun on CUDA with `gates_419_v4.py`.

No excess from these files is quoted or compared with the allowance here.

## CUDA driver check

**`gates_419.py` (sha256 `ce8c4abd...`) was not enough.** It did not record D at step ends, the drift from each cell's own start against the FP64 density, or the inputs of the gate 3 allowance.

**`gates_419_v2.py`** (sha256 `1353dc0c8a2a4f8d9a1c05e651580c8ab0557bc51b85587f3b89292d30062dcb`) only adds recorded quantities:
- `gate2_rule`: cell drift, D at step ends (0..N and 1..N), limit, margin, N=0 offset, ratio.
- `gate3_inputs`: D over all stages, the gross dry Courant number C, the density range R, the tracer flux ratio Cs, and the largest excess through steps 1 and 100. It does not evaluate the allowance.

Checks on CPU: in all 24 cases of the last score, every field of the old driver is identical. On the block-boundary deck its gate 2 numbers equal those of Sihe's `bb_l4.py`.

The moist and dry decks run with the rule driver, which already records everything gate 2 needs.

### Commands for Sihe

`TREE` is a source checkout of `6f3a89f136ff49fcbdbc0216d45adf1d74f04b3b`. The imported `snapy` must be a CUDA build of the same commit. Run from this directory.

```bash
mkdir -p out
# A. gate 2, moist and dry decks: 6 runs
for arm in keyon32 keyon32tr32 keyoff64; do
  python gates_l4_rule.py --snapy TREE --arm $arm --device cuda --steps 100 --deckdir out/decks-moist --out out/moist_$arm.json
  python gates_l4_rule.py --snapy TREE --arm $arm --device cuda --steps 100 --dry --deckdir out/decks-dry --out out/dry_$arm.json
done

# B. gates 1, 2 and 3 on the block-boundary deck: 2 runs
python gates_419_v2.py --snapy TREE --arm keyon32 --device cuda --wind 10  --out out/inv_p10.json
python gates_419_v2.py --snapy TREE --arm keyon32 --device cuda --wind -10 --out out/inv_m10.json

# C. gate 3 upper bound: 4 runs, plus 1 control that shows the bound limiter acts
for arm in keyon32 keyon32tr32 keyon64 keyoff64; do
  python gates_419_v2.py --snapy TREE --arm $arm --device cuda --fixture bound --out out/bound_$arm.json
done
python gates_419_v2.py --snapy TREE --arm keyon32 --device cuda --fixture bound --no-bound --out out/bound_control.json
```

All 13 commands have been run (see "CUDA results"). For gate 3, group C is replaced by the `gates_419_v4.py` commands in the gate 3 note.

| file | source | sha256 |
|---|---|---|
| `gates_l4_rule.py` | [`tools/lane4/` at `1071c122`](https://github.com/JiachenLiu-Atmos/snapy/blob/1071c1220b4d0265c8f4427f8fbf061eded597cb/tools/lane4/gates_l4_rule.py) | `5957d6c6acc30d91eea20dec7950c74f3f9b3e19eef7894c2768801e45d5d38b` |
| `gates_419_v2.py` | this directory | `1353dc0c8a2a4f8d9a1c05e651580c8ab0557bc51b85587f3b89292d30062dcb` |

No deck files are needed as input: both drivers build their decks from `TREE/tests/test_reference_column.yaml`. The rule driver writes its decks to `--deckdir`; for `keyon32` they should have sha256 `56e52c50...` (moist) and `5abdaa1d...` (dry), as in these CPU runs. Copies of the six decks from the CPU runs are in `decks/`, for comparison only.

## Not run

The bound deck on CUDA with `gates_419_v4.py`. The gate 3 upper bound is not scored here; its allowance is in the separate derivation. The key-on FP64 setting is not scored for gate 2 on CPU or CUDA, and the block-boundary deck was run on CUDA only in the default setting.
