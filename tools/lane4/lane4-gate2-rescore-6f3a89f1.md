# Gate 2 under the settled rule, at `6f3a89f136ff49fcbdbc0216d45adf1d74f04b3b`

**Result: gate 2 passes on every deck.** For the default setting (FP32 hydro, FP64 tracers) the smallest margin is 40x on the moist deck and 42x on the dry deck. CPU only; CUDA is not run.

**One point differs from the request.** The request also asks for drift(100) <= 10 x drift(1). The settled note says that check was **withdrawn**. It is reported here as a number, not as a condition. If it were a condition, the dry deck would miss it (21.5) and so would the block-boundary deck (11.9).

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
| growth check | drift(100) <= 10 x drift(1) required | withdrawn; ratio recorded only |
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

| deck | N=0 offset (against the mean) | drift(100) / drift(1) | against the withdrawn x10 check |
|---|---:|---:|---|
| moist | 5.02e-10 | 6.5 | would pass |
| dry | 3.38e-10 | 21.5 | would miss |
| block boundary | 3.39e-10 | 11.9 | would miss |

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

Group C can run now. Score it only after the seats accept the allowance.

| file | source | sha256 |
|---|---|---|
| `gates_l4_rule.py` | [`tools/lane4/` at `1071c122`](https://github.com/JiachenLiu-Atmos/snapy/blob/1071c1220b4d0265c8f4427f8fbf061eded597cb/tools/lane4/gates_l4_rule.py) | `5957d6c6acc30d91eea20dec7950c74f3f9b3e19eef7894c2768801e45d5d38b` |
| `gates_419_v2.py` | this directory | `1353dc0c8a2a4f8d9a1c05e651580c8ab0557bc51b85587f3b89292d30062dcb` |

No deck files are needed as input: both drivers build their decks from `TREE/tests/test_reference_column.yaml`. The rule driver writes its decks to `--deckdir`; for `keyon32` they should have sha256 `56e52c50...` (moist) and `5abdaa1d...` (dry), as in these CPU runs. Copies of the six decks from the CPU runs are in `decks/`, for comparison only.

## Not run

CUDA. The gate 3 upper bound is not scored here; its allowance is in the separate derivation.
