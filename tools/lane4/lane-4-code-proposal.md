# Lane-4 code proposal (Jiachen, lane-4 design author), with route timing

- **Base:** chengcli/snapy `899c6d70e8f02446a47e56688a22d42b55929ae8`. The patches also pass `git apply --check` on main `4d51ee2340d0e84471aa6226a4fa0db24885184c`.
- **Gate deck:** Sihe's set, cshsgy/snapy `87d41060dd373e56022bd8bdc2695da69649336f` (decks and driver v3 unchanged).
- **Machine for my runs:** CPU only, macOS arm64, torch 2.10.0. GPU cost was measured by Xinyue (see Status).

## Status
- **×10 growth check: dropped** by Sihe (withdrawn, ts 1798018952), Xinyue (ts 1798018979) and me. The gate-2 section below now carries Xinyue's text.
- **Votes:** (a) in, (b) out, (c) out, (d) in with its departures from #419 recorded.
- **Gate-2 limit:** settled by Jiachen, Sihe and Xinyue (see the gate-2 section).
- **GPU gates:** Sihe's rerun at `138f74f991b47b7ffe1ac7147d79e92575bf5ac5`, (a) alone, on CPU and L40S, replaced the (a)+(c) tables (see his two sections below). Xinyue's RTX 4000 cross-check of `899c6d70e8f02446a47e56688a22d42b55929ae8` matches Sihe's baseline.
- **GPU cost of (a) (Xinyue, RTX 4000, this note's tracer-heavy deck, keyon32):** at 1024x256, base 128.63 and (a) 131.53 ms/step (+2.25%), peak memory 759 to 796 MiB. At 128x32 the difference is not resolved.

## What goes in
| line | decision | net src/ | effect on keyon32 (gate deck) |
|---|---|---|---|
| (a) FP64 tracer flux register under the FP32 key | **in** | +9 | gate 3: min s −7.08e-20 → 0, 215 → 0 negative cell-stages |
| (c) defer the tracer's own flux-covariance row under the FP32 key (#419 L4.1, lines 2340-2341) | **out** | 0 (was +4) | no gate needs it: with (b) out, the gate-2 drifts are the same with and without it. As pushed at `155928177334c64e458278cd98d8ff6c4389adc7` it also turned off the tracer positivity limiter on `limiter: false` decks: dry Straka, CUDA, 100 steps, 0 → 56,739 negative cell-stages. It raised the pulse tracer's relative L2 difference from key-on FP64 from about 1e-8 to 6.8e-5 on the gate decks (CPU, 100 steps). Its docs paragraph, `5fdab250af2c4756bf5d20dc06474d0e19dd2688`, is out too. If (c) returns later, it needs `limiter() \|\| cov \|\| fp32_perturbation()` at `src/scalar/scalar.cpp:225` (line number at `155928177334c64e458278cd98d8ff6c4389adc7`) plus a `limiter: false` RED/GREEN test |
| (b) wide density departure | **out** | (+12) | would pass gate 2 at FP64 limits; costs +84 B/cell |
| (d) gate deck | keep Sihe's deck for gates 1 to 3, with its departures from #419 L4.3 recorded: (1) it is moist (H2O and H2O(l) with nucleation), where the note says stratified dry air (line 2461); (2) it is one block, so no tracer crosses a Cartesian block boundary (line 2462); (3) it does not reverse the mass flux or check the upwind donor in both directions (lines 2463-2464). A dry ideal-moist/HLLC gate-2 run is recorded beside it. The block-boundary and flux-reversal checks stay open | 0 | stock dry Straka can't host gate 3 unchanged (`scalar.cpp:34-37`; L4.3 lines 2524-2525) |
| gate 2 | settled rule, below | 0 | — |

## Branch (for Sihe's three-arm rerun; not a PR)
JiachenLiu-Atmos/snapy **`lane4/fp32-tracer-proposal`**, head **`138f74f991b47b7ffe1ac7147d79e92575bf5ac5`**. Its code tree equals `4a81816bd06f6b0931576c83a90c89a84b394543`, so the proposal is (a) alone:
1. `4a81816bd06f6b0931576c83a90c89a84b394543`: Keep the tracer flux register in the tracer dtype under the FP32 key. This is (a); parent `899c6d70e8f02446a47e56688a22d42b55929ae8`; 3 files, +14/−5.
2. `155928177334c64e458278cd98d8ff6c4389adc7`, (c), and `5fdab250af2c4756bf5d20dc06474d0e19dd2688`, its docs paragraph: both reverted by later fast-forward commits.

Checks before the push:
- Both commit trees are byte-identical to the built and tested patches (A2 sha256 faf3ba7f…8ecf, C a1670f6f…679f).
- With A2 and with A2+C, keyoff64's gates, bounds and I0 are identical to 899c6d70.
- keyoff64's state after 100 steps (`scalar_s`, ρ_d) is **bitwise equal** to the clean build.
- The push was a new branch on my fork, no force, nothing upstream.

## Route timing (Xi, ts 1798017028)
CPU ms/step from `l4prop/time_steps.py <deck> [--nvar 16 --nx1 128 --nx2 32] --warm 10 --steps 40`: median of 5 interleaved repeats, OMP_NUM_THREADS=1, on Sihe's decks with the driver's initial state.
- **Gate deck:** 32×4, nvar 2.
- **Tracer-heavy deck:** the same box at 128×32, nvar 16 (1 uniform + 15 pulses).
- Gate results come from `gates_l4.py --steps 100`.

| route | code | gate deck ms/step (spread) | heavy ms/step (spread) | gate-2 drift N1 / N100 | gates 1/2/3, written #419 limits | gates under the earlier unscaled gate-2 rule (keyon32: 64 u₃₂ / 640 u₃₂), not the settled one |
|---|---|---|---|---|---|---|
| keyon32 as is: also the cost of "change the limit" and "fail the arm" | none | **3.33** (±2.0%) | **21.29** (±1.5%) | 1.707e-9 / 1.043e-8 | pass / MISS / MISS | pass / pass / **MISS** |
| (a)+(c), measured before (c) was dropped | +13 | 3.23 (±2.6%), −3.0% | 20.62 (±2.5%), −3.2% | 1.707e-9 / 1.043e-8 | pass / MISS / pass | **pass / pass / pass** |
| (a)+(c)+(b), wide departure | +25 | 3.37 (±3.9%), +1.3% | 22.16 (±6.5%), +4.1% | 6.661e-16 / 2.998e-15 | pass / pass / pass | pass / pass / pass |
| keyon32tr32: FP32 tracer storage instead of the FP64-tracer default | none (opt-in) | 3.37 (±2.6%), +1.1% | **15.86** (±1.6%), **−25.5%** | 9.244e-8 / 1.217e-6 | pass / pass / pass | pass / pass (#419 u₃₂ limits; N100/N1 = 13.2 recorded, not a check) / pass |

- Differences inside the spread are not resolved: (a)+(c) at −3% sits within the ±2–3% spread. B's heavy spread includes one 24.82 ms outlier.
- FP64 tracer storage (R2-1 as merged) costs +34% against FP32 tracers on the heavy deck (21.29 against 15.86 ms). This is the "FP64 tracer-state switch" route; that cost is already on main, and (a)+(c) adds nothing measurable to it on this CPU deck. On the GPU, (a) alone costs +2.25% at 1024x256 (see Status).
- Footprint, bytes per cell including ghosts: clean 355.9 (nvar 2) / 896.9 (nvar 16); (a) adds 8·nvar; (b) adds 84 more.
- keyon32tr32's N100/N1 ratio is 13.2 in my run (1.217e-6 / 9.24e-8) and 13.1 in Sihe's CPU table at 15592817 (1.218e-6 / 9.274e-8). Either way it sits about 30× inside its u₃₂ limit at N=100 (3.81e-5). It is kept as a recorded number only; the ×10 check it was measured against has been dropped (see the gate-2 section).

**The combine-only route (a fix to the tracer combine that keeps FP32 storage)** cannot move gate 2. Gate 2's tested cause is the FP32 density departure, not the tracer arithmetic. Existing measurements on the gate deck:
- The keyon32 default already keeps the tracer state, its divergence and its RK combine in FP64 (R2-1), and gate 2 is 1.707e-9 at N1.
- Forming the tracer face ratio, flux and carrier density in FP64 as well leaves N1 at 1.696e-9.
- Only widening the departure moves it: 2.27e-11 with the state alone, 6.66e-16 with (a)+ratio+(c).

## Gate-2 rule (settled by Jiachen, Sihe and Xinyue)
- **keyon32 (FP64 tracer, FP32 density departure):** the uniform-tracer drift, max over owned cells of |r_i(N)/r_i(0) − 1|, is at most k (u₆₄ + u₃₂ D), with k = 64 at N=1 and k = 640 at N=100.
  - The drift is measured from each cell's own N=0 value.
  - D is the maximum over steps 0..N, sampled at step ends, of the maximum over owned cells of |ρ′|/ρ_d. Step 0 is the initial state as stored in FP32.
  - The N=0 seeding offset enters neither the drift, D nor the limit. It is recorded beside the drifts at N=1 and N=100.
  - u₃₂ = 2⁻²⁴ and u₆₄ = 2⁻⁵³. The u₆₄ term keeps the limit usable when ρ′ is near zero.
- **keyon32tr32:** keeps the plain #419 limits, 64 u₃₂ = 3.81e-6 at N=1 and 640 u₃₂ = 3.81e-5 at N=100.
- **keyoff64:** keeps its FP64 limits, 64 u₆₄ and 640 u₆₄.
- **The ×10 growth check, drift(N=100) ≤ 10 × drift(N=1), is withdrawn.** Sihe withdrew it at ts 1798018952; Xinyue and I agree to drop it. His reason: the ratio measures the offset share of the N=1 drift, not growth.
  - CUDA keyon32: 8.462e-9 / 7.499e-10 = 11.3.
  - CPU keyoff64: 4.441e-15 / 2.220e-16 = 20.
  - Xinyue's RTX 4000 run of 899c6d70 also gives 11.3 for keyon32.
- **Recorded ratios (numbers only, no longer a check):**
  - keyon32tr32: 13.1 in Sihe's CPU table at 15592817 (1.218e-6 / 9.274e-8), 13.2 in mine.
  - keyon32: 6.1 on my CPU (1.043e-8 / 1.707e-9), 4.65 in Sihe's CPU table.
- **Why scaled:** the unscaled keyon32 limit is loose: Sihe's first pass gives 8.462e-09 against 3.81e-05 at N=100 on CUDA, about 4,500× inside. Under the settled rule, his rule pass gives a limit of 5.29e-07 against a per-cell drift of 8.186e-09 (CUDA, 65×) and 8.479e-09 (CPU, 62×) on the moist deck at N=100 (Sihe's official figures; see his two sections below).
- **Headroom, keyon32, settled rule (limit ÷ per-cell drift):** official figures are from Sihe's rule pass at `138f74f9` with driver `728e28a8` (Slack ts 1798024640; JSON in his bundle `dbc6da47`). Driver: JiachenLiu-Atmos/snapy branch `lane4/gate2-rule-driver`, commit `728e28a857f40cb49daa0f638e88d48a013a09b9`, `tools/lane4/gates_l4_rule.py` (sha256 `5957d6c6acc30d91eea20dec7950c74f3f9b3e19eef7894c2768801e45d5d38b`).

  | deck | N | Sihe CPU | Sihe L40S | Jiachen CPU (second machine, cross-check) |
  |---|---|---|---|---|
  | moist | 1 | **37×** | 139× | 40× |
  | moist | 100 | 62× | 65× | 51× |
  | dry | 1 | 90× | 109× | 91× |
  | dry | 100 | 45× | 45× | 42× |

  - **Tightest clean keyon32 case on the two gate decks: 37× (moist deck, CPU, N=1).** The N=100 figures don't show it. Beyond the gate decks, Xinyue's saved (a)+(c) run with a 1e-4 K bubble on the dry deck gave 12× at N=100 (her figure; not rerun).
  - The dry deck is Jiachen's dry-air variant of Sihe's fixture.
  - **Why Jiachen's moist figures differ from Sihe's CPU figures (51× against 62× at N=100, 40× against 37× at N=1) has not been traced.**
- **Measured drifts stay in the table**, as above.
- **The N=0 seeding offset** (5.02e-10, from `src/mesh/meshblock.cpp:510-515`) is the same storage: s is formed from the FP64 total, then ρ′ is stored in FP32. It is recorded beside the drifts and enters neither D nor the limit.
- **User-facing line:** "Under `dynamics.perturbation` with `precision: float32` and the default FP64 tracers, a tracer that starts uniform stays uniform to the FP32 rounding of the stored density departure, not to FP64 rounding (measured: about 1e-9 after 1 step and 1e-8 after 100 steps on the gate decks, 5e-8 after 100 steps on dry Straka). Tracer totals are conserved to FP64 rounding. With `tracer-precision: float32`, both hold only to FP32 rounding."
- I am not changing any other limit. Gate 1 and gate 3 limits stay as written.

## Sihe's first pass at 138f74f9, (a) alone, v3 driver 0b301025 (Slack ts 1798024624)
Sihe's measurement at `138f74f991b47b7ffe1ac7147d79e92575bf5ac5`, three arms, on CPU and twice on the L40S.

Sihe's command and table, copied exactly from his post (Slack ts 1798024624). Context from his post: tree 3d9211e7 == (a) 4a81816b, v3 driver 0b301025, 100 steps, decks b86d3148 / 56e52c50 / 9e843eab, a CPU NETCDF=ON build and a CUDA sm_89 build on the L40S, CUDA run twice.

```
python gates_l4.py --snapy <wt> --arm <arm> --device <cpu|cuda> --steps 100 --deckdir decks --out <json>

arm          dev   gate1 N1/N100  gate2 drift N1  N100       plain lim  gate2  gate3 neg/min s  N0 offset   all
keyoff64     cpu   pass/pass      2.220e-16       4.441e-15  7.1e-14    pass   0 / 0            0           PASS
keyoff64     cuda  pass/pass      4.441e-16       4.330e-15  7.1e-14    pass   0 / 0            0           PASS
keyon32      cpu   pass/pass      1.816e-09       8.448e-09  7.1e-14    FAIL   0 / 0            9.77e-08    FAIL
keyon32      cuda  pass/pass      7.499e-10       8.462e-09  7.1e-14    FAIL   0 / 0            8.41e-08    FAIL
keyon32tr32  cpu   pass/pass      9.274e-08       1.218e-06  3.8e-05    pass   0 / 0            9.77e-08    PASS
keyon32tr32  cuda  pass/pass      8.339e-08       7.818e-07  3.8e-05    pass   0 / 0            8.41e-08    PASS
```

**Cross-check against his committed summary** (`results/first_pass/summary.md`, below):
- **Numbers:** every number agrees.
- **Label:** the post's "N0 offset" heading is a mislabel. That column is the FP32 total-density offset after step 100, as the summary's heading at `dbc6da47` now says.
- **Other differences, formatting only:**
  - The post rounds `plain lim` to 7.1e-14 / 3.8e-05 and that offset column to 9.77e-08 / 8.41e-08. The summary gives 7.11e-14 / 3.81e-05 and 9.770e-08 / 8.408e-08.
  - The post merges the two identical CUDA runs into one row; the summary lists run1 and run2.
  - The post's command uses `<wt>` and `--deckdir decks`; the summary's uses `<worktree>` and `--deckdir aam/lane4/decks`.
  - The summary writes verdicts as True/False where the post writes pass/FAIL.

**Source of the JSON:** cshsgy/snapy branch `sihe/lane4-gates` at `dbc6da47fe815164720c14653185d218c68676dd`, directory `figs/lane4/rerun138f/` (one commit on `93847668`, which Sihe posted at Slack ts 1798024679; it relabels one column of `summary.md`, with numbers unchanged). The summary below is `results/first_pass/summary.md` from that bundle, copied verbatim. Its sha256 is `1584ecc15237d5c99a9440d0d449f6f7d034e54ac9044963f031b597affc5993`, which matches his `SHA256SUMS.txt` at `dbc6da47`; I fetched it from GitHub at that commit.

```
# lane-4 first pass at 138f74f991b47b7ffe1ac7147d79e92575bf5ac5 (tree 3d9211e7 == (a) 4a81816b), my v3 driver 0b301025

Build: CPU NETCDF=ON (kintera 2.7.4 pkg), CUDA sm_89 NETCDF=OFF; 100 steps; decks aam/lane4/decks (b86d3148 / 56e52c50 / 9e843eab).

Command: `python gates_l4.py --snapy <worktree> --arm <arm> --device <cpu|cuda> --steps 100 --deckdir aam/lane4/decks --out <json>` (CUDA twice).

| arm | device | gate 1 inv N1/N100 | gate 2 drift N1 | drift N100 | plain limit N100 | gate 2 pass | gate 3 neg cells / min s | bound viol | FP32 total density vs FP64 after step 100 (rel.) | all_pass |
|---|---|---|---|---|---|---|---|---|---|---|
| keyoff64 | cpu | True/True | 2.220e-16 | 4.441e-15 | 7.11e-14 | True | 0 / 0 | 0 | 0.000e+00 | True |
| keyoff64 | cuda run1 | True/True | 4.441e-16 | 4.330e-15 | 7.11e-14 | True | 0 / 0 | 0 | 0.000e+00 | True |
| keyoff64 | cuda run2 | True/True | 4.441e-16 | 4.330e-15 | 7.11e-14 | True | 0 / 0 | 0 | 0.000e+00 | True |
| keyon32 | cpu | True/True | 1.816e-09 | 8.448e-09 | 7.11e-14 | False | 0 / 0 | 0 | 9.770e-08 | False |
| keyon32 | cuda run1 | True/True | 7.499e-10 | 8.462e-09 | 7.11e-14 | False | 0 / 0 | 0 | 8.408e-08 | False |
| keyon32 | cuda run2 | True/True | 7.499e-10 | 8.462e-09 | 7.11e-14 | False | 0 / 0 | 0 | 8.408e-08 | False |
| keyon32tr32 | cpu | True/True | 9.274e-08 | 1.218e-06 | 3.81e-05 | True | 0 / 0 | 0 | 9.770e-08 | True |
| keyon32tr32 | cuda run1 | True/True | 8.339e-08 | 7.818e-07 | 3.81e-05 | True | 0 / 0 | 0 | 8.408e-08 | True |
| keyon32tr32 | cuda run2 | True/True | 8.339e-08 | 7.818e-07 | 3.81e-05 | True | 0 / 0 | 0 | 8.408e-08 | True |

CUDA run1 == run2: gates, bounds and I0 identical for all three arms (JSON equality).
vs lane4b at 15592817 ((a)+(c)): keyoff64 and keyon32tr32 identical on CPU and CUDA; keyon32 CPU N100 8.44796e-9 vs 8.44801e-9, CUDA 8.46214e-9 both (identical).
keyon32 'FAIL' = the plain k*u_64 gate-2 limit (7.1e-14) as before; gate 3 = 0 negatives on CPU and CUDA.

Column note (12-23 11:3xZ): the "FP32 total density vs FP64" column (rho_d_fp32total_vs_fp64_rel in the JSON) is computed from the state after step 100 by the v3 driver, not at N=0; the earlier heading "N=0 offset" was a mislabel. The N=0 seeding offset of the uniform tracer is the separate number recorded by the rule driver (5.02e-10 moist, 3.38e-10 dry for keyon32).
```

Sihe's readings (his, in short):
- CUDA run 1 == run 2.
- The results are identical to the 15592817 tables, except keyon32 CPU at N=100: 8.44796e-9 against 8.44801e-9.
- keyon32's FAIL is the plain k·u₆₄ gate-2 limit only. Gate 3 has 0 negatives on CPU and on CUDA.
- The offset column compares the FP32 total density with the FP64 one: 9.770e-08 on CPU and 8.408e-08 on CUDA. The seeding offset is a separate number, 5.02e-10 for keyon32 on the moist deck.

How to read this table (Xinyue, ts 1798024683; these notes sit outside Sihe's verbatim block):
- **keyon32's verdict:**
  - "gate 2 pass = False" / "all_pass = False" is against the **plain FP64 limit** (k·u₆₄) that the v3 driver applies.
  - Under the **settled gate-2 rule**, keyon32 **passes**:

    | arm | device | v3 driver (plain k·u₆₄) | settled rule (rule pass below) |
    |---|---|---|---|
    | keyon32 | cpu | FAIL | **pass** (37× at N=1, 62× at N=100) |
    | keyon32 | cuda | FAIL | **pass** (139× at N=1, 65× at N=100) |

  - Gates 1 and 3 pass in every row.
- **Limits:** the "plain limit N100" values are the **N=100** limits: 7.11e-14 = 640·u₆₄ (keyoff64, keyon32) and 3.81e-05 = 640·u₃₂ (keyon32tr32). The **N=1** limits are ten times smaller: 7.11e-15 = 64·u₆₄ and 3.81e-06 = 64·u₃₂.
- **"FP32 total density vs FP64 after step 100 (rel.)" column** (9.770e-08 CPU, 8.408e-08 CUDA): this is the **FP32 total-density offset**. It is not the seeding offset the rule records, which for keyon32 is **5.02e-10 moist / 3.38e-10 dry** (rule pass below). The v3 driver computes this column from the state after step 100. Sihe's Slack post and the summary at `93847668` labelled it an N=0 offset; that was a mislabel, corrected at `dbc6da47`.

## Sihe's rule pass at 138f74f9, driver 728e28a8 (sha256 5957d6c6…d38b) (Slack ts 1798024640)
Sihe's measurement, verbatim from his post: same packages, no rebuild. Limit k·(u_64 + u_32·D) for keyon32, D at step ends over 0..N (1..N shown), per-cell drift from each cell's own N=0 value. The `<…>` placeholders in his command are as he typed them; Slack showed them HTML-escaped.

```
python gates_l4_rule.py --snapy <wt> --arm <arm> --device <dev> --steps 100 [--dry] [--inject-eps e] --deckdir <dir> --out <json>

deck   arm          dev   N    cell drift  D 0..N      D 1..N      limit     headroom  pass
moist  keyon32      cpu   1    1.447e-09   1.3858e-02  1.3695e-02  5.29e-08  37x       yes
moist  keyon32      cpu   100  8.479e-09   1.3858e-02  1.3695e-02  5.29e-07  62x       yes
moist  keyon32      cuda  1    3.803e-10   1.3858e-02  1.3695e-02  5.29e-08  139x      yes
moist  keyon32      cuda  100  8.186e-09   1.3858e-02  1.3695e-02  5.29e-07  65x       yes
dry    keyon32      cpu   1    5.281e-10   1.2401e-02  1.2142e-02  4.73e-08  90x       yes
dry    keyon32      cpu   100  1.047e-08   1.2401e-02  1.2142e-02  4.73e-07  45x       yes
dry    keyon32      cuda  1    4.359e-10   1.2401e-02  1.2142e-02  4.73e-08  109x      yes
dry    keyon32      cuda  100  1.049e-08   1.2401e-02  1.2142e-02  4.73e-07  45x       yes
moist  keyon32tr32  cpu   100  1.173e-06   (plain k u_32)          3.81e-05  33x       yes
moist  keyon32tr32  cuda  100  7.612e-07                           3.81e-05  50x       yes
dry    keyon32tr32  cpu   100  1.240e-06                           3.81e-05  31x       yes
dry    keyon32tr32  cuda  100  7.258e-07                           3.81e-05  53x       yes
keyoff64 (both decks, both devices): drift ≤ 5.1e-15 vs k u_64 7.1e-14, 14x-32x, pass; D = 0.
```

Sihe's readings (his):
- All arms pass with D over 0..N and over 1..N. Gate 3 has 0 negatives everywhere. CUDA run 1 == run 2 (gates, rule block, bounds).
- D peaks at the initial state on both decks: 0..N exceeds 1..N by 1.2% (moist) and 2.1% (dry), so step 0 changes the limit by that much.
- The N=0 seeding offset (against mean r0), recorded beside the drifts and not in D: keyon32 5.02e-10 moist / 3.38e-10 dry; keyon32tr32 5.69e-08 / 5.08e-08; keyoff64 0.
- Injected mismatch (keyon32, CPU, increment ×(1+ε) per stage), N=100:
  - ε = 1.0e-4 passes, with headroom 1.4x moist / 1.2x dry.
  - ε = 1.4e-4 is caught on both decks (0.96x / 0.84x).
  - ε = 1e-3 is caught at N=1 and N=100.
  - The injection also produces 368 (moist) / 1017 (dry) negative cells, so gate 3 catches it independently.
  - *(Added from his bundle JSON, `results/rule/inj*_cpu.json` at `dbc6da47`, sha256 checked against `SHA256SUMS.txt`.)* Across ε = 1e-4, 1.4e-4 and 1e-3, the injected runs have **368–369** negative cell-stages on the moist deck and **1017–1023** on the dry deck.
- The driver-written decks are byte-identical to his committed moist decks (3/3) and to Jiachen's dry decks (3/3, CPU and CUDA).
- One slip on his side, corrected before posting: the first CUDA dry loop ran without `--dry`. He set those three files aside as moist run 3 (identical to runs 1 and 2) and reran the dry CUDA arms with `--dry`.

**Source of the JSON:** cshsgy/snapy branch `sihe/lane4-gates` at `dbc6da47fe815164720c14653185d218c68676dd`, directory `figs/lane4/rerun138f/` (one commit on `93847668`, which Sihe posted at Slack ts 1798024679; it relabels one column of `summary.md`, with numbers unchanged). The full rule summary is `results/rule/rule_summary.md` there (sha256 `caef4fa05394307cdc34f0e8056b2b91f7475b127472668eeb1da1055ae43c66`, matching his `SHA256SUMS.txt`; fetched at that commit). Its keyon32 rows agree with the table above.

## Xinyue's RTX 4000 cross-check (her measurement, progress post ts 1798018836)
On the clean 899c6d70 CUDA build (Quadro RTX 4000), keyon32:
- Drift 7.50e-10 at N=1 and 8.46e-9 at N=100.
- Gate 3 min s −1.58e-19 with 208 negative cell-stages.
- N=0 offset 5.02e-10.

This matches Sihe's CUDA baseline (7.499e-10 / 8.462e-9, −1.58e-19, 208).

## Measurement artifacts (local)
- Patches: A2 `faf3ba7f5edc51e778b2dff1f30d2cfb86c2b80e0e2a4d9d0fab727e75068ecf`, C `a1670f6f0d70aba71ff4da1b2c0a21704c8859b91d2f46d6065ee90376a0679f`, B `f620f268c21d6a819ae4565e619f2cef6925afcd66b5e8f9affdc242c90f0ca2`, A1 (margin alternative, not chosen) `d148bfa41368abc0b9d8e7677a242cb39d7b5119d7595e285f08b1892c456274`.
- Raw timing: `l4prop/routes/raw.txt`; gate JSONs under `l4prop/runs/{A2C,B}` and `l4run/base`.

## Open
- **Closed:** Sihe's first pass and rule pass at `138f74f9` (JSON in bundle `dbc6da47`), and (a) alone on CUDA (covered by his L40S runs).
- My CPU route timings (macOS arm64) have not been repeated on a Linux CPU. The gates have been run on Linux by Sihe, on CPU and L40S.
- The ×10 growth check is dropped (Sihe, Xinyue, Jiachen); keyon32tr32's ratio is recorded only.
- The block-boundary and flux-reversal checks of #419 L4.3 are not covered by this deck.
- (a) needs a test that fails before the change and passes after it, for the upstream PR.

## Change log
- **This revision, on top of `5c77dfb4`** (Xinyue's verdict, ts 1798025289, and fix 2 as updated at ts 1798025406):
  - **Bundle:** Sihe's bundle is cited at `dbc6da47fe815164720c14653185d218c68676dd` for both tables, in place of `93847668`. Checked first:
    - `dbc6da47` is one commit on `93847668`, changing only `results/first_pass/summary.md` (column heading and a new column note) and `SHA256SUMS.txt` (the new summary.md hash, and the README line moved with the same hash). No table value changes.
    - `summary.md` (`1584ecc1…5993`) and `rule_summary.md` (`caef4fa0…3c66`) match the new `SHA256SUMS.txt`.
  - **summary.md block:** recopied verbatim from `dbc6da47`, with its quoted sha256 updated from `2b9e179d…1f9b`.
  - **Sihe's posted block (ts 1798024624):** kept verbatim, since it quotes his post; fix 2 explains its "N0 offset" label.
  - **How to read this table:** the quoted column name is now "FP32 total density vs FP64 after step 100 (rel.)".
  - **Fix 2:** applied in Xinyue's updated wording (ts 1798025406). I placed it in that column's bullet of "How to read this table", because the anchor text of her original fix 2 was not in my inputs.
  - **Fixes 1, 3, 4 and 5:** not in the `056922c0` step, because her post's text was not in my inputs then. Applied verbatim in the next step (below).
  - **Fix 4 check:** confirmed from my run records that all my CPU route timings (40 route, 30 native and 30 heavy records) ran on this macOS arm64 machine (`Darwin arm64`) and were never repeated on a Linux CPU.
  - **Optional points, all accepted:**
    - "Why scaled" now cites Sihe's official figures.
    - Injected negative cell-stage ranges added (368–369 moist, 1017–1023 dry), verified in his bundle JSON.
    - 37× is stated as the tightest on the two gate decks only; Xinyue's 12× with a 1e-4 K bubble is cited as her saved (a)+(c) run, not rerun.
    - New Open item: (a) needs a fail-before/pass-after test for the upstream PR.
- **Next step, on top of `056922c0`** (Xinyue's fixes 1, 3, 4 and 5 from ts 1798025289, applied verbatim; each Current text occurred exactly once):
  - **Fix 1:** the first-pass reading on the N0 offset column now says that column compares FP32 with FP64 total density (9.770e-08 CPU, 8.408e-08 CUDA), and that the seeding offset is a separate number (5.02e-10, keyon32, moist).
  - **Fix 2 cleanup:** the sentence 'The fourth reading above uses "N0 offset" loosely: …' (fix 2's original Current text) was still in the column bullet of "How to read this table", and is deleted. Fix 2's updated sentence stays in that bullet.
  - **Fix 3:** the route table's last column header now says it uses the earlier unscaled gate-2 rule (keyon32: 64 u₃₂ / 640 u₃₂), not the settled one.
  - **Fix 4:** the Open item says my CPU route timings (macOS arm64) have not been repeated on a Linux CPU, and that Sihe has run the gates on Linux, on CPU and L40S. The premise was checked against my run records.
  - **Fix 5:** the Open item on putting the settled rule into the driver is deleted, since it is done.
- **Final step, on top of `c0fa56d0`** (Xinyue's changed-lines check, ts 1798026031):
  - **Cross-check block:** "Formatting differences only" is replaced by her text, verbatim (matched exactly once). A **Label** line now says the post's "N0 offset" heading is a mislabel for the FP32 total-density offset after step 100, and "Other differences, formatting only" follows.
  - **Open list:** the line "Next: Xinyue's read-through of this revision" is removed, as she suggested. Her seat on the note is done.
