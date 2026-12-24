# Gate 3: an allowance for `s <= b*rho` from the rounding in each stage

**For checking by the seats. Nothing is scored here.**

**Disclosure.** The earlier excesses were already known when this was written: 16, 14 and 9.1 ulp for the three uniform-precision settings, and 1.2e-10 for FP32 hydro with FP64 tracers. No constant below is fitted to them. Each one is a count of roundings in the code. The allowance is not evaluated on any deck here and not compared with any measurement.

Code: chengcli/snapy at `6f3a89f136ff49fcbdbc0216d45adf1d74f04b3b`. All `file:line` references are to that commit.

## Result

Score each owned cell after every RK stage of steps 1..N, in FP64:

    s_i <= b * rho_i * (1 + A(N)),      A(N) = S + N * R * K

| setting | S | K |
|---|---|---|
| key off, FP64 | 2 u64 | [ 10.34 + (25.5 + 3d) C ] u64 |
| key on, FP64 | 4 u64 | [ 5.17 (1 + D) + (25.5 + 3d) C ] u64 |
| **FP32 hydro, FP64 tracers** | (1 + 2D) u32 + 4 u64 | [ 3.67 D + (12.5 + d) C ] u32 + [ 5.17 + (20.7 + 2d) C ] u64 |
| all FP32 | 3 u32 + 2 u64 | [ 3.67 (1 + D) + (34.5 + 3d) C ] u32 |

- u32 = 2^-24, u64 = 2^-53; d is the number of active dimensions; N is the number of steps.
- `rho_i` is the stored departure plus the **working** reference, added in FP64, as #419 asks. With the key off it is the stored density.
- **C**: largest value over cells and stages of dt * (sum over the cell's faces of A |F_dry|) / (V rho), with the full step dt.
- **D**: largest |rho'|/rho over cells and all stages.
- **R**: largest over cells of (maximum rho over time) / (minimum rho over time).
- C, D and R are measured in the run being scored. They describe the flow, not the excess.

**Short reason.** The bound limiter keeps `b*rho - s >= 0` in exact arithmetic. Its safety margin is a fraction of `b*rho - s`, so it vanishes as a cell reaches the bound, while the rounding errors are fractions of `b*rho` and do not. Each stage can therefore add a few roundings. Nothing pulls the excess back, so in the worst case it grows linearly with the number of steps. A fixed 2 or 8 ulp cannot be a worst-case limit for 100 steps.

> **UNTESTED: the donor limiter runs after the bound limiter** (`src/scalar/scalar.cpp:203-219`, then `:221-232`). At large C a cell might therefore end above the bound even in exact arithmetic. The formula excludes that range: it needs 3C below 1 (assumption 3). See section 8.

## Scope: which faces and grids this covers

**What b is.** b is the configured `scalar.upper-bound`, the largest allowed mixing ratio r = s / rho_dry (`src/scalar/scalar.cpp:203-209`). It is 2e-3 in the gate decks. "2b" is twice that ratio. It is an assumption about the face value and not a setting in the code.

**The path of the face value:**

1. s and rho are reconstructed separately along the face normal, with the same scheme and scale-invariant weights: `src/scalar/scalar.cpp:41-57`, `:119-125`. The gate decks use WENO5. Its kernel is `src/recon/recon_point.h:88-103` and `:129-166`.
2. **No monotone limiter acts on them.** The only limiting is a clamp at zero, which gives r_face >= 0: `src/recon/reconstruct.cpp:239-247`, and `src/recon/recon_faces.hpp:80-83` on CUDA.
3. r_face is the ratio of the two. Where the reconstructed density is not positive, the cell value is used: `src/scalar/scalar.cpp:121-123`.
4. The upwind side is multiplied by the dry mass flux: `src/riemann/riemann.cpp:166-173`, `src/scalar/scalar.cpp:141` and `:181-190`.
5. In x2 and x3 a covariance term is added, on by default: `src/scalar/scalar.cpp:174-191`, `src/hydro/hydro_forward.cpp:287-350`, `src/options/hydro.yaml:40-44`.
6. The bound limiter and then the donor limiter act on the flux, not on r_face: `src/scalar/scalar.cpp:203-232`.

**How well |r_face| <= 2b is supported.** For cell values 0 <= s <= b rho and the uniform-grid WENO5 table:

- **Uniform density, provable:** the largest candidate stencil gives r_face <= (13/6) b, about 2.17b (`src/recon/recon_point.h:46-54`). This is slightly **above** 2b.
- **Uniform density, numerical search over the five cell values:** the largest value found is 1.25b. This is evidence, not a proof.
- **Varying density:** multiply by (largest rho in the stencil) / rho_face.

**OPEN: assumption 2 does not bound the covariance term.** The derivation uses |F_s| <= 2b |F_dry|, which follows from |r_face| <= 2b only for the product r_face F_dry. The x2 and x3 covariance term is not proportional to F_dry on the same face, so it is not covered. The formula has not been changed for this. In a three-step check with the key off on the two-block deck, the term changed x2 fluxes only at round-off level. That does not show it is small elsewhere.

**Coverage:**

| setting | covered? |
|---|---|
| 2-D uniform Cartesian, interior faces | yes, under the assumptions and the open point above |
| Cartesian block boundaries | yes, if both blocks use identical fluxes and theta on the shared face (assumption 5) |
| 3-D uniform Cartesian | the rounding counts include d = 3, but no gate deck runs it, and the covariance point also applies in x3 |
| stretched x1 grids | no: they use other WENO5 tables |
| cubed sphere, interior or seam faces | **no** |

**OPEN: seam faces on the cubed sphere are not covered, and no separate argument has been made for them.** There the two sides of the face value come from different panels and are exchanged (`src/scalar/scalar.cpp:144-172`). The ghost cells behind them, the curved metric and the seam treatment of the dry mass flux (`src/hydro/hydro_forward.cpp:1064`) would all need their own argument. The gate 3 decks have no seam faces.

## 1. Operations and their precision

"h" is the hydro dtype, "t" the tracer dtype.

| step | operation | code | precision |
|---|---|---|---|
| seed | s0 = rho r, then rho' = rho - rho_ref, then stored | `src/mesh/meshblock.cpp:530`, `:533-538`; `src/hydro/hydro.cpp:799-806` | formed in FP64, rho' stored in h, s in t |
| density | rho = rho' + rho_ref | `src/hydro/hydro.hpp:333-335`; `src/hydro/hydro.cpp:774-788`; `src/scalar/scalar.cpp:105` | sum in h, with the reference cast to h under the FP32 key; then cast to t |
| complement flux | g = b F_dry - F_s | `src/scalar/scalar.cpp:207` | b F_dry in h (b itself is rounded to FP32 when h is FP32); difference in t |
| available | b rho - s | `src/scalar/scalar.cpp:209` | t |
| limiter | theta = min(1, (1 - 4096 eps_t) V (b rho - s)+ / drain) | `src/hydro/flux_positivity.cpp:43-80` | t |
| new flux | F_s <- F_s + (g - g theta) | `src/scalar/scalar.cpp:216-217`; `src/hydro/flux_register.cpp:552-572` | t |
| donor limiter | F_s <- F_s * factor | `src/scalar/scalar.cpp:222-232`; `src/hydro/flux_positivity.cpp:281`; `src/hydro/flux_register.cpp:581-592` | t |
| tracer tendency | -dt * div(A F_s) / V | `src/scalar/scalar.cpp:236-242`; `src/coord/coordinate.cpp:641-647`, `:717-749` | t |
| density tendency | the same with F_dry | `src/hydro/hydro_forward.cpp:1149-1151`, `:1254-1263` | h, with A, V and dt cast to h |
| combine, FP64 | (w0 x0 + w1 x1) + w2 dx | `src/mesh/meshblock_advance.cpp:469`; pyharp `IntegratorImpl::forward`; CUDA `src/mesh/rk_stage.cu:38-41` | FP64 |
| combine, FP32 | x0 + w1 (x1 - x0) + w2 dx | `src/mesh/meshblock_advance.cpp:327-333`, `:465`; CUDA `src/mesh/rk_stage.cu:38-41` | FP32 |
| the check | b * (rho' + rho_ref) | the gate driver | FP64 |

Which dtype each row uses: `src/mesh/precision_policy.hpp:38-64`. The tracer register's dtype: `src/scalar/scalar.cpp:70-77`.

The flux `F_dry` read by the tracer is the array the density tendency uses (`src/scalar/scalar.cpp:131-137`; `src/hydro/hydro_forward.cpp:1149-1151`). So the fluxes themselves are common to both updates, and how they were computed does not matter.

## 2. Exact arithmetic

Let c = b rho - s. For one stage, `c1 = c - drain + gain`, where the limiter ensures drain <= max(c, 0).

- **If c >= 0:** c1 >= 0.
- **If c < 0:** the drain is 0, so c1 >= c. An existing excess is not removed, but the stage does not enlarge it.

The rk3 combine takes w0 c0 + w1 (c + dc) with w0 + w1 = 1 and w2 = w1. That is an average of an earlier value and a limited one, so it keeps the bound.

This gives the recursion used below. If the limiter works with a complement that is wrong by up to xi, then after the stage

    excess_out <= max(excess_in, xi) + rounding of this stage

So **xi enters once and does not add up**. The stage roundings do add up.

## 3. Rounding of one stage, in units of b*rho

Assume |r_face| <= 2b before limiting (assumption A2). Then |F_s| <= 2b|F| and |g| <= 3b|F|.

**Limiter fluxes.** The final complement flux differs from its exact value by:

| rounding | FP64 | FP32 hydro, FP64 tracers | all FP32 |
|---|---|---|---|
| b F_dry | 1 u64 | 2 u32 | 2 u32 |
| g, g theta, g - g theta: 3 each | 9 u64 | 9 u64 | 9 u32 |
| add to F_s | 2 u64 | 2 u64 | 2 u32 |
| donor scaling | 2 u64 | 2 u64 | 2 u32 |
| total, times C | 14 u64 | 2 u32 + 13 u64 | 15 u32 |

The roundings inside theta are relative errors of about ten units. They are covered by the 4096 eps margin, which is 8192 units.

**Tendencies.** Each face term passes a product, a difference, d - 1 sums, a division and the product with dt: d + 3 roundings.
- Tracer: 2 (d + 3) u_t C, because |F_s| <= 2b|F|.
- Density: (d + 3) u_h C.
- FP32 hydro with FP64 tracers: 3 u32 C more, because the density uses A, V and dt rounded to FP32 and the tracer does not. In the other settings both sides use the same rounded values.

**Sum a, which the combine weights by w1:**

| setting | a |
|---|---|
| FP64, key on or off | (23 + 3d) C u64 |
| FP32 hydro, FP64 tracers | (8 + d) C u32 + (19 + 2d) C u64 |
| all FP32 | (24 + 3d) C u32 |

**Combine, c_k for stage k:**
- **FP64:** stage 1 has only the final sum, 1 unit. Stages 2 and 3 have three units on the state, plus w2 units on the tendency.
- **FP32 delta form:** 2 units on the state, plus 3 w1 |x1 - x0| + 2 w2 |dx|. This covers both the CPU order and the CUDA order.
- **Size of the state:** b rho for the tracer. For the density it is rho with the key off, and only D rho with the key on.
- **FP32 hydro, FP64 tracers:** 1.0 C u32 more, because the weight 2/3 is rounded in FP32 for the density and not for the tracer.

**Through one rk3 step.** With weights (0, 1, 1), (3/4, 1/4, 1/4), (1/3, 2/3, 2/3) the errors reach the end of the step as

    a + c1/6 + 2 c2/3 + c3

This is K. The excess after stage 1 or 2 is smaller than one full K in every setting, so A(N) also covers the inner stages of step N.

| setting | combine part of K |
|---|---|
| key off, FP64 | [ 10.34 + 2.5 C ] u64 |
| key on, FP64 | [ 5.17 (1 + D) + 2.5 C ] u64 |
| FP32 hydro, FP64 tracers | [ 3.67 D + 4.5 C ] u32 + [ 5.17 + 1.7 C ] u64 |
| all FP32 | [ 3.67 (1 + D) + 10.5 C ] u32 |

**R** converts an error made when the cell was denser to the cell's present density.

## 4. The part that does not grow, S

S = max(seeding error, limiter mismatch xi) + the check's own rounding.

| setting | seeding | xi | check | S |
|---|---|---|---|---|
| key off, FP64 | 1 u64 | 1 u64 | 1 u64 | 2 u64 |
| key on, FP64 | (1 + D) u64 | 2 u64 | 2 u64 | 4 u64 |
| FP32 hydro, FP64 tracers | (1 + 2D) u32 + 2 u64 | u32 + u64 | 2 u64 | (1 + 2D) u32 + 4 u64 |
| all FP32 | (2 + 2D) u32 | 3 u32 | 2 u64 | 3 u32 + 2 u64, for D <= 1/2 |

With FP32 hydro the limiter sees rho rounded to FP32, while the check forms it in FP64. So the check can differ from the limiter by one u32 of `b*rho` even if everything else were exact. If the FP64 reference were used in the check instead, S would need one more u32.

## 5. How the allowance depends on the run

- **Steps:** linear in N, worst case.
- **Stages:** through the rk3 weights only. Another integrator needs its own sum.
- **CFL:** through C, which is measured. A smaller dt gives a smaller C but more steps.
- **D:** only in the settings with the key on. With FP32 hydro and FP64 tracers, the FP32 part of the growth vanishes when both D and C vanish.

## 6. Worst case or estimate

| quantity | status |
|---|---|
| all integers and weights in K and S | worst-case counts to first order in u |
| linear growth in N | worst case: assumes every rounding has the harmful sign in the same cell |
| |r_face| <= 2b | **assumption**, not a proven bound |
| C, D, R | measured in the run |

No statistical estimate, such as growth with the square root of N, is used. The allowance is therefore expected to be generous.

## 7. Assumptions

1. Explicit rk3 on a uniform Cartesian grid. No implicit solve, acoustic filter, embedded boundary, sedimentation or tracer source.
2. |r_face| <= 2b before limiting, and no covariance term beyond it. See the open points under "Scope".
3. **3C <= 1 - 4096 eps_t.** This is needed because the donor limiter runs after the bound limiter; see section 8.
4. The density floor does not act, and no step is redone.
5. Neighbouring blocks use identical fluxes and theta on their shared face.
6. FP32 and FP64 round to nearest. A fused multiply-add only removes roundings.

## 8. Does this point to a defect?

**No rounding defect was found.** The bound is finite and small for the settings here.

**One gap in exact arithmetic, from reading only and not tested.** The donor limiter runs last (`src/scalar/scalar.cpp:221-232`). When it cuts a cell's outgoing tracer, that cell keeps more tracer than the bound limiter assumed. If the cell also receives tracer with r > b in the same stage, it could end above the bound by more than rounding. Assumption 3 rules this out:
- After the cut, the cell holds at most the 4096 eps_t remainder of its own tracer plus what flows in.
- A face that brings in dry mass m brings in at most 2b m of tracer and raises b rho by b m: a net b m.
- A face that takes out dry mass m can, with r < 0, bring in 2b m of tracer and lowers b rho by b m: a net 3b m.
- So 3C <= 1 - 4096 eps_t keeps the cell below the bound. It is sufficient, not necessary.

For larger C the gate should not be scored with this formula.

## 9. What the seats should check

1. The table in section 1: is any operation on s, rho or the bound missing, or in another precision? The CUDA kernels matter most.
2. The recursion in section 2: an excess is not removed, and xi enters once.
3. The counts d + 3, 14, 2 u32 + 13 u64 and 15, and the 3 u32 for cast A, V and dt.
4. The rk3 sum a + c1/6 + 2 c2/3 + c3.
5. Assumption 2, |r_face| <= 2b, which cannot be read from the driver's output, and assumption 3, 3C <= 1 - 4096 eps_t.
6. Whether a limit linear in N is acceptable for the gate. The alternative is a statistical one, which would be an estimate and not a bound.

## 10. Formula to score against, if accepted

For FP32 hydro with FP64 tracers in two dimensions (d = 2):

    A(N) = (1 + 2D) u32 + 4 u64 + N R { [3.67 D + 14.5 C] u32 + [5.17 + 24.7 C] u64 }

The gate passes if, at every stage through step N, every owned cell has `s <= b*rho*(1 + A(N))`, the bound limiter acts, and 3C <= 1 - 4096 eps_t. Score N = 1 and N = 100 separately, each with C, D and R taken through that step. `gates_419_v2.py` records these under `gate3_inputs.through_step`.
