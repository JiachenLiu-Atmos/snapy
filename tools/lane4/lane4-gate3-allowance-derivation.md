# Gate 3: an allowance for `s <= b*rho` from the rounding in each stage

**Accepted at `41775a9735c1e00b6b978191acb1877ac51a1593` by both seats, Xinyue and Sihe (2026-12-24, Slack ts 1798150385.336449 and 1798151305.000649).** Later commits change wording and gate rules, and add the CUDA results (section 14). No formula, coefficient, driver, deck or example has changed since.

**What this revision changes.** It takes in Xinyue's independent check, item by item, after verifying each one:

- A(N) is now R (S + N K): R also multiplies S (section 4).
- |r_face| <= 2b is no longer used. It is false in general (section 10).
- Two flux sums take its place, as in Xinyue's file and as Cheng asked: **X** in K, and **C_s, after both limiters,** in the run condition C + C_s <= 1 - 4096 eps_t (section 6). `21c0496f` and `95dd3736` called X "C_s".
- The `--no-bound` control shows that the bound limiter acts.
- A limit on the excess gained in a single step is proposed (section 7).

**Disclosure.** Earlier excesses were known when the first version was written. No constant is fitted to them: each one is a count of roundings in the code. The allowance was first compared with measured excesses after both seats had accepted it; see section 14.

Code: chengcli/snapy at `6f3a89f136ff49fcbdbc0216d45adf1d74f04b3b`. All `file:line` references are to that commit.

## Result

Score each owned cell after every RK stage of steps 1..N, in FP64:

    s_i <= b * rho_i * (1 + A(N)),      A(N) = R * (S + N * K)

| setting | S | K |
|---|---|---|
| key off, FP64 | 2 u64 | [ 10.34 + (7.84 + d) C + (8.84 + d) X ] u64 |
| key on, FP64 | 4 u64 | [ 5.17 (1 + D) + (7.84 + d) C + (8.84 + d) X ] u64 |
| **FP32 hydro, FP64 tracers** | (1 + 2D) u32 + 4 u64 | [ 3.67 D + (12.5 + d) C ] u32 + [ 5.17 + 3 C + (8.84 + d) X ] u64 |
| all FP32 | 3 u32 + 2 u64 | [ 3.67 (1 + D) + (11.5 + d) (C + X) ] u32 |

**The formula may be used only if the run shows, from recorded values,**

    C + C_s <= 1 - 4096 eps_t          (C_s after both limiters)

- u32 = 2^-24, u64 = 2^-53, eps_t = 2 u_t. "t" is the tracer dtype.
- d is the number of active dimensions; N is the number of steps.
- `rho_i` is the stored departure plus the **working** reference, added in FP64, as #419 asks. With the key off it is the stored density.
- **D**: largest |rho'| / rho over cells, over the start of the run and all stages.
- **R**: largest over cells of (maximum rho over time) / (minimum rho over time), over the start of the run and all stages.
- **C**, **X** and **C_s** are defined next.
- C, X, C_s, D and R are measured in the run being scored. They describe the flow, not the excess.

### C, X and C_s

Each is taken for each owned cell in each RK stage, then the largest value over cells and stages is used:

    C   = max  dt / (V rho_in)     * sum over the cell's faces of  A |F_dry|
    X   = max  dt / (V b rho_in)   * sum over the cell's faces of  A max( |F_s before both limiters|, b |F_dry| )
    C_s = max  dt / (V b rho_in)   * sum over the cell's faces of  A |F_s after both limiters|

| quantity | used in | why |
|---|---|---|
| C | K and the run condition | dry flux |
| X | **K only** | the roundings act on the flux before, between and after the limiters, and X covers all three |
| C_s | **the run condition only** | it bounds the tracer a cell really receives |

- **dt** is the full step dt, in every stage. The stage weight is not applied.
- **rho_in** is the total dry density of the state that **enters** the stage.
- **F_dry** is the dry mass flux the tracer rides on, `mass.dry.limited` (`src/scalar/scalar.cpp:131-137`; `src/hydro/hydro_forward.cpp:1147-1151`).
- **F_s before both limiters** is the register as it stands after `apply_prescribed` and before the bound limiter (`src/scalar/scalar.cpp:195`, before `:203`). It includes the covariance term added at `:174-191`.
- **F_s after both limiters** is the register that the divergence reads (`src/scalar/scalar.cpp:236`).
- With several bounded tracers, use the largest value of each.

**X >= C >= 0 and X >= C_s**, for the same cell and stage, in exact arithmetic. The bound limiter replaces F_s by F_s + (1 - theta)(b F_dry - F_s) with 0 <= theta <= 1, which lies between F_s and b F_dry. The donor limiter multiplies by a factor between 0 and 1. So |F_s| never exceeds max(|F_s before|, b |F_dry|). In stored numbers it can, by about two units of rounding.

**The plain sum of |F_s| before limiting is not an upper bound for C_s** (Cheng). For a full cell with s = b rho, a dry outflow of 0.3 and a face ratio of 0, the tracer flux is 0 before limiting and 0.3 after: the cell has no room to lose density without losing tracer, so the bound limiter raises the flux to b F_dry. Section 6 has the run.

### How A depends on N

- As a formula, A = R (S + N K) is linear in N.
- C, X, D and R are maxima through step N, so they can grow with N. A(100) can therefore be more than R (S + 100 K) with the values of step 1.
- S has no explicit N. In the FP32-hydro, FP64-tracer setting it contains D, so it can also grow with N. In the other three settings S is a constant, valid for D <= 1 (key on, FP64) and D <= 1/2 (all FP32).

### How the gate uses A

- **A(N) decides pass or fail** at N = 1 and N = 100.
- **The per-step limit of section 7 is a second pass/fail check**, agreed by both seats. When it is scored at all follows the settled control rule in section 13.
- excess / A(N), the growth of the excess from step 1 to step 100, and the excess at the end of every step are recorded as **information only**.

**Known limits of the gate:**

- A is a worst case and can be much larger than the actual rounding. A real defect smaller than A would pass (raised by Sihe).
- **A(N) alone can pass a single bad event at N = 100**, because it allows 100 steps' worth of rounding at once (raised by Xinyue). Illustration, not a deck: d = 2, C = X = 0.3, D = 0, R = 1 gives A(100) of about 2.6e-5, so one event of 2e-5 would pass. The per-step limit for the same numbers is about 3.2e-7.
- With the per-step limit, a steady error smaller than K per step still passes. That is why the excess at every step is recorded.
- **E_n is a net change over one step.** An excess that appears in one stage and is gone by the end of the step does not show in it. The A(N) check covers every stage, but with a wider limit.
- The constants are first-order counts. Products of two roundings are left out.
- The covariance part of the x2 flux has no independent check in the driver. The replay shows that it is the code's own value, and the recomputation of r_face F_dry is compared bit for bit in x1 only.

**Short reason for the form of A.** The bound limiter keeps `b*rho - s >= 0` in exact arithmetic. Its safety margin is a fraction of `b*rho - s`, so it vanishes as a cell reaches the bound, while the rounding errors are fractions of `b*rho` and do not. Each stage can therefore add a few roundings. Nothing pulls the excess back, so in the worst case it grows linearly with the number of steps.

> **UNTESTED: the donor limiter runs after the bound limiter** (`src/scalar/scalar.cpp:203-219`, then `:221-232`). At large C + C_s a cell can therefore end above the bound even in exact arithmetic. The condition above excludes that range. See section 6.

## Scope

**b** is the configured `scalar.upper-bound`, the largest allowed mixing ratio r = s / rho_dry (`src/scalar/scalar.cpp:203-209`).

| setting | covered? |
|---|---|
| uniform Cartesian, interior faces | yes, under the condition and the assumptions in section 9 |
| uniform Cartesian, block boundaries | yes, if both blocks use identical fluxes and theta on the shared face (assumption 4) |
| 3-D uniform Cartesian | the counts include d = 3, but no gate deck runs it |
| stretched x1 grids | no |
| cubed sphere, interior or seam faces | **no** |

On cubed-sphere seams the ghost cells are interpolated, the two sides of a face value come from different panels (`src/scalar/scalar.cpp:144-172`) and the dry mass flux is reconciled (`src/hydro/hydro_forward.cpp:1064`). None of that is treated here. The gate 3 decks have no such faces.

## 1. Operations and their precision

"h" is the hydro dtype, "t" the tracer dtype.

| step | operation | code | precision |
|---|---|---|---|
| seed | s0 = rho r, then rho' = rho - rho_ref, then stored | `src/mesh/meshblock.cpp:530`, `:533-538`; `src/hydro/hydro.cpp:799-806` | formed in FP64, rho' stored in h, s in t |
| density | rho = rho' + rho_ref | `src/hydro/hydro.hpp:333-335`; `src/hydro/hydro.cpp:774-788`; `src/scalar/scalar.cpp:105` | sum in h, with the reference cast to h under the FP32 key; then cast to t |
| tracer flux before limiting | F_s = r_face F | `src/scalar/scalar.cpp:119-125`, `:141`, `:181-190` | r_face and the product in h, stored in t; common to all later steps, so its own rounding does not matter |
| covariance term, x2 and x3 | added to F_s before it is stored; on by default | `src/scalar/scalar.cpp:174-191`; `src/hydro/hydro_forward.cpp:287-350` | h; part of F_s, so the same holds |
| complement flux | g = b F_dry - F_s | `src/scalar/scalar.cpp:207` | b F_dry in h (b itself is rounded to FP32 when h is FP32); difference in t |
| available | b rho - s | `src/scalar/scalar.cpp:209` | t |
| limiter | theta = min(1, (1 - 4096 eps_t) V (b rho - s)+ / drain) | `src/hydro/flux_positivity.cpp:43-80` | t |
| new flux | F_s <- F_s + (g - g theta) | `src/scalar/scalar.cpp:213-218`; `src/hydro/flux_register.cpp:552-572` | t |
| donor limiter | F_s <- F_s * factor | `src/scalar/scalar.cpp:221-232`; `src/hydro/flux_positivity.cpp:281`; `src/hydro/flux_register.cpp:581-592` | t |
| tracer tendency | -dt * div(A F_s) / V | `src/scalar/scalar.cpp:236-242`; `src/coord/coordinate.cpp:641-647`, `:717-749` | t |
| density tendency | the same with F_dry | `src/hydro/hydro_forward.cpp:1149-1151`, `:1254-1263` | h, with A, V and dt cast to h |
| combine, FP64 | (w0 x0 + w1 x1) + w2 dx | `src/mesh/meshblock_advance.cpp:469`; pyharp `IntegratorImpl::forward`; CUDA `src/mesh/rk_stage.cu:38-41` | FP64 |
| combine, FP32 | x0 + w1 (x1 - x0) + w2 dx | `src/mesh/meshblock_advance.cpp:327-333`, `:465`; CUDA `src/mesh/rk_stage.cu:38-41` | FP32 |
| the check | b * (rho' + rho_ref) | the gate driver | FP64 |

Which dtype each row uses: `src/mesh/precision_policy.hpp:38-64`. The tracer register's dtype: `src/scalar/scalar.cpp:70-77`.

The `F_dry` read by the tracer is the array the density tendency uses. So the two fluxes are common to both updates, and only what is done to them afterwards is counted.

## 2. Exact arithmetic

Let c = b rho - s. For one stage, `c1 = c - drain + gain`, where the bound limiter ensures drain <= max(c, 0).

- **If c >= 0:** c1 >= 0.
- **If c < 0:** the drain is 0, so c1 >= c. An existing excess is not removed, but the stage does not enlarge it.

The rk3 combine takes w0 c0 + w1 (c + dc) with w0 + w1 = 1 and w2 = w1. That is an average of an earlier value and a limited one, so it keeps the bound.

If the limiter works with a complement that is wrong by up to xi, then after the stage

    excess_out <= max(excess_in, xi) + rounding of this stage

So **xi enters once and does not add up**. The stage roundings do add up. The effect of the donor limiter is in section 6.

## 3. Rounding of one stage, in units of b*rho

Three sums over a cell's faces are needed. In units of V b rho / dt:

- sum of A b |F_dry| <= C, from the definition.
- sum of A |F_s| <= X, before limiting. **After** the bound limiter the flux lies between F_s and b F_dry, and the donor factor is at most 1, so its sum is also <= X (see the definitions).
- sum of A |g| <= C + X, because |g| <= b |F_dry| + |F_s|.

### 3a. Limiter fluxes

The final complement flux b F_dry - F_s is compared with the exact product theta g, for the g and theta the code computed.

| rounding | code | weight | FP64 | FP32 hydro, FP64 tracers | all FP32 |
|---|---|---|---|---|---|
| b cast to h | `scalar.cpp:207` | C | 0 | 1 u32 | 1 u32 |
| b F_dry | `scalar.cpp:207` | C | 1 u64 | 1 u32 | 1 u32 |
| difference, g | `scalar.cpp:207` | C + X | 1 u64 | 1 u64 | 1 u32 |
| g theta | `scalar.cpp:217` | C + X | 1 u64 | 1 u64 | 1 u32 |
| g - g theta | `scalar.cpp:217` | C + X | 1 u64 | 1 u64 | 1 u32 |
| add to F_s | `flux_register.cpp:569` | X | 1 u64 | 1 u64 | 1 u32 |
| donor factor | `flux_register.cpp:591` | X | 1 u64 | 1 u64 | 1 u32 |
| **sum** | | | (4C + 5X) u64 | 2C u32 + (3C + 5X) u64 | (5C + 5X) u32 |

The roundings inside theta are relative errors of about ten units. They are covered by the 4096 eps margin (`src/hydro/flux_positivity.cpp:69-70`), which is 8192 units.

### 3b. Tendencies

Each face term passes a product A F, a difference, d - 1 sums, a division by V and the product with dt: **d + 3** roundings.

- Tracer: (d + 3) X u_t.
- Density: (d + 3) C u_h.
- FP32 hydro with FP64 tracers: 3 C u32 more, because the density uses A, V and dt rounded to FP32 and the tracer does not. In the other settings both sides use the same rounded values.

### 3c. Sum of 3a and 3b, called a

| setting | a |
|---|---|
| FP64, key on or off | [ (7 + d) C + (8 + d) X ] u64 |
| FP32 hydro, FP64 tracers | (8 + d) C u32 + [ 3 C + (8 + d) X ] u64 |
| all FP32 | (8 + d) (C + X) u32 |

### 3d. The rk3 combine

**FP64 form.** Stage 1 has weights (0, 1, 1), so only the final sum rounds: 1 unit on the state. Stages 2 and 3 round two products, the first sum and the final sum: 3 units on the state, and w2 units on the tendency.

**FP32 delta form.** Counted so that it covers both the CPU and the CUDA order: 2 units on the state, 3 on w1 |x1 - x0| and 2 on w2 |dx|. The increments are bounded by |x1 - x0| <= 1 unit of flux sum entering stage 2 and 1/2 entering stage 3. So the tendency part is 2, 5/4 and 7/3 units of the flux sum in stages 1, 2 and 3. Stage 1 is counted generously: there x1 = x0 and w2 = 1.

**Which size each unit has.** For the tracer: state b rho, flux sum X. For the density: state rho with the key off and D rho with the key on, flux sum C.

**Rounded weight.** With FP32 hydro and FP64 tracers, stage 3 has 2/3 rounded in FP32 for the density only. That adds (2/3)(1/2 + 1) C = 1.0 C u32. In the other settings both sides use the same weights.

### 3e. Through one step

With weights (0, 1, 1), (3/4, 1/4, 1/4), (1/3, 2/3, 2/3), errors c1, c2, c3 made by the combine in stages 1, 2, 3 and the error a in each tendency reach the end of the step as

    K = a (1/6 + 1/6 + 2/3) + c1/6 + 2 c2/3 + c3 = a + c1/6 + 2 c2/3 + c3

| part | arithmetic | value |
|---|---|---|
| FP64 state, one variable | 1/6 + 2 + 3 | 31/6 |
| FP64 tendency | (2/3)(1/4) + 2/3 | 5/6 |
| FP32 state, one variable | 2/6 + 4/3 + 2 | 11/3 |
| FP32 tendency | 2/6 + (2/3)(5/4) + 7/3 | 7/2 |

So K is, exactly:

| setting | K |
|---|---|
| key off, FP64 | [ 31/3 + (47/6 + d) C + (53/6 + d) X ] u64 |
| key on, FP64 | [ (31/6)(1 + D) + (47/6 + d) C + (53/6 + d) X ] u64 |
| FP32 hydro, FP64 tracers | [ (11/3) D + (25/2 + d) C ] u32 + [ 31/6 + 3 C + (53/6 + d) X ] u64 |
| all FP32 | [ (11/3)(1 + D) + (23/2 + d)(C + X) ] u32 |

The result table rounds these up. An earlier message gave 8.83 for 53/6 = 8.8333...; rounded up it is **8.84**.

The error after stage 1 or stage 2 is no larger than K, term by term, in every setting. So A(N) also covers the inner stages of step N.

**R** converts an error made when the cell was denser to the cell's present density. It applies to S as well as to K (section 4).

The counts are slightly generous. For example, products with 1/4 are exact, which would lower 31/6 to 5. No constant is tightened here.

### 3f. Check against the earlier version

Setting X = 2C gives the earlier coefficients:

| setting | with X = 2C | earlier |
|---|---|---|
| FP64 | (47/6 + d) + 2 (53/6 + d) = 25.5 + 3d | 25.5 + 3d |
| FP32 hydro, FP64 tracers, u64 part | 3 + 2 (53/6 + d) = 20.67 + 2d | 20.7 + 2d |
| all FP32 | 3 (23/2 + d) = 34.5 + 3d | 34.5 + 3d |

The u32 part of the FP32-hydro, FP64-tracer setting contains no tracer flux, so it did not change.

## 4. The part that does not grow, S

S = max(seeding error, limiter mismatch xi) + the check's own rounding. No tracer flux enters.

| setting | seeding | xi | check | S |
|---|---|---|---|---|
| key off, FP64 | 1 u64 | 1 u64 | 1 u64 | 2 u64 |
| key on, FP64 | (1 + D) u64 | 2 u64 | 2 u64 | 4 u64, for D <= 1 |
| FP32 hydro, FP64 tracers | (1 + 2D) u32 + 2 u64 | u32 + u64 | 2 u64 | (1 + 2D) u32 + 4 u64 |
| all FP32 | (2 + 2D) u32 | 3 u32 | 2 u64 | 3 u32 + 2 u64, for D <= 1/2 |

With FP32 hydro the limiter sees rho rounded to FP32, while the check forms it in FP64. So the check can differ from the limiter by one u32 of `b*rho` even if everything else were exact. If the FP64 reference were used in the check instead, S would need one more u32.

**Why R multiplies S.** An excess is an amount of s, not a fraction of it. Write E for the excess s - b rho of a cell in absolute units. From section 2, each step gives

    E_out <= max(E_in, xi b rho_then) + K b rho_then        (E counted as 0 when s <= b rho)

Nothing in the update lowers E when rho falls. So after N steps E is at most b rho_max (max(seeding, xi) + N K), where rho_max is the cell's largest density so far. Divided by the present b rho this is at most R (max(seeding, xi) + N K). If a cell starts with a relative excess e and its density halves, the relative excess becomes 2e. The check's own rounding does not need R, so R S is slightly generous.

## 5. Worst case or estimate

| quantity | status |
|---|---|
| all integers and weights in K and S | worst-case counts to first order in u |
| linear growth in N | worst case: assumes every rounding has the harmful sign in the same cell |
| C, X, C_s, D, R | measured in the run |
| C + C_s <= 1 - 4096 eps_t | condition, shown from recorded values |

No statistical estimate, such as growth with the square root of N, is used.

## 6. The donor limiter and the condition on C + C_s

**Order in the code.** The bound limiter changes the tracer flux first (`src/scalar/scalar.cpp:203-219`). The donor limiter then scales it down where a cell would lose more tracer than it has (`:221-232`). The divergence reads the result (`:236`). The dry flux is not changed by either.

**Which cells the donor limiter can harm.** At a face it cuts, two cells are affected:

- *The receiving cell* gets less tracer and the same dry mass. Its s is lower than the bound limiter planned. That is safe.
- *The donor cell* keeps tracer that the bound limiter expected to leave, and still loses the dry mass. Only this cell can end above the bound.

**The condition is sufficient.** In exact arithmetic, for a donor cell that is cut:

1. C <= 1 - 4096 eps_t follows from the condition. Then the dry air alone cannot drain the cell, `td` is 1 (`src/hydro/flux_positivity.cpp:194`), and the relaxed theta (`:161`, `:220`) is not used.
2. So the cut leaves the cell exactly 4096 eps_t of its own tracer (`:69-78`).
3. It gains the tracer that really flows in. That is the flux **after both limiters**, including cuts made by its neighbours, so it is at most C_s b rho.
4. Dry mass flowing out lowers b rho by at most C b rho.
5. Together: s_new <= 4096 eps_t b rho + C_s b rho, and b rho_new >= (1 - C) b rho. So s_new <= b rho_new if C + C_s <= 1 - 4096 eps_t. This takes s <= b rho on entry. An existing excess is multiplied by 4096 eps_t here, so it does not grow.

Signs do not matter: with the covariance term, tracer and dry mass can cross a face in opposite directions, and both are still counted. A cell that is not cut keeps the bound by section 2.

**Comparison with Xinyue's file.** It gives the same condition with the same quantity, C_s after both limiters, for the same reason. Step 1 is added here, because the 4096 eps_t remainder needs the plain theta.

**Why not X.** X in the condition would also be safe, because X >= C_s, but it is stricter than needed. The plain sum before limiting would **not** be safe in general, because it can be smaller than C_s.

- The condition is **sufficient, not necessary**. A run that breaks it may still respect the bound.
- It is an exact-arithmetic argument. The donor limiter's theta has about ten units of rounding, which matters only for a run within about ten units of the limit.
- **If it fails**, the argument no longer bounds s even in exact arithmetic, and A(N) does not apply. The run is then **not scored**: neither pass nor fail. A smaller dt lowers both C and C_s.

### Two examples run through the code

`gate3_limiter_examples.py` calls the model's own tracer transport (reconstruction, upwind flux, both limiters, divergence) for one Euler step on a small mesh. Only the dry fluxes are set by hand. Units: b = V = dt = 1, and rho = 1 in the examined cell. Run on CPU.

| | full cell (Cheng) | donor cut (Xinyue) |
|---|---|---|
| s at the start | 1 | 0.5 |
| dry flux | out 0.3 | in 0.5, out 0.6 |
| face ratio / b | 0 | in 2, out 1 |
| tracer flux before limiting | 0 | in 1.0, out 0.6 |
| tracer flux after both limiters | **0.3** | in 1.0, out **0.5** |
| C | 0.3 | 1.1 |
| plain sum before limiting | **0** | 1.6 |
| X | 0.3 | 1.6 |
| C_s, after both limiters | **0.3** | 1.5 |
| C + C_s | 0.6, condition met | 2.6, **condition fails** |
| s and rho at the end | 0.7 and 0.7 | 1.0 and 0.9 |
| s / (b rho) - 1 at the end | 0 | **0.111** |

- The values are those of key off, FP64. Key on in FP64 gives the same. With FP32 hydro and FP64 tracers they agree to FP32 rounding.
- Both cases are exact, not approximations. The face ratio 0 comes from a cp5 undershoot clamped at zero, with rho = 4, 1, 4 and s = 4, 1, 0 in the cells below, at and above the examined one. The ratio 2 comes from cp3.
- **Relation to the UNTESTED line above:** the donor case shows that the gap is real in the transport code when the condition fails. It is one step with prescribed dry fluxes. No full simulation has been run in that range.

## 7. Proposed limit on one step

**Status: pass/fail, agreed by both seats.** It catches a single bad event that A(100) would let through (Xinyue's proposal).

For step n, let e = max(s - b rho, 0) for each owned cell, with the working reference, in FP64:

    E_n = max over cells of  (e at the end of step n - e at its start) / (b * rho_top)

rho_top is the cell's largest density at the start of step n and after its three stages.

    E_n <= S + K + 2 u64

**Where 2 u64 comes from.** E_n needs the excess twice: at the start and at the end of the step. Each evaluation in the driver rounds twice in FP64, one unit for rho' + rho_ref and one unit for b rho (`rho_w` and `over` in `gates_419_v4.py`). S already holds one evaluation, as "the check" in section 4. The 2 u64 are the second one. With the key off there is no reference to add, so one evaluation is 1 u64 and the 2 u64 are generous.

**No density factor is needed.** E_n is the increase of an absolute amount, s - b rho, over one step. It is not a difference of two relative excesses. The factor R in A(N) is needed only because A(N) compares a relative excess after the density has changed.

**Derivation.** The step relation in section 4 gives E_out - E_in <= (xi + K) b rho_top. No R is needed, because every error of the step is made at a density of at most rho_top. The seeding error does not enter either: it is already in the excess at the start of the step. The two evaluations of e add the check's rounding twice. So the count is xi + K + 2 (check):

| setting | xi + 2 (check) | S + 2 u64 |
|---|---|---|
| key off, FP64 | 1 u64 + 2 u64 = 3 u64 | 4 u64 |
| key on, FP64 | 2 u64 + 4 u64 = 6 u64 | 6 u64 |
| FP32 hydro, FP64 tracers | u32 + 5 u64 | (1 + 2D) u32 + 6 u64 |
| all FP32 | 3 u32 + 4 u64 | 3 u32 + 4 u64 |

The proposed limit is therefore right: never smaller than the count, and equal to it in two settings. It needs the same condition on C + C_s. Use the C, X and D of the row N it is reported with.

## 8. CUDA compared with the counts above

**Read, not run.** No difference changes a constant.

| part | CPU | CUDA | effect |
|---|---|---|---|
| FP64 combine | three products, two sums, in the order (w0 x0 + w1 x1) + w2 dx (pyharp, called at `meshblock_advance.cpp:469`) | the same order, products rounded separately with `__dmul_rn` (`rk_stage.cu:35`, `:40`) | none |
| FP32 combine | (x0 + w1 d) + w2 dx, d = x1 - x0 (`meshblock_advance.cpp:331-332`): 2 units on the state, 2 on w1 \|d\|, 1 on w2 \|dx\| | x0 + (w1 d + w2 dx) (`rk_stage.cu:39`): 1 on the state, 3 on w1 \|d\|, 2 on w2 \|dx\| | none: 3d uses the larger count of each, 2, 3 and 2 |
| weights | cast to the state's dtype | the same (`rk_stage.cu:60-62`) | none |
| who uses the FP32 form | FP32 state with the key on (`meshblock_advance.cpp:442-467`) | the same (`meshblock_advance.cpp:411-441`) | none |
| divergence | product, difference, d - 1 sums, division, as separate operations (`coordinate.cpp:641-647`, `:739-748`) | one kernel, same operations and order; face products rounded separately (`coord_dispatch.cu:34-35`, `:69-81`) | none: d + 3 with the dt product |
| divergence dtype | area and volume in the output dtype (`coordinate.cpp:723-728`) | the same: FP32 density with FP32 area, FP64 tracer with FP64 area (`coord_dispatch.cu:94-100`) | none |
| dt | host double, rounded to the operand's dtype | the same; a captured graph reads an FP64 device dt (`step_dt.hpp:12-16`; `scalar.cpp:239-240`; `hydro_forward.cpp:1257-1258`) | none |
| limiters | tensor operations (`scalar.cpp:203-232`; `flux_positivity.cpp:43-80`) | the same source lines; there is no separate CUDA limiter kernel | none |
| clamp of face values at zero | after the reconstruction (`reconstruct.cpp:245`) | inside the kernel (`recon_faces.hpp:80-83`) | none: it comes before F_s |

- The build sets no fused-multiply-add, flush-to-zero or fast-division option (`cmake/compilers.cmake:6-7`), so the nvcc defaults apply. A fused multiply-add only removes roundings.
- Assumed, not checked in this repository: PyTorch's CUDA operations round each element once, as its CPU operations do.
- If the fused kernels' guards fail, the code falls back to the CPU column's operations (`meshblock_advance.cpp:442-470`; `coordinate.cpp:739-748`).

## 9. Assumptions

1. Explicit rk3 on a uniform Cartesian grid. No implicit solve, acoustic filter, embedded boundary, sedimentation or tracer source.
2. **Condition, to be shown for each run:** C + C_s <= 1 - 4096 eps_t, with C_s after both limiters.
3. The density floor does not act, and no step is redone. The driver's `check_redo == 0` assert covers both for these decks:
   - `integration.redo` is on by default (`src/mesh/meshblock.hpp:95`, read at `src/mesh/meshblock_options.cpp:66`), and the deck does not change it. **With `redo: false` the assert would check nothing** (`src/mesh/meshblock_redo.cpp:239`; `src/mesh/mesh.cpp:515-519`).
   - The limiter runs after every stage when there are tracers (`src/mesh/meshblock_advance.cpp:479-481`). If a floor changes the density or energy of an owned cell, it sets a mark (`src/eos/equation_of_state.cpp:346-348`, `:381-386`). Marks are reset only at the start of a step (`src/mesh/meshblock_advance.cpp:193`) and are a redo cause (`src/mesh/meshblock_redo.cpp:143-144`, `:165-166`).
   - A density or pressure within 0.1 % of its floor at the end of the step is also a redo cause (`:122-129`).
   - This needs `limiter: true`, which the deck sets. Ghost cells are not covered.
4. Neighbouring blocks use identical fluxes and theta on their shared face.
5. FP32 and FP64 round to nearest.
6. D <= 1 with the key on in FP64, and D <= 1/2 in all FP32.

There is no assumption on r_face.

## 10. Why |r_face| <= 2b was dropped

The code reconstructs s and rho separately, clamps both at zero and divides them (`src/scalar/scalar.cpp:119-125`; `src/recon/reconstruct.cpp:238-247`). Nothing limits the quotient from above.

**When it fails.** For weno5 the search passes 2b once the density varies by about a factor of 2 inside one stencil; wenoz does so from about 1.8. With the covariance term it can fail at any density contrast, where F_dry is close to zero.

**Counterexample (weno5).** Cell values r/b = 0, 0, 1, 1, 1 with rho = 3, 2.25, 1, 3, 1 give r_face = 3.58 b. One full solver stage on CPU gave the same ratio.

**Second example, by hand (plm, from Xinyue).** rho = 1, 0.1, 0.01 with r/b = 0, 1, 1: the tracer has a local maximum, so its face value is 0.1 b, while the density's is 0.0182. The ratio is 5.5 b.

**Largest r_face / b found**, by the largest density ratio inside one stencil. From a numerical search on a uniform grid with cell ratios in [0, b]. **These are lower bounds on the true maximum.**

| scheme | 1 | 1.1 | 1.5 | 2 | 3 | passes 2b near |
|---|---|---|---|---|---|---|
| dc | 1 | 1 | 1 | 1 | 1 | never |
| plm | 1 | 1.09 | 1.33 | 1.50 | 1.67 | 9 |
| cp3 | 1.17 | 1.19 | 1.27 | 1.40 | 1.75 | 3.5 |
| weno3 | 1.17 | 1.20 | 1.38 | 1.81 | 2.38 | 2.3 |
| cp5 | 1.27 | 1.30 | 1.46 | 1.73 | 2.71 | 2.4 |
| weno5 (gate decks) | 1.25 | 1.29 | 1.54 | 2.01 | 3.70 | 2.0 |
| wenoz | 1.23 | 1.28 | 1.68 | 2.29 | 3.93 | 1.8 |

**Covariance shear case.** `flux-covariance` is on by default (`src/options/hydro.yaml:40-43`). It adds a tracer flux on x2 and x3 faces (`src/scalar/scalar.cpp:174-191`; `src/hydro/hydro_forward.cpp:287-350`) that does not vanish with F_dry. With u2 close to zero at a level where the tracer changes with height, one solver stage gave |F_s| / (b |F_dry|) = 5.17 with the term on and 1.00 with it off. No fixed multiple of |F_dry| bounds such a flux. X does, because it uses the actual flux.

## 11. What the driver records

`gates_419_v4.py` records everything the formulas need, at N = 1 and N = 100 through that step. It prints raw numbers and no gate 3 result. All fields of `gates_419_v2.py` and `gates_419_v3.py` are kept.

Under `gate3_record.through_step.<N>`:

| field | meaning |
|---|---|
| `C` | C |
| `X` | X, used in K |
| `C_s_before` | the plain sum of A \|F_s\| before both limiters, for information |
| `C_s_after` | **C_s, used in the run condition**, from the scored mesh |
| `C_plus_C_s_after` | the left side of the condition |
| `one_minus_4096_eps_t` | the right side of the condition |
| `condition_met` | whether the condition holds. It says only that the formula may be used; it is not a gate result |
| `C_plus_C_s_after_cell` | the largest C + C_s of a single cell and stage, for information |
| `max_form_after` | the sum of A max(\|F_s\|, b \|F_dry\|) after both limiters, for information |
| `D`, `R` | D and R |
| `r_face_max_over_b` | largest face ratio, recomputed with the model's own reconstruction |
| `Fpre_minus_2b_Fdry_max` | largest \|F_s\| - 2b \|F_dry\| on a face, divided by b times the stage's largest \|F_dry\|; 0 or less means no face passes 2b |
| `limited_over_max_form_face` | largest limited flux over max(\|F_s\|, b \|F_dry\|) on a face |
| `excess` | max over cells and stages of s / (b rho) - 1 |
| `E_max`, `E_max_step` | largest E_n through step N, and its step |

Under `gate3_record`: `E_n` for every step, and `excess_at_step_end` for every step.

All flux sums use the same normalization, dt / (V b rho_in), and are maxima over tracers, owned cells and stages.

**How X is read.** The model does not store the flux before limiting. The driver runs a one-block copy of the deck beside the scored mesh and calls the copy's tracer transport again on each stage's input with dt = 0. With a zero dt nothing drains, so both limiters have factor 1 (`src/hydro/flux_positivity.cpp:71-79`). **`X` and `C_s_before` are valid only if** `face_flux.through_step.<N>` shows `shadow_equal` and `replay_exact` equal to `stages`. If not, the run is not scored. `C` and `C_s_after` come from the scored mesh and do not depend on the copy.

**Evidence that the bound limiter acts:** the control run with `--no-bound`. Its `excess` must be above the A(N) of the bounded run (control rule in section 13). `limiter_hits` is not evidence, because both limiters add to it (`src/scalar/scalar.cpp:210`, `:230`).

**Checked on CPU:** in the four bounded arms and the control, every v2 and v3 field is unchanged, and the copy and the replay are exact at all 300 stages. The condition is met in every arm: C + C_s is at most 0.070. In these runs the plain sum before limiting is slightly smaller than C_s through step 100 (0.03469 against 0.03471, bounded FP32-hydro arm), so the difference between the two also appears in the gate deck. For CUDA, see section 14.

### Commands for the CUDA rerun

These replace group C in the gate 2 note. `TREE` is a source checkout of `6f3a89f136ff49fcbdbc0216d45adf1d74f04b3b`; it is used only for `tests/test_reference_column.yaml`. The imported `snapy` must be a CUDA build of the same commit. Run from this directory.

```bash
mkdir -p out
for arm in keyon32 keyon32tr32 keyon64 keyoff64; do
  python gates_419_v4.py --snapy TREE --arm $arm --device cuda --fixture bound --out out/v4_bound_$arm.json
done
python gates_419_v4.py --snapy TREE --arm keyon32 --device cuda --fixture bound --no-bound --out out/v4_bound_control.json
```

Optional, the two examples of section 6 on the GPU:

```bash
python gate3_limiter_examples.py --snapy TREE --arm keyon32 --device cuda --out out/examples_keyon32.json
```

## 12. What the seats should check

1. Section 1: is any operation on s, rho or the bound missing, or in another precision?
2. Sections 2 and 4: an excess is not removed, xi enters once, and R multiplies S.
3. Section 3: the three flux sums, the counts in 3a and 3b, and the rk3 sum in 3e.
4. The definitions: X in K, and C_s after both limiters in the condition.
5. Section 6: that the condition is sufficient, and that a run which breaks it is not scored.
6. Section 7: the per-step limit, and **whether it becomes pass/fail**.
7. Section 8: the CUDA comparison, which was read and not run.

## 13. Formula and rules to score against

For FP32 hydro with FP64 tracers in two dimensions (d = 2):

    K    = [3.67 D + 14.5 C] u32 + [5.17 + 3 C + 10.84 X] u64
    S    = (1 + 2D) u32 + 4 u64
    A(N) = R (S + N K)

**Before scoring.** A run is scored only if all of these hold:

- C + C_s <= 1 - 4096 eps_t, with eps_t = 2^-52 and C_s after both limiters.
- X is valid (section 11): `shadow_equal` and `replay_exact` equal `stages`, and **`shadow_equal_at_start` is true**.
- No step was redone. Record whether the density floor acted; a completed run shows that it did not (section 9, item 3).

For information only: the margin of C + C_s below 0.99.

**Pass or fail**, at N = 1 and N = 100 separately, each with C, X, C_s, D and R taken through that step:

1. *Upper bound:* at every stage through step N, every owned cell has `s <= b*rho*(1 + A(N))`.
2. *Per step:* E_n <= S + K + 2 u64 in every step through N.

**Control rule for the upper bound, agreed by both seats and the author.** Every scored arm has its own `--no-bound` control, with the same arm, the same device and the same N. The control's `excess` is compared with A(N) **of the bounded run**.

- If the control is above A(N), the upper-bound check at that N can tell a working bound limiter from none, and it is scored.
- If the control is not above A(N), the upper-bound check at that N is **NOT SCORED**. It is not a failure, and not a pass either.

**Same rule for the per-step limit: settled, agreed by both seats and the author.** Xinyue raised `keyon32tr32` at N = 1. Jiachen added `keyon32` at N = 1, and Xinyue and Sihe then agreed to it (Slack ts 1798151959.862489 and 1798151989.358129; recorded as settled by Cheng, ts 1798152033.367619). The control's largest E_n is compared with S + K + 2 u64 **of the bounded run**, for the same arm, device and N.

- If the control's largest E_n exceeds the limit, the per-step check at that N is scored.
- If it does not, the per-step check at that N is **NOT SCORED**. It is not a failure, and not a pass either.

Control commands, one per arm (from this directory, `TREE` as in section 11):

```bash
python gates_419_v4.py --snapy TREE --arm keyon32     --device cuda --fixture bound --no-bound --out out/v4_bound_control_keyon32.json
python gates_419_v4.py --snapy TREE --arm keyon32tr32 --device cuda --fixture bound --no-bound --out out/v4_bound_control_keyon32tr32.json
python gates_419_v4.py --snapy TREE --arm keyon64     --device cuda --fixture bound --no-bound --out out/v4_bound_control_keyon64.json
python gates_419_v4.py --snapy TREE --arm keyoff64    --device cuda --fixture bound --no-bound --out out/v4_bound_control_keyoff64.json
```

For the FP32-tracer arm, eps_t is 2^-23. S and K of the other arms are in the result table.

## 14. CUDA results

**On CUDA, seven of the eight upper-bound checks are scored, and all seven pass. The eighth, all FP32 at N = 1, is NOT SCORED. Six of the eight per-step checks are scored, and all six pass. The other two, `keyon32` and `keyon32tr32` at N = 1, are NOT SCORED.** All eight bounded runs are within the per-step limit.

**Per-step rule: a control that stays inside the limit cannot score the per-step check** (settled, section 13). This is why the count is six of eight. Both unscored checks were run, with their controls, so neither is missing work.

**Evidence.** Runs by Sihe: cshsgy/snapy, commit `7eb8d6b39a0f8671abb48ebc440bddc142d5c1be`, [`figs/lane4/pr479/gates-cuda-v4-41775a97/`](https://github.com/cshsgy/snapy/tree/7eb8d6b39a0f8671abb48ebc440bddc142d5c1be/figs/lane4/pr479/gates-cuda-v4-41775a97). All 31 files listed in its `SHA256SUMS.txt` match. Files used: `v4_bound_<arm>.json`, `v4_bound_control.json` (control of `keyon32`) and `v4_bound_control_<arm>.json`.

| item | value | recorded in |
|---|---|---|
| driver and examples | `41775a9735c1e00b6b978191acb1877ac51a1593`, stated as unchanged | README, run logs |
| snapy | CUDA build of `6f3a89f136ff49fcbdbc0216d45adf1d74f04b3b` | README |
| PyTorch, pyharp, kintera | 2.10.0+cu128, 2.7.17, 2.7.8 | run log; kintera also in the JSONs |
| card and system | one L40S, CUDA 12.8 toolkit, Python 3.12, Linux x86_64 | README |

**Scoring.** The numbers below were recomputed from the raw JSON fields with S and K taken from the result table (d = 2), independently of Sihe's script. They agree with every value Sihe posted, to the digits given.

### Verdicts

| setting | N | excess | A(N) | excess / A(N) | upper bound | largest E_n | S + K + 2 u64 | ratio | per step |
|---|---:|---:|---:|---:|---|---:|---:|---:|---|
| FP32 hydro, FP64 tracers (`keyon32`) | 1 | 3.223e-8 | 8.716e-8 | 0.370 | PASS (marginal control) | 1.886e-8 | 8.713e-8 | 0.22 | **NOT SCORED** |
| FP32 hydro, FP64 tracers (`keyon32`) | 100 | 5.793e-8 | 3.414e-6 | 0.017 | PASS | 2.287e-8 | 9.416e-8 | 0.24 | PASS |
| all FP32 (`keyon32tr32`) | 1 | 7.173e-8 | 4.438e-7 | 0.162 | **NOT SCORED** | 5.612e-8 | 4.437e-7 | 0.13 | **NOT SCORED** |
| all FP32 (`keyon32tr32`) | 100 | 8.596e-7 | 2.835e-5 | 0.030 | PASS | 1.139e-7 | 4.568e-7 | 0.25 | PASS |
| key on, FP64 (`keyon64`) | 1 | 2.135e-16 | 1.087e-15 | 0.196 | PASS | 2.135e-16 | 1.309e-15 | 0.16 | PASS |
| key on, FP64 (`keyon64`) | 100 | 3.558e-15 | 6.751e-14 | 0.053 | PASS | 4.355e-16 | 1.328e-15 | 0.33 | PASS |
| key off, FP64 (`keyoff64`) | 1 | 2.300e-16 | 1.432e-15 | 0.161 | PASS | 2.300e-16 | 1.654e-15 | 0.14 | PASS |
| key off, FP64 (`keyoff64`) | 100 | 2.419e-15 | 1.247e-13 | 0.019 | PASS | 4.432e-16 | 1.673e-15 | 0.26 | PASS |

- The run condition holds in every arm: C + C_s is at most 0.0699. It is also below 0.99 (information only).
- `shadow_equal_at_start` is true and X is valid in every run, controls included.
- No negative tracer cell in any run. All eight runs completed, so no step was redone and the density floor did not act (section 9, item 3).

### Inputs

| arm | N | C | X | C_s | C + C_s | D | R | S | K | copy equal / replay exact / stages |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `keyon32` | 1 | 0.02700 | 0.02700 | 0.02644 | 0.05344 | 1.24e-2 | 1.00026 | 6.108e-8 | 2.605e-8 | 3 / 3 / 3 |
| `keyon32` | 100 | 0.03514 | 0.03514 | 0.03471 | 0.06985 | 1.24e-2 | 1.01336 | 6.108e-8 | 3.308e-8 | 300 / 300 / 300 |
| `keyon32tr32` | 1 | 0.02700 | 0.02700 | 0.02644 | 0.05344 | 1.24e-2 | 1.00026 | 1.788e-7 | 2.649e-7 | 3 / 3 / 3 |
| `keyon32tr32` | 100 | 0.03514 | 0.03514 | 0.03471 | 0.06985 | 1.24e-2 | 1.01336 | 1.788e-7 | 2.780e-7 | 300 / 300 / 300 |
| `keyon64` | 1 | 0.02700 | 0.02700 | 0.02644 | 0.05344 | 1.24e-2 | 1.00026 | 4.441e-16 | 6.431e-16 | 3 / 3 / 3 |
| `keyon64` | 100 | 0.03514 | 0.03514 | 0.03471 | 0.06985 | 1.24e-2 | 1.01336 | 4.441e-16 | 6.618e-16 | 300 / 300 / 300 |
| `keyoff64` | 1 | 0.02702 | 0.02702 | 0.02644 | 0.05345 | 0 | 1.00027 | 2.220e-16 | 1.210e-15 | 3 / 3 / 3 |
| `keyoff64` | 100 | 0.03514 | 0.03514 | 0.03472 | 0.06986 | 0 | 1.01335 | 2.220e-16 | 1.229e-15 | 300 / 300 / 300 |

### Controls (`--no-bound`)

| arm | N | control excess | A(N) of the bounded run | ratio | above A(N)? | control's largest E_n | above the per-step limit? |
|---|---:|---:|---:|---:|---|---:|---|
| `keyon32` | 1 | 9.015e-8 | 8.716e-8 | 1.034 | yes | 5.977e-8 | **no** |
| `keyon32` | 100 | 2.047e-2 | 3.414e-6 | 6.0e3 | yes | 4.006e-4 | yes |
| `keyon32tr32` | 1 | 1.238e-7 | 4.438e-7 | 0.279 | **no** | 6.983e-8 | **no** |
| `keyon32tr32` | 100 | 2.047e-2 | 2.835e-5 | 7.2e2 | yes | 4.006e-4 | yes |
| `keyon64` | 1 | 6.043e-8 | 1.087e-15 | 5.6e7 | yes | 6.043e-8 | yes |
| `keyon64` | 100 | 2.047e-2 | 6.751e-14 | 3.0e11 | yes | 4.006e-4 | yes |
| `keyoff64` | 1 | 6.043e-8 | 1.432e-15 | 4.2e7 | yes | 6.043e-8 | yes |
| `keyoff64` | 100 | 2.047e-2 | 1.247e-13 | 1.6e11 | yes | 4.006e-4 | yes |

- **All FP32, N = 1: neither check is scored.** Its control stays inside A(1) and inside the per-step limit, so neither check can tell a working limiter from none. The bounded run itself is below both limits.
- **FP32 hydro with FP64 tracers, N = 1: upper bound scored, but marginal; per-step check not scored.** The control is only 3.4 % above A(1). The two FP64 controls show what one step without the limiter does apart from FP32 rounding: 6.04e-8, which is 0.69 of this arm's A(1). So this control passes the limit only together with FP32 rounding, and its largest E_n stays inside the per-step limit. The bounded run itself is below both limits. The N = 100 check is the evidence for this setting.
- At N = 100 every control is far above A(N) and above the per-step limit.

### Examples of section 6 on CUDA

`keyon32`, `keyon64` and `keyoff64` give the values of section 6: full cell, C_s 0 before and 0.3 after, no excess; donor cut, C + C_s = 2.6, excess 0.111.

### Not covered

- Stretched x1 grids, all cubed-sphere faces, and 3-D grids.
- Decks other than the bound deck: 32 x 8 cells, two blocks in x2, 100 steps, explicit rk3, wind 10 m/s.
- Runs with C + C_s above the limit.
- Repeats: each run was made once.
- CPU scoring of these four arms.
