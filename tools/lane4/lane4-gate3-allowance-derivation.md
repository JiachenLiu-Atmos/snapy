# Gate 3: an allowance for `s <= b*rho` from the rounding in each stage

**Revision for checking by the seats. Nothing is scored here.**

**What this revision changes.** It takes in Xinyue's independent check, item by item, after verifying each one:

- A(N) is now R (S + N K): R also multiplies S (section 4).
- |r_face| <= 2b is no longer used. It is false in general (section 10). The tracer flux before limiting is a measured quantity, `C_s`, which includes the x2/x3 covariance term.
- Each run must show C + C_s <= 1 - 4096 eps_t (section 6).
- The `--no-bound` control shows that the bound limiter acts.
- A limit on the excess gained in a single step is proposed (section 7).

**Disclosure.** Earlier excesses were known when the first version was written. No constant is fitted to them: each one is a count of roundings in the code. The allowance is not evaluated on any deck here and not compared with any measurement.

Code: chengcli/snapy at `6f3a89f136ff49fcbdbc0216d45adf1d74f04b3b`. All `file:line` references are to that commit.

## Result

Score each owned cell after every RK stage of steps 1..N, in FP64:

    s_i <= b * rho_i * (1 + A(N)),      A(N) = R * (S + N * K)

| setting | S | K |
|---|---|---|
| key off, FP64 | 2 u64 | [ 10.34 + (7.84 + d) C + (8.84 + d) C_s ] u64 |
| key on, FP64 | 4 u64 | [ 5.17 (1 + D) + (7.84 + d) C + (8.84 + d) C_s ] u64 |
| **FP32 hydro, FP64 tracers** | (1 + 2D) u32 + 4 u64 | [ 3.67 D + (12.5 + d) C ] u32 + [ 5.17 + 3 C + (8.84 + d) C_s ] u64 |
| all FP32 | 3 u32 + 2 u64 | [ 3.67 (1 + D) + (11.5 + d) (C + C_s) ] u32 |

**The formula may be used only if the run shows, from recorded values,**

    C + C_s <= 1 - 4096 eps_t

- u32 = 2^-24, u64 = 2^-53, eps_t = 2 u_t. "t" is the tracer dtype.
- d is the number of active dimensions; N is the number of steps.
- `rho_i` is the stored departure plus the **working** reference, added in FP64, as #419 asks. With the key off it is the stored density.
- **D**: largest |rho'| / rho over cells, over the start of the run and all stages.
- **R**: largest over cells of (maximum rho over time) / (minimum rho over time), over the start of the run and all stages.
- **C** and **C_s** are defined next.
- C, C_s, D and R are measured in the run being scored. They describe the flow, not the excess.

### C and C_s

Both are taken for each owned cell in each RK stage, then the largest value over cells and stages is used:

    C   = max  dt / (V rho_in)     * sum over the cell's faces of  A |F_dry|
    C_s = max  dt / (V b rho_in)   * sum over the cell's faces of  A max( |F_s|, b |F_dry| )

- **dt** is the full step dt, in every stage. The stage weight is not applied.
- **rho_in** is the total dry density of the state that **enters** the stage.
- **F_dry** is the dry mass flux the tracer rides on, `mass.dry.limited` (`src/scalar/scalar.cpp:131-137`; `src/hydro/hydro_forward.cpp:1147-1151`).
- **F_s** is the tracer flux **before any limiter**: the register as it stands after `apply_prescribed` and before the bound limiter (`src/scalar/scalar.cpp:195`, before `:203`). It includes the covariance term added at `:174-191`.
- With several bounded tracers, use the largest C_s.
- The maximum with b |F_dry| is needed because the bound limiter can leave the flux anywhere between F_s and b F_dry. It also gives C_s >= C.

### How A depends on N

- As a formula, A = R (S + N K) is linear in N.
- C, C_s, D and R are maxima through step N, so they can grow with N. A(100) can therefore be more than R (S + 100 K) with the values of step 1.
- S has no explicit N. In the FP32-hydro, FP64-tracer setting it contains D, so it can also grow with N. In the other three settings S is a constant, valid for D <= 1 (key on, FP64) and D <= 1/2 (all FP32).

### How the gate uses A

- **A(N) decides pass or fail** at N = 1 and N = 100.
- **Proposed as a second pass/fail check, until both seats agree:** the per-step limit of section 7.
- excess / A(N), the growth of the excess from step 1 to step 100, and the excess at the end of every step are recorded as **information only**.

**Known limits of the gate:**

- A is a worst case and can be much larger than the actual rounding. A real defect smaller than A would pass (raised by Sihe).
- **A(N) alone can pass a single bad event at N = 100**, because it allows 100 steps' worth of rounding at once (raised by Xinyue). Illustration, not a deck: d = 2, C = C_s = 0.3, D = 0, R = 1 gives A(100) of about 2.6e-5, so one event of 2e-5 would pass. The per-step limit for the same numbers is about 3.2e-7.
- With the per-step limit, a steady error smaller than K per step still passes. That is why the excess at every step is recorded.

**Short reason for the form of A.** The bound limiter keeps `b*rho - s >= 0` in exact arithmetic. Its safety margin is a fraction of `b*rho - s`, so it vanishes as a cell reaches the bound, while the rounding errors are fractions of `b*rho` and do not. Each stage can therefore add a few roundings. Nothing pulls the excess back, so in the worst case it grows linearly with the number of steps.

> **UNTESTED: the donor limiter runs after the bound limiter** (`src/scalar/scalar.cpp:203-219`, then `:221-232`). At large C + C_s a cell might therefore end above the bound even in exact arithmetic. The condition above excludes that range. See section 6.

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
- sum of A |F_s| <= C_s, before limiting. **After** the bound limiter the flux lies between F_s and b F_dry, and the donor factor is at most 1, so its sum is also <= C_s.
- sum of A |g| <= C + C_s, because |g| <= b |F_dry| + |F_s|.

### 3a. Limiter fluxes

The final complement flux b F_dry - F_s is compared with the exact product theta g, for the g and theta the code computed.

| rounding | code | weight | FP64 | FP32 hydro, FP64 tracers | all FP32 |
|---|---|---|---|---|---|
| b cast to h | `scalar.cpp:207` | C | 0 | 1 u32 | 1 u32 |
| b F_dry | `scalar.cpp:207` | C | 1 u64 | 1 u32 | 1 u32 |
| difference, g | `scalar.cpp:207` | C + C_s | 1 u64 | 1 u64 | 1 u32 |
| g theta | `scalar.cpp:217` | C + C_s | 1 u64 | 1 u64 | 1 u32 |
| g - g theta | `scalar.cpp:217` | C + C_s | 1 u64 | 1 u64 | 1 u32 |
| add to F_s | `flux_register.cpp:569` | C_s | 1 u64 | 1 u64 | 1 u32 |
| donor factor | `flux_register.cpp:591` | C_s | 1 u64 | 1 u64 | 1 u32 |
| **sum** | | | (4C + 5C_s) u64 | 2C u32 + (3C + 5C_s) u64 | (5C + 5C_s) u32 |

The roundings inside theta are relative errors of about ten units. They are covered by the 4096 eps margin (`src/hydro/flux_positivity.cpp:69-70`), which is 8192 units.

### 3b. Tendencies

Each face term passes a product A F, a difference, d - 1 sums, a division by V and the product with dt: **d + 3** roundings.

- Tracer: (d + 3) C_s u_t.
- Density: (d + 3) C u_h.
- FP32 hydro with FP64 tracers: 3 C u32 more, because the density uses A, V and dt rounded to FP32 and the tracer does not. In the other settings both sides use the same rounded values.

### 3c. Sum of 3a and 3b, called a

| setting | a |
|---|---|
| FP64, key on or off | [ (7 + d) C + (8 + d) C_s ] u64 |
| FP32 hydro, FP64 tracers | (8 + d) C u32 + [ 3 C + (8 + d) C_s ] u64 |
| all FP32 | (8 + d) (C + C_s) u32 |

### 3d. The rk3 combine

**FP64 form.** Stage 1 has weights (0, 1, 1), so only the final sum rounds: 1 unit on the state. Stages 2 and 3 round two products, the first sum and the final sum: 3 units on the state, and w2 units on the tendency.

**FP32 delta form.** Counted so that it covers both the CPU and the CUDA order: 2 units on the state, 3 on w1 |x1 - x0| and 2 on w2 |dx|. The increments are bounded by |x1 - x0| <= 1 unit of flux sum entering stage 2 and 1/2 entering stage 3. So the tendency part is 2, 5/4 and 7/3 units of the flux sum in stages 1, 2 and 3. Stage 1 is counted generously: there x1 = x0 and w2 = 1.

**Which size each unit has.** For the tracer: state b rho, flux sum C_s. For the density: state rho with the key off and D rho with the key on, flux sum C.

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
| key off, FP64 | [ 31/3 + (47/6 + d) C + (53/6 + d) C_s ] u64 |
| key on, FP64 | [ (31/6)(1 + D) + (47/6 + d) C + (53/6 + d) C_s ] u64 |
| FP32 hydro, FP64 tracers | [ (11/3) D + (25/2 + d) C ] u32 + [ 31/6 + 3 C + (53/6 + d) C_s ] u64 |
| all FP32 | [ (11/3)(1 + D) + (23/2 + d)(C + C_s) ] u32 |

The result table rounds these up. An earlier message gave 8.83 for 53/6 = 8.8333...; rounded up it is **8.84**.

The error after stage 1 or stage 2 is no larger than K, term by term, in every setting. So A(N) also covers the inner stages of step N.

**R** converts an error made when the cell was denser to the cell's present density. It applies to S as well as to K (section 4).

The counts are slightly generous. For example, products with 1/4 are exact, which would lower 31/6 to 5. No constant is tightened here.

### 3f. Check against the earlier version

Setting C_s = 2C gives the earlier coefficients:

| setting | with C_s = 2C | earlier |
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
| C, C_s, D, R | measured in the run |
| C + C_s <= 1 - 4096 eps_t | condition, shown from recorded values |

No statistical estimate, such as growth with the square root of N, is used.

## 6. The donor limiter and the condition on C + C_s

The donor limiter runs last (`src/scalar/scalar.cpp:221-232`). When it cuts a cell's outgoing tracer, that cell keeps more tracer than the bound limiter assumed. In exact arithmetic, for a cell that is cut:

1. The cut leaves the cell with 4096 eps_t of its own tracer (`src/hydro/flux_positivity.cpp:69-78`). This needs the plain theta. The relaxed one (`:161`, `:194`, `:220`) acts only where the dry air alone would drain the cell, which needs C of about 1 or more.
2. Tracer flowing in adds at most C_s b rho. Both limiters only shrink that inflow or move it towards b F_dry, so the value before limiting is safe here.
3. The dry mass flowing out lowers b rho by at most C b rho.
4. So s <= b rho after the stage if 4096 eps_t + C_s <= 1 - C.

That is the condition. Because C_s >= C it also gives C <= 1/2, which confirms step 1. The earlier 3C <= 1 - 4096 eps_t is the case C_s = 2C.

- **One C_s in both places.** K and the condition use the same C_s, taken before any limiter with max(|F_s|, b |F_dry|). It is never smaller than the sum after limiting: the bound limiter leaves the flux between F_s and b F_dry, and the donor factor lies between 0 and 1. This holds in exact arithmetic. In the stored numbers a limited face can exceed the maximum by about 2 units of rounding, which changes C_s only in its seventh digit in FP32. The flux after both limiters would also be enough for the condition (Xinyue's form), but not for the counts in 3a.
- The condition is **sufficient, not necessary**. A run that breaks it may still respect the bound.
- **If it fails**, the argument no longer bounds s even in exact arithmetic, and A(N) does not apply. The run is then **not scored**: neither pass nor fail. A smaller dt lowers both C and C_s.
- **Relation to the UNTESTED line above:** that line describes what might happen when the condition fails. An example with one cell shows that the gap is real in exact arithmetic (Xinyue; rechecked by hand). With b = rho = V = 1 and s = 0.5, take a dry inflow of 0.5 at r_face = 2b and a dry outflow of 0.6 at r_face = b. The bound limiter does not cut. The donor limiter cuts the outflow from 0.6 to 0.5, and the cell ends with s = 1.0 and rho = 0.9, 11 % above the bound. There C + C_s = 1.1 + 1.6 = 2.7, so the condition excludes it. This was not tried in a full run. The condition only keeps scored runs out of that range.

## 7. Proposed limit on one step

**Status: proposed as pass/fail, until both seats agree.** It catches a single bad event that A(100) would let through (Xinyue's proposal).

For step n, let e = max(s - b rho, 0) for each owned cell, with the working reference, in FP64:

    E_n = max over cells of  (e at the end of step n - e at its start) / (b * rho_top)

rho_top is the cell's largest density at the start of step n and after its three stages.

    E_n <= S + K + 2 u64

**Derivation.** The step relation in section 4 gives E_out - E_in <= (xi + K) b rho_top. No R is needed, because every error of the step is made at a density of at most rho_top. The seeding error does not enter either: it is already in the excess at the start of the step. The two evaluations of e add the check's rounding twice. So the count is xi + K + 2 (check):

| setting | xi + 2 (check) | S + 2 u64 |
|---|---|---|
| key off, FP64 | 1 u64 + 2 u64 = 3 u64 | 4 u64 |
| key on, FP64 | 2 u64 + 4 u64 = 6 u64 | 6 u64 |
| FP32 hydro, FP64 tracers | u32 + 5 u64 | (1 + 2D) u32 + 6 u64 |
| all FP32 | 3 u32 + 4 u64 | 3 u32 + 4 u64 |

The proposed limit is therefore right: never smaller than the count, and equal to it in two settings. It needs the same condition on C + C_s. Use the C, C_s and D of the row N it is reported with.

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
2. **Condition, to be shown for each run:** C + C_s <= 1 - 4096 eps_t.
3. The density floor does not act, and no step is redone.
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

**Covariance shear case.** `flux-covariance` is on by default (`src/options/hydro.yaml:40-43`). It adds a tracer flux on x2 and x3 faces (`src/scalar/scalar.cpp:174-191`; `src/hydro/hydro_forward.cpp:287-350`) that does not vanish with F_dry. With u2 close to zero at a level where the tracer changes with height, one solver stage gave |F_s| / (b |F_dry|) = 5.17 with the term on and 1.00 with it off. No fixed multiple of |F_dry| bounds such a flux. C_s does, because it sums the actual flux.

## 11. What the driver records

`gates_419_v4.py` records everything the formulas need, at N = 1 and N = 100 through that step. It prints raw numbers and no gate 3 result. All fields of `gates_419_v2.py` and `gates_419_v3.py` are kept.

Under `gate3_record.through_step.<N>`:

| field | meaning |
|---|---|
| `C` | C |
| `C_s_pre` | **C_s, the one used in K and in the condition** |
| `C_s_post` | the sum of A \|F_s\| after both limiters, for information |
| `C_s_post_with_max` | the same with max(\|F_s\|, b \|F_dry\|), for information |
| `C_plus_C_s_pre` | C + C_s, the left side of the condition |
| `C_plus_C_s_pre_cell` | the largest C + C_s of a single cell and stage, for information |
| `one_minus_4096_eps_t` | the right side of the condition |
| `D`, `R` | D and R |
| `r_face_max_over_b` | largest face ratio, recomputed with the model's own reconstruction |
| `Fpre_minus_2b_Fdry_max` | largest \|F_s\| - 2b \|F_dry\| on a face, divided by b times the stage's largest \|F_dry\|; 0 or less means no face passes 2b |
| `limited_over_pre_face_max` | largest limited flux over max(\|F_s\|, b \|F_dry\|) on a face |
| `excess` | max over cells and stages of s / (b rho) - 1 |
| `E_max`, `E_max_step` | largest E_n through step N, and its step |

Under `gate3_record`: `E_n` for every step, and `excess_at_step_end` for every step.

**How C_s is read.** The model does not store the flux before limiting. The driver runs a one-block copy of the deck beside the scored mesh and calls the copy's tracer transport again on each stage's input with dt = 0. With a zero dt nothing drains, so both limiters have factor 1 (`src/hydro/flux_positivity.cpp:71-79`). **`C_s_pre` is valid only if** `face_flux.through_step.<N>` shows `shadow_equal` and `replay_exact` equal to `stages`. If not, the run is not scored.

**Evidence that the bound limiter acts:** the control run with `--no-bound`. Its `excess` must break the A(N) limit that the bounded run has to keep (section 13). `limiter_hits` is not evidence, because both limiters add to it (`src/scalar/scalar.cpp:210`, `:230`).

**Checked on CPU:** in the four bounded arms and the control, every v2 and v3 field is unchanged, and the copy and the replay are exact at all 300 stages. C + C_s stays at or below 0.071 in every arm. **CUDA was not run;** the driver was read for device use only.

### Commands for the CUDA rerun

These replace group C in the gate 2 note. `TREE` is a source checkout of `6f3a89f136ff49fcbdbc0216d45adf1d74f04b3b`; it is used only for `tests/test_reference_column.yaml`. The imported `snapy` must be a CUDA build of the same commit. Run from this directory.

```bash
mkdir -p out
for arm in keyon32 keyon32tr32 keyon64 keyoff64; do
  python gates_419_v4.py --snapy TREE --arm $arm --device cuda --fixture bound --out out/v4_bound_$arm.json
done
python gates_419_v4.py --snapy TREE --arm keyon32 --device cuda --fixture bound --no-bound --out out/v4_bound_control.json
```

## 12. What the seats should check

1. Section 1: is any operation on s, rho or the bound missing, or in another precision?
2. Sections 2 and 4: an excess is not removed, xi enters once, and R multiplies S.
3. Section 3: the three flux sums, the counts in 3a and 3b, and the rk3 sum in 3e.
4. The single definition of C_s, used in K and in the condition.
5. Section 6: the condition, and that a run which breaks it is not scored.
6. Section 7: the per-step limit, and **whether it becomes pass/fail**.
7. Section 8: the CUDA comparison, which was read and not run.

## 13. Formula to score against, if accepted

For FP32 hydro with FP64 tracers in two dimensions (d = 2):

    K    = [3.67 D + 14.5 C] u32 + [5.17 + 3 C + 10.84 C_s] u64
    S    = (1 + 2D) u32 + 4 u64
    A(N) = R (S + N K)

The gate passes if all of these hold:

- C + C_s <= 1 - 4096 eps_t, with eps_t = 2^-52, and `C_s_pre` is valid (section 11). Otherwise the run is not scored.
- At every stage through step N, every owned cell has `s <= b*rho*(1 + A(N))`.
- The `--no-bound` control breaks `s <= b*rho*(1 + A(N))`. This shows that the deck needs the bound limiter and that the limiter acts in the bounded run. (Proposed criterion; not evaluated here.)
- **Proposed:** E_n <= S + K + 2 u64 in every step through N.

Score N = 1 and N = 100 separately, each with C, C_s, D and R taken through that step.
