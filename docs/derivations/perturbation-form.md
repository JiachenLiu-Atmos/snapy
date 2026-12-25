---
myst:
  enable_extensions: [colon_fence, deflist, dollarmath]
---

# V3 perturbation-form dynamics

**Draft for lane review and Cheng's ruling.** This note proposes an opt-in
conservative formulation and numerical gates. The source baseline is SNAPy
[main at kickoff](https://github.com/chengcli/snapy/commit/2a731e3f2474bd7ea44e30cc656ce0b8b257ac0f).
The full kickoff and original technical replies remain unavailable. Lane 2
carries Cheng’s Gate 3 wording as quoted in Sihe’s pinned handoff.
Other thresholds remain proposals or baseline test assertions. The draft
incorporates Xinyue (lane 1), Sihe (lane 2 and Kintera),
Zoey (SNAPy revision 2), and Jiheng (lane 5). Jiachen drafted
[lane 4](#l41-scope) as Linfeng’s stand-in for
[CANOE-71](https://fridica.atlassian.net/browse/CANOE-71).

Cheng reported design Epic **CANOE-66** in CANOE sprint 7.
[CANOE sprint 7](https://fridica.atlassian.net/issues/?jql=sprint%20%3D%207)

Sihe reviewed Kintera §§3.1–3.8 and lane 2 §§L2.1–L2.7 at
`56eb071beab978853452e72a684ba5d61a6b093b`. His section
comment supplies the factual refreshes below. The three-signer gate
still applies before READY.
[Sihe’s section review](https://github.com/chengcli/snapy/pull/419#pullrequestreview-6247543573)

## Accepted campaign rulings

**CANOE-73/74.** Use separate increment entry points beside
the existing Kintera APIs, with their signatures unchanged.
Kintera owns the FP32-vs-FP64 increment unit test with sub-ulp
inputs. The Bryan integration test belongs to Zoey’s SNAPy PR.
[Cheng’s rulings as recorded in Sihe’s review](https://github.com/chengcli/snapy/pull/419#pullrequestreview-6247543573) ·
[Kintera implementation](https://github.com/chengcli/kintera/pull/164)

**CANOE-77.** Build one explicit, bubble-free, one-dimensional
hydrostatic reference on the global vertical or radial grid. All
blocks and panels use the same column. The deck supplies temperature
or dry potential temperature and species mass fractions of total
density by height. A problem setup may pass its environment column
through the same interface. L1.7 describes the recurrence,
reference-plus-departure initialization and #367 restart contract.
Lane 5 owns the radial recurrence at the shared builder entry (L5.1).

**CANOE-78.** In round 1, the face fallout flux uses each settling
species’ upwind-cell reference density plus its stored departure.
Include the accepted settling mass flux once in face-mass gravity
work. For moist Gate 1, use a condensate-free reference or turn
sedimentation off. [Cheng’s kickoff ruling nhz-20261208-1150-2](https://app.slack.com/archives/C0C2D3PCW20/p1796748820389579)

**CANOE-79.** Round 1 uses option A with closure (ii). Use the
FP64 reference master to assemble FP64 totals and call the existing
FP64 phase solve once per timestep after the last RK stage. Subtract
the cached reference increment in FP64 and cast the species
increments once. Under option (b), the SNAPy caller skips exact-zero
increments and writes NaNs (Kintera §3.4a). Equilibrate the
reference once at setup
with the same solve and refuse a column whose own post-equilibration
increment exceeds the setup refusal bound. Sihe’s proposed normalized
setup bound is $4096\,\epsilon_{64}$ (Kintera §3.4a). The
Kintera READY gate requires exact-zero moist-reference increments
in FP32 and FP64 on CPU and CUDA, alongside the increment test.
The `ftol` floor is 64 times the solve dtype’s epsilon (Kintera §3.5).
It is inactive under A at Bryan’s unchanged `ftol: 1e-8`. Kintera
passes `ftol` through unchanged and does not enforce the floor, so
keeping `ftol` at or above it is up to whoever writes the deck.
The $4096\,\epsilon_{64}$ bound (`kReferenceIncrementBound`) is a separate limit on species increments,
relative to total density. It is active under A: a reference above it is
refused, and a cell with every increment within it returns exact zero
(Kintera §3.4a). Option B follows
round 1 with Zoey’s derivation as its specification.

**CANOE-80.** The sphere uses one global deck-supplied radial
reference column. Precompute the metric arrays in FP64 and cast
them once in lane 2’s cache. The spherical face-mass gravity
work belongs to the new-key path. Preserve the existing key-off
and legacy spherical paths. Refuse a one-cell radial block, a
legacy-key combination, and axial-momentum conservation with a
specific reason for each. Scope any non-Cartesian key-off work
to a separate issue.
[Cheng’s kickoff ruling nhz-20261208-1150-3](https://app.slack.com/archives/C0C2D3PCW20/p1796752632487159)

**CANOE-82.** Use the face-pressure mean to close the cell density
before moist equilibration. Demand-build any reference face density
or fallback enthalpy in FP64 and cast once. Deck θ means dry
potential temperature, and species entries mean mass fractions of
total density. Lane 1’s 700 lines cover the stock energy rows.
If Straka Gate 2 finds an energy-flux error, bring Cheng the
measurements and the split’s line cost. Count the split against
the roughly 2,000-line campaign total if it goes ahead. Lane 5
adds the radial recurrence at the same builder entry.
[Cheng’s CANOE-82 ruling](https://app.slack.com/archives/C0C2D3PCW20/p1796760898443969)

**CANOE-85.** With the new spherical key on, identify and refuse
any block with `nx1 == 1`, regardless of the global radial extent.
Refuse both `transport` and `exact` axial-momentum modes until
[#400](https://github.com/chengcli/snapy/issues/400) is settled
under [CANOE-84](https://fridica.atlassian.net/browse/CANOE-84).
[Cheng’s CANOE-85 ruling](https://app.slack.com/archives/C0C2D3PCW20/p1796760898630439)

**CANOE-90 (Q0 A).** Keep the physical bottom sealed for settling
in round one with `dynamics.perturbation` on or off. Round one
adds no sink key. Use a sealed deck with nonzero internal settling
for the budget row. Moist Gate 1 keeps the CANOE-78 conditions.
Lane 3 can proceed. File the surface-sink follow-up after its SNAPy
PR merges and start from Zoey’s §3.3b.

**Moist Gate 1 write-back, option (b).** Keep the gate bitwise.
Skip exact-zero species increments and write NaN increments.
The SNAPy lane 3 test must show a stored −0.0 survives a full
step in an unchanged cell. CANOE-89 set Kintera v2.7.0 as
SNAPy’s planned floor; main now requires `kintera>=2.7.8`
(Kintera §3.7). Xinyue owns the dependency bump in lane 1.
[CANOE-89](https://fridica.atlassian.net/browse/CANOE-89) ·
[Xi’s floor confirmation](https://app.slack.com/archives/C0C2D3PCW20/p1796784419989689)

**CANOE-143.** Two Bryan gate-4 rows are scored differently from
rule (b): θ_e max against the conserved bound, with P no worse
than stock on the same deck, and the q_l field by self-convergence
against each arm’s own 25 m run with an observed order of at least
0.5. FP32 stays P32 vs P64 per resolution and the other rows keep
the agreed rule. The rule (b) record stays as measured, with its
two diagnostics (SNAPy §3.6).
[Cheng’s ruling `nhz-20261216-1623-1` as recorded in #437](https://github.com/chengcli/snapy/pull/437)

**Campaign counting rule.** Count net lines under `src/`, additions
minus removals against each lane’s base, excluding blank lines,
comment-only lines, tests and docs. Each PR body includes the count
and the command that produced it. The campaign roll-up applies the
same rule against the 2,000-line budget.

Cheng’s three rulings are recorded in Slack event `Ev0CQUDB1VC1`
(21:09 EST, 2026-12-08).
[CANOE-90](https://fridica.atlassian.net/browse/CANOE-90) ·
[Sihe’s rev 3 write-back record](https://github.com/cshsgy/snapy/blob/01b42553ff29d910ed3186813907cb2d95ad1ad4/docs/derivations/perturbation-form-kintera-section.md#L60-L72) · [Sihe’s rev 3 counting record](https://github.com/cshsgy/snapy/blob/01b42553ff29d910ed3186813907cb2d95ad1ad4/docs/derivations/perturbation-form-kintera-section.md#L106-L122)

## Common conservative form

Take a stationary, zero-velocity reference $(\rho_0,p_0,E_0)$ and a stationary
gravity potential $\Phi$, with $\mathbf g=-\nabla\Phi$ and
$\nabla p_0=\rho_0\mathbf g$. Let $E$ be internal plus kinetic energy per unit
volume, $\mathbf m=\rho\mathbf u$, and primes denote finite increments about
the reference. For a dry constant-$\gamma$ gas,
$p'=(\gamma-1)(E'-|\mathbf m|^2/(2(\rho_0+\rho')))$. Use the shared CANOE-77 reference for storage, EOS recovery, fluxes,
and gravity. For moist flow the density
perturbation is the sum of the dry and constituent density perturbations
included in the inertial mass.

$$
\begin{aligned}
\partial_t\rho' + \nabla\cdot\mathbf m &= 0,\\
\partial_t\mathbf m + \nabla\cdot(\mathbf m\otimes\mathbf u + p'\mathbf I)
  &= \rho'\mathbf g,\\
\partial_t E' + \nabla\cdot((E_0+p_0+E'+p')\mathbf u)
  &= \mathbf m\cdot\mathbf g,\\
\partial_t(E'+\Phi\rho') +
 \nabla\cdot((E_0+p_0+E'+p')\mathbf u+\Phi\mathbf m) &= 0.
\end{aligned}
$$

For upward Cartesian $z$ and constant downward $g>0$, the vertical momentum
source is $-g\rho'$. The energy flux carries reference enthalpy
$(E_0+p_0)\mathbf u$ as well as perturbation enthalpy. Dropping reference
enthalpy would change wave propagation and energy conservation. These
identities describe transport and stationary gravity. Physical heating,
external mass transfer, and energy fluxes through the boundary enter the budget
as separately signed terms.

For a moist constituent $k$, evolve
$\partial_t\rho'_k+\nabla\cdot(\rho_k\mathbf u+\mathbf j_k)=Q_k$,
where $\mathbf j_k$ is its nonadvective mass flux, such as settling, and
$Q_k$ is its phase or chemistry source. Closed internal phase exchanges
satisfy $\sum_k Q_k=0$, including all involved constituents. The accepted
species transfers must sum to the accepted total mass transfer when the
species rows partition total density. Include the energy carried by
settling species in the accepted energy flux. CANOE-78 uses the
upwind-cell condensate total for fallout and includes that accepted
mass transfer once in face-mass gravity work.

### Discrete reference and fluxes

For cell $i$, let $D_i$ be outward finite-volume divergence using the accepted
face areas and volume. A shared face reference pressure $p_{0,f}$ defines
the pressure split. The momentum source in the split is
$\rho'_i\mathbf g_i+\mathbf R_i$, with
$\mathbf R_i=(\rho_0\mathbf g)_i-D_i(p_{0,f}\mathbf n_f)$ and $\mathbf n_f$
the outward face normal. Here $(\rho_0\mathbf g)_i$ is the reference force
under the same cell quadrature as the source. Cancel the two reference terms
algebraically where the discrete reference construction equates them. Retain
the residual where geometry, reference floors, an imbalanced profile, or a
seam update breaks that identity. For a curved grid, the residual uses the
same pressure-force operator, including its metric terms and face basis, as
the unsplit scheme. A reference claimed to be at rest needs a compatible
discrete force in every active direction. SNAPy already documents a residual
and seam correction for its current perturbation path.
[SNAPy M3 reconstruction and source](https://github.com/chengcli/snapy/blob/2a731e3f2474bd7ea44e30cc656ce0b8b257ac0f/docs/derivations/fp32-perturbation-dynamics.md#L48-L93)

Propose reconstructing $(\rho',\mathbf u,p')$ and rebasing each side to the
same face reference before solving. Carry the signed pressure increment into
LMARS and HLLC. Form pressure jumps and contact-pressure corrections from
the split arguments. Wave speeds, inertia, energy transport, and admissibility
decisions use the physical total state, which can be represented as a
reference plus increment. Apply a pressure floor to the total relative to its
precomputed reference margin. A limited flux must use the same pressure
gauge on both sides of the blend and in the source. Public face pressure and
any existing consumer expecting totals keep total semantics. The kickoff
implementation already distinguishes shifted HLLC momentum pressure from
total wave inputs and restores total pressure for other consumers. Its
horizontal sweep can still reconstruct in a pressure gauge and form the
perturbation later.
[SNAPy HLLC and LMARS](https://github.com/chengcli/snapy/blob/2a731e3f2474bd7ea44e30cc656ce0b8b257ac0f/src/riemann/riemann_kernels.h#L56-L96) ·
[LMARS pressure and mass flux](https://github.com/chengcli/snapy/blob/2a731e3f2474bd7ea44e30cc656ce0b8b257ac0f/src/riemann/riemann_kernels.h#L197-L252) ·
[Snapshot sweep and total face pressure](https://github.com/chengcli/snapy/blob/2a731e3f2474bd7ea44e30cc656ce0b8b257ac0f/src/hydro/sweep.cpp#L230-L291) ·
[Face solver dispatch](https://github.com/chengcli/snapy/blob/2a731e3f2474bd7ea44e30cc656ce0b8b257ac0f/src/hydro/sweep.cpp#L309-L354)

### Energy storage and face-mass work

Propose evolving $E'$ and booking gravitational work from the final,
area-integrated mass flux of the same stage. This keeps internal energy
recovery on the EOS scale and avoids subtracting $\Phi\rho$ from a stored
total after each stage. An augmented energy row $E'+\Phi\rho'$ would
evolve by a single conservative flux and its stored scale and internal
energy recovery would depend on the choice of potential origin.
Let $M_{if}$ be the accepted mass flux out of cell
$i$ through face $f$, already multiplied by area, and $H_{if}$ be its accepted
area-integrated hydrodynamic energy flux. Use
$V_i\dot\rho'_i=-\sum_f M_{if}$ and

$$
V_i\dot E'_i=-\sum_f H_{if}+\sum_f(\Phi_i-\Phi_f)M_{if}.
$$

Adding $\Phi_i V_i\dot\rho'_i$ gives
$V_i(\dot E'_i+\Phi_i\dot\rho'_i)=-\sum_f(H_{if}+\Phi_f M_{if})$.
Thus a shared $\Phi_f$ and equal-and-opposite face transfers cancel at
interior faces. This is a semidiscrete identity in exact arithmetic. Apply
the same RK weights to both sides. For an accepted mass increment, use
the same work expression on the increment with no extra timestep factor.
Form $\Phi_i-\Phi_f$ from FP64 geometry before rounding. A later
limiter, sedimentation, seam reconciliation, implicit correction, or
redistribution that changes mass needs compatible energy accounting for that
transfer. A retry must discard both rejected mass and its work. The energy
owner for each such transfer and any corrected potential-energy terms on
curved grids need lane review. SNAPy currently forms Cartesian work from
post-limiter, post-sedimentation x1 mass, including constituent transport.
[Cartesian work helper](https://github.com/chengcli/snapy/blob/2a731e3f2474bd7ea44e30cc656ce0b8b257ac0f/src/hydro/gravity_work.hpp#L12-L29) ·
[SNAPy gravity-work ordering](https://github.com/chengcli/snapy/blob/2a731e3f2474bd7ea44e30cc656ce0b8b257ac0f/src/hydro/hydro_forward.cpp#L1210-L1245)

For the new spherical path, CANOE-80 uses this same face-mass
identity with the spherical face areas and cell volumes. The
lane 2 metric cache supplies the working coefficients. The
legacy spherical gravity-work form remains in the key-off path.

### Constant-$c_v$ moist thermodynamics

Let $B=E-\tfrac{|\mathbf m|^2}{2\rho}-\sum_k \rho_k e_{\mathrm{ref},k}$,
$C=\sum_k \rho_k c_{v,k}$, and $A=\sum_{\text{gases }k}\rho_k R_k$.
With $T_0=B_0/C_0$, define
$B'=E'-\tfrac{|\mathbf m|^2}{2\rho}-\sum_k \rho'_k e_{\mathrm{ref},k}$.
Compute $A'$ and $C'$ by summing directly over constituent increments.
The exact finite increments for positive $C_0$ and $C_0+C'$ are

$$
T'=\frac{B'-T_0C'}{C_0+C'},\qquad
p'=A_0T'+T_0A'+A'T'.
$$

Near saturation, let $s(T)=\rho_{\rm sat}(T)$ and precompute
$S_0=\rho_{v,0}-s(T_0)$ in the reference construction. Form
$S=S_0+\rho_v'-s(T_0)\operatorname{expm1}(\Delta\log s)$, where
$\Delta\log s$ is a finite increment evaluated with a stable ratio or
equivalent formula for the actual saturation law. For example the density
factor from $1/T$ contributes $-\log1p(T'/T_0)$ for a saturation pressure
converted to density using a constant vapor gas constant. Derive and
review the remaining increment for each admitted law. Specify a residual
scale and convergence tests for the phase and internal-energy balances.
A tolerance must reflect FP32 arithmetic and the conditioning of the
active phase solve, including nearly empty phases. With zero departures,
this residual equals $S_0$. Round 1 instead uses the existing
FP64 phase solve and closure (ii) under CANOE-79, as set out in
Kintera §3.4a. Zoey’s departure residual specifies option B for
after round 1. The two formulations have distinct reference and
round-off checks. The existing caloric
iteration has a dtype-aware temperature floor on its stopping criterion.
[SNAPy split EOS and capacity guard](https://github.com/chengcli/snapy/blob/2a731e3f2474bd7ea44e30cc656ce0b8b257ac0f/src/eos/ideal_moist.cpp#L123-L161) ·
[kintera constant-cv pressure helper](https://github.com/chengcli/kintera/blob/e34f5753240764f131619a274ce82ebf84090825/src/thermo/eval_uhs.hpp#L37-L52) ·
[kintera UV caloric stopping criterion](https://github.com/chengcli/kintera/blob/e34f5753240764f131619a274ce82ebf84090825/src/thermo/equilibrate_uv.h#L558-L567)

## Proposed dtype contract

The candidate below targets a genuinely FP32 explicit perturbation step.
The current M4 policy is a separate comparison. Its documented state and RK
accumulation are FP64 even when its face solve is FP32.
[SNAPy current M4 precision boundaries](https://github.com/chengcli/snapy/blob/2a731e3f2474bd7ea44e30cc656ce0b8b257ac0f/docs/derivations/fp32-compute-policy.md#L24-L59)

| Quantity or operation | Candidate precision | Reason and boundary |
| --- | --- | --- |
| Static reference, geometry and reference-force residual | FP64 masters | Build compatible cell and face values from the single global reference. Form metric products, reference margins and potential differences before casting working coefficients. Restore the saved column at restart and refresh the derived cache when needed. |
| Conserved rows and explicit RK stage, backup and tendency storage | FP32 | Store $\rho'$, $\mathbf m$, $E'$ and admitted constituent perturbations directly. Stage arithmetic adds increments on their own scale. Initialization and restart conversion form increments from high-precision input before rounding when totals are supplied. |
| EOS, reconstruction, face state and explicit Riemann arithmetic | FP32 increments and working coefficients | Preserve pressure, density and temperature increments through all cancellation-sensitive operations. Use the split physical totals for speeds, energy and guard decisions. |
| Final face flux, volume update and discrete gravity work | FP32 hot path | Publish one rounded flux for a shared face. Use the same accepted mass transfer for density and work and cast geometry differences only after forming them. |
| Explicit-stage positivity decisions | FP32 increment and reference-margin comparisons | Record ambiguous decisions and any precision escalation separately. Cheng to rule on the allowed guard and fallback boundary. Near-zero physical species require an absolute scale as well as relative error. |
| Round 1 moist phase adjustment (CANOE-79) | FP64 totals, solve, and cached-increment subtraction | Pass the FP64 reference master and call the existing UV solver once per step after the last stage. Cast the returned increments once, skip exact-zero updates and write NaNs. Pre-equilibrate the reference at setup and validate its cached increment. |
| Implicit correction, forcing, other chemistry and restart I/O | Existing interface dtypes pending each applicable scope ruling | Use #367 metadata for the saved FP64 column and stored departures. Describe other adapters and report any per-stage widening. Existing readers may need physical totals, including energy and pressure. |
| Diagnostics, reference comparison and global conservation reductions | FP64 | Sum cell-volume-weighted increments and explicitly signed flux/source terms from the same accepted states. Report kernel dtype traces and fallback counts independently. |

## FP32 error budget and proposed acceptance

Use round-to-nearest FP32 unit roundoff $u_{32}=2^{-24}\approx5.96\times10^{-8}$.
Subtracting two independently rounded values of scale $X_0$ can
inject an error of order $2u_{32}|X_0|$ before any downstream arithmetic,
giving a relative error of order $2u_{32}/\epsilon$ when the signal is
$\epsilon|X_0|$. For example, FP32 spacing near $10^5$ Pa is
$2^{-7}=0.0078125$ Pa. A pressure increment of $10^{-3}$ Pa is smaller
than half that spacing, yet storing the increment directly gives a normal
rounding scale of about $6\times10^{-11}$ Pa. Use this contrast to test
input assembly, EOS outputs, reconstruction, and solver pressure differences.

For normal, well-conditioned arithmetic use
$\gamma_n=nu_{32}/(1-nu_{32})$. As a starting allocation for a
small kernel, $\gamma_{32}\approx1.91\times10^{-6}$ and
$\gamma_{64}\approx3.81\times10^{-6}$. Use the sum of magnitudes entering
a cancellation as the absolute scale, with conditioning factors or explicit
guard cases as required. For a pressure check, a starting scale is
$|A_0T'|+|T_0A'|+|A'T'|$, with the propagated uncertainty in
$B'-T_0C'$ included. For a flux or source check, use the magnitudes of
the actual split contributions to each row. The relevant cancellation
scales include $(E_0+p_0)u_n$ and $(\Phi_i-\Phi_f)M_{if}$ for energy.
Coefficient rounding, input conversion, and summation across stages
contribute separately. Local operation counts are estimates for setting
tests. Long-time budgets, limiter branch changes, overflow, and very small
phases require independent cases.

Before running a gate, pin the grid, deck, step count, CFL, device/backend,
solver, dtype and reference construction. Use the same discrete problem
for FP32 and FP64 perturbation comparisons. Compare the FP64 perturbation
form with the FP64 baseline scheme separately, so a discretization change
has its own error measurement. Use a predeclared positive physical scale
for each scored field. For moving cases, use an amplitude scale fixed from
the deck or a pinned FP64 reference. Report errors per field, including
small-amplitude fields and any admissibility decisions. A budget residual
is the measured change plus the outward flux integral minus the source
integral, divided by the initial inventory or another positive
predeclared scale for rows with zero inventory.

| Proposed gate | Acceptance to take to Cheng |
| --- | --- |
| Dry Cartesian Gate 1 | On a discrete-compatible, representable rest deck with no active physical sources other than gravity, require exactly zero face mass and stored momentum/perturbation increments at each explicit stage for LMARS and HLLC. Exercise both uniform and stretched grids for 100 steps. On a deliberately imbalanced deck, require the first-stage force to retain its sign and match the independently assembled signed reference residual within the local kernel budget. |
| Moist Gate 1 | Require a condensate-free reference or sedimentation off. With CANOE-79 option A and closure (ii), require exact-zero tendencies and phase increments and bitwise preservation of stored rows after a full step, including a stored −0.0 in an unchanged cell. The merged SNAPy check is `Gate1/MoistRest` in `tests/test_perturbation_moist.cpp` at `0a080867`: both variants, fresh and resumed, change every stored row by exactly 0 on CPU and CUDA, in FP64 decks. FP32 coverage is the moist no-cast/capture test and the limiter write-back test, not a P32 rest gate. See SNAPy §3.6 and L3 as merged. |
| Kintera READY | Alongside the increment test, require the exact moist-reference rest test on CPU and CUDA in both FP32 and FP64 working dtypes. This tests closure (ii)’s returned species increments. SNAPy’s full-step check also covers transport, fallout and write-back. |
| Local EOS and face kernels | Against FP64 on identical split inputs, require per-row absolute error at most $64u_{32}$ times the chosen kernel scale on well-conditioned cases, plus the propagated input/reference error. Sweep relative increments from $10^{-8}$ to $10^{-2}$ and include zero, both signs, and pressure increments below one total-state ulp. Use separate expected decisions for floor, near-phase-boundary and fallback cases. |
| Dry moving flow and closed-domain budgets | Use a gravity-wave or acoustic deck with a fixed analysis window. Propose relative $L_2$ error $\le 2\times10^{-4}$ and normalized $L_\infty$ error $\le 10^{-3}$ for scored perturbations versus FP64. Propose normalized mass and gas-plus-potential energy residuals $\le 10^{-6}$ for one accepted step and $\le 10^{-5}$ over 100 steps. Include flux through any open boundary in the residual. |
| Moist Bryan and constituent conservation | Exercise phase change, limiter activation and at least one sealed-bottom deck with nonzero internal settling. Require finite state, admissible total species and heat capacity in every accepted stage, no unreported fallback, and constituent family and energy budget residuals $\le 2\times10^{-4}$ over a proposed 1000-step window. Score temperature, vertical velocity, vapor, and condensate against paired FP64 with per-field normalized $L_2\le10^{-3}$ outside guard transitions. Report phase/limiter events and guarded-cell errors separately. Final deck, window and tolerances need lane-3 review. |
| Panel seams and retained paths | Require a single accepted face transfer in a common basis and opposite signed mass and energy changes across a seam. Compare closed-sphere mass and energy to the same normalized 100-step budget and score rest and a moving case against paired FP64. Record a within-backend bitwise comparison of old/default results using their existing precision. Lane 5 to supply the geometry-aware pressure and momentum metrics and any curved-grid corrections. |
| Dtype and performance | Require a dtype trace of state, EOS, reconstruction, face solve, flux, and RK storage, with counts and reasons for every wider fallback. Record synchronized, warmed CUDA timing and memory for both paths on the same deck and device. Lane 2 carries the reported Gate 3 target and pairing. Gate 3’s measured ratio is not in the merged record; the measured campaign results are in the as-merged blocks. |

The pinned tests provide potential fixtures and independent precedents. The
split-column test specifies FP32 thresholds of $2\times10^{-5}$ on relative
field errors and $2\times10^{-6}$ on its conservation residual. The perturbation-flux
test checks that an imbalanced background still produces motion and
checks mass/energy on the rest deck. CTest registers the FP32 acceptance
label, JW06 and the Bryan balance initialization test. These are assertions
and registrations at the baseline.
[Split-reference assertions](https://github.com/chengcli/snapy/blob/2a731e3f2474bd7ea44e30cc656ce0b8b257ac0f/tests/test_perturbation_flux_split.py#L28-L39) ·
[Rest and imbalanced profile assertions](https://github.com/chengcli/snapy/blob/2a731e3f2474bd7ea44e30cc656ce0b8b257ac0f/tests/test_perturbation_flux.py#L120-L139) ·
[FP32 CTest registrations](https://github.com/chengcli/snapy/blob/2a731e3f2474bd7ea44e30cc656ce0b8b257ac0f/tests/CMakeLists.txt#L625-L633) ·
[JW06 registrations](https://github.com/chengcli/snapy/blob/2a731e3f2474bd7ea44e30cc656ce0b8b257ac0f/tests/CMakeLists.txt#L555-L559) ·
[Bryan balance initialization registration](https://github.com/chengcli/snapy/blob/2a731e3f2474bd7ea44e30cc656ce0b8b257ac0f/tests/CMakeLists.txt#L849-L859)

## Lane sections

| Scope | Author or assembler | Reviewers identified in available context |
| --- | --- | --- |
| Common note and five-lane assembly | Jiachen | Cheng for design rulings |
| 1. Cartesian dry core | Xinyue | Jiachen, Tianhao, Sihe (CUDA) |
| 2. FP32 and speed | Sihe | Tianhao (timing verification), Zoey (CUDA), Linfeng |
| 3. Kintera increments | Sihe | Xinyue, Zoey, Jiheng |
| 3. SNAPy moisture | Zoey | Jiachen, Xinyue, Sihe (CUDA) |
| 4. Tracers (CANOE-71) | Jiachen, stand-in draft for Linfeng | Zoey (CUDA), Jiheng |
| 5. Cubed sphere | Jiheng | Jiachen, Xinyue |

### Lane 1 — Cartesian core dry path

*Author: Xinyue (XinyueWang05). Draft at SNAPy `2a731e3f2474bd7ea44e30cc656ce0b8b257ac0f`.*

Scope: dry Cartesian dynamics with `ideal-gas` or `ideal-moist` without
species, constant gravity along x1, and LMARS and HLLC. The proposed
`dynamics.perturbation: true` path uses the static reference and
directly reconstructs the departures. Lane 1 proposes FP64 state.
Lane 2 owns the FP32 state and working-cache audit. Prototype measurements
are reported separately below.

#### L1.1 Stored rows

With a static, horizontally uniform reference ρ_h(z), p_h(z), the stored rows are

$$
U = \big(\rho',\ \rho\mathbf u,\ E'\big),\qquad \rho = \rho_h+\rho',\quad E' = \frac{p'}{\gamma-1} + \tfrac12\rho|\mathbf u|^2 .
$$

With E_h,int = p_h/(γ−1) static, E' is the non-gravitational energy minus
its time-independent cell reference. This is the energy-row subtraction
pattern of the existing anomaly storage. The pinned anomaly path admits
`ideal-moist`, and this proposal adds the dry `ideal-gas` stored-row
conversion and hydrostatic reference.

$$
\begin{aligned}
\partial_t\rho' + \nabla\cdot(\rho\mathbf u) &= 0,\\
\partial_t(\rho\mathbf u) +
  \nabla\cdot(\rho\mathbf u\otimes\mathbf u + p'\mathbf I)
 &= -\rho' g\,\hat{\mathbf z}
  + \big[-\partial_z p_h - \rho_h g\big]\hat{\mathbf z},\\
\partial_t E' + \nabla\cdot\big[(E' + p' + \rho_h h_h)\mathbf u\big]
 &= -\rho g\,w,\qquad \rho_h h_h = \frac{\gamma}{\gamma-1}p_h .
\end{aligned}
$$

The bracket vanishes for a hydrostatic reference. Drop it where the
discrete reference satisfies C1 (L1.6). Recover p' as
(γ−1)(E' − ½|ρ**u**|²/ρ). [Anomaly admission](https://github.com/chengcli/snapy/blob/2a731e3f2474bd7ea44e30cc656ce0b8b257ac0f/src/hydro/hydro.cpp#L121-L137) · [Stored-row helpers](https://github.com/chengcli/snapy/blob/2a731e3f2474bd7ea44e30cc656ce0b8b257ac0f/src/hydro/hydro.cpp#L599-L623) · [Ideal-gas EOS dispatch](https://github.com/chengcli/snapy/blob/2a731e3f2474bd7ea44e30cc656ce0b8b257ac0f/src/eos/ideal_gas.cpp#L55-L96)

#### L1.2 LMARS in p'

Reconstruct ρ', **u** and p'. The face totals are ρ_{L,R} = ρ_h,f + ρ'_{L,R} and p_{L,R} = p_h,f + p'_{L,R}, where ρ_h,f and p_h,f are the static face reference (x1 faces) or the cell-row reference (x2/x3 faces). With ρ̄ = ½(ρ_L+ρ_R) and c̄ = √(½γ̄(p_L+p_R)/ρ̄),

$$
p'^* = \tfrac12(p'_L+p'_R) + \tfrac12\bar\rho\bar c\,(u_L-u_R),\qquad u^* = \tfrac12(u_L+u_R) + \frac{p'_L-p'_R}{2\bar\rho\bar c}.
$$

The fluxes are $u^*\rho_{\rm up}$ for mass,
$u^*\rho_{\rm up}u_{\rm up}+p'^*$ for normal momentum, and
$u^*\rho_{\rm up}h_{\rm up}$ for energy, with
$h=\gamma p/[(\gamma-1)\rho]+|\mathbf u|^2/2$ evaluated from totals.
The proposed change uses the stock LMARS formulas for $\bar c$ and $h$
and evaluates the shifted pressure and velocity formulas directly.
With a shared $p_{h,f}$, the total-form contact pressure is
$p_{h,f}+p'^*$. The pressure difference in the velocity formula
is invariant under the shared shift at fixed $\bar\rho\bar c$. [LMARS kernel](https://github.com/chengcli/snapy/blob/2a731e3f2474bd7ea44e30cc656ce0b8b257ac0f/src/riemann/riemann_kernels.h#L197-L254)

#### L1.3 HLLC

HLLC goes through `RiemannSolver::forward_perturbations` (`src/riemann/riemann.cpp:194-206`) with `reference_pressure = p_h,f`. The kernel (`src/riemann/riemann_kernels.h:56-194`) already carries p' in the pressure rows and the momentum flux (`:183`), totals in the wave speeds and the energy flux (`:186-187`), and clamps p'* at −p_h,f (`:130-131`). The only new piece is ideal-gas face thermo (e = p/(γ−1), c = √(γp/ρ)) beside the moist `dry_split` path. [HLLC entry](https://github.com/chengcli/snapy/blob/2a731e3f2474bd7ea44e30cc656ce0b8b257ac0f/src/riemann/riemann.cpp#L194-L206) · [Shifted face thermodynamics](https://github.com/chengcli/snapy/blob/2a731e3f2474bd7ea44e30cc656ce0b8b257ac0f/src/riemann/riemann.cpp#L247-L293) · [HLLC kernel](https://github.com/chengcli/snapy/blob/2a731e3f2474bd7ea44e30cc656ce0b8b257ac0f/src/riemann/riemann_kernels.h#L56-L194)

#### L1.4 Gravity source

Momentum: −ρ'g on the x1 row only, through `ConstGravity::forward_split(du, w, dt, ρ')` (`src/forcing/const_gravity.cpp:36-42`). Energy: the module's ρwg is replaced by the face-mass work `gravity_work_from_face_mass` (`src/hydro/gravity_work.hpp:17-30`) plus the Cartesian corrected-PE term (`src/hydro/hydro_forward.cpp:1253-1288`), as on main. The static reference supplies the balanced contribution in place of the per-stage scan. [Split gravity source](https://github.com/chengcli/snapy/blob/2a731e3f2474bd7ea44e30cc656ce0b8b257ac0f/src/forcing/const_gravity.cpp#L36-L53) · [Face and corrected work](https://github.com/chengcli/snapy/blob/2a731e3f2474bd7ea44e30cc656ce0b8b257ac0f/src/hydro/hydro_forward.cpp#L1210-L1288)

#### L1.5 Point (a): storing E' with the face work is storing augmented energy, cell by cell

One x1 column, cell i, faces i±½, Φ = gz, Δt the stage step, F_{i±½} the x1 mass flux and G'_{i±½} the x1 energy flux of L1.2/L1.3. Both schemes see the same face states, because p' is recovered identically: (γ−1)(E − ½ρ|u|² − ρ'Φ_i) = (γ−1)(E' − ½ρ|u|²). So F and G' are the same numbers.

- **Scheme A** stores E_i = E'_i + ρ'_iΦ_i and carries the potential energy in the x1 flux as Φ_{i±½}F_{i±½}:

  $$
  E_i^{+} = E_i - \tfrac{\Delta t}{\Delta z}\big[(G'+\Phi F)_{i+\frac12} - (G'+\Phi F)_{i-\frac12}\big].
  $$

- **Scheme B** stores E'_i and adds the face-mass work:

  $$
  E_i'^{+} = E'_i - \tfrac{\Delta t}{\Delta z}\big[G'_{i+\frac12}-G'_{i-\frac12}\big] - \tfrac{\Delta t}{\Delta z}\big[(\Phi_{i+\frac12}-\Phi_i)F_{i+\frac12} - (\Phi_{i-\frac12}-\Phi_i)F_{i-\frac12}\big].
  $$

With ρ'^+_i = ρ'_i − (Δt/Δz)(F_{i+½} − F_{i−½}):

$$
E_i^{+} - \Phi_i\rho'^{+}_i = E'_i - \tfrac{\Delta t}{\Delta z}\big[G'_{i+\frac12}-G'_{i-\frac12}\big] - \tfrac{\Delta t}{\Delta z}\big[\Phi_{i+\frac12}F_{i+\frac12} - \Phi_{i-\frac12}F_{i-\frac12}\big] + \Phi_i\tfrac{\Delta t}{\Delta z}\big[F_{i+\frac12}-F_{i-\frac12}\big] = E_i'^{+}.
$$

The identity also applies to horizontal faces, RK combinations and corrected work.

- **x2/x3 faces.** Φ is uniform along them, so the PE flux Φ_iF_{j±½} and −Φ_iΔρ' cancel, and Scheme B needs no horizontal work.
- **SSP-RK stages.** The map E = E' + Φ_iρ' is linear and static, and the stage weights act on both rows alike.
- **The corrected-PE term.** It is linear in the stage Δρ', so Scheme A would carry the matching static term g⟨(z−z_c)²⟩·slope(ρ') in E. This is the same argument with a three-point stencil.

For the plain face form, summing over a column cancels internal transfers
in the budget for Σ(E' + ρ'Φ_c)V. With the corrected work, use the
matching corrected potential-energy functional in both schemes and in
the budget. In this comparison E denotes the augmented row in scheme A.
Recovering pressure from that row involves E − ρ'Φ, whose rounding
error can grow with the potential scale. Xinyue recommends storing
E' (scheme B). [Corrected potential energy](https://github.com/chengcli/snapy/blob/2a731e3f2474bd7ea44e30cc656ce0b8b257ac0f/src/hydro/gravity_work.hpp#L210-L224)

#### L1.6 Rest: why every tendency is exactly zero

Take ρ' = 0, ρ**u** = 0, E' = 0 in every cell, ghost and halo:

1. **Primitives.** p' = (γ−1)(0 − 0) = 0 and **u** = 0/ρ = 0 (ρ = ρ_h,c > 0), exactly in any dtype.
2. **Ghosts.** Wall parity (even ρ', p'; odd normal u) and Cartesian exchange copy zeros. No reference is added or subtracted at a ghost.
3. **Reconstruction.** Every stencil sees zeros. In snapy's kernels: WENO5 weights are d_k/(β_k+ε)² with ε = 1e-6 (`src/recon/recon_point.h:84-85`, `:159-161`), so they are finite and the face value is Σα_k·0/Σα_k = 0. With `scale: true` an all-zero stencil returns 0 explicitly (`src/recon/recon_faces.hpp:64-67`). PLM's slope is 0 when dl·dr ≤ 0 (`src/recon/recon_faces.hpp:45-52`). The cp3/cp5 polynomials are linear in the data, so they also return 0. The WENO-Z FP32 path falls back to FP64 indicators for tiny β (`src/recon/wenoz.hpp:80-90`); I have not traced its output to an exact 0, so for WENO-Z this is a **hypothesis** until gate 1 runs it. This holds only because ρ', **u** and p' are reconstructed, not totals minus a gauge. The FP32 split path at `src/hydro/sweep.cpp:250-253` reconstructs (p0 − gauge) + p', which is nonzero at rest.
4. **LMARS.** p'* = 0 + ½ρ̄c̄·0 = 0 and u* = 0. All fluxes are products with u* or p'*, so they are 0. ρ̄ and c̄ are positive and finite because ρ_h,f > 0 and p_h,f > 0.
5. **HLLC.** pmid = 0, t_L = t_R = 0, so a_m = 0 and p'* = 0. With a_m ≥ 0 we get s_L = 0/(0 − b_m) = +0, s_R = 0 and s_m = 1. Every flux row is 0·f + 1·0 = 0, and the energy row carries s_m(p_h,f + 0)·a_m = 0. Both FP32 and FP64 branches of `hllc_impl` take this path.
6. **Sources.** −ρ'g = 0. The face-mass work and the corrected-PE term are linear in F = 0, so they are 0.

For the proposed balanced branch and the stencils above, these operations
yield exact zeros when the reference is admissible, the model initializes
and exchanges exact-zero departures, and only gravity acts. C1 establishes
when the branch is consistent with the original momentum equation.
[PLM and zero scaling guard](https://github.com/chengcli/snapy/blob/2a731e3f2474bd7ea44e30cc656ce0b8b257ac0f/src/recon/recon_faces.hpp#L45-L67) · [WENO5](https://github.com/chengcli/snapy/blob/2a731e3f2474bd7ea44e30cc656ce0b8b257ac0f/src/recon/recon_point.h#L84-L161) · [WENO-Z fallback](https://github.com/chengcli/snapy/blob/2a731e3f2474bd7ea44e30cc656ce0b8b257ac0f/src/recon/wenoz.hpp#L75-L92)

**Reference and discretization conditions**

- **C1 (discrete hydrostatic balance at faces):** p_h,f(i+½) − p_h,f(i−½) = −g ρ_h,c(i) Δz_i. Build p_h,f by this recurrence in FP64 from one boundary value. Then the omitted bracket in L1.1 is exactly the stock well-balanced x1 residual, which `src/hydro/hydro_forward.cpp:579-587` assumes zero ("the unclamped scan satisfies grad(p0)=g*rho0"). **Xinyue’s prototype:** recurrence residual max|δp_h/δz + gρ_h| = 8.0e-14 Pa/m in FP64. After casting p_h,f to FP32 it is 3.5e-5 Pa/m, i.e. 1 ulp of 1e5 Pa over 200 m. The perturbation form never differences p_h inside a stage, so this FP32 residual never enters a tendency.
- **C2:** The reference pressures and densities used in the solver
  must be positive and finite (wave speeds and the HLLC clamp at
  $-p_{h,f}$). Construct $\rho_{h,f}$ only if a reader needs it (L1.7).
- **C3 (hypothesis, Straka equivalence):** with C1 and the same face states, the u = 0 total-form WB scheme and this scheme give the same momentum tendency to rounding. Not yet tested against snapy's WB path.

#### L1.7 Shared hydrostatic reference and restart (CANOE-77/82)

Build the bubble-free column once on the global grid and index it
consistently for every block and panel, including ghosts and faces.
Lane 1 supplies the vertical recurrence. Lane 5 adds the radial
recurrence to the same builder entry for the global deck column
on the cubed sphere (L5.1). The initial physical state is
$U_h+U'$, with the disturbance supplied and stored as $U'$.

**Deck profiles (A3/A4).** Document `reference-column` θ as
dry potential temperature, $\theta=T(p_{\rm ref}/p)^{\kappa_d}$,
with the dry exponent $\kappa_d=R_d/c_{p,d}$ and the deck’s
reference pressure $p_{\rm ref}$. A deck with a different
temperature convention supplies $T$ against height or passes its
own column through the same builder entry. Document the species
entries as **mass fractions of total density**,
$q_i=\rho_i/\rho$, as in the SNAPy primitive rows. This is the
meaning of “mixing ratios” in CANOE-77. The cell density includes
dry air and all reference species.
[Cheng’s deck-key ruling](https://app.slack.com/archives/C0C2D3PCW20/p1796760898443969) ·
[Primitive species layout](https://github.com/chengcli/snapy/blob/2a731e3f2474bd7ea44e30cc656ce0b8b257ac0f/src/eos/moist_base.hpp#L23-L30) ·
[Baseline dry-density conversion](https://github.com/chengcli/snapy/blob/2a731e3f2474bd7ea44e30cc656ce0b8b257ac0f/src/eos/moist_base.cpp#L73-L83)

**Face-mean closure (A1).** Starting from the boundary pressure
anchor, solve the FP64 C1 recurrence with the cell pressure
given by the arithmetic mean of the two adjacent face pressures:

$$
\begin{aligned}
p_{h,f,i+1/2}-p_{h,f,i-1/2}
  &= -g\,\rho_{h,c,i}\,\Delta z_i,\\
\bar p_{h,i} &= \tfrac12(p_{h,f,i-1/2}+p_{h,f,i+1/2}).
\end{aligned}
$$

Use $\bar p_{h,i}$ with the deck profile and EOS to fix
$\rho_{h,c,i}$. Stop the iteration on a repeat or a two-value cycle.
Cheng accepts the reported one-ulp pressure difference from the
per-cell iteration and retains the **two-ulp test bound**. The local
72-cell stretched-grid observation is reported. The builder and its
test landed in #435: `tests/test_reference_column.cpp` covers the
uniform and stretched grids, with p_c the mean of its faces by
construction on every exit of the cell iteration, and the #435 body
records the reference column 18/18 with C1 0.41 ulp on both grids
and p_c equal to the face mean exactly. #439 later replaced the
face-mean step with the exact hydrostatic point values (L5.10), so
the two-ulp bound no longer describes the merged builder.
[Cheng’s A1 ruling](https://app.slack.com/archives/C0C2D3PCW20/p1796760898443969) ·
[Baseline face-gradient balance](https://github.com/chengcli/snapy/blob/2a731e3f2474bd7ea44e30cc656ce0b8b257ac0f/src/hydro/hydro_forward.cpp#L577-L587)

Apply this closure before the one-time moist
`equilibrate_reference` call. Keep the builder’s total cell
density and both face pressures bitwise through equilibration.
Store the cell-centre EOS pressure and temperature of the
equilibrated rows. Report the maximum over the column of
$|p_{h,c}^{\rm EOS}-\bar p_h|/|\bar p_h|$. Cheng’s ruling states
that this difference vanishes only for an already equilibrated
profile. This is a thermodynamic diagnostic. C1 continues to
use the retained density and face pressures. Kintera’s mass test
allows round-off, so verify the builder’s bitwise requirement
separately.
[Cheng’s moist A1 ruling](https://app.slack.com/archives/C0C2D3PCW20/p1796760898443969) ·
[Pinned Kintera equilibration entry](https://github.com/cshsgy/kintera-270/blob/78ae1ce4184c202f958dafdec9c6daede63c9d9e/src/thermo/thermo_y.cpp#L387-L401) ·
[Kintera mass check](https://github.com/cshsgy/kintera-270/blob/78ae1ce4184c202f958dafdec9c6daede63c9d9e/tests/test_perturbation_increments.py#L182-L192)

Save the FP64 reference with the #367 anomaly metadata, including
the grid identity and stored departure rows. On restart, restore
that saved column and accepted departure state and refresh the
derived working caches. The pinned #367 path saves physical totals,
exact stored anomalies, the FP64 reference and species reference,
and grid faces. Its metadata rejects reference grid mismatches.
The perturbation mode requires the explicit saved column.

Proposed refusal messages

- Fresh setup: `dynamics.perturbation requires an explicit hydrostatic reference profile or a setup-supplied environment column`.
- Restart: `dynamics.perturbation restart is missing the saved hydrostatic reference column in the #367 anomaly metadata`.

[Cheng’s CANOE-77 ruling](https://app.slack.com/archives/C0C2D3PCW20/p1796748820389579) ·
[Existing anomaly initialization](https://github.com/chengcli/snapy/blob/2a731e3f2474bd7ea44e30cc656ce0b8b257ac0f/src/mesh/meshblock.cpp#L365-L398) ·
[Merged #367](https://github.com/chengcli/snapy/pull/367) ·
[#367 reference write](https://github.com/chengcli/snapy/blob/2a731e3f2474bd7ea44e30cc656ce0b8b257ac0f/src/output/restart.cpp#L58-L79) ·
[Metadata and grid checks](https://github.com/chengcli/snapy/blob/2a731e3f2474bd7ea44e30cc656ce0b8b257ac0f/src/output/restart.cpp#L320-L352) ·
[Existing restore and fallback](https://github.com/chengcli/snapy/blob/2a731e3f2474bd7ea44e30cc656ce0b8b257ac0f/src/mesh/meshblock_restart.cpp#L147-L189)

**Deferred face values (A2).** Omit the x1 face-density array
until a reader needs it. If the stage path needs face density
or the energy-flux fallback needs face enthalpy, form it in
FP64 from this same column and cast it once to the working dtype.
Horizontal faces of the uniform column use the matching cell-row
reference. The x1 interpolation and boundary treatment remain
open. Xinyue’s lane 1 handoff (L1.7, line 125 of the attachment)
lists evaluation of the analytic profile and interpolation as options.
Record the agreed rule
for each x1 quantity here when its reader is identified.
[Cheng’s A2 ruling](https://app.slack.com/archives/C0C2D3PCW20/p1796760898443969)

| Reference quantity | Where | Use | Precision |
|---|---|---|---|
| $\rho_{h,c}$ | Global x1 cell column | Total density and hydrostatic balance | FP64 master, cast once for dynamics |
| $\rho_{i,h,c}$ | Cell dry-air and species rows | EOS, saturation, limiter totals and CANOE-78 donor fallout | FP64 master, saved with the column |
| $p_{h,c}$, $T_{h,c}$ | Cells | Deck closure, EOS and diagnostics | FP64 master, cast once for dynamics |
| $p_{h,f}$ | x1 faces | C1 balance and Riemann reference pressure | FP64 master, cast once for dynamics |
| $\rho_{h,f}$, $h_{h,f}$ | x1 faces when a reader needs them | Face totals or fallback flux | Form from the FP64 column, then cast once |

**Stock energy rows first (A5).** The stock Riemann energy rows
landed in #435. The enthalpy-departure split in L2.4 is not part of
that merge: `src/riemann/riemann_kernels.h` is unchanged between
`20bf2c85` and `b95773bf`, and the reference-enthalpy face-energy
flux (CANOE-136 option (b)) reaches main in #439’s squash
`0a080867` through `a630d9cc` (L5.10). Count that split against the
roughly 2,000-line campaign total through #439’s diff, not lane 1’s.
L1.10 and L1.11 report the standalone prototypes; the merged Gate 2
storage record is in L1/L2 as merged.
[Cheng’s A5 ruling](https://app.slack.com/archives/C0C2D3PCW20/p1796760898443969)

#### L1.8 Gates (lane 1 thresholds, stated before the run)

- **Rest (gate 1, Cartesian):** max over cells, rows and stages of |dU/dt| **== 0.0 exactly**, and max|U| == 0.0 after 100 RK3 steps. The matrix is {FP64, FP32} × {LMARS, HLLC} × {WENO5, PLM} × {CPU, CUDA} × {1 block, x1×x2 = 2×2 blocks}. Any nonzero value fails. Because this gate is exact by construction, a second check rides with it: the C1 residual of the built reference is ≤ 1e-12 Pa/m in FP64 (measured 8e-14 Pa/m on a 200 m grid).
- **Reference closure (CANOE-82 A1).** Keep the 2-ulp pressure
  bound against the per-cell iteration. Exercise repeat and
  two-value-cycle termination. For a moist column, check bitwise
  preservation of cell density and face pressures after equilibration
  and report the maximum relative EOS pressure difference from the
  face mean (L1.7).
- **Key off (Gate 7).** With `perturbation` unset, compare the
  retained path with the kickoff main. Lane 2 records the matched
  two-build state hashes in the PR body and retains the existing
  capture and FP32-labelled CTests (L2.3). Lane 1’s broader proposed
  regression coverage also keeps the full CPU CTest suite. Shared
  LMARS/HLLC changes must preserve the old arithmetic when unshifted.

#### L1.9 Implementation plan and line budget (700 net src lines)

Xinyue’s baseline-read numbers are estimates under the
campaign’s net `src/` convention. Count additions minus removals
against the lane base, excluding blank lines, comment-only lines,
tests and docs. Put the count and command in the PR body.
CANOE-82 A5 assigns lane 1’s 700 lines to the stock energy rows.
The split is unbooked under this lane budget. Lane 5 owns the
radial recurrence at the shared entry.
[Cheng’s line-budget ruling](https://app.slack.com/archives/C0C2D3PCW20/p1796760898443969)

| file | change | est. net lines |
|---|---|---|
| `src/hydro/hydro_options.{hpp,cpp}` | `perturbation` key, YAML/env, verbose line | +20 |
| `src/hydro/hydro.{hpp,cpp}` | admission (ideal-gas/ideal-moist-dry, Cartesian, grav1, lmars/hllc, not with `anomaly`/`perturbation-flux`/EB); register the column in `Fp64Store`; accessors | +45 |
| `src/hydro/perturbation_reference.hpp` (new) | static cell column and face pressures, Cartesian C1 and A1 closure in FP64; cast-once accessors for readers | +80 |
| `src/mesh/meshblock.cpp` | build the global CANOE-77 column from the explicit deck profile or setup environment, initialize the physical state as reference plus departure, and retain the departure rows | +50 |
| `src/eos/ideal_gas.cpp` (+ `equation_of_state.cpp` dispatch) | `U'->W`/`W->U'` for ideal-gas; floors on totals | +45 |
| `src/hydro/hydro_forward.cpp` | new branch: skip `total_u`/scan; −ρ' gravity via `forward_split`; reuse face work; no `background_force1` | +90 |
| `src/hydro/sweep.cpp` | perturbation reconstruction on ρ', u, p'; face totals for c, h; pass p_h,f / p_h,c to the solver | +60 |
| `src/riemann/riemann.{hpp,cpp}` | `forward_perturbations` admits lmars; ideal-gas face thermo for the shifted entry | +40 |
| `src/riemann/riemann_kernels.h`, `riemann_dispatch.{cpp,cu}` | LMARS `reference_pressure` argument (shifted branch only) and dispatch | +40 |
| `src/mesh/meshblock_exchange.cpp`, boundary parity | exchange perturbations directly; wall parity for ρ', p' | +35 |
| `src/output/restart.cpp`, `src/mesh/meshblock_restart.cpp` | persist the column and stored rows with #367 metadata and refuse key-on restart without the saved reference | +35 |
| output/diagnostics totals | `total_u` adds the column (mostly reuse) | +15 |
| **total** | | **≈ 575** (margin ≈ 125) |

Verification outside the line budget includes the rest-gate matrix, a C1 residual check, key-off parity evidence, and an LMARS-vs-HLLC Straka smoke test. Lane 2’s key-off evidence is the two-build comparison in L2.3.

First-phase boundary coverage is reflecting vertical walls and the supported
horizontal periodic or reflecting fills. Lane 1 supplies the shared
reference and dry-air and constituent densities for lane 3. The reference
is restored from #367 metadata on restart. For moist decks, CANOE-79 requires a
one-time FP64 equilibration on fresh setup after the A1 closure.
Keep the FP64 reference master and validate the reference-increment
cache (Kintera §3.4a). [Ghost exchange in totals at the baseline](https://github.com/chengcli/snapy/blob/2a731e3f2474bd7ea44e30cc656ce0b8b257ac0f/src/mesh/meshblock_exchange.cpp#L286-L307)

#### L1.10 Standalone Torch prototype (Xinyue)

Xinyue reports these measurements from `pert_column.py`, a standalone
Torch model of the proposed algebra. It uses an isentropic θ = 300 K
reference, WENO5 on the departures, SSP-RK3, reflecting vertical walls,
horizontal periodicity, and plain face-mass work. The prototype covers the plain face-work model. Corrected-PE and SNAPy execution are separate proposed tests.
The standard mesh was 128 × 32 at 200 m with a 0.143 s step.
The cold bubble had θ′ down to −15 K, radii 4 km × 2 km, and p′ = 0.
Source: Xinyue’s handoff, `lane1-perturbation-core.md`, section 4.

| command | case | result |
|---|---|---|
| `python -I pert_column.py --steps 100` | rest, 32×128, CPU | FP64 & FP32, LMARS & HLLC: max\|dU/dt\| = [0, 0, 0, 0]; max\|U\| after 100 steps = 0.0 |
| `python -I pert_column.py --steps 100 --device cuda` | rest, RTX 4000 | same, all 0.0 |
| `python -I pert_column.py --steps 100 --nz 128 --height 25600 --zb 20000` | rest, deep | all 0.0 |
| `python -I pert_column.py --steps 100` | A vs B, FP64, 14.3 s | LMARS 4.547e-13 Pa, HLLC 6.821e-13 Pa (max\|p'\| = 532.622 Pa); ρ' diff 6.2e-17 / 9.7e-17 |
| `python -I pert_column.py --steps 100` | FP32 vs FP64-B, bubble 3 km | LMARS A 1.130e-3, B 1.112e-3 Pa; HLLC A 1.047e-3, B 1.025e-3 Pa |
| `python -I pert_column.py --steps 100 --device cuda` | same on GPU | LMARS A 1.720e-3, B 1.777e-3 Pa; HLLC A 1.654e-3, B 1.668e-3 Pa |
| `python -I pert_column.py --steps 100 --nz 128 --height 25600 --zb 20000` | FP32 vs FP64-B, bubble 20 km | LMARS A 1.312e-4, B 8.290e-5 Pa; HLLC A 1.219e-4, B 7.893e-5 Pa (max\|p'\| = 33.2 Pa) |
| inline check | C1 residual | FP64 8.0e-14 Pa/m; FP32-cast 3.53e-5 Pa/m |

Xinyue ran each case once. At 3 km, the direction of the smaller pressure
error changes between CPU and CUDA. In the 20 km case, scheme B gave the
smaller error with both solvers. The rest runs had exactly zero tendency
in every measured row and exactly zero stored perturbations after
100 steps. The proposed SNAPy checks cover the rest matrix,
key-off parity, corrected-PE accounting, and the Straka per-stage estimate.

#### L1.11 Xinyue’s follow-up prototype report

Sihe’s pinned §2.6 records Xinyue’s standalone Torch measurements
against FP64 for a 100 m grid, 64×256 at 300 s. The reported
per-stage FP32 comparisons are:

| Quantity | Stock energy rows | Enthalpy-departure split |
| --- | ---: | ---: |
| $p'$, LMARS | 1.82e-3 Pa | 1.31e-3 Pa |
| $p'$, HLLC | 1.05e-3 Pa | 1.07e-3 Pa |
| $\theta'$, reported example | 2.11e-6 K | 1.14e-6 K |

Xinyue reported a 1.6–1.9× $\theta'$ improvement across the two
solvers and exact zero at rest for all tested flux forms. In the
300 s FP32 LMARS run (4200 steps), both forms ended within
0.30 Pa in $p'$ and 1.9e-2 K in $\theta$ of FP64. The cited
commands in L1.10 are for the earlier tests. The exact invocation,
error norm details, and drift beyond 300 s remain unavailable or
unverified. These results describe the standalone prototype.
The merged SNAPy Gate 2 record is in L1/L2 as merged.
[Sihe’s pinned report of Xinyue’s measurements](https://github.com/cshsgy/snapy/blob/11eb56d9537945f2eb29aa405ebcb95bc4fce9a3/docs/derivations/perturbation-form-lane2-section.md#L43-L45)

### Lane 2 — FP32 end to end and the Straka speed gate

*Author: Sihe. Reviewers: Zoey (CUDA), Linfeng, and Tianhao (independent
timing).* This is a source-based design proposal. The only lane 2 timing
reported so far is the preliminary FP64 denominator below. The proposed
change stacks on lane 1 and has a 300-net-`src/`-line budget under
the campaign counting rule.
[Sihe’s pinned lane 2 draft](https://github.com/cshsgy/snapy/blob/11eb56d9537945f2eb29aa405ebcb95bc4fce9a3/docs/derivations/perturbation-form-lane2-section.md)

#### L2.1 Precision policy and reference cache

Under today's `precision: float32`, the policy narrows both fields for
`kFlux` and narrowing is compute-only for `kReference` and, by
default, `kImplicit`. Hydro and scalar state, backups and primitives
stay FP64 by policy. The source read identifies conversion boundaries in
hydro, restart and scalar code. Checkout-time policy use counts and
runtime casts inside a captured step are different measurements. The
existing performance note reports 4.15% more captured GPU time for the
FP32 path in that earlier comparison.
[Policy rows](https://github.com/chengcli/snapy/blob/2a731e3f2474bd7ea44e30cc656ce0b8b257ac0f/src/mesh/precision_policy.hpp#L12-L48) ·
[Earlier captured Straka comparison](https://github.com/chengcli/snapy/blob/2a731e3f2474bd7ea44e30cc656ce0b8b257ac0f/docs/notes/fp32-straka-speed-plan.md#L190-L199)

With `dynamics.perturbation: true` and `precision: float32`,
#435 merged FP32 working storage and compute for the explicit state,
RK backups, primitives and flux register: every state row is FP32,
the grid masters and the reference are cast once into FP32 buffers,
the flux register books in the flux dtype, and an FP32 stage performs
no dtype conversion. #482 (R2-5) adds an exception: with the default
`phase-precision: auto`, when the two species rows are a vapour and its
own condensate, each stage combines those two rows in FP64 from the
stored FP32 rows and casts them back (`MeshBlockImpl::rk_stage_pair_rows`).
(Since #448 and #479 the all-FP32 statement holds for hydro and for
`tracer-precision: float32`. By default the tracer state, flux register
and bookings are FP64, and the FP32 face values are converted when they
enter that register.) The FP64 reference masters stay, read through
one-time cast caches. The lane 1 builder supplies the
cell reference and face pressures. Under A2 it derives x1 face
density or fallback face enthalpy only when a reader requires it.
Form reference differences in FP64 before caching working copies. Reference
replacement and restart must refresh or invalidate the cache. For
CANOE-80 the same lane 2 cache holds spherical metrics precomputed
once in FP64 and cast once to the working dtype. The key-off path
keeps its current metric handling. The merged admission block
(`src/hydro/hydro.cpp` at `b95773bf`) refuses a missing reference
column, `anomaly` and `perturbation-flux`, an EOS other than
`ideal-gas` or `ideal-moist`, a Riemann solver other than `lmars` or
`hllc`, conversion order 4, a non-Cartesian grid, and gravity not
along $-x_1$; it does not refuse the vertical implicit correction,
which the proposal above did. EB is refused separately:
`src/mesh/meshblock_eb.cpp:518` (the same line at `b95773bf` and
`0a080867`) is
`TORCH_CHECK(!phydro->options->perturbation_flux() && !phydro->anomaly(), "embedded boundaries require total-state dynamics")`,
and `Hydro::anomaly()` is `options->anomaly() || options->perturbation()`
(`src/hydro/hydro.hpp:238` at `b95773bf`, `:252` at `0a080867`), so any
embedded boundary refuses the key through that accessor rather than
through the `hydro.cpp` admission block. At `0a080867`
`src/hydro/hydro.cpp:507-510` restricts the FP32 vertical solve to
Cartesian ideal-moist, which limits the solve and does not refuse the
key with `icorr`. At `0a080867` the same block also admits
`gnomonic-equiangle` with the `cubed-sphere` layout
(`src/hydro/hydro.cpp:141-155`), so "a non-Cartesian grid" describes
`b95773bf` and not main. CANOE-79 places the once-per-step FP64
option A phase call after the last RK stage, outside the no-cast
probe’s stage window. Gate 3 uses stock ideal-gas Straka with a
passive tracer and no moist species, so it never reaches the phase call.
[Sihe’s scope clarification](https://github.com/chengcli/snapy/pull/419#pullrequestreview-6247543573)

#### L2.2 Runge–Kutta and graph capture

The selected pyharp schemes combine state weights that sum to one in
exact arithmetic, so a stationary reference factors out. The
`IntegratorImpl::forward` out path requires matching input and output
dtype and device. SNAPy passes the stage state as the output. The
fused CUDA stage is instantiated per scalar type in #435, and the FP32
combine is the delta form `u0 + w1 (u1 − u0) + w2 du` whenever
`w0 + w1 = 1` (CANOE-136), taken under the key only, with the same
branch on the eager CPU path as `MeshBlockImpl::rk_stage_delta`
(`src/mesh/meshblock_advance.cpp:400-404` at `0a080867`); FP64 keeps
the weighted form, bitwise with pyharp, and an FP32 state without the
key keeps the integrator’s path.
[pyharp RK weights and out path](https://github.com/chengcli/pyharp/blob/fb4376e0a17d3982b78367360e444eaf2c54e93a/src/integrator/integrator.cpp#L35-L85) ·
[SNAPy RK dispatch](https://github.com/chengcli/snapy/blob/2a731e3f2474bd7ea44e30cc656ce0b8b257ac0f/src/mesh/meshblock_advance.cpp#L357-L378)

Use the existing capture allow-list, with the mode's additional
exclusions and existing limiter/geometry checks. The strict Straka arm
expects stable addresses and no added host stage. Unchanged captures
through ordinary replays are a proposal. When a cache refresh replaces
storage, verify the existing generation invalidation sees the new
addresses or add explicit invalidation. On the single-block Cartesian
timing case, check graph and replay counts, zero eager steps and zero
recaptures over the measurement window. The existing strict RK3S4 test
provides a precedent. Panel exchange and its graph cuts remain a lane 5
concern.
[Capture policy](https://github.com/chengcli/snapy/blob/2a731e3f2474bd7ea44e30cc656ce0b8b257ac0f/src/mesh/stage_executor.cpp#L652-L736) ·
[Graph key](https://github.com/chengcli/snapy/blob/2a731e3f2474bd7ea44e30cc656ce0b8b257ac0f/src/mesh/stage_executor.hpp#L54-L76) ·
[Key construction](https://github.com/chengcli/snapy/blob/2a731e3f2474bd7ea44e30cc656ce0b8b257ac0f/src/mesh/stage_executor.cpp#L775-L804) ·
[Strict graph test](https://github.com/chengcli/snapy/blob/2a731e3f2474bd7ea44e30cc656ce0b8b257ac0f/tests/test_graph_rk3s4_strict.py#L113-L145)

#### L2.3 No-cast probe, fused-stage parity and key-off evidence

Sihe’s latest §§2.4 and 2.9 retain these two lane 2 tests:

- The no-cast probe `tests/test_perturbation_no_cast.py` runs a
  Straka step under `TorchDispatchMode`. It reads the actual tensor dtypes of
  dispatched ATen operations and checks for mixed floating-point
  dtypes among tensor inputs and outputs with more than one element.
  The single-element host timestep is outside that check. Verify
  `hydro_u`, `hydro_w`, `scalar_s` and `scalar_r` are FP32 after
  the step.
  Its strict CUDA-graph check compares three replayed steps bitwise
  with eager, with one capture per stage and zero eager steps in the
  graph arm. The probe’s `--key-off` case checks FP64 state dtype.
- `tests/test_rk_stage_dtypes.cpp` checks the fused CUDA stage
  combine against pyharp’s `Integrator::forward`, bitwise in both
  FP32 and FP64 across all three RK3 stages.

The reported local lane-2 head
`bb1bb4f51307ada76d32e95afc41a6c8a879a885` on kickoff main is
superseded: the published head is
`b73967cb8d39b9d497aaba13946c35a691e89066`, merged as `b95773bf`,
and the probe is green. The #435 body records at that head no
cross-dtype op in an FP32 perturbation step, 3 captures / 0 cuts /
9 replays bitwise against eager with the key on, FP64 unchanged with
the key off, `test_rk_stage_dtypes` 2/2 and `ctest -L
"fp32|perturbation|capture"` 50/50. CI run
[49658761649](https://github.com/chengcli/snapy/actions/runs/49658761649)
on `b73967cb` is green (ubuntu-latest, macOS-latest, pre-commit).
[No-cast probe in Sihe’s §2.4](https://github.com/cshsgy/snapy/blob/11eb56d9537945f2eb29aa405ebcb95bc4fce9a3/docs/derivations/perturbation-form-lane2-section.md#L23-L27) ·
[Retained tests in §2.9](https://github.com/cshsgy/snapy/blob/11eb56d9537945f2eb29aa405ebcb95bc4fce9a3/docs/derivations/perturbation-form-lane2-section.md#L75-L94) ·
[Sihe’s reported SHA and invocation](https://github.com/chengcli/snapy/pull/419#pullrequestreview-6247543573)

**Key-off bitwise parity** is a two-build measurement. With the key
unset, compare state hashes after the same $N$ steps of the stock
FP64 deck and the existing anomaly `precision: float32` deck,
using main and branch packages on matched CPU and CUDA runs. Record
the hashes, commands, $N$ and build pins in the PR body. Keep the
existing `test_stage_executor_capture` and
`test_graph_rk3s4_strict` tests and the `fp32-foundations`,
`fp32-compute`, `fp32-dynamics` and `fp32-pressure-scan`
ctests green. The PR body can also include a one-stage profiler
table with launch and FP64 kernel counts. The proposed FP32 arm
expects zero FP64 kernels. The paired benchmark and Gate 2
accuracy measurements also go in the PR body.
[Two-build and CTest plan](https://github.com/cshsgy/snapy/blob/11eb56d9537945f2eb29aa405ebcb95bc4fce9a3/docs/derivations/perturbation-form-lane2-section.md#L71-L88) ·
[Baseline split/pressure labels](https://github.com/chengcli/snapy/blob/2a731e3f2474bd7ea44e30cc656ce0b8b257ac0f/tests/CMakeLists.txt#L21-L28) ·
[Baseline capture registration](https://github.com/chengcli/snapy/blob/2a731e3f2474bd7ea44e30cc656ce0b8b257ac0f/tests/CMakeLists.txt#L543-L549) ·
[Baseline strict graph registration](https://github.com/chengcli/snapy/blob/2a731e3f2474bd7ea44e30cc656ce0b8b257ac0f/tests/CMakeLists.txt#L580-L583) ·
[Baseline FP32 registrations](https://github.com/chengcli/snapy/blob/2a731e3f2474bd7ea44e30cc656ce0b8b257ac0f/tests/CMakeLists.txt#L624-L633)

Radiation remains a call-site audit. If placed outside the hydro
stage, it can form totals in its required dtype and return a heating
increment. The placement and input contract still need verification.

#### L2.4 Point (b): enthalpy departure and face-energy flux

Lane 1 starts with the stock energy rows. Sihe’s corrected §2.6,
based on Xinyue’s conservation check, gives the fallback if SNAPy
Straka Gate 2 identifies an energy-flux error. At a physical state
the specific enthalpy splits exactly as

$$
h=\frac{E+p}{\rho}=h_h+h',
\qquad
h_h=\frac{E_h+p_h}{\rho_h},
\qquad
h'=\frac{E'+p'-h_h\rho'}{\rho}.
$$

For $F_\rho=\rho_f u_{n,f}$, use the **same total face mass flux** in
both terms,

$$
F_E=h_{h,f}F_\rho+h'_f F_\rho=(E_f+p_f)u_{n,f}.
$$

The $-h_h\rho'$ term accounts for the reference enthalpy already
carried by the density departure in the total mass flux. Lane 1 owns
the numerical face construction. The advective identity fixes the
split at a physical face state. The LMARS/HLLC implementation must
preserve the solver’s energy transport and pressure work through
the accepted mass transfer, HLLC star states and limiter blends.

For outward, area-integrated mass transfer rate $M_{if}$, the
reference-enthalpy contribution to the flux divergence is

$$
\frac{1}{V_i}\sum_f h_{h,f}M_{if}
 =
 h_{h,i}\frac{\sum_f M_{if}}{V_i}
 +
 \frac{1}{V_i}\sum_f(h_{h,f}-h_{h,i})M_{if}.
$$

The first term reuses the accepted mass divergence. The second uses
the face-to-cell enthalpy differences formed from the FP64 reference
before casting. Add $V_i^{-1}\sum_f h'_f M_{if}$ for the departure
contribution. All three terms vanish when the mass fluxes vanish.

**Xinyue’s reported prototype check.** At rest all tested
energy-flux forms gave exactly zero in FP32 and FP64. In the
FP64 nonzero-flow comparison, the earlier flux expression
produced stage pressures that differed from the full-flux result
by up to 50 Pa. The corrected enthalpy-departure form agreed to
$10^{-12}$ Pa on that prototype. These are results from the reported
standalone lane 1 prototype. Xinyue’s follow-up reports a per-stage
FP32 $\theta'$ benefit and $p'$ round-off around $10^{-3}$ Pa, with
comparable LMARS errors at 300 s. See L1.11 for the scope and missing
command provenance.
[Prototype result in Slack](https://app.slack.com/archives/C0C2D3PCW20/p1796748422953719) ·
[Sihe’s correction in Slack](https://app.slack.com/archives/C0C2D3PCW20/p1796748777059529) ·
[Corrected §2.6](https://github.com/cshsgy/snapy/blob/11eb56d9537945f2eb29aa405ebcb95bc4fce9a3/docs/derivations/perturbation-form-lane2-section.md#L33-L45)

Sihe’s earlier $4\times10^{-5}$ Pa estimate applies to the
enthalpy contribution at the assumed mass-update scale. Xinyue’s
prototype reports whole-stage $p'$ round-off on the order of
$10^{-3}$ Pa with either form, while the $\theta'$ error improves
with the split. Xinyue’s explanation is an **untested hypothesis**:
rounding total-scale mass and momentum fluxes in FP32 could
account for the remaining pressure error. The prototype has yet
to isolate those terms. Gate 2 measures the full SNAPy path and
longer drift. Under CANOE-82 A5 lane 1’s 700 lines cover the stock
energy rows. If Straka Gate 2 identifies an energy-flux error,
bring Cheng the measurements and the corrected $h'$ split’s line
cost. Count any approved split against the roughly 2,000-line
campaign total, and check it through the accepted Riemann and
limited fluxes. The reported scales are prototype results and
per-contribution estimates. Acceptance thresholds remain open.
[Updated §2.6 and Gate 2 condition](https://github.com/cshsgy/snapy/blob/11eb56d9537945f2eb29aa405ebcb95bc4fce9a3/docs/derivations/perturbation-form-lane2-section.md#L33-L45) ·
[Stock LMARS energy flux](https://github.com/chengcli/snapy/blob/2a731e3f2474bd7ea44e30cc656ce0b8b257ac0f/src/riemann/riemann_kernels.h#L197-L254) ·
[Face-mass work precedent](https://github.com/chengcli/snapy/blob/2a731e3f2474bd7ea44e30cc656ce0b8b257ac0f/src/hydro/gravity_work.hpp#L12-L29)

#### L2.5 Gate 3 wording and measurement plan

Sihe’s immutable draft quotes Cheng’s Gate 3 wording as follows. The
original kickoff reply remains unavailable in the supplied material.

> Speed: the stock Straka physics (ideal-gas, LMARS, WENO5, RK3, the tracer on), both sides under cuda-graph on the same GPU, three alternating pairs, median cell updates per second. Sweep from 64×256 up; the gate is 1.5x at 1024×4096 or larger. Report the small grids too. Tianhao repeats the timing on dungeon3.

[Gate 3 quotation and proposed protocol](https://github.com/cshsgy/snapy/blob/11eb56d9537945f2eb29aa405ebcb95bc4fce9a3/docs/derivations/perturbation-form-lane2-section.md#L47-L56)

Sihe’s measurement plan uses the stock Straka deck scaled in cell count,
`nb2: 1`, outputs and cycle output disabled, strict CUDA graphs, and
$\Delta t=0.1\,{\rm s}\times64/n_{x1}$ with the timestep limit checked.
Warm up 20 steps, then time 100 steps between CUDA events. Record wall
time, finite states, zero redo, zero eager stages, and
$100\times\text{stages}\times\text{blocks}$ replays. Use three alternating
pairs per grid, with the same device for both arms. Report median
throughput and ratios for every tested grid. Tianhao repeats the pair on
dungeon3 with the same script and pins.

**Gate 2 accuracy.** Sihe’s plan records $\theta'$ fields, front position,
minimum $\theta'$ and mass/energy drift at 300, 600 and 900 s. Cheng’s
CANOE-125 ruling (`nhz-20261213-1305-1`, Slack `1797185228.283159`)
records that the formulation half (CANOE-116) passed at `cc82723e`.
CANOE-125 is Done. Under item 5 of Cheng’s ruling `nhz-20261213-1609-1`,
Gate 2 storage for lane 2 was pending until the perturbation-form energy flux (CANOE-136, option (b) of CANOE-135) met its criterion.
That is superseded. The CANOE-138 yardstick was ruled on 2026-12-14,
and the #435 body records the storage half as passed under it at
`ef39d406`: one-step E′/p′ 0.0005 × (ε₃₂·max|total|) on CPU and
0.0003 on CUDA, worst item-4 ratio against the storage-only arm 2.59
(< 3), and check (c) at 300 s max|dθ′| 8.58e-4 K and max|dp′|
3.82e-3 Pa.
[Formulation commit](https://github.com/cshsgy/snapy/commit/cc82723e722835041e43110b6cf845f4d09c512b) ·
[Storage commit](https://github.com/cshsgy/snapy/commit/99a7317ec3b12755256a43ad3ce2bece0d0c213d)

**Item 4 (CANOE-138).** Cheng’s ruling `nhz-20261214-1152-1`
(2026-12-14, 11:52 EST) supersedes the item-4 criterion Xi restated under
`nhz-20261213-1609-1`.

> Item 4's yardstick is replaced. All four rows (rho', theta', E', p') of
> fp32pert minus pert64 stay within 3x of the storage-only arm at 1 step, 1,
> 10 and 100 s on 64x256, dt 0.1 s, eager, hllc, on CPU and CUDA. The 300 s
> row is recorded, not gating. The item-3 one-step bound and the physical
> check (c) at 300 s gate as before. Reason: the storage-only arm is the floor
> of any scheme that stores FP32, and Sihe's tables put it at 63x and about
> 170x of the t = 0 control at 10 and 100 s, so the criterion as written
> could not be met by the design itself.

| Storage gate | Acceptance |
| --- | --- |
| (a) | Apply bound (a) exactly as ruled in `nhz-20261212-1953-2`. |
| (b) After one step, $\rho'$ and $\theta'$ | Maximum absolute error per row $\le 8\,\epsilon_{32}\max\lvert\mathrm{departure}\rvert$. Both rows already pass under CANOE-117. |
| (b) After one step, $E'$ and $p'$ | Maximum absolute error per row $\le 8\,\epsilon_{32}\max\lvert\mathrm{departure}\rvert$. At `99a7317e`, the reported ratios of 26–38 exceeded the limit of 8. At the fix head `a947045b`, Xi reports that Sihe measured 1.40/1.41 (CPU/CUDA) for each of $E'$ and $p'$. Both rows pass. |
| (c) Physical check | Apply bound (c) exactly as ruled in `nhz-20261212-1953-2`. The ruling records a pass at $1.82\times10^{-2}$ K and $0.187$ Pa. |

| 128×512 FP64 key-on noise control (recorded only) | FP32 / control, $\theta'$ | FP32 / control, $p'$ |
| --- | ---: | ---: |
| 300 s | 29× | 47× |
| 600 s | 4.7× | 18× |
| 900 s | 3.9× | 4.9× |

The 128×512 grid and the 600 and 900 s rows are outside the gate under
`nhz-20261212-1953-2`. FP32 exceeds the control at all three times.
In Sihe’s per-stage data, $\max\lvert\Delta E'\rvert$ was about
$0.013\,\epsilon_{32} E_{\mathrm{total}}$ after stage 1 and did not grow.
The far-field ratio was 0.6–1.2, and CPU and CUDA agreed. Scaling by the
maximum departure overstates the error when the departure is small compared
with the total.

The pending 64×256 rows at `99a7317e` are superseded by the CANOE-138
record above, and lane 2 is merged. For p′ the merged code answers the
totals-scale question: `src/eos/ideal_moist.cpp:171-186` at `0a080867`
calls kintera’s per-species overload under the key, and its comment
records that the difference `thermal0 * dgas - p0 * dcv` of two
totals-scale products leaves ~5e-4 Pa of per-cell noise in p′ wherever
drho ≠ 0 in the stored FP32 (CANOE-68). No merged record closes the
CANOE-68 follow-up Task itself.

**Ideal-gas dependency, resolved.** Gate 3 requires the stock
`ideal-gas` Straka deck. #435 admits `dynamics.perturbation` for
`ideal-gas` as well as `ideal-moist` (`src/hydro/hydro.cpp` at
`b95773bf`), and its key-off parity arm hashes the stock FP64 Straka
deck on cpu and cuda against main `20bf2c85`. CANOE-77 defines the
reference input semantics.
[Sihe’s dependency note](https://app.slack.com/archives/C0C2D3PCW20/p1796751860936769)

[Stock Straka physics](https://github.com/chengcli/snapy/blob/2a731e3f2474bd7ea44e30cc656ce0b8b257ac0f/examples/straka.yaml#L12-L49) ·
[Sihe’s accuracy plan](https://github.com/cshsgy/snapy/blob/11eb56d9537945f2eb29aa405ebcb95bc4fce9a3/docs/derivations/perturbation-form-lane2-section.md#L75-L94)

#### L2.6 Preliminary FP64 denominator reported by Sihe

Sihe timed stock Straka in FP64 on an NVIDIA L40S, with a
CUDA=ON sm_89 Release package from
`afdbe54fe4017acc20822a5df2298ee17753b70b` (#410 head).
GitHub shows the same Git tree on merged main
`ea56105f6930df3d9e5b3517295a1dbb56a229cc`. The reported
environment was CUDA 12.8, driver 595.91.07, Torch 2.10.0+cu128,
Kintera 2.6.14 and pyharp 2.7.17 (main).

The reported command was
`python straka_bench.py --out straka_bench_fp64.json`.
Defaults were grids from 64×256 through 1024×4096, 20 warm-up
steps, 100 timed steps between CUDA events, three repeats per
grid, `nb2: 1`, $\Delta t=0.1\,\mathrm{s}\times64/n_{x1}$
and strict CUDA graphs. Every run reported 300 replays per
window, zero eager steps and zero `check_redo`. The reported
repeat spread was below 0.1% at every grid. The external gate
record retains the script. Sihe reports SHA-256 prefix
`f0a1451a9acc48cb` for its current revision with
`--arms fp64,fp32pert` and the same FP64 code path.
The full hash and original script have not been verified here.
[Sihe’s provenance and command](https://github.com/chengcli/snapy/pull/419#pullrequestreview-6247543573) ·
[Timing report](https://app.slack.com/archives/C0C2D3PCW20/p1796748118854109) ·
[#410 head](https://github.com/chengcli/snapy/commit/afdbe54fe4017acc20822a5df2298ee17753b70b) ·
[Merged main](https://github.com/chengcli/snapy/commit/ea56105f6930df3d9e5b3517295a1dbb56a229cc)

| Grid | Median ms/RK3 step | Cell updates/s | Peak allocation |
| --- | ---: | ---: | ---: |
| 64×256 | 2.677 | 6.12e6 | 18 MiB |
| 128×512 | 3.559 | 1.84e7 | 70 MiB |
| 256×1024 | 7.889 | 3.32e7 | 268 MiB |
| 512×2048 | 28.36 | 3.70e7 | 1057 MiB |
| 1024×4096 | 146.37 | 2.87e7 | 4207 MiB |

Using the reported L40S median gives a provisional target of
$146.37/1.5\approx97.6$ ms per step at 1024×4096 on that device.
Tianhao’s repeat uses its own matched FP64 denominator.
Throughput drops between the largest two grids. Sihe hypothesizes a bandwidth constraint.
The paired FP32 arm’s measured result and Tianhao’s independent
repeat are not in the merged record: neither #435’s body nor the
repository carries the gate-3 ratio, and the repeat’s status is
recorded only in the round-1 close-out.

**Xi’s placement ruling from message `1796748130.990059`.** Put the
timing table for both arms at every grid, exact command, pinned SHAs,
package provenance, GPU, driver and Torch versions, and capture evidence
in the eventual PR body. Keep the benchmark script with the gate record
outside the repository, or use an existing benchmark or tools location
if it ships. The Gate 2 accuracy runner is also measurement evidence.
Keep both scripts out of the test suite. The two retained lane 2
checks and the key-off PR-body measurement are listed in L2.3.
[Sihe’s revision for Xi’s placement guidance](https://github.com/cshsgy/snapy/blob/11eb56d9537945f2eb29aa405ebcb95bc4fce9a3/docs/derivations/perturbation-form-lane2-section.md#L51-L59) ·
[Retained tests and the accuracy runner](https://github.com/cshsgy/snapy/blob/11eb56d9537945f2eb29aa405ebcb95bc4fce9a3/docs/derivations/perturbation-form-lane2-section.md#L85-L92)

#### L2.7 Estimated code budget and dependencies

Sihe estimates 175 net `src/` lines of the 300-line budget; the
measured count for the merged lanes is in L1/L2 as merged.
Count additions minus removals against the lane base, excluding
blank lines, comment-only lines, tests and docs. The PR body
includes the count and command. The estimate
covers policy rows (25), graph admission (15), fused float RK (15),
reference cache (35), dtype plumbing (40), restart (30) and debug
assertions (15). Sihe’s §2.9 lists the two retained tests and the
separate key-off state-hash measurement in L2.3. Lane 2 needs lane 1’s
stored rows, explicit reference and ideal-gas admission for Gate 3.
The corrected face-energy split is not in #435:
`src/riemann/riemann_kernels.h` is unchanged between `20bf2c85` and
`b95773bf`, and the reference-enthalpy energy flux (CANOE-136 option
(b)) reaches main in #439’s squash `0a080867` through `a630d9cc`
(L5.10). Lane 3 is
needed for the later moist FP32 path. Lane 4 proposes
[tracer checks for the comparison](#l43-proposed-acceptance-tests).
[Sihe’s §2.9 budget and verification plan](https://github.com/cshsgy/snapy/blob/11eb56d9537945f2eb29aa405ebcb95bc4fce9a3/docs/derivations/perturbation-form-lane2-section.md#L75-L88)

#### L1/L2 as merged (#435)

Lanes 1 and 2 landed together in
[#435](https://github.com/chengcli/snapy/pull/435), merged into main on
2026-12-15 as `b95773bf14e763a5434d229ed037aaa2f56ec981` (tag `v3.2.0`), a
squash of PR head `b73967cb8d39b9d497aaba13946c35a691e89066` on base
`20bf2c8536f6c43254495ed4b3fcf0d5e6763bcc`. L1.1–L2.7 above stay as written;
this subsection records where the merged code differs from them.

**What landed.** Under the key: the CANOE-77 static reference column, built
once at setup from the deck, equilibrated through kintera’s
`equilibrate_reference`, stored in FP64 and read through one-time cast caches;
the #367 restart contract with the saved column; FP32 storage of every state
row, with the flux register in the flux dtype and no dtype conversion inside an
FP32 stage (since #482, except the FP64 combine of a vapour and its condensate,
L2.1); the fused CUDA RK stage instantiated per scalar type with the delta
combine `u0 + w1 (u1 − u0) + w2 du` whenever `w0 + w1 = 1`, under the key only,
and the same branch on the eager CPU path (`MeshBlockImpl::rk_stage_delta`);
initial departures formed from the FP64 primitives, within one ulp32 at t = 0;
and `forward_perturbations` admitting `lmars` as well as `hllc`
(`src/riemann/riemann.cpp`, +18 −4 in this merge). The key admits `ideal-gas`
and `ideal-moist`, `lmars` or `hllc`, conversion order 2, Cartesian grids and
gravity along $-x_1$ only, and refuses a missing reference column, `anomaly`
and `perturbation-flux` (`src/hydro/hydro.cpp` at `b95773bf`). An embedded
boundary refuses the key separately, at `src/mesh/meshblock_eb.cpp:518`
through `Hydro::anomaly()` (L2.1). Setup refuses an
unequilibrated reference and x1 walls without parity, and p′ is mirrored at a
reflecting x1 wall without its hydrostatic part (later replaced by the
wall-ghost fill of L5.10).

**Key-off parity.** `tests/test_perturbation_no_cast.py --key-off` is the
parity arm. The #435 body records the two-build comparison against main
`20bf2c85` after 20 steps (sha256 of the state, cpu and cuda, for the stock
FP64 Straka deck, the anomaly-32 deck and both perturbation-flux arms, all
identical), and a CPU FP64 deck byte gate over 13 single-process example decks
at 5 steps: 15 output files compared, 13 identical, the 2 differing files being
json sidecars whose only differing field is the wall-clock `seconds`.

**Gates.** The #435 body records, at the merged head, `test_rk_stage_dtypes`
2/2, the no-cast probe with no cross-dtype op and 3 captures / 0 cuts /
9 replays bitwise against eager with the key on and FP64 unchanged with the key
off, `ctest -L "fp32|perturbation|capture"` 50/50, the reference-column gtests
18/18 and the eb subset 18/18. CI run
[49658761649](https://github.com/chengcli/snapy/actions/runs/49658761649) on
`b73967cb` is green (ubuntu-latest, macOS-latest, pre-commit). CANOE-138 items
3/4 at `ef39d406`: one-step E′/p′ 0.0005 × (ε₃₂·max|total|) on CPU and 0.0003 on
CUDA, worst item-4 ratio against the storage-only arm 2.59 (< 3), and check (c)
at 300 s max|dθ′| 8.58e-4 K and max|dp′| 3.82e-3 Pa.

**Not in #435.** The enthalpy-departure face-energy flux of L2.4 (CANOE-136
option (b)) is not part of this merge: `src/riemann/riemann_kernels.h` is
unchanged between `20bf2c85` and `b95773bf`. It reaches main in #439’s squash
`0a080867` through `a630d9cc` (L5.10). The gate-3 speed ratio at 1024×4096 is
not in the merged record, and neither is the status of the dungeon3 repeat.

**Net src lines.** Under the campaign rule, `git diff -U0 20bf2c85..b95773bf
-- src` with blank and comment-only lines dropped gives 683 added and 170
removed, **513 net**; `git diff --numstat 20bf2c85..b95773bf -- src` gives 891
and 188, 703 net. That total carries Tianhao’s CANOE-126 `src/eb` fold, which
the #435 body records at −13 src lines and which measures 67 added and 79
removed, −12 net, under the same filter (`src/eb/*` and
`src/mesh/meshblock_eb.cpp`). The repository does not split the remaining lines
between lane 1 and lane 2.

### Lane 3 — moist increments and SNAPy ideal-moist (Sihe and Zoey)

Sihe authors the Kintera increment proposal. Zoey Hu authors the SNAPy
proposal. Jiachen and Xinyue review the SNAPy piece, and Sihe covers CUDA
and the interface. Xinyue, Zoey and Jiheng are named Kintera reviewers.
CANOE-79 settles the round-one adjustment and exact-rest READY
gate. CANOE-73 preserves the existing helper signatures and adds
separate increment entries. CANOE-74 assigns Kintera the increment
unit test and SNAPy the Bryan integration test.

Zoey’s source pointers use S for the SNAPy kickoff revision and K for
the Kintera source pin. Zoey’s KS comparison refers to Sihe’s original
handoff. Sihe’s revised section below reflects the latest verified fork
head. Source citations describe existing behavior. Lane 3 thresholds,
estimates and proposed interfaces await validation and ruling; the
SNAPy half’s merged record is in L3 as merged (#437).
[SNAPy 2a731e3f2474bd7ea44e30cc656ce0b8b257ac0f](https://github.com/chengcli/snapy/commit/2a731e3f2474bd7ea44e30cc656ce0b8b257ac0f) ·
[Kintera e34f5753240764f131619a274ce82ebf84090825](https://github.com/chengcli/kintera/commit/e34f5753240764f131619a274ce82ebf84090825) ·
[Original Kintera handoff](https://github.com/cshsgy/snapy/commit/b42c956239976421ea030cc6e0914f13b4033352) ·
[Kintera revision 2 commit](https://github.com/cshsgy/snapy/commit/ccf7ad79e530c54123a6f86fedf2e05bc02101d1)

#### Sihe — Kintera moist increments

*Author: Sihe. The pinned CANOE-79 handoff includes the revised
setup refusal proposal and the corrected CPU FP64 measurements.*
[Sihe’s pinned Markdown](https://github.com/cshsgy/snapy/blob/01b42553ff29d910ed3186813907cb2d95ad1ad4/docs/derivations/perturbation-form-kintera-section.md)

##### Kintera 3.1 Rows and the energy that is stored

Stored rows: ρ_i' = ρ_i − ρ_i,h(z) for every species (dry air included), momentum ρu, and E' with

    E' = e' + ρ|u|²/2,     e' = e − e_h,     e = Σ_i ρ_i (c_v,i T + u0_i),     e_h = Σ_i ρ_i,h (c_v,i T_h + u0_i).

u0_i is kintera's internal-energy offset at T = 0 (`ThermoY::u0`, J/kg). At finite temperature the vapor–cloud energy difference also includes the heat-capacity term. ρ' = Σ_i ρ_i'. Sihe uses the lane 1 proposal to store E′ with face-mass gravity work. The thermodynamics uses e′. The departure EOS takes the stored rows directly. The option A phase adjustment forms FP64 totals locally and leaves E′ unchanged (Kintera 3.4).

Today's `dynamics.anomaly` differs in two ways the new mode removes: only IDN and IPR are anomalies while species rows are totals (`IdealMoist::perturbations` builds `drho` as `u[species] − species0`), and the perturbation helper prepares its inputs in FP64 (`stored.to(kFloat64)`). [Existing anomaly EOS](https://github.com/chengcli/snapy/blob/2a731e3f2474bd7ea44e30cc656ce0b8b257ac0f/src/eos/ideal_moist.cpp#L79-L101)

##### Kintera 3.2 Pressure increment: the existing helper is already the right form

For a constant-c_v ideal mixture p = Θ·G/C with

    Θ = Σ_i ρ_i c_v,i T = e − Σ_i ρ_i u0_i   (thermal energy without offsets),
    G = Σ_{i ∈ gas} ρ_i R_i,    C = Σ_i ρ_i c_v,i.

Split each as reference plus increment, Θ = Θ_h + ΔΘ, G = G_h + ΔG, C = C_h + ΔC, with

    ΔΘ = e' − Σ_i ρ_i' u0_i = E' − KE − Σ_i ρ_i' u0_i,
    ΔG = Σ_{gas} ρ_i' R_i,    ΔC = Σ_i ρ_i' c_v,i.

`kintera::eval_const_cv_pressure_delta(Θ_h, G_h, C_h, ΔΘ, ΔG, ΔC)` returns exactly

    p' = [ΔΘ (G_h + ΔG) + Θ_h ΔG − p_h ΔC] / (C_h + ΔC),     p_h = Θ_h G_h / C_h,

which is p − p_h without ever forming p from totals. Every term is a product of one reference quantity and one increment (or two increments), so in FP32 the rounding is relative to the perturbation scale: δp' ≈ 3 ε₃₂ · max(|ΔΘ| G_h, Θ_h |ΔG|, p_h |ΔC|)/C_h. The reference arrays Θ_h, G_h, C_h, p_h are FP64 values cast once (3.6); the only reference-only product inside the helper, p_h = Θ_h G_h/C_h, is multiplied by ΔC/(C_h+ΔC) ≪ 1, so its FP32 rounding (≈ 0.01 Pa for p_h = 10⁵ Pa) enters scaled by that ratio. [Pinned pressure helper](https://github.com/chengcli/kintera/blob/e34f5753240764f131619a274ce82ebf84090825/src/thermo/eval_uhs.hpp#L37-L52)

CANOE-73 retains that helper’s signature. Under
`dynamics.perturbation` the merged code does not call it:
`src/eos/ideal_moist.cpp:181-186` at `0a080867` calls kintera’s
per-species overload `eval_const_cv_pressure_delta(thermal0, cv0,
dthermal, drho, rho0, gas, cv)` (kintera #174, CANOE-137, floor 2.7.4).
That overload forms the composition share as
`thermal0 / cv0 * sum_s drho_s sum_t rho0_t (g_s c_t − g_t c_s)`, whose
coefficient matrix is antisymmetric with a zero diagonal, instead of
the difference `thermal0 * dgas − p0 * dcv` of two totals-scale
products, which the merged comment records as leaving ~5e-4 Pa of
per-cell noise in p′ wherever drho ≠ 0 in the stored FP32 (CANOE-68).
The 6-argument call above is the key-off path. Kintera #164 adds the
separate temperature helper (§3.3) and increment-returning adjustment
(§3.4). [CANOE-73 and its implementation](https://github.com/chengcli/snapy/pull/419#pullrequestreview-6247543573)

##### Kintera 3.3 Matching temperature increment

T = Θ/C, so

    T' = T − T_h = (ΔΘ − T_h ΔC) / (C_h + ΔC),

again products of a reference and an increment only. Proposed helper, same style as the pressure one (8 lines):

    inline torch::Tensor eval_const_cv_temperature_delta(thermal0, cv0, dthermal, dcv)
        { return (dthermal - thermal0 / cv0 * dcv) / (cv0 + dcv); }

(T_h = thermal0/cv0 is a reference-only quotient; pass T_h precomputed if the caller has it, to avoid one FP32 division of reference quantities.) The helper itself is kintera's and is outside #437's diff, but **[dropped in #437]** its SNAPy consumer is gone: `a20bc6aa` removed the `eval_const_cv_temperature_delta` call and the `temperature_delta` field, so at `51e747b3` `IdealMoist::perturbations()` forms no T′ and `IdealMoistPerturbations` carries no `temperature_delta` for the saturation, sedimentation or limiter code to read. The totals T = T_h + T' are formed only where kintera's tables need an absolute temperature (log svp, 3.4), in FP64 under option A.

##### Kintera 3.4 Phase change at fixed E': return species increments

`ThermoY::forward(rho, intEng, yfrac)` solves the UV problem (`equilibrate_uv`): at fixed internal energy and volume, find T and the composition on the saturation manifold. Because u0 carries the latent heat, a reaction extent ξ_j moving mass between a vapor and its cloud changes T but not e. In the perturbation mode e' is therefore unchanged by the adjustment, and the only outputs needed are the species increments

    Δρ_i = μ_i Σ_j ν_ij ξ_j,     ρ_i' ← ρ_i' + Δρ_i,     E' unchanged,     p' recomputed from 3.2  (T' dropped in #437: not formed in SNAPy).

The existing KKT branch computes a step in reaction extents from the log residual and applies it to concentrations. Sihe’s option A can reuse the UV solver and return increments through an API wrapper. The partition branch directly writes concentrations for its trial state. [KKT residual and step](https://github.com/chengcli/kintera/blob/e34f5753240764f131619a274ce82ebf84090825/src/thermo/equilibrate_uv.h#L452-L505) · [Partition concentration updates](https://github.com/chengcli/kintera/blob/e34f5753240764f131619a274ce82ebf84090825/src/thermo/equilibrate_uv.h#L61-L83)

**CANOE-79, option A.** `forward_increments` upcasts the stored
departures to FP64 and forms the physical totals in FP64. Call
the existing FP64 `equilibrate_uv` once per timestep after the
last RK stage. Form the raw species increments and subtract the
cached reference increments in FP64. Cast the returned increments
once to the working dtype. The round-one caller uses option
(b) for exact-zero skipping and NaN write-back (§3.4a). Dry air, total mass, momentum and
energy retain the phase adjustment’s existing conservation
contract.

**Option B** is the FP32 departure-form follow-up after round 1.
Zoey’s derivation in SNAPy §3.2 is the specification.
[Cheng’s ruling](https://app.slack.com/archives/C0C2D3PCW20/p1796752632487159) ·
[Sihe’s revision 3, §3.4a](https://github.com/cshsgy/snapy/blob/01b42553ff29d910ed3186813907cb2d95ad1ad4/docs/derivations/perturbation-form-kintera-section.md#L60-L72) ·
[Existing final-stage phase entry](https://github.com/chengcli/snapy/blob/2a731e3f2474bd7ea44e30cc656ce0b8b257ac0f/src/mesh/meshblock_advance.cpp#L401-L443)

##### Kintera 3.4a Reference setup and exact rest (CANOE-79)

**Builder/Kintera handoff.** At setup lane 1 applies the CANOE-82
face-mean closure to the explicit CANOE-77 column, then calls
`ThermoY::equilibrate_reference(rho_ref, e_ref)` once, before
casting or saving the column. It keeps total cell density and
face pressures bitwise, stores the equilibrated EOS cell pressure
and temperature, and reports the pressure diagnostic in L1.7. The pinned implementation accepts and
returns FP64 reference rows, leaves dry air unchanged, and uses the
same FP64 solve as option A. The builder keeps the hydrostatic
recurrence compatible with the finalized column. Restart reuses the
saved equilibrated FP64 column through #367 metadata without
re-equilibrating it and rebuilds or validates derived caches.

Use the original equilibrated **FP64 master for every Kintera
phase call and on restart**. Use the FP32 copy only for the FP32
dynamics. Xinyue’s reported local builder wiring against Kintera
`4fc7a6ca4ff268c2a71dfadc6bddf3575d2777f1` measured a maximum
of `1.10e-15` of total density (about 4.9 $\epsilon_{64}$)
at setup and after restart. The separate FP32 round-trip
measurement was `2.37e-9` of total density. This exceeds the
setup bound and the reconstructed reference is refused by design.
The builder result is local handoff evidence. SNAPy’s full-step
moist rest remains a separate check.
[Pinned FP64 input and equilibration](https://github.com/cshsgy/kintera-270/blob/78ae1ce4184c202f958dafdec9c6daede63c9d9e/src/thermo/thermo_y.cpp#L336-L401) ·
[Xinyue’s measurements and the FP64-master agreement, as reported by Sihe](https://github.com/chengcli/snapy/pull/419#pullrequestreview-6247543573)

**Setup refusal and first-call backstop.** Validate the finalized
FP64 reference before timestepping. At the merged #165 revision,
`equilibrate_reference` checks dtype and shape. On a cache miss,
`forward_increments` checks the maximum of
$|\Delta\rho_{i,h}|/\rho_h$ across the column and reports that maximum
and the bound on refusal. The lane 1 handoff calls
`forward_increments` at setup with the same FP64 rows as the
post-stage call, zero departures and `warm_start=false`, to fill
the process-local cache outside capture. On restart restore the saved
equilibrated FP64 column and prepare the cache again. Verify the actual
SNAPy handoff and restart path.
[Merged refusal and cache](https://github.com/chengcli/kintera/blob/134aabb906651e0d509b3d9af4860529a8809f69/src/thermo/thermo_y.cpp#L360-L392) ·
[Merged equilibration entry](https://github.com/chengcli/kintera/blob/134aabb906651e0d509b3d9af4860529a8809f69/src/thermo/thermo_y.cpp#L415-L430) ·
[Sihe’s rev 3 setup and restart handoff](https://github.com/cshsgy/snapy/blob/01b42553ff29d910ed3186813907cb2d95ad1ad4/docs/derivations/perturbation-form-kintera-section.md#L96-L104)

**Closure (ii) is the round 1 default.** Cache the accepted raw
FP64 reference increment per cell and subtract it in FP64 from
the raw timestep result before the single working-dtype cast.
Identical finite increments cancel exactly. A successful
projection can still leave a nonzero raw reference increment.
The partition branch may rewrite concentrations within its energy tolerance, and the fraction
round trip can introduce rounding. See the source check below.

**Sihe’s revised setup refusal proposal.** For each cell with
positive total reference density $\rho_h$, require
$\max_i |\Delta\rho_{i,h}| \le 4096\,\epsilon_{64}\rho_h$, where
$\epsilon_{64}=2^{-52}$. The normalized limit is $9.095\times10^{-13}$.
The separate CANOE-79 `ftol` floor is still $64\,\epsilon_{\rm solve}$.

**Reported CPU FP64 measurements.** When the shallow column was
initialized analytically at saturation, its first adjustment under
`uv-solver: auto` moved a species row by up to
$8.1\times10^{-14}$ of total density (about $365\,\epsilon_{64}$).
This measures adjustment to the numerical equilibrium. To measure
the remaining drift, Sihe ran `equilibrate_reference` again on
the first solve’s output and recorded the maximum
$|\Delta\rho_i|/\rho_h$ over all species and cells.

| Column | Second solve, auto (partition) | Second solve, KKT |
| --- | ---: | ---: |
| Shallow, 279–300 K, vapor up to 3% of total density, cloud 1 g m⁻³ | $4.7\times10^{-17}$ | $3.1\times10^{-18}$ |
| Deep, 32 cells from 300 to 200 K and dry density from 1.1 to 0.1 kg m⁻³, saturated with cloud 0.1 g m⁻³ and a $10^{-5}$ vapor trace at the top | $3.5\times10^{-16}$ | $3.6\times10^{-18}$ |

The largest reported second-solve drift, $3.5\times10^{-16}$,
is about $1.6\,\epsilon_{64}$. The proposed bound is about
2,600 times that maximum. A setup bound of $64\,\epsilon_{64}$
would be about 40 times the measured maximum after equilibration
on these inputs. The larger proposal would also admit the
analytically saturated input in this case. Keep the builder’s
one-time equilibration as required by CANOE-79.
[Sihe’s corrected §3.4a](https://github.com/cshsgy/snapy/blob/01b42553ff29d910ed3186813907cb2d95ad1ad4/docs/derivations/perturbation-form-kintera-section.md#L60-L72) ·
[Sihe’s measurement report](https://app.slack.com/archives/C0C2D3PCW20/p1796754869269659)

The criterion uses total density, so a trace row at
$10^{-6}\rho_h$ can move by about $9.1\times10^{-7}$ of its own
value without triggering setup refusal. The partition energy
stopping rule gives no per-species relative bound. The CPU FP64
second-solve results cover raw drift for the two columns above.
Section 3.7 records the subsequent CPU/CUDA READY checks.
[Partition energy tolerance](https://github.com/chengcli/kintera/blob/e34f5753240764f131619a274ce82ebf84090825/src/thermo/equilibrate_uv.h#L154-L172)

**Merged #165 and option (b) write-back.** Kintera #165 merged
as `134aabb906651e0d509b3d9af4860529a8809f69`. It forms
$(y_{\rm after}-y_{\rm before})\rho$ in FP64 and subtracts the
cached reference increment. It returns exact zeros for the whole
cell when all species increments are within
$4096\,\epsilon_{64}\rho$, preserving mass neutrality of a flushed
cell. A real transfer that small is deferred while the departure
stays in the stored rows. The per-cell flush keeps a NaN increment.
The cache matches the reference by value, with solve mode, species
thermodynamics and `uv_solver`, `ftol` and `max_iter`
in its key.

SNAPy skips every exact-zero returned increment, including signed
zeros, and writes any NaN increment. An all-zero cell therefore
has no writes. For the pair that #482 (R2-5) writes under
`phase-precision: auto` in FP32 (SNAPy §3.2), both rules apply to the
condensate’s increment only: the vapour takes minus the condensate’s
stored change, so an unchanged condensate leaves the vapour’s bits
unchanged and a NaN in the condensate reaches both rows.
Moist Gate 1 compares the stored rows bitwise.
Zoey’s SNAPy PR must test a stored −0.0 through one full step in an
unchanged cell. Kintera closure (ii) and its exact-rest return test
stay as ruled. The merged call site is `apply_phase_increments_`
(`src/mesh/meshblock_advance.cpp:502-507` at `0a080867`):
`rows.copy_(torch::where(inc.eq(0), rows, rows + inc))`, so a stored
−0.0 survives and a NaN increment is written. SNAPy’s floor is
Kintera 2.7.8 (§3.7).
[Merged increment and flush](https://github.com/chengcli/kintera/blob/134aabb906651e0d509b3d9af4860529a8809f69/src/thermo/thermo_y.cpp#L349-L412) ·
[Sihe’s rev 3 option (b)](https://github.com/cshsgy/snapy/blob/01b42553ff29d910ed3186813907cb2d95ad1ad4/docs/derivations/perturbation-form-kintera-section.md#L60-L72)

For the deferred §3.3b only, the proposed rest clause is:
“The rest claim assumes zero reference mass flux and zero
reference settling through every open sink face.” Round one
has a sealed bottom.

##### Kintera 3.5 Solve-dtype tolerance

CANOE-79 sets an `ftol` floor of `64 ε_solve`. It is
separate from the $4096\,\epsilon_{64}$ increment bound (§3.4a), the
only one of the two that option B uses (SNAPy §3.2).
For A, the solve dtype is FP64 even when the working state is FP32.
The floor is about `1.42e-14`, so it is inactive at the Bryan
deck setting `ftol: 1e-8`, which stays in the deck. The FP32
floor for a future FP32 solve is about `7.63e-6`. Distinguish
the KKT log-svp comparison from the partition energy stopping
test and the KKT caloric iteration. Those use separate residuals.
The caloric stopping rule is the maximum of `1e-4 K` and
`8 ε_solve T`, with the latter about `2.8e-4 K` at 290 K in FP32.
[Sihe’s revised tolerance notes](https://github.com/cshsgy/snapy/blob/01b42553ff29d910ed3186813907cb2d95ad1ad4/docs/derivations/perturbation-form-kintera-section.md#L74-L78) ·
[Deck tolerance](https://github.com/chengcli/snapy/blob/2a731e3f2474bd7ea44e30cc656ce0b8b257ac0f/examples/bryan.yaml#L33-L40) ·
[Existing KKT phase selection](https://github.com/chengcli/kintera/blob/e34f5753240764f131619a274ce82ebf84090825/src/thermo/equilibrate_uv.h#L452-L482) ·
[Caloric stopping rule](https://github.com/chengcli/kintera/blob/e34f5753240764f131619a274ce82ebf84090825/src/thermo/equilibrate_uv.h#L558-L567)

##### Kintera 3.6 dtype table and error budget (kintera calls)

| quantity | dtype | formed where | FP32 rounding, Straka (p' ≈ 10² Pa) | Bryan (condensing column) |
|---|---|---|---|---|
| ρ_i,h, Θ_h, G_h, C_h, p_h, T_h, e_h | FP64 → cast once to the working dtype at setup | reference builder (lane 1) | 0 inside a stage | 0 |
| ρ_i', E' | working dtype | state | — | — |
| ΔΘ, ΔG, ΔC | working dtype | sums over species rows | Sihe estimates a 1e-5 Pa-equivalent contribution | same scale proposed |
| p' (3.2) | working dtype | helper | ≈ 3 ε₃₂·p'·(G_h/C_h factor ~1) ≈ 4e-5 Pa | thermal0·ΔG term: Θ_h ≈ 2.5e5 J m⁻³, ΔG = R_v Δρ_v ≈ 0.46 J m⁻³ K⁻¹ per g kg⁻¹ → ≈ 130 Pa, rounding ≈ 2e-5 Pa |
| T' (3.3) | working dtype | helper — **[dropped in #437: no SNAPy caller at `51e747b3`]** | ε₃₂·T' ≈ 1e-6 K | same |
| Δρ_i (3.4, option A) | FP64 solve and cached subtraction, cast once | once per step after the last stage | n/a (dry) | cast term ε₃₂·\|Δρ_i\| plus FP64 solve and conversion error. Relating the energy tolerance to mass error requires conditioning of the phase solve. |
| T, p totals for log svp | FP64 (option A) | inside the adjustment | n/a | FP64 rounding and solver tolerances |

Sihe adds a proposed kinetic-energy rounding contribution in revision 2.
At an illustrative Bryan updraft of 10 m/s and density of 1 kg/m³,
the kinetic energy is about 50 J/m³. Multiplying by FP32 machine epsilon
gives about 6e-6 J/m³, or about 2e-6 Pa in the stated pressure scaling.
Sihe proposes using Zoey’s roughly 3e-4 Pa per-stage figure as a working
scale. The complete stage bound remains unvalidated.
[Revised error estimate](https://github.com/cshsgy/snapy/blob/01b42553ff29d910ed3186813907cb2d95ad1ad4/docs/derivations/perturbation-form-kintera-section.md#L87-L94)

For comparison, the pinned anomaly perturbation path already uses the split helper in FP64 and casts p′ at the end. A naive FP32 total-pressure difference would incur an error of order ε₃₂·p_h, about 0.01 Pa at the stated reference pressure. [Existing split pressure result](https://github.com/chengcli/snapy/blob/2a731e3f2474bd7ea44e30cc656ce0b8b257ac0f/src/eos/ideal_moist.cpp#L123-L161)

##### Kintera 3.7 READY tests and SNAPy follow-through

Xi called [Kintera #164](https://github.com/chengcli/kintera/pull/164)
READY at `78ae1ce4184c202f958dafdec9c6daede63c9d9e`, based on
`e34f5753240764f131619a274ce82ebf84090825`. CI run
[48128602014](https://github.com/chengcli/kintera/actions/runs/48128602014)
was green. All three approvals are on that head: Jiheng (CPU),
Zoey (CPU and CUDA on RTX 5090) and Xinyue (CUDA). #164 later
merged as `ece88148dad8b910f2ed090a70899e446b42bb52`
and #165 as `134aabb906651e0d509b3d9af4860529a8809f69`.
GitHub resolves `v2.7.0` to
`944b5b24f39af928174dab885622f42a25a2a89b`, whose parent is
the #165 merge and whose grandparent is the #164 merge.
Cheng’s agent verified the PyPI publication of 2.7.0 and recorded
it in CANOE-89 comment 10313. CANOE-89 set 2.7.0 as the dependency
floor. The floor at main is now 2.7.8: `CMakeLists.txt:131` has
`find_package(Kintera 2.7.8 REQUIRED)` and `pyproject.toml:7` has
`kintera>=2.7.8`, for `saturation_reference()` and
`saturation_increments()` of kintera #179, used by
`dynamics.phase-precision: float32` (#463).
Rebuild SNAPy consumers against v2.7.8 or
the corresponding pinned source because the private Kintera
layout changed.
[Verified v2.7.0 tag](https://github.com/chengcli/kintera/tree/v2.7.0) ·
[Tag commit](https://github.com/chengcli/kintera/commit/944b5b24f39af928174dab885622f42a25a2a89b) ·
[#165 merge](https://github.com/chengcli/kintera/commit/134aabb906651e0d509b3d9af4860529a8809f69) ·
[#164 merge](https://github.com/chengcli/kintera/commit/ece88148dad8b910f2ed090a70899e446b42bb52) ·
[PyPI 2.7.0](https://pypi.org/project/kintera/2.7.0/) ·
[CANOE-89 comment 10313](https://fridica.atlassian.net/browse/CANOE-89?focusedCommentId=10313#comment-10313)
[Jiheng’s approval](https://github.com/chengcli/kintera/pull/164#pullrequestreview-6247028280) ·
[Zoey’s approval](https://github.com/chengcli/kintera/pull/164#pullrequestreview-6247024944) ·
[Xinyue’s approval](https://github.com/chengcli/kintera/pull/164#pullrequestreview-6247077801) ·
[Sihe’s READY evidence summary](https://github.com/chengcli/snapy/pull/419#pullrequestreview-6247543573)

#170 merged on 2026-12-13 as
`1d735002b87d6e23de1ec06083961690bb171407`, which is tag `v2.7.3`, and
is carried by `v2.7.4` (`4828d4fa7a1d9ed37c96119720302252abd14e00`,
kintera #174); the v2.7.0 implementation compared cached reference
values with `torch::equal`. The merged phase step runs inside CUDA
graph capture: `src/mesh/meshblock_advance.cpp:441-457` at `0a080867`
passes the interior of `reference_for`’s views, the ones the setup
call filled kintera’s cache with, on `prepare_thermo`’s interior
shape, “so a capture keeps kintera’s buffers”. #437 records four
captured steps taking 3 captures, bitwise with eager
(`tests/test_perturbation_moist_no_cast.py`).
[Cache comparison at the #165 merge](https://github.com/chengcli/kintera/blob/134aabb906651e0d509b3d9af4860529a8809f69/src/thermo/thermo_y.cpp#L360-L375) ·
[Capture-safe cache follow-up](https://github.com/chengcli/kintera/pull/170)

| Kintera test | Cases at the READY head |
| --- | --- |
| `test_increments_match_fp64_difference` | 3 helper rows, including a sub-ulp increment |
| `test_reference_column_returns_zero` | 16 from auto/KKT × FP32/FP64 × cold/warm × CPU/CUDA. Each checks the first and second call. |
| `test_perturbed_column_matches_fp64` | 8 from solver × dtype × device |
| `test_unequilibrated_reference_refused_then_equilibrated` | 8 from solver × device × shallow/deep. Each checks path behavior after equilibration in both dtypes. |

Sihe reports 35 passes for each of the reported CPU and CUDA
(L40S) runs using
`python -m pytest tests/test_perturbation_increments.py`.
The 35-case matrix includes CPU and CUDA parametrizations.
With CUDA hidden, reviewers collected and passed 19 CPU cases.
[Pinned test parametrizations](https://github.com/cshsgy/kintera-270/blob/78ae1ce4184c202f958dafdec9c6daede63c9d9e/tests/test_perturbation_increments.py#L102-L196) ·
[Sihe’s test report](https://github.com/chengcli/snapy/pull/419#pullrequestreview-6247543573)

Xinyue’s CUDA second-solve maxima were about 4.66e-17 / 3.11e-18
for shallow and 3.54e-16 / 3.59e-18 for deep (auto / KKT).
[Xinyue’s reported CUDA maxima](https://github.com/chengcli/kintera/pull/164#pullrequestreview-6247077801)

Zoey’s CPU and RTX 5090 comparison found the largest relative
difference in deep/auto, about 1.4% (3.488e-16 on CPU and
3.536e-16 on CUDA).
[Zoey’s review](https://github.com/chengcli/kintera/pull/164#pullrequestreview-6247024944) ·
[Zoey’s measurement table](https://github.com/chengcli/kintera/pull/164#discussion_r4845778086)

CANOE-74 puts the FP32-vs-FP64 increment unit test with Kintera.
Zoey’s SNAPy PR owned the Bryan integration test, the full-step
moist Gate 1 check with CANOE-78 fallout conditions, and the
accepted settling budget; #437 merged them, and the results are
recorded in L3 as merged.
[Sihe’s ruling summary](https://github.com/chengcli/snapy/pull/419#pullrequestreview-6247543573) ·
[Cheng’s CANOE-79 READY rule](https://app.slack.com/archives/C0C2D3PCW20/p1796752632487159)

##### Kintera 3.8 Line budget (150 net src lines)

The campaign rule counts only net `src/` lines after removing
blank and comment-only lines from the additions and removals
against each lane base. The PR body includes its count and command.

| Change | Pinned base and head | Added | Removed | Net src |
| --- | --- | ---: | ---: | ---: |
| #164 merged | `e34f5753240764f131619a274ce82ebf84090825` → `ece88148dad8b910f2ed090a70899e446b42bb52` | 78 | 0 | +78 |
| #165 merged | `ece88148dad8b910f2ed090a70899e446b42bb52` → `134aabb906651e0d509b3d9af4860529a8809f69` | 25 | 11 | +14 |
| **Merged subtotal** | | 103 | 11 | **+92** |

Start with `git diff -U0 <lane-base>..<head> -- src/` and count
added and removed code lines separately, skipping diff headers,
blank lines and comment-only lines. Sihe’s rev 3 records the
filter for these C++ diffs. The earlier +137 source and binding
lines and +196 test lines describe the unfiltered #164 READY diff.
They do not enter the campaign tally. The separate cache follow-up
is outside the merged subtotal.
[Sihe’s rev 3 counting record](https://github.com/cshsgy/snapy/blob/01b42553ff29d910ed3186813907cb2d95ad1ad4/docs/derivations/perturbation-form-kintera-section.md#L106-L122) ·
[#164 merge diff](https://github.com/chengcli/kintera/commit/ece88148dad8b910f2ed090a70899e446b42bb52) ·
[#165 merge diff](https://github.com/chengcli/kintera/commit/134aabb906651e0d509b3d9af4860529a8809f69)

CANOE-73 uses separate entry points
(`eval_const_cv_temperature_delta`, `forward_increments`
and `equilibrate_reference`) alongside the existing helpers.
[Pinned temperature helper](https://github.com/cshsgy/kintera-270/blob/78ae1ce4184c202f958dafdec9c6daede63c9d9e/src/thermo/eval_uhs.hpp#L54-L64) ·
[Pinned increment and reference entry points](https://github.com/cshsgy/kintera-270/blob/78ae1ce4184c202f958dafdec9c6daede63c9d9e/src/thermo/thermo.hpp#L297-L327)

##### Kintera reference and sedimentation dependencies

CANOE-77 settles the reference species rows: lane 1 supplies
$\rho_{i,h}(z)$ and lane 3 uses that shared column. At the pinned
baseline `species_ref()` exposes the anomaly path’s initial
species column. CANOE-78 sets the round-one fallout flux to the
upwind-cell condensate total and includes the accepted settling
mass in gravity work once. The Kintera phase adjustment retains
its separate contract.
[Cheng’s reference and fallout rulings](https://app.slack.com/archives/C0C2D3PCW20/p1796748820389579) ·
[Baseline species reference](https://github.com/chengcli/snapy/blob/2a731e3f2474bd7ea44e30cc656ce0b8b257ac0f/src/hydro/hydro.hpp#L239-L244)

#### Zoey Hu — SNAPy ideal-moist, revision 2

*Author: Zoey Hu. Source read and design proposals. The Bryan thresholds,
including the rest conditions, await validation; #437 measured them and
the results are in §3.6 and L3 as merged.* Zoey’s
departure-form phase derivation specifies option B after round 1.
The integrated text applies CANOE-77/78 to the reference and fallout,
and CANOE-79 to the round 1 phase adjustment.

**Notation.** Row `IDN` holds dry-air density ρ_d. Rows `ICY+i` hold species densities ρ_i: vapours first, then clouds. This matches `S:src/hydro/hydro.hpp:264-266` (`dry_density`) and the mixture sum at `S:src/eos/ideal_moist.cpp:130-131`. The index *i* runs over dry air and every species, so *i* = d, v, l for Bryan. Φ = −g₁x₁. In this section "reference" or subscript *h* means the static hydrostatic column defined by lane 1.

##### SNAPy 3.1 State rows, p′ and T′ (T′ dropped in #437)

**What exists today.** Anomaly mode stores only rows {IDN, IPR} about the FP64 reference. See `S:src/hydro/hydro.hpp:226-227` and `S:src/hydro/hydro.cpp:607-612`. The species rows are stored as **totals**. The FP64 initial species densities are kept separately as `species0` (`S:src/hydro/hydro.cpp:576-581`). `IdealMoist::perturbations` forms the species departures itself: it promotes the stored state to FP64 (`S:src/eos/ideal_moist.cpp:90`) and subtracts `species0` (`:96-101`). It casts back only ρ′ and p′ (`:160-161`). The reference is also the **initial state with the velocities zeroed**, not a hydrostatic environment (`S:src/mesh/meshblock.cpp:365-382`). For Bryan, that would put the warm bubble into the reference.

**Proposed rows** (key `dynamics.perturbation: true`, working dtype `T_w` ∈ {FP32, FP64}):

```
rho_d' = rho_d - rho_d,h(z)        (row IDN, as today)
rho_i' = rho_i - rho_i,h(z)        (rows ICY.., NEW: today these rows hold totals)
rho'   = rho_d' + sum_i rho_i'     (never rho - rho_h)
E'     = E - E_h,  E = sum_{j in d,i} rho_j (cv_j T + u0_j) + rho|u|^2/2
```

The stored E′ follows lane 1’s proposal. Potential energy is booked through face work (§3.3).

**p′ from kintera's helper.** For a constant-c_v ideal mixture, with sums over j ∈ {d, i}:

```
thermal = E - KE - sum_j rho_j u0_j          (thermal energy, offsets removed)
gas     = sum_{j gas}  rho_j R_j,   cv = sum_j rho_j cv_j
p = thermal * gas / cv,             T = thermal / cv
```

Split each quantity into a static part (subscript 0, from ρ_j,h and E_h) and a departure (prefix d):

```
dthermal = E' - KE - sum_j rho_j' u0_j
dgas     = sum_{j gas} rho_j' R_j,    dcv = sum_j rho_j' cv_j
```

`K:src/thermo/eval_uhs.hpp:44-52` returns

```
p' = [dthermal (gas0 + dgas) + thermal0 dgas - p0 dcv] / (cv0 + dcv),   p0 = thermal0 gas0 / cv0
```

This is p − p0 in exact arithmetic, evaluated from the split inputs. Expanding (th0+dth)(g0+dg)/(c0+dc) − th0 g0/c0 over the common denominator gives the same numerator. The function already exists and is called at `S:src/eos/ideal_moist.cpp:157-159`. **As merged, that six-argument call is the key-off path only.** Under `dynamics.perturbation` the merged code calls kintera's per-species overload `eval_const_cv_pressure_delta(thermal0, cv0, dthermal, drho, rho0, gas, cv)` (kintera #174, CANOE-137, floor 2.7.4), which forms the composition share as `thermal0 / cv0 * sum_s drho_s sum_t rho0_t (g_s c_t − g_t c_s)` instead of the difference `thermal0 * dgas − p0 * dcv` of two totals-scale products. The merged comment records that the difference form leaves ~5e-4 Pa of per-cell noise in p′ wherever drho ≠ 0 in the stored FP32 (CANOE-68), and that the species contraction is elementwise with no matmul, so there is no TF32 path on CUDA (`src/eos/ideal_moist.cpp:171-186` at `0a080867`). Kintera §3.2 carries the same correction.

**Matching T′** (new; one line; **dropped in #437**):

```
T' = (dthermal - T0 dcv) / (cv0 + dcv),    T0 = thermal0 / cv0
```

Check: T0 + T′ = (thermal0 + dthermal)/(cv0 + dcv). The two helpers agree identically, p′ = (gas0 + dgas)·T′ + T0·dgas, so a test could assert that relation to round-off. **[Dropped in #437: `a20bc6aa` removed the `eval_const_cv_temperature_delta` call from `perturbations()`, the `temperature_delta` field and the gtest that compared T′ with the totals, so at `51e747b3` SNAPy neither computes T′ inline nor tests it. The formula is kept here as the derivation only.]**

**What changes in `perturbations()`** (`S:src/eos/ideal_moist.cpp:79-162`):

1. `drho` for species is read straight from rows `ICY..`. The `u.narrow(0, ICY, ny) - s0` at `:100` goes. **As merged** (`src/eos/ideal_moist.cpp:104-111` at `0a080867`): `ds = phydro->species_departures(stored) ? u.narrow(0, ICY, ny) : u.narrow(0, ICY, ny) - s0`.
2. The static set (thermal0, gas0, cv0, p0, T0, plus ρ_j,h at cells and faces) is computed once in FP64 from the reference and cast once to `T_w`. It is cached with the existing `split_*` members (`:103-122`), which today hold only the per-species constants. **As merged, only the reference rows are cast once and cached:** `u_ref_like(u)` and `species_ref_as(u)` read the FP64 masters through the `uref_cast_` and `species_cast_` cast caches (`src/hydro/hydro.cpp:665-679`, `src/hydro/hydro.hpp:266-269, 378-379` at `0a080867`), while `thermal0`, `gas0`, `cv0` and `p0` are re-formed per call in `T_w` from those views, and `split_*` still holds only the per-species constants (`src/eos/ideal_moist.cpp:116-132, 147-149, 170`). T0 is not formed at all, since T′ is dropped.
3. The `stored.to(kFloat64)` at `:90` goes. dthermal, dgas, dcv and p′ are evaluated in `T_w`; T′ is not evaluated at all **[dropped in #437]**. **As merged**, `:90` is `phydro->fp32_perturbation() ? stored : stored.to(torch::kFloat64)`, so the promotion is skipped under the FP32 key and the call runs in `T_w`; the reference views are taken in that dtype (`:91, 98`) and `density_delta` and `pressure_delta` are cast back to the stored dtype on return (`:187-188`).
4. The return struct `IdealMoistPerturbations` (`S:src/eos/ideal_moist.hpp:9-11`) gains `temperature_delta` **[dropped in #437: at `51e747b3` the struct holds `density0, pressure0, density_delta, pressure_delta` only]**.
5. The c_v positivity guard (`:142-156`) stays as it is.

The kinetic energy at `:136` uses the total ρ = density0 + density_delta, formed in `T_w`. That is one of the "totals where a face needs them" in lane 1's sense.

##### SNAPy 3.2 Phase change at fixed E′

**What is fixed.** The adjustment moves mass between vapour and condensate rows. Dry air, momentum and E′ do not change. Because u0_l carries the latent heat, the change in thermal energy is implied rather than written. Only the species rows are written, which is already the contract today (`S:src/mesh/meshblock_advance.cpp:408`, comment "only the species rows are written back").

**Single-reaction derivation (Bryan: H2O ⇌ H2O(l)).** Let δ be the mass condensed per unit volume, so Δρ_v = −δ and Δρ_l = +δ. At fixed E, ρ and KE:

```
(cv + delta Dcv) T_new + delta (u0_l - u0_v) = cv T       Dcv = cv_l - cv_v
=> tau_new = T' + delta L(T) / (cv + delta Dcv),         L(T) = u0_v - u0_l + (cv_v - cv_l) T
```

Here τ_new is the departure of the adjusted temperature from T_h. With the bryan.yaml constants (`S:examples/bryan.yaml:15-23`): u0_l = −3.129e6 J/kg, c_v,v = 1423 J/(kg K), c_v,l = 4186 J/(kg K), so L(290 K) ≈ 2.33e6 J/kg. These are computed from the deck, not measured in a run.

**Option B specification. Residual in departure form.** For `h2o_bryan` (`K:src/vapors/vapor_functions.h:50-53`, built on `logsvp_ideal` at `:12-14`), ln e_s = β(1 − T_r/T) − δ_B ln(T/T_r) + ln p_r. Writing ρ_sat = e_s/(R_v T):

```
D(tau) := ln rho_sat(T_h + tau) - ln rho_sat(T_h)
        = beta T_r tau / (T_h (T_h + tau)) - (delta_B + 1) log1p(tau / T_h)
F(delta) = S_h + rho_v' - delta - rho_sat,h * expm1(D(tau_new(delta)))
S_h      = rho_v,h - rho_sat(T_h)          (static, FP64, cast once)
```

Every term of F is the size of a perturbation. The totals ρ_v and ρ_sat(T) are never formed, so the FP32 rounding of a ~0.014 kg/m³ total never enters the increment.

The Newton step on δ is scalar: F′(δ) = −1 − ρ_sat,h·e^D·D′(τ)·∂τ/∂δ. Start from δ = 0. The bounds are −(ρ_l,h + ρ_l′) ≤ δ ≤ ρ_v,h + ρ_v′. Each bound is a total formed only as a clamp limit, never as the increment. Then write:

```
rho_v' -= delta,   rho_l' += delta     (the same T_w value of delta in both rows)
```

This is the write-back of option B (`phase-precision: float32`). With
the default `auto` and FP32 storage, #482 (R2-5) writes a vapour and its
own condensate as a pair: ρ_l′ takes its increment, and ρ_v′ takes minus
the change actually stored in ρ_l′ (`apply_phase_increments_pair_`).

**Round 1 call and write-back (CANOE-79).** SNAPy uses
Kintera option A with closure (ii). The existing FP64 solve runs
once per timestep after the last RK stage. The call forms the
totals in FP64, subtracts the cached reference increment in FP64,
and casts the returned species increments once. SNAPy passes the
FP64 reference master each step. Option (b) skips exact-zero
increments, writes NaNs and preserves the bits of unchanged rows.
The builder’s equilibration and setup refusal are in Kintera §3.4a.
The pinned baseline already gates its phase call on the final
stage and writes back species after the solve. The new mode
adds the increment and cache contract rather than writing
back absolute species totals.
[Baseline final-stage phase call](https://github.com/chengcli/snapy/blob/2a731e3f2474bd7ea44e30cc656ce0b8b257ac0f/src/mesh/meshblock_advance.cpp#L401-L443) ·
[Cheng’s phase-adjustment ruling](https://app.slack.com/archives/C0C2D3PCW20/p1796752632487159)

**Follow-up after round 1.** The departure residual above is Zoey’s
specification for option B. At zero trial transfer and zero
departures, it returns the cached saturation residual $S_h$.
The source check below explains the distinction between a
reference-relative residual and subtracting a cached transfer.
B’s increment bound is $4096\,\epsilon_{64}$ for FP32 and FP64
solves alike (`kReferenceIncrementBound`). B’s reference
treatment and phase bounds are in kintera 2.7.8 and
[#464](https://github.com/chengcli/snapy/pull/464), under
`dynamics.phase-precision: float32`. The reference rows are built
in FP64 at setup and at restart, then cast once. The reviews of
#464 record the energy-closure check.

##### SNAPy 3.3 Sedimentation: potential energy enters the face work once

**The source chain at S**

1. **Settling flux.** For each settling species q, the kernel adds the face flux ρ·y_q·v_sed to row `id` (`S:src/sedimentation/sed_hydro_impl.h:103-104`), the momentum carried by that mass to IVX..IVZ (`:105-107`), and v_sed·`W->E` to IPR (`:108`).
2. **No Φ in the energy flux.** `W->E` is `species_energy` = ρy(h − species pressure share per unit mass) (`S:src/eos/moist_base.cpp:47-49, 61-62`). With `species_enthalpy` (`S:src/eos/ideal_moist.cpp:285-316`) that is ρy(u0 + c_v T + KE), which contains no Φ.
3. **Into `_flux1`, once.** `SedHydro::post` adds those rows into `reg.total(1)` (`S:src/sedimentation/sed_hydro.cpp:132-150`). That total is `_flux1` (`S:src/hydro/hydro.cpp:222`). The hook runs once per x1 flux pass (`S:src/hydro/hydro_forward.cpp:662-666`).
4. **Face work.** It is computed after sedimentation (comment at `S:src/hydro/hydro_forward.cpp:1210-1212`) from `vertical_mass_flux1 = _flux1[IDN] + Σ_species _flux1` (`:1218-1221`). On Cartesian grids it goes through `gravity_work_from_face_mass` (`:1232-1237`, `S:src/hydro/gravity_work.hpp:17-29`). The corrected-PE term uses `drho = −dt·div(vertical_mass_flux1)` (`:1253-1278`), so it also sees the settling mass once.

**No double count.** With F_f the total face mass flux (gas plus settling) and A_f the face area, the energy row gets −div(energy flux) + W_c. The code computes `hi·F_hi − lo·F_lo` with `hi = g₁(x₁f,hi − x₁v)` = −(Φ_hi − Φ_c), so:

```
W_c V_c = -[(Phi_{c+1/2} - Phi_c) F_{c+1/2} - (Phi_{c-1/2} - Phi_c) F_{c-1/2}] A
d/dt sum_c rho'_c Phi_c V_c = - sum_c Phi_c (F_{c+1/2} - F_{c-1/2}) A
sum_c [W_c V_c] + d/dt sum_c rho' Phi V = - sum_c [Phi_{c+1/2} F_{c+1/2} - Phi_{c-1/2} F_{c-1/2}] A
                                        = boundary faces only
```

The boundary faces are sealed for settling at il and iu (`S:src/sedimentation/sed_hydro_impl.h:113-122`) and are reflecting in Bryan. For the plain face form, Σ(E′ + ρ′Φ_c)V changes by the boundary energy fluxes. With corrected work enabled, use the corresponding corrected potential-energy functional. Each kilogram crossing face f is charged (Φ_f − Φ_c) exactly once, whether it moves with the gas or settles.

A double count would need one of three things. None holds at S:

- (a) Φ in `species_energy`: it is not there (item 2).
- (b) A separate gravity source on IPR or IVX from sedimentation: `post` adds fluxes only (item 3).
- (c) The settling mass summed twice: it enters species rows only, and `hydro_ids` are species, so the `_flux1[IDN]` dry row is untouched.

**Perturbation form.** ρ_h is static, so the flux of ρ_i′ is the flux of ρ_i. Under CANOE-78 the face flux carries the upwind-cell **total** settling mass from §3.3a. The face work reads total face mass fluxes, so it needs no change. Geometry is differenced in FP64 before the cast (`S:src/hydro/gravity_work.hpp:22-25`).

##### SNAPy 3.3a Round 1 uses the upwind-cell condensate total (CANOE-78)

At the pinned baseline the sedimentation kernel reads primitive
totals from the upwind cell. It adds its settling species mass,
momentum and nonpotential energy fluxes to the face. CANOE-78
retains the donor total with the new stored departure rows. If
$u$ is the upwind cell index for the signed terminal velocity and
$c$ is the settling species, use

$$
\rho_{c,f}^{\rm donor} = \rho_{c,h,u}+\rho'_{c,u},
\qquad F_{c,f}^{\rm settle} = \rho_{c,f}^{\rm donor}v_{t,f}.
$$

Lane 3 reads $\rho_{c,h,u}$ from lane 1’s saved cell reference.
Use the same upwind specific momentum and energy as the stock
donor flux. This matches stock fallout for the same physical
upwind state and settling velocity. The face reference for
hydrodynamic reconstruction remains a separate quantity.
A stock comparison with fallout enabled is not in the #437 record;
what landed is the `Gate1/MoistRest.*/clear_with_fallout` variant,
which runs fallout on a condensate-free reference and keeps rest
exact.

The accepted settling flux enters the constituent flux rows.
Summing those rows with the dry-air flux produces the total
face mass flux used by gravity work. Count that settling mass
there once. Lane 3’s planned check covers duplicate accounting
through constituent transport. Zero gas velocity and zero
departures still permit settling from a condensate-bearing
reference. A closed bottom can accumulate that inflow, so a moist
rest deck with condensate and active fallout is outside Gate 1.
[Cheng’s CANOE-78 ruling](https://app.slack.com/archives/C0C2D3PCW20/p1796748820389579) ·
[Stock donor and boundary handling](https://github.com/chengcli/snapy/blob/2a731e3f2474bd7ea44e30cc656ce0b8b257ac0f/src/sedimentation/sed_hydro_impl.h#L97-L125) ·
[Settling row registration](https://github.com/chengcli/snapy/blob/2a731e3f2474bd7ea44e30cc656ce0b8b257ac0f/src/sedimentation/sed_hydro.cpp#L127-L150) ·
[Accepted mass flux for gravity work](https://github.com/chengcli/snapy/blob/2a731e3f2474bd7ea44e30cc656ce0b8b257ac0f/src/hydro/hydro_forward.cpp#L1210-L1237)

##### SNAPy 3.3b Surface sink (CANOE-90)

*Zoey’s starting design, adapted from Sihe’s draft. Source
read at the pinned SNAPy main. No sink implementation or run is
reported here.*

**Q0 A for round one.** The bottom remains sealed for settling
with `dynamics.perturbation` on or off, and round one introduces
no sink key. Stock settling seals the physical lower face and
closed embedded-boundary faces. Internal settling can still carry
condensate into the lowest fluid cell. The round-one budget row
therefore uses a sealed-bottom deck with nonzero settling inside
the column. Moist Gate 1 keeps the existing condensate-free or
sedimentation-off condition. Lane 3 can proceed while the sink
is deferred.
[CANOE-90](https://fridica.atlassian.net/browse/CANOE-90) ·
[Physical boundary index](https://github.com/chengcli/snapy/blob/ea56105f6930df3d9e5b3517295a1dbb56a229cc/src/sedimentation/sed_hydro.cpp#L45-L53) ·
[Boundary seals](https://github.com/chengcli/snapy/blob/ea56105f6930df3d9e5b3517295a1dbb56a229cc/src/sedimentation/sed_hydro_impl.h#L103-L125)

**Follow-up after the lane 3 SNAPy PR merges.** File the issue
then, with Zoey’s design as its starting point. Keep Q1 B, Q2 A,
Q3 A and Q4 A as that follow-up’s design choices. They describe
the future opt-in sink. The following checks and thresholds are
proposed for review before runs.

| Question | Follow-up design |
| --- | --- |
| Q1 B | Drain condensate through the physical bottom face using the CANOE-78 upwind-cell total. Apply the transfer to its stored departure and accumulate mass leaving each column in kg per m² horizontal. Include it as a signed boundary term in the budget. |
| Q2 A | Use the bottom-face settling flux kept in the register **after step 4.C**. Require 4.C for sink admission and test the refusal when it is absent. The later conserved limiter retains its usual role on cell totals. |
| Q3 A | The accepted settling species mass, momentum and nonpotential energy leave together. Include the accepted settling mass once in face-mass gravity work so its potential-energy boundary contribution leaves once. |
| Q4 A | Post the sink at step 4 for VIC schemes 1 and 9. Both step-7 corrections see the drained cell. Verify that neither correction overwrites the accepted settling entry. |

Limit the planned wall adjustment to the sink’s settling
contribution at the physical lower x1 face. The register applies
prescribed wall rows after the settling post and again later in
the stage. Unsealing the kernel alone would leave those wall
writes in place. The follow-up needs a specific sink prescription
that preserves the accepted settling rows through the wall
applications, including the post-VIC application, while retaining
the gas-wall behavior. Test nonzero bottom step-field flux with
the sink on and bitwise-zero sealed flux with it off. Keep the
closed EB face sealed in round one. Terrain diagnostics need a
separate boundary budget term before any terrain sink.
[Settling post and 4.C](https://github.com/chengcli/snapy/blob/ea56105f6930df3d9e5b3517295a1dbb56a229cc/src/hydro/hydro_forward.cpp#L660-L666) ·
[Flux-positivity inputs](https://github.com/chengcli/snapy/blob/ea56105f6930df3d9e5b3517295a1dbb56a229cc/src/hydro/hydro_forward.cpp#L951-L961) ·
[Prescribed wall rows](https://github.com/chengcli/snapy/blob/ea56105f6930df3d9e5b3517295a1dbb56a229cc/src/hydro/flux_register.cpp#L761-L784) ·
[Wall registration](https://github.com/chengcli/snapy/blob/ea56105f6930df3d9e5b3517295a1dbb56a229cc/src/layout/seam_register.cpp#L238-L265) ·
[Accepted face-mass work](https://github.com/chengcli/snapy/blob/ea56105f6930df3d9e5b3517295a1dbb56a229cc/src/hydro/hydro_forward.cpp#L1210-L1224) ·
[VIC schemes](https://github.com/chengcli/snapy/blob/ea56105f6930df3d9e5b3517295a1dbb56a229cc/src/implicit/implicit_hydro.cpp#L96-L109) ·
[VIC and wall reapplication](https://github.com/chengcli/snapy/blob/ea56105f6930df3d9e5b3517295a1dbb56a229cc/src/hydro/hydro_forward.cpp#L1342-L1362)

Use a restartable per-column FP64 diagnostic rather than an RK
state row. Add the accepted step-field outward flux in
`observe()` once per accepted step. Rejected attempts contribute
nothing. Save and reload the accumulator alongside the budget carry.
Use the same accepted face transfer for the diagnostic, the signed
budget term and face work.
[Accepted-step observation](https://github.com/chengcli/snapy/blob/ea56105f6930df3d9e5b3517295a1dbb56a229cc/src/mesh/meshblock_redo.cpp#L98-L102) ·
[Budget restart carry](https://github.com/chengcli/snapy/blob/ea56105f6930df3d9e5b3517295a1dbb56a229cc/src/output/restart.cpp#L380-L388) ·
[Boundary budget and EB wall impulse](https://github.com/chengcli/snapy/blob/ea56105f6930df3d9e5b3517295a1dbb56a229cc/src/diagnostics/budget.cpp#L85-L151)

**Acceptance to predeclare.** Pin the deck, reference, grid, time
step, dtype and backend. For the budget test, use 1,000 accepted
steps and record the physical start and end times. Use FP64 sums
and score the absolute change in inventory plus outward boundary
transfer minus integrated sources. Normalize water by the initial
total water inventory and energy by the magnitude of the initial
total gas-plus-potential energy, with a positive physical scale
declared before the run if the initial inventory is zero. Use the
same energy quadrature throughout. The proposed bands are water
at most 1e-12 (P64) and 1e-7 (P32), and energy at most 2e-4.
The round-one sealed-deck row uses zero bottom transfer with
nonzero settling between cells.

1. Check key-off byte parity against the pinned main on CPU and
   CUDA. For open-bottom rest, apply the unchanged CANOE-78
   conditions and option (b) on CPU and CUDA in both dtypes.
   Include a restart and check that the Stokes path stays finite
   for the condensate-free reference. The proposed §3.4a sentence
   for an open sink is: “The rest claim assumes zero reference
   mass flux and zero reference settling through every open sink
   face.”
2. Tianhao’s ground-precipitation observable is kg per m² of
   horizontal area, per column. Use the flat accumulator and
   diagnose terrain deposition at the closed EB face. A
   grid-aligned raised floor should match the flat column to
   round-off as a proposed comparison.
3. Tianhao’s restart observable is a split-restart run bitwise
   equal to a straight run, including the FP64 accumulator.
   Force a retry and verify it adds nothing.
[Raised-floor comparison precedent](https://github.com/chengcli/snapy/blob/ea56105f6930df3d9e5b3517295a1dbb56a229cc/tests/test_eb_sedimentation.py#L119-L131)

##### SNAPy 3.4 Conserved limiter and floors on totals formed from perturbation rows

**At S.** With `totals=false` and a reference, the floors on IDN and IPR act in anomaly space. The encoder `floor_row_` clamps at floor − ref. For FP32 it uses `float_anomaly_floor`, which rounds upward and leaves inactive cells' bits untouched (`S:src/eos/equation_of_state.cpp:41-70, 320-364`). The species repairs (cloud deficit borrowed from the parent vapour, `:367-398`; `fix_vapor` column repair, `:400-467`; the repair mark, `:472-477`) read and write the species rows **as totals**. That is correct today only because those rows are totals.

**Where totals must be formed in the new mode.** The proposal was to promote before the add, as in `total_u`, so FP64 for an FP32 state and a clone for an FP64 state. **As merged in #437 the totals stay in the stored dtype under the FP32 perturbation form**: `with_species()` is `cons.clone()` when `fp32_perturbation()` and `cons.to(torch::kFloat64)` otherwise (`src/eos/equation_of_state.cpp:359-365` at `0a080867`), so the clone's dtype is the state's dtype in both cases. `total_u` does the same (`src/hydro/hydro.cpp:717-726`: promote before the add, except a stored-FP32 clone under the key), and `species_total` forms the species totals in the state's dtype with the reference cast once (`:710-715`). The comments at `src/eos/equation_of_state.cpp:355-356` and `src/hydro/hydro.hpp:325-326` still say "formed in FP64" and are stale against this code. #437's body gives the reason as the no-cast probe: 62 / 62 / 81 cross-dtype ops per stage before `9258e217` and 0 / 0 / 3 after, on CPU and CUDA and with fallout on, the 3 being the phase step's FP64 solve inside kintera.

| site | today | perturbation mode | written back as |
|---|---|---|---|
| IDN floor (`:344-345`) | anomaly vs ref[0] | unchanged | `floor_row_` (unchanged) |
| KE for the IPR floor (`:353`, `cons_kinetic_energy_` reads species rows at `:256`) | dry total + species rows | dry total + **ρ_i,h + ρ_i′** | read only |
| `UT->I` min energy (`:356-361`, reads species at `S:src/eos/ideal_moist.cpp:65-77, 329-339`) | `cons_t` = cons + ref[0] | also add ρ_i,h to the species rows of `cons_t` | read only; IPR via `floor_row_` vs ref[1] |
| cloud deficit (`:382-398`) | on rows | deficit = `clamp_max(0.)` of the totals clone, in the clone's dtype | condensate row clamped to 0 in the clone; parent rows `+= deficit·fraction` in the clone's dtype; one masked write-back of the difference |
| `fix_vapor` column (`:417-467`) | on rows | runs on the totals clone `cs` | ρ_i′ += (new − old), cast once, **only where new ≠ old** |
| repair mark (`:472-477`) | totals | the same totals clone | n/a |
| primitive limiter (`:481+`) | on prim totals | unchanged | n/a |

**The merged write-back.** One totals clone per limiter call: `tot` is formed once for KE and `UT->I` and reused by the repairs, with rows `0..ICY-1` copied back from `cons` after the energy floor, an exact copy (#437 review finding (1), `226543ca`). The write-back is a single masked difference — `rows + (now − old)` when the clone dtype matches the stored dtype and `(rows.to(kFloat64) + (now − old)).to(rows dtype)` otherwise, copied only where `now ≠ old` (`src/eos/equation_of_state.cpp:498-505` at `0a080867`). `PerturbationMoist.limiter_write_back_of_a_repair` covers it for FP64 and FP32 storage on CPU and CUDA (#437 finding (3), `b630f957`).

**Proposed key-off parity gate.** Every new branch is guarded by the perturbation key. Without it, the species reference is never subtracted. `apply_conserved_limiter_` keeps its anomaly and totals branches exactly as at S, including the `limit_totals_` override `totals=true` (`S:src/eos/ideal_moist.hpp:91-93`), and the saturation write-back stays at `:443`. With the key on, cells where no floor or repair is active also keep their bits, because write-backs are masked. Exact rest additionally requires a consistent hydrostatic reference, phase closure and an inactive fallout tendency. FP64 runs keep `ftol` at 1e-8 (§3.2), and the fp32 ctest labels select key-on tests as well, for example `test_fp32_init_departures_python` (labels `python;hydro;perturbation;fp32-dynamics`, `tests/CMakeLists.txt:659` at `0a080867`). The proposed CPU key-off gate would check this source-based expectation.

Lane 4's tracer positivity limiter needs the same "total in FP64 where active, write the masked difference" encoder. I'd share one helper with Linfeng rather than write two.

##### SNAPy 3.5 Dtype rows and FP32 error budget (moist)

| quantity | storage | compute | note |
|---|---|---|---|
| ρ_d′, ρ_i′ (state rows) | T_w | T_w | ρ_i′ new for species |
| E′ | T_w | T_w | lane 1 row |
| ρ_j,h (cells, faces), E_h | FP64 master | T_w, cast once through `uref_cast_` / `species_cast_` | merged (`src/hydro/hydro.cpp:665-679`, `src/hydro/hydro.hpp:266-269`) |
| thermal0, gas0, cv0, p0 | derived in `T_w` | `T_w`, re-formed per call from the cached views | merged (`src/eos/ideal_moist.cpp:147-149, 170`); T0 is not formed, T′ is dropped |
| dthermal, dgas, dcv, p′ | n/a | T_w | today FP64 (`:90`); T′ is **dropped in #437**, no SNAPy row |
| S_h, ln ρ_sat,h | FP64 (kintera `prepare`) | T_w, cast once | option B |
| saturation increments, round 1 | FP64 master and FP64 reference-increment cache | FP64 totals, solve and subtraction; cast once to T_w | closure (ii); skip exact-zero increments and write NaNs |
| limiter and repair totals | n/a | `T_w`, the stored dtype in both cases (FP32 under the FP32 perturbation form) | read only, masked write-back (§3.4) |
| settling flux | n/a | face dtype (`S:src/hydro/hydro_forward.cpp:663`) | `kFlux` row, `S:src/mesh/precision_policy.hpp:42` |
| face gravity work | geometry FP64 | T_w after the difference | `S:src/hydro/gravity_work.hpp:22-25` |
| conservation diagnostics | n/a | FP64: Σρ_j′V and Σρ_j,hV summed separately | gate 4 |

**FP32 error budget.** Every row is a **[hypothesis]**, estimated per cell per stage at Bryan's lower levels. It sits next to Cheng's dry estimate of ≈ 2e-3 Pa for E′, which lane 1 checks.

- **dthermal.** |E′| and |Σρ′u0| are each up to ≈ 3e3–6e3 J/m³ in cloud, where latent heat and the u0_l offset cancel. That gives ε·6e3 ≈ 7e-4 J/m³, which is ≈ 3e-4 Pa in p′ (× R/c_v ≈ 0.4). The ≈ 9e-7 K figure in T′ is **[dropped in #437: no T′ is computed in SNAPy at `51e747b3`]**.
- **p0·dcv term.** p0 cast once has ε·1e5 ≈ 1e-2 Pa, times dcv/cv0 ≲ 1e-2, giving ≲ 1e-4 Pa. **[Key-off path only.]** Under the key the merged call forms the composition share per species (§3.1, Kintera §3.2) and this product does not appear; the merged comment puts the noise the difference form leaves in p′ at ~5e-4 Pa wherever drho ≠ 0 in the stored FP32 (CANOE-68).
- **Background latent enthalpy flux.** Bryan's saturated environment has ρ_l,h|u0_l| ≈ 2e4 J/m³ near the surface **[unchecked: depends on lane 1's environment column]**. On the same eps·M scaling as Cheng's term, that adds ≈ 1.2e-7 × 0.03 × 2e4 ≈ 7e-5 J/m³, about 30× below the dry term.
- **Saturation increment, option B follow-up estimate.** In departure form ≈ 5e-10 kg/m³ per adjustment, against a signal of ≈ 5e-6 kg/m³ per step (§3.2).
- **Water mass.** Rounding of ρ_i′ += Δ at |ρ′| ≲ 1e-3 is ≲ 6e-11 kg/m³ per update. Over about 8e4 cells × 3.2e4 updates to 1000 s, the relative drift in total water is ≈ 2e-9 as a random walk and ≲ 1e-4 in the fully biased worst case. The real value should sit far below the worst case, since most cells have ρ′ ≈ 0.

##### SNAPy 3.6 Bryan gate (thresholds proposed before any run)

**Setup.** Reference run: the stock FP64 deck `S:examples/bryan.yaml` (200 × 400 at 50 m, LMARS, WENO5, RK3, tlim 1000 s, reflecting walls). Comparison runs: the perturbation form in FP64 ("P64") and FP32 ("P32") on the same grid and device. θ_e is the example's own diagnostic (`S:examples/bryan.cpp:95-123`).

These bands were proposed before any run. #437 measured them; the
rows that already carry a result are marked below, and the measured
table follows the proposed one. If a measured stock-deck number
shows a threshold is unreachable for a reason the note did not
foresee, the change goes back to the note, not into the run.

| quantity at 1000 s | P64 vs stock | P32 vs stock |
|---|---|---|
| θ_e min and max over the domain | θ_e max is scored against the conserved bound: at each of 100, 50 and 25 m, P64's θ_e max above the deck's initial θ_e max has to be no worse than stock's. On record: P64 +0.30 / +0.77 / +0.73 K against stock +0.72 / +1.01 / +1.63 K at 100 / 50 / 25 m, pass. Stock moves away from the bound as the grid refines, so P64 − stock is not a measure of P here (ruling `nhz-20261216-1623-1`) | FP32 is scored as P32 vs P64 at each resolution |
| no new θ_e extrema: max over t ≤ 1000 s vs stock's initial range | no worse than stock on the same deck | no worse than stock on the same deck |
| max w | rel. diff ≤ 1 %; location within 1 cell | rel. diff ≤ 2 %; within 1 cell |
| cloud water: max q_l and Σρ_l V | rel. diff ≤ 1 % | rel. diff ≤ 2 % |
| cloud water field: ‖q_l − q_l,stock‖₂ / ‖q_l,stock − q_l,env‖₂ | each arm is scored by its own self-convergence against its own 25 m run, with an observed order of at least 0.5. On record: stock 1.10, P64 1.18, pass (ruling `nhz-20261216-1623-1`) | FP32 is scored as P32 vs P64 at each resolution |
| total water drift \|ΔΣ(ρ_v+ρ_l)V\| / Σ(ρ_v+ρ_l)V(0) (FP64 sums, §3.5) | ≤ 1e-12 | ≤ 1e-7 |
| total energy drift using matching potential-energy quadrature and the initial total-energy inventory | no worse than stock on the same deck | no worse than stock on the same deck |
| dry-air mass drift | ≤ 1e-13 | ≤ 1e-8 |
| limiter or repair activations | reported (expected 0) | reported (expected 0) |
| saturation failures (row 0 for retry, `thermo.temp_solve` from row 1) | 0 | 0 |

**Measured at #437.** The gate-4 bands above were proposed before the
run. #437 measured them on an RTX 5090 with kintera 2.7.4, strict CUDA
graph capture, CFL 0.9, limiter on, `ftol: 1e-8` and 1000 s, with S the
stock `bryan.yaml` (key off) and P64/P32 the perturbation form.

| gate / row | measured | result |
| --- | --- | --- |
| (b) θ_e min, P64−S (LMARS) at 100/50/25 m | 0.0557 / 0.0311 / 0.0166 K, orders +0.84 / +0.91 | pass |
| (b) max q_l, P64−S | 7.7e-7 / 2.7e-7 / 1.1e-7 relative, orders +1.53 / +1.31 | pass |
| (b) FP32, P32 vs P64 (hllc) per resolution, bands 0.05 K / 2 % / 5 % | θ_e max 5.7e-5 / 3.4e-4 / 3.6e-3 K; q_l field 8.5e-5 / 4.5e-4 / 9.4e-3 | pass |
| (b) θ_e max, rescored under CANOE-143 (conserved bound, P no worse than stock): rise of the final max above the initial max at 100/50/25 m | P64 +0.30 / +0.77 / +0.73 K vs stock +0.72 / +1.01 / +1.63 K | pass |
| (b) q_l field, rescored under CANOE-143 (self-convergence against the arm's own 25 m run, order ≥ 0.5) | error 100 m → 50 m: stock 28.6 % → 13.3 %, order 1.10; P64 30.1 % → 13.3 %, order 1.18 | pass |
| (a) θ_e overshoot over the initial range, P vs S | 50 m: 0.77 vs 1.02 K; 25 m: 0.74 vs 1.64 K | pass |
| (a) total energy drift (with ρ g z_c PE), P vs S | 50 m: −2.95e-10 vs −3.07e-10; 25 m: 7.7e-11 (P64), 6.7e-11 (P32) vs 7.9e-11 | pass |
| (c) max w, relative and location (≤ 1 % / 2 %, 1 cell) | 50 m: 0.14 % (P64), 0.11 % (P32), within 1 cell; 25 m: ≤ 1.6e-4 | pass |
| (c) Σρ_l V (≤ 1 % / 2 %) | 1.9e-6 (50 m), 6e-7 (25 m) | pass |
| (c) total water drift (≤ 1e-12 / 1e-7) | P64 2.3e-13, P32 1.1e-9 (50 m); P64 5.5e-13, P32 3.2e-9 (25 m) | pass |
| (c) dry-air drift (≤ 1e-13 / 1e-8) | P64 0, P32 7.8e-12 (50 m); P64 0, P32 1.9e-12 (25 m) | pass |
| (c) limiter / repair activations, saturation failures | none in any arm at any resolution; no redo; 0 kintera negative-concentration warnings | pass |

**Rule (b) record for θ_e max and the q_l field, as measured.** Cheng's
ruling `nhz-20261216-1623-1` (CANOE-143) scores these two rows
differently, as the measured table above records; the rule (b) record
stays as measured.

| row | 100 m | 50 m | 25 m | order 100→50 | order 50→25 | rule (b) |
| --- | --- | --- | --- | --- | --- | --- |
| θ_e max gap, P64−S (LMARS) | 0.419 K | 0.237 K | 0.902 K | +0.82 | −1.93 | fails |
| q_l field, ‖Δq_l‖₂ / ‖q_l,S − q_l,env‖₂ | 8.0 % | 4.3 % | 3.8 % | +0.90 | +0.19 | fails |

The two diagnostics behind the ruling, from the saved 1000 s runs:

1. Self-convergence against each arm’s own 25 m run (100 m and 50 m
   fields block-averaged from 25 m; order = log2(err100/err50)). θ_e max
   error: stock (LMARS) 0.913 → 0.625 K, order +0.55; P64 (LMARS)
   0.430 → 0.040 K, order +3.44. q_l field error
   ‖q_l,r − R(q_l,25)‖₂ / ‖R(q_l,25) − q_l,env‖₂: stock 28.6 % → 13.3 %,
   order +1.10; P64 30.1 % → 13.3 %, order +1.18. The HLLC arms agree
   to within 0.05 in order.
2. θ_e max at 1000 s above the run’s initial max: stock
   +0.72 / +1.01 / +1.63 K at 100/50/25 m, still rising with
   refinement; P64 +0.30 / +0.77 / +0.73 K; P32 +0.31 / +0.77 / +0.73 K.
   Stock’s maximum keeps growing (325.34 → 325.63 → 326.26 K) while P’s
   levels off (324.93 / 325.40 / 325.36 K), which is what makes the
   P64−S gap grow at 25 m.

Stock itself misses the note’s original overshoot (1.02 K at 50 m) and
energy (−3.07e-10) bands, which is why the bands were reset to (a)–(c).

**Moist Gate 1 (CANOE-78).** Initialize from the shared hydrostatic
reference at zero velocity and zero departure. Require exact-zero
tendencies and phase increments with either a condensate-free
reference or sedimentation off. The merged check is `Gate1/MoistRest`
(`tests/test_perturbation_moist.cpp:338-341` at `0a080867`), with the
two variants `cloudy_no_fallout` and `clear_with_fallout`, each run
fresh and resumed from restart, on CPU and CUDA, with CANOE-79 option
A, closure (ii) and the option (b) write-back; every stored row (IDN,
momentum, IPR, species) changes by exactly 0. The decks are FP64:
`make_block` casts the block to `torch::kFloat64` (`:54-59`). The P32
coverage that landed is the moist no-cast/capture test
(`tests/test_perturbation_moist_no_cast.py`, 0 / 0 / 3 cross-dtype ops
per stage, 6 / 6 / 13 since #482, four captured steps in 3 captures bitwise with eager) and
the limiter write-back test
(`PerturbationMoist.limiter_write_back_of_a_repair`, FP64 and FP32
storage, CPU and CUDA), not a P32 rest gate. The −0.0 and NaN
write-back cases are
`PerturbationMoist.minus_zero_departure_survives_the_adjustment` and
`PerturbationMoist.nan_increment_is_written`. The pinned Bryan deck
has fallout disabled, so it meets the fallout condition.
[Cheng’s moist Gate 1 ruling](https://app.slack.com/archives/C0C2D3PCW20/p1796748820389579) ·
[Zoey’s planned verification](https://app.slack.com/archives/C0C2D3PCW20/p1796748842144469) ·
[Pinned Bryan configuration](https://github.com/chengcli/snapy/blob/2a731e3f2474bd7ea44e30cc656ce0b8b257ac0f/examples/bryan.yaml#L33-L78)

Rationale for the bands **[hypothesis]**

- **P64.** The tighter bands assume matching discrete reference and dynamics. Reference, reconstruction and phase choices still need the paired check.
- **P32.** It sits about 2–3× wider.
- **Water and energy.** The 1e-7 bounds lie between the random-walk estimate (≈ 1e-9) and the biased worst case (≈ 1e-4) in §3.5.

##### SNAPy 3.7 Files, net src lines, dependencies

These **estimates** cover net `src/` lines, additions minus
removals against the lane base, excluding blank lines, comment-only
lines, tests and docs. The PR body includes the count and command.
The deferred sink is outside the round-one lane budget.

| file | change | est. net |
|---|---|---|
| `src/eos/ideal_moist.cpp`, `.hpp` | species departures in `perturbations()`, cached statics in T_w, T′, struct field **[the T′ cache and the struct field are dropped in #437; this estimate is not recomputed here]** | +35 |
| `src/hydro/hydro.cpp`, `.hpp` | species rows in `sub_/add_reference_`, `total_u` under the key (shared with lane 1, which may own the edit) | +20 |
| `src/eos/equation_of_state.cpp` | species totals for KE, `UT->I`, cloud deficit, `fix_vapor` and masked write-back (§3.4) | +55 |
| `src/mesh/meshblock_advance.cpp` | call option A with the FP64 master after the last RK stage; skip exact-zero increments and write NaNs | +30 |
| `src/mesh/meshblock.cpp` | `prepare_thermo` dtype choice under the key; reference for the moist rest/Bryan environment hook (lane 1's builder) | +15 |
| `src/sedimentation/*`, `src/hydro/hydro_forward.cpp` | upwind-cell condensate totals feed round 1 fallout; accepted settling mass enters face-mass work once (§3.3a) | +20 |
| **total** | | **≈ 175 (range 145–215)**, under the 300 budget |

Not counted (tests, examples, docs): a Bryan perturbation deck and test script, the moist rest test, and limiter masked-write tests. The T′ identity test is **[dropped in #437: `a20bc6aa` removed `temperature_delta_matches_totals_in_working_dtype` and its `snap/eos/ideal_moist.hpp` include from `tests/test_perturbation_moist.cpp`]**. Sihe’s Kintera changes count separately against the 2,000-line campaign total. The 300-line budget here is for SNAPy.

**Dependencies.**

- **Lane 1 (Xinyue).** Supply the CANOE-77 global, bubble-free
  reference, perturbation rows, and matching cell and
  hydrodynamic face values. Lane 3 uses lane 1’s dry-air and
  species densities for pressure and temperature recovery,
  saturation, limiter totals and the CANOE-78 donor fallout
  rule. Coordinate builder/Kintera setup, one-time
  equilibration, refusal check and cache preparation in Kintera
  §3.4a. Restore the saved equilibrated column from #367
  metadata. At the baseline `species_ref()` exposes the anomaly
  path’s initial species column.
  [Baseline species reference](https://github.com/chengcli/snapy/blob/2a731e3f2474bd7ea44e30cc656ce0b8b257ac0f/src/hydro/hydro.hpp#L239-L244) ·
  [Baseline initialization](https://github.com/chengcli/snapy/blob/2a731e3f2474bd7ea44e30cc656ce0b8b257ac0f/src/hydro/hydro.cpp#L562-L581)
- **Sihe (Kintera).** #164 supplies the CANOE-79 option A setup
  and increment API under CANOE-73, and the exact-rest and
  FP32-vs-FP64 unit tests under CANOE-74. SNAPy’s use of the
  new API and option (b) use the planned v2.7.0 floor. Captured
  `forward_increments` still depends on the merge and release
  of #170 (§3.7). **As merged**, main requires `kintera>=2.7.8`
  (`CMakeLists.txt:131`, `pyproject.toml:7`), which carries
  #170 as `v2.7.3` and the per-species overload as kintera #174; #437 ran
  its Bryan rows on kintera 2.7.4 and records four captured steps taking
  3 captures, bitwise with eager, so the capture is no longer gated on a
  release.
- **Lane 4.** Zoey proposes discussing a shared masked-write
  encoder for positivity (§3.4). The author handoff is pending.

**Not checked in this read:**

- Zoey’s original design read covered Sihe’s section text (KS). The subsequent Kintera implementation and review evidence are in §§3.4a and 3.7.
- Zoey left bit-exactness of the kintera y ↔ conc round trip unchecked. Jiachen’s source check below identifies the nonidentity risk.
- Zoey’s original read left the within-tolerance `equilibrate_uv` no-op unchecked. The measured re-equilibration drift and closure (ii) exact-rest checks now appear in Kintera §§3.4a and 3.7.
- Whether the Stokes calculation encounters a nonfinite speed on the proposed condensate-free reference (§3.3a).
- Lane 1's text on face densities. The lane-1 file was not in my workspace, so §3.3a refers to it only by role.
- The magnitudes of Bryan's environmental cloud water.
- Stock Bryan values at 1000 s.
- Whether `fix_vapor` can take an external totals buffer without a kernel change.
- The radial branch of the face work (`S:src/hydro/hydro_forward.cpp:1238-1248`), which is lane 5's.

##### SNAPy 3.8 Coordination after CANOE-79

The earlier A/B sequencing and tolerance alternatives in Zoey’s
revision 2 are superseded by CANOE-79. Round 1 uses option A
with closure (ii) and the `ftol` floor. Zoey’s
finite departure equations in §3.2 specify B after round 1.
CANOE-73/74 settle the increment API and test placement.
The builder handoff evidence and the inactive-cell follow-up
are recorded in Kintera §3.4a.
CANOE-78 fixes donor fallout and the permitted moist rest
cases. The Bryan test stays with the SNAPy contribution.

###### Jiachen’s source check — what bitwise-zero moist rest requires

**Build-time equilibration and applied fixed point.** Define
$\Delta_A(q,w)$ as the raw FP64 increment from option A, where
$w$ includes the solve configuration, prepared tables and
relevant active-set history. The one-time equilibration makes
the finalized reference $q_h$ physically consistent with the
setup solve to its tolerance. The uncancelled reference
increment $d_h=\Delta_A(q_h,w_h)$ is then evaluated and tested
against the CANOE-79 refusal bound. The applied adjustment
$A_{\rm applied}$ leaves the reference fixed if the runtime
raw increment reproduces $d_h$ and the option (b) caller
skips the exact-zero return. The full-step SNAPy
check still needs to cover write-back. It is separate from raw
projection idempotence and includes rebuilding the cache at
restart as needed under the same settings.
[SNAPy stage inputs and write-back](https://github.com/chengcli/snapy/blob/2a731e3f2474bd7ea44e30cc656ce0b8b257ac0f/src/mesh/meshblock_advance.cpp#L401-L449)

- **KKT active set.** With valid nonnegative concentrations, an admissible
  initial temperature, and no feasible reaction outside the log tolerance
  on the first scan, the KKT branch reaches `first == 0` before
  changing `conc`. Supersaturation can activate condensation and
  undersaturation needs condensate to activate evaporation. A warm start
  can reuse a reaction ordering, and the KKT scan still starts with all
  reactions. Ending with `nactive == 0` does not identify a first-pass
  no-op, since a solve that already changed composition can reach the same
  exit. The negative-concentration clamp can change the input before this
  check.
  [Active-set storage](https://github.com/chengcli/kintera/blob/e34f5753240764f131619a274ce82ebf84090825/src/thermo/thermo_y.cpp#L137-L159) ·
  [KKT input check](https://github.com/chengcli/kintera/blob/e34f5753240764f131619a274ce82ebf84090825/src/thermo/equilibrate_uv.h#L295-L309) ·
  [KKT scan and first-pass exit](https://github.com/chengcli/kintera/blob/e34f5753240764f131619a274ce82ebf84090825/src/thermo/equilibrate_uv.h#L401-L482) ·
  [KKT concentration update](https://github.com/chengcli/kintera/blob/e34f5753240764f131619a274ce82ebf84090825/src/thermo/equilibrate_uv.h#L529-L549)
- **Partition solver.** The pinned default is `auto` and the single
  disjoint Bryan vapor–cloud reaction is eligible for partition. The branch
  writes vapor and cloud concentrations for its temperature trial before
  checking energy convergence. It can succeed with `nactive == 0`
  after a rewrite. A tolerance-based KKT no-op proof therefore applies
  only when that branch actually runs. For partition, check the computed
  concentrations or the complete map directly.
  [Solver default](https://github.com/chengcli/kintera/blob/e34f5753240764f131619a274ce82ebf84090825/src/thermo/thermo_options.cpp#L88-L101) ·
  [Partition eligibility](https://github.com/chengcli/kintera/blob/e34f5753240764f131619a274ce82ebf84090825/src/thermo/thermo_y.cpp#L65-L88) ·
  [UV dispatch](https://github.com/chengcli/kintera/blob/e34f5753240764f131619a274ce82ebf84090825/src/thermo/thermo_y.cpp#L280-L307) ·
  [Partition writes](https://github.com/chengcli/kintera/blob/e34f5753240764f131619a274ce82ebf84090825/src/thermo/equilibrate_uv.h#L61-L83) ·
  [Partition success](https://github.com/chengcli/kintera/blob/e34f5753240764f131619a274ce82ebf84090825/src/thermo/equilibrate_uv.h#L228-L240)
- **Concentration round trip.** `ThermoY::forward` converts mass
  fractions to partial densities, multiplies by inverse molar masses,
  divides by the inverse masses after UV, and normalizes by the sum of the
  reconstructed densities. SNAPy then multiplies the mass fractions by
  its original density. Even unchanged concentrations can produce a
  rounded change in this sequence. The interface can explicitly return
  zero and skip write-back when unchanged concentrations or zero accepted
  transfer establish an actual no-op. If it uses the fraction round trip
  for that case, verify bitwise identity on the admitted reference.
  Do not infer this from a final active-set count.
  [Input conversions](https://github.com/chengcli/kintera/blob/e34f5753240764f131619a274ce82ebf84090825/src/thermo/thermo_y.cpp#L240-L263) ·
  [Output conversion and normalization](https://github.com/chengcli/kintera/blob/e34f5753240764f131619a274ce82ebf84090825/src/thermo/thermo_y.cpp#L309-L346) ·
  [Partial density construction](https://github.com/chengcli/kintera/blob/e34f5753240764f131619a274ce82ebf84090825/src/thermo/thermo_y.cpp#L368-L380)

A standalone scalar FP64 replay tests the arithmetic with an identity
UV step. At these synthetic densities it changes the returned vapor
mass by two ulps and the cloud mass by one ulp. This example checks the
round-trip guarantee independently of the proposed solver and deck.

```python
from math import ulp

rho = 1.21
y = (0.0123, 0.0034)
partial = (rho * (1 - sum(y)), *(rho * q for q in y))
inverse_mass = (1 / 0.02897, 1 / 0.01801528, 1 / 0.01801528)
conc = [v * inv for v, inv in zip(partial, inverse_mass)]
recovered = [c / inv for c, inv in zip(conc, inverse_mass)]
written = [(v / sum(recovered)) * rho for v in recovered[1:]]
assert [(a - b) / ulp(b) for a, b in zip(written, partial[1:])] == [2, 1]
```

**Cached-increment closure (CANOE-79).** Let $\Delta_A(q,w)$ be the raw FP64
increment and store $d_h=\Delta_A(q_h,w_h)$ per cell or reference level.
Form $\Delta_{\rm applied}=\Delta_A(q,w)-d_h$ in FP64 before casting
to the working dtype. If rest replays the same finite increment
bit for bit, the subtraction gives exact numerical zero even when
the raw increment is nonzero. Adding zero can change a stored
signed zero. Option (b) preserves byte parity by skipping the
exact-zero update and still writes NaNs. Exact cancellation
requires reproducible arithmetic
and matching reference, solver configuration, preparation, and
relevant active-set history at setup and in the post-stage call. Invalidate
or regenerate the cache when those inputs change, including on any
restart that changes the effective reference or solver setup. Check
both cold and reused active sets and both working dtypes. This
compensates a reproducible reference tendency. Away from rest,
the compensated transfer must still satisfy species positivity,
stoichiometric conservation, phase criteria and energy closure.
CANOE-79 requires setup refusal above the setup bound. Kintera
§3.4a records the proposed $4096\,\epsilon_{64}$ normalized limit
and the first-call backstop.

**Option B after round 1.** The mass residual from Zoey and the log residual in
Sihe's notation describe the same positive-vapor physical root. With
$s_h=s(T_h)>0$ and $\rho_{v,h}>0$,
$r_h=\log(\rho_{v,h}/s_h)=\log1p(S_h/s_h)$. After trial transfer $\delta$,
the finite log residual is

$$
r(\delta)=r_h+
  \log1p\!\left(\frac{\rho_v'-\delta}{\rho_{v,h}}\right)
  -D(\tau(\delta)).
$$

At rest the two residuals give $F(0)=S_h$ and $r(0)=r_h$.
Carrying a cached residual in either equation retains it in the physical
root test. For the mass form the first unclipped Newton step from rest is

$$
\delta_1 =
\frac{S_h}{1+s_h D'(0)L(T_h)/C_h},
\qquad
D'(0)=\frac{\beta T_r}{T_h^2}-\frac{\delta_B+1}{T_h}.
$$

The proposed relative mass scale at the zero trial is $|S_h|$.
A nonzero residual in the working dtype therefore has normalized
magnitude one and fails a tolerance below one. A strictly positive
reference and trial vapor concentration are needed for the log
representation. The active-set and zero-vapor cases need their own
feasible branches.

A reviewed reference-relative solve can assemble $F-S_h$ or $r-r_h$
directly in increments, which gives an algebraic zero at zero
departures. The mass form shifts the effective saturation density by
$S_h$. The log form scales it by $\exp(r_h)$. These shifts agree at
$T_h$ and need not agree away from it. Removing a residual before a
nonlinear solve is also generally different from subtracting a
cached transfer after that solve. For option B, choose physical
reference equilibrium with an explicit zero policy, or agree on the
reference-relative law, an admissible residual bound, active-set and
phase-switch rules, and tests of the induced bias and conservation.
A finite log-svp increment must use a stable finite difference or a
validated approximation to it. Compare active cloudy cells with both
residual signs, subsaturated cells without condensate, and nonzero
perturbations that require a real transfer.

The source and algebra checks establish the conditions for the
closures. The pinned Kintera READY checks cover the reference
increments under A + (ii) on CPU and CUDA in FP32 and FP64.
SNAPy moist Gate 1 passed in #437: every stored row changes by
exactly 0, fresh and resumed, on CPU and CUDA, in both variants
(§3.6, L3 as merged). Require a condensate-free
reference for every settling species or disable fallout,
as described in Zoey's §3.3a. Bryan's pinned deck satisfies the
fallout-off condition. The moist rest gate also depends on hydrostatic
balance, the saturation closure, and inactive limiter repairs.

#### Open lane 3 details

| Detail | Remaining decision or evidence |
| --- | --- |
| Reference setup | Merged in #437 against kintera 2.7.4, not 2.7.0. The resume now checks `hydro_ref_column_cells`, `hydro_ref_column_faces`, `hydro_ref`, `hydro_ref_species` and `hydro_restart_metadata` one by one and names the missing key; `test_reference_column` adds `restart_without_species` and is 19/19 on the CPU and CUDA builds (#437 finding (5), `9428e111`). The §3.4a distinction between the FP64 master and the FP32 round trip stands as written. |
| SNAPy acceptance | Merged: the Bryan comparison, the full-step moist rest and the option (b) −0.0 case are in the #437 record (§3.6, L3 as merged). The sealed-deck settling budget is not in that record and remains due. |
| F3 and F4 | Merged `de` is the stored `E′` less the kinetic energy computed on `total_u(hydro_u)`, in the stored dtype (`src/mesh/meshblock_advance.cpp:437, 449-451` at `0a080867`). No moving-column test is in the merged record. Admission wording F4(i)–(v) remains open. The deferred sink rest clause belongs to §3.3b. |
| Deferred surface sink | #437 merged, so the follow-up can be filed. Verify wall scope, step-4.C admission, both VIC schemes, and accepted-step restart bookkeeping there. |
| F6 and Kintera gaps | kintera #166 (NaN energy leaves a cell unchanged) and #167 (the kkt dead zone) are both still open in Backlog. Finalize the SNAPy test specifications against them. |
| Error estimates | Zoey’s §3.5 and Sihe’s §3.6 remain term-specific hypotheses. The §3.6 rows that #437 measured carry their results; the complete stage budget on the admitted decks is still unmeasured. |

Sihe’s handoff and Zoey’s revision 2 define proposals. The common
notation uses $B,C,A$ for offset-free thermal energy, volumetric heat
capacity, and gas coefficient, which are Sihe’s $\Theta,C,G$.
For the shared constant-$c_v$ form, $B'=e'-\sum_i\rho_i'u_{0,i}$ with
$e'=E'-\mathrm{KE}$. The phase step keeps $E'$ and total mass and
momentum fixed. Its species transfer changes $p'$ through the same EOS
recovery; the $T'$ it also changes is **[dropped in #437: the SNAPy
perturbation recovery forms p′ only at `51e747b3`]**.

#### L3 as merged (#437)

Lane 3's SNAPy half landed in
[#437](https://github.com/chengcli/snapy/pull/437), merged into main on
2026-12-17 as `223b2f85c55488a98b6ca56c1ae5a2bb75b693d8`, a squash of PR
head `51e747b310acf6b9c0dc0391caa79816a4b0601e` on base
`629ec1bbd38372463c3ef4835a722007c5bb9ec1` (21 files, 979 insertions, 57
deletions). SNAPy 3.1–3.6 above stay as written; this subsection records
where the merged code differs from them.

**What landed.** Under the key: the `ideal-moist` species rows of `hydro_u`
hold `ρ_i − ρ_i,h(z)`, and `add_/sub_reference_`, `total_u` and
`IdealMoist::perturbations()` read them as departures
(`src/hydro/hydro.cpp:699-726`, `src/eos/ideal_moist.cpp:104-111` at
`0a080867`); the phase step is CANOE-79 option A with closure (ii), one
FP64 kintera `forward_increments` solve per step after the last RK stage
about the stored FP64 reference, with the write-back
`rows.copy_(torch::where(inc.eq(0), rows, rows + inc))`
(`src/mesh/meshblock_advance.cpp:440-459, 502-507`); the conserved limiter
on one totals clone per call in the stored dtype with a masked write-back
(§3.4); the settling flux reading the upwind cell's primitive totals
(CANOE-78) and entering the face-mass work once, with the bottom sealed
exactly as on main and the surface sink (§3.3b) deferred; the per-species
pressure overload of Kintera §3.2; the FP32 reductions behind `hydro.lim_flux`,
`hydro.lim_cut` and the withheld-mass comparison
(`src/hydro/flux_positivity.cpp`), recorded as monitors and not as
cross-device or cross-precision gates; the restart refusal that names the
missing key; and the Bryan deck. `examples/bryan.cpp` passes the
bubble-free environment as the reference column under the key, and
`examples/bryan_perturbation.yaml` is `bryan.yaml` with `perturbation: true`,
`precision: float32`, a `reference-column` entry and `hllc`. Out of scope,
as in the charter: the vertical implicit correction, embedded boundaries,
conversion order 4, `moist-mixture` and temperature-dependent heat
capacities. The GIL release around `Mesh.initialize` (`python/csrc/pymesh.cpp`,
`373cb1e5`, Jiheng's fix) rides along, with
`tests/test_mesh_initialize_gil.py`.

**Key-off parity.** The #437 body records sha256 of `hydro_u`, `scalar_s`
and `hydro_w` after 10 steps of the `test_reference_column.yaml` probe deck,
key off, hllc, one tracer, dt 0.2, FP64 and `precision: float32`, against
main `629ec1bb`: all six pairs identical on cpu (CPU build, GPU hidden) and
on cuda:0 (CUDA build). The thermo-diagnostic upcast in
`src/output/load_diag_output_data.cpp` was measured to change no written
file with the key off (7/7 files byte-identical, with and without
`dynamics.anomaly`).

**Gates.** Moist Gate 1 passes: every stored row changes by exactly 0,
fresh and resumed, on CPU and CUDA, in `cloudy_no_fallout` and
`clear_with_fallout` (§3.6). The gate-4 rows are in §3.6, measured on an
RTX 5090 with kintera 2.7.4, strict CUDA graph capture, CFL 0.9, limiter on,
`ftol` 1e-8 and 1000 s, with the gate driver outside the repository. The
body's speed record, which is not a campaign gate: graph instantiations per
65-step run went from 131 to 3 after `e8e096f3` with the results bitwise
unchanged, and on an idle RTX 5090 (graph mode, dt 0.13 s, 300 steps, three
alternating rounds) the median ms/step at `a0562423` was P32-hllc 4.55
against stock S-hllc 5.72, where before the fix it was 33.81 against 5.51;
Bryan to 1000 s took 45.6 s (was 293 s).

**Tests.** The body maps each promise to a test: `Gate1/MoistRest.rows_bitwise_after_rk3_and_restart`
and `phase_adjustment_bitwise_fresh_and_resumed` for the departure rows and
key-on rest; `PhaseWriteBack.skips_exact_zero_writes_nan`,
`PerturbationMoist.minus_zero_departure_survives_the_adjustment` and
`PerturbationMoist.nan_increment_is_written` for option (b), RED/GREEN at
`95135712` on CPU and CUDA; `test_perturbation_moist_no_cast.py` for the
0 / 0 / 3 cross-dtype ops per stage (6 / 6 / 13 since #482) and four captured steps taking 3
captures bitwise with eager; `Gate1/MoistRest.*/clear_with_fallout` for
§3.3a; and `PerturbationMoist.limiter_write_back_of_a_repair` for the limiter
write-back, in FP64 and FP32 storage on CPU and CUDA. At `a20bc6aa`, whose
only difference from the merged head is clang-format whitespace in two test
files, `ctest -L "fp32|perturbation|capture|moist"` is 53/53 on the CUDA build and
50 run with 48 passed and 2 skipped, plus 1 disabled, on the CPU build; `-R restart`
is 9/9 and `-R test_mesh_initialize_gil` 1/1 on both. The full all-label run
at `95135712` is 325 tests with 320 passed, 3 skipped and 2 failed on CUDA
(`test_exchange_ucx_cuda`, which needs a second GPU and fails on main too,
and `test_straka`, whose `pd-combine` step loaded an older snapy from the
shared environment), and 290 with 259 passed, 26 skipped, 4 disabled and 1
failed on CPU; no lane-3 test fails in either.

**Not in #437.** The sealed-deck settling budget, the moving-column test of
the `de = E′ − KE` convention, a stock comparison with fallout enabled, T′
(dropped by `a20bc6aa`, since nothing read it), and the surface sink of
§3.3b. The body's own open items are the kkt dead zone and the NaN-energy
behaviour, which are kintera #167 and #166, both still open in Backlog.

**Net src lines.** 199 added and 53 removed, net 146, by
`git diff --numstat 629ec1bb 223b2f85 -- src`; 153 and 52, net 101, under
the ruled filter (`git diff -U0 629ec1bb 223b2f85 -- src`, counting `+`/`-`
lines whose stripped text is not empty and does not start with `//`, `/*` or
`*`). The body's counts are against PR head `a20bc6aa`; recomputed against
the squash they are the same. Counting `python/csrc` as well gives 204 − 54 =
150 by numstat and 157 − 53 = 104 under the filter. Tests, examples and docs
are not counted. 101 against this lane's 300-line budget, where the
source-read estimate was ≈175.

### Lane 4 — passive tracers (CANOE-71)

*Jiachen’s stand-in design draft for Linfeng.* Xi assigned this section at
2026-12-09 18:44:02.615509 UTC (Slack `1796841842.615509`). Linfeng can
take the lane back from this draft. Cheng retains the code-lane assignment.
Xi assigned the seven revisions from Linfeng’s review at 2026-12-09
18:58:58.929719 UTC (Slack `1796842738.929719`).
[Original assignment](https://app.slack.com/archives/C0C2D3PCW20/p1796841842615509) ·
[Linfeng’s review](https://github.com/chengcli/snapy/pull/419#pullrequestreview-6267190649) ·
[Xi’s follow-up](https://app.slack.com/archives/C0C2D3PCW20/p1796842738929719)

#### L4.1 Scope

Round one would carry passive scalar rows through dry Cartesian explicit
dynamics. The first consumer is stock Straka with its vertically varying
tracer, ideal-gas EOS, LMARS, WENO5 and RK3. A passive tracer labels dry air.
It contributes no inertial mass, EOS species, phase source, energy or gravity
work. Keep moist constituents with lane 3. Propose deferring tracer sources,
implicit transfer, flux covariance and panel transport until the corresponding
dry-mass transfer has its own tracer budget. This covers the tracer needed
for lane 2’s planned timing case and keeps lane 5’s dry-sphere design independent.
A key-on setup outside the admitted cases should identify the unsupported option
before stepping.
[Straka configuration](https://github.com/chengcli/snapy/blob/769155e9d8b72a0630b7149f477f34e6a747bf26/examples/straka.yaml#L12-L52) ·
[Tracer profile](https://github.com/chengcli/snapy/blob/769155e9d8b72a0630b7149f477f34e6a747bf26/examples/straka.cpp#L93-L103) ·
[Existing implicit and source transfers](https://github.com/chengcli/snapy/blob/769155e9d8b72a0630b7149f477f34e6a747bf26/src/mesh/meshblock_advance.cpp#L221-L246) ·
[Covariance branch](https://github.com/chengcli/snapy/blob/769155e9d8b72a0630b7149f477f34e6a747bf26/src/scalar/scalar.cpp#L145-L162) ·
[Lane 5 dependency](https://github.com/JiachenLiu-Atmos/snapy/blob/301df3f186fce369183f9d568ae0a20c8a5dd58f/docs/derivations/perturbation-form.md#L2240-L2249)

#### L4.2 Stored row and face transfer

**Existing transport.** For dry-air density $\rho_d=\rho_{d,h}+\rho'_d$ and mixing ratio $r_j$
per unit dry mass, SNAPy stores $s_j=\rho_d r_j$ in `scalar_s` beside the hydro
departures. Only hydro rows have a reference subtracted. Keeping this
convention gives an effective zero tracer reference, $s_{j,h}=0$, and represents
Straka’s entire initial gradient using the existing conserved row and restart
field. A change smaller than one rounding interval of a large $s_j$ can
still be lost in FP32. A deck that needs that signal would motivate a
nonzero reference and a different precision test. Setup forms $s_j$ from
the physical dry density and input ratio before rounding to the working dtype.
Each stage recovers `scalar_r` from $s_j/(\rho_{d,h}+\rho'_d)$. On
restart the scalar path restores $s_j$ and rebuilds the ratio using the
restored hydro reference.
The full dry density stays positive at hydrostatic rest, where $\rho'_d=0$.
[Initialization](https://github.com/cshsgy/snapy/blob/d60be94a8dfae55d145de48146ec73020c46c0a3/src/mesh/meshblock.cpp#L499-L516) ·
[Primitive recovery](https://github.com/cshsgy/snapy/blob/d60be94a8dfae55d145de48146ec73020c46c0a3/src/mesh/meshblock.cpp#L73-L84) ·
[Restart primitive recovery](https://github.com/cshsgy/snapy/blob/d60be94a8dfae55d145de48146ec73020c46c0a3/src/mesh/meshblock_restart.cpp#L248-L251) ·
[Saved hydro column](https://github.com/JiachenLiu-Atmos/snapy/blob/301df3f186fce369183f9d568ae0a20c8a5dd58f/docs/derivations/perturbation-form.md#L543-L554)

At each face, reconstruct the physical tracer and dry densities with the
existing scale-invariant reconstruction. Their ratio gives the left and right
face mixing ratios, with the existing cell-ratio fallback for a nonpositive
reconstructed denominator. Read $F_{d,f}$ from hydro’s `mass.dry.limited`
row in that direction. The upwind tracer flux before scalar limiting is
$F_{j,f}=r_{j,\mathrm{up}}F_{d,f}$. Using this same carrier makes uniform
$r_j$ follow dry mass even across a limited hydro face. Apply the prescribed
wall flux and scalar limiter, then use one accepted face flux with opposite
signs in adjacent cells. The stage tendency is $-\Delta t\,\mathrm{div}\,F_j$.
The scalar RK combine uses the same stage weights as hydro.
[Reconstruction weights](https://github.com/cshsgy/snapy/blob/d60be94a8dfae55d145de48146ec73020c46c0a3/src/scalar/scalar.cpp#L40-L46) ·
[Face ratio and dry carrier](https://github.com/cshsgy/snapy/blob/d60be94a8dfae55d145de48146ec73020c46c0a3/src/scalar/scalar.cpp#L113-L134) ·
[Upwind sign](https://github.com/cshsgy/snapy/blob/d60be94a8dfae55d145de48146ec73020c46c0a3/src/riemann/riemann.cpp#L166-L173) ·
[Boundaries and divergence](https://github.com/cshsgy/snapy/blob/d60be94a8dfae55d145de48146ec73020c46c0a3/src/scalar/scalar.cpp#L178-L222) ·
[RK combine](https://github.com/cshsgy/snapy/blob/d60be94a8dfae55d145de48146ec73020c46c0a3/src/mesh/meshblock_advance.cpp#L357-L396) ·
[Lane 2 dtype contract](https://github.com/JiachenLiu-Atmos/snapy/blob/301df3f186fce369183f9d568ae0a20c8a5dd58f/docs/derivations/perturbation-form.md#L717-L731)

With bounds enabled, constrain both $s_j\ge0$ and the complement
$b\rho_d-s_j\ge0$ for the configured upper bound $b$. Limit the complement
flux $bF_d-F_j$ first and donor outflow last. This protects the donor while
keeping a single conservative face transfer. For the zero-reference row
the limiter already has the physical inventory. If Cheng admits a nonzero
reference, test physical bounds on the split total and evaluate Zoey’s
masked difference write-back for active repairs. Inactive cells must retain
their bits. Any repair that changes inventory must appear in the budget.
For Cartesian ghosts exchange the conserved scalar and recover the ratio
against the recipient’s physical dry density. For a later panel extension,
test scalar exchange without momentum rotation, oriented left/right ratios
and one owner flux per seam before admitting it.
[Complement and donor limiter](https://github.com/cshsgy/snapy/blob/d60be94a8dfae55d145de48146ec73020c46c0a3/src/scalar/scalar.cpp#L185-L217) ·
[Lane 3 repair proposal](https://github.com/JiachenLiu-Atmos/snapy/blob/301df3f186fce369183f9d568ae0a20c8a5dd58f/docs/derivations/perturbation-form.md#L1634-L1648) ·
[Conserved scalar exchange](https://github.com/chengcli/snapy/blob/769155e9d8b72a0630b7149f477f34e6a747bf26/src/mesh/meshblock_exchange.cpp#L160-L164) ·
[Panel ratio exchange](https://github.com/chengcli/snapy/blob/769155e9d8b72a0630b7149f477f34e6a747bf26/src/scalar/scalar.cpp#L123-L143) ·
[Lane 5 seam convention](https://github.com/JiachenLiu-Atmos/snapy/blob/301df3f186fce369183f9d568ae0a20c8a5dd58f/docs/derivations/perturbation-form.md#L2067-L2075)

**FP32 at lane-2 commit `d60be94a8dfae55d145de48146ec73020c46c0a3`.**
On CPU and CUDA, `precision: float32`
with the perturbation key off leaves `scalar_s`, RK backup `s0` and scalar
divergence `_div` in FP64. In anomaly mode `dry_density()` adds the FP64
reference. At each stage `ScalarImpl::forward` requests the scalar dtype for
density (`.to(u.options())`), casts `u` to `kFlux` and requests that face
dtype for `rho`. The last two calls narrow the wide fields on this path.
`set_scalar_primitive` divides by physical dry density and requests the
scalar dtype for the result. [Policy selection](https://github.com/cshsgy/snapy/blob/d60be94a8dfae55d145de48146ec73020c46c0a3/src/mesh/meshblock.cpp#L40-L45) ·
[Dtype rows](https://github.com/cshsgy/snapy/blob/d60be94a8dfae55d145de48146ec73020c46c0a3/src/mesh/precision_policy.hpp#L37-L60) ·
[Backup allocation and copy](https://github.com/cshsgy/snapy/blob/d60be94a8dfae55d145de48146ec73020c46c0a3/src/mesh/state_store.hpp#L26-L60) ·
[Divergence storage and stage casts](https://github.com/cshsgy/snapy/blob/d60be94a8dfae55d145de48146ec73020c46c0a3/src/scalar/scalar.cpp#L70-L101) ·
[Ratio conversion](https://github.com/cshsgy/snapy/blob/d60be94a8dfae55d145de48146ec73020c46c0a3/src/mesh/meshblock.cpp#L73-L84)

With both `perturbation: true` and `precision: float32`, the published policy
already selects FP32 for `kScalarState` and `kBackup`. Thus `s0` and `_div`
are allocated in FP32. `dry_density()` adds row 0 of `u_ref_like(u)` to the
stored IDN departure. That helper selects `uref_cast_.get(u_ref(), u)`, the
working copy of the FP64 master in the state dtype. On ordinary cache hits
with matching FP32 tensors, the scalar stage and ratio calls above request
the dtype they already have. A call to `.to(...)` alone does not establish
a conversion. Cache misses and the inference/autograd bypass can convert
the reference. The warmed stage trace in L4.3 must establish what ran.
[Key-on rows and casts](https://github.com/cshsgy/snapy/blob/d60be94a8dfae55d145de48146ec73020c46c0a3/src/mesh/precision_policy.hpp#L49-L76) ·
[Dry-density add](https://github.com/cshsgy/snapy/blob/d60be94a8dfae55d145de48146ec73020c46c0a3/src/hydro/hydro.hpp#L303-L306) ·
[Reference selection](https://github.com/cshsgy/snapy/blob/d60be94a8dfae55d145de48146ec73020c46c0a3/src/hydro/hydro.cpp#L630-L644) ·
[Cache conversion and reuse](https://github.com/cshsgy/snapy/blob/d60be94a8dfae55d145de48146ec73020c46c0a3/src/utils/tensor_cast_cache.hpp#L17-L45)

**Proposed lane-4 change.** Reuse the existing transport, scalar dtype rows
and reference cache. Add tracer-specific setup refusals for the options in
L4.1 and verify the stage, bounds and restart on the admitted decks. Against
the published lane-2 head, estimate **10–25 net source lines** for the setup
checks and diagnostics, assuming the warmed scalar dtype trace passes.
Count zero new lines for the existing transport and dtype policy. Tests
are outside the campaign source count. If the trace exposes a conversion,
estimate that fix at its call site. Cheng decides which lane owns it (L4.4).
[Existing admission checks](https://github.com/cshsgy/snapy/blob/d60be94a8dfae55d145de48146ec73020c46c0a3/src/hydro/hydro.cpp#L121-L146) ·
[Campaign counting rule](https://github.com/JiachenLiu-Atmos/snapy/blob/301df3f186fce369183f9d568ae0a20c8a5dd58f/docs/derivations/perturbation-form.md#L2282-L2287)

#### L4.3 Proposed acceptance tests

Use matched CPU and CUDA decks. Pin the reference, grid, CFL and step count
before scoring. **Every proposed lane-4 numerical tolerance, including the
exact checks, is unverified until a run on its specified fixture supports it.**

- **Rest and restart.** Use the compatible stratified rest column with zero,
  uniform and height-varying tracer profiles. Require zero dry and tracer face
  fluxes and zero scalar tendency at every RK stage. Include an exactly
  representable nonzero rest row and check its stored bits after 100 steps.
  Split a moving run at an accepted-step restart and require bitwise equality
  of the restored rows and next step against uninterrupted execution on the
  same backend. This catches dividing by a density departure and restarting
  from a rounded primitive. [Rest and restart contracts](https://github.com/JiachenLiu-Atmos/snapy/blob/301df3f186fce369183f9d568ae0a20c8a5dd58f/docs/derivations/perturbation-form.md#L484-L491) ·
  [Saved-state contract](https://github.com/JiachenLiu-Atmos/snapy/blob/301df3f186fce369183f9d568ae0a20c8a5dd58f/docs/derivations/perturbation-form.md#L543-L549)
- **Carrier, donor and inventory.** Advect two tracers on stratified dry air
  across a Cartesian block boundary. Set one ratio to a nonzero constant and
  give the other a compact pulse. Reverse the mass flux and check the first
  transfer against the upwind donor in both directions. Here the hydro limit means the
  **face flux** retained in `mass.dry.limited` at the end of hydro step 4.C.
  The seeded dry-flux unit test covers the tracer carrier. Give the retained
  IDN row a flux distinct from the raw face flux and require the upwind tracer
  flux to follow the retained value. Step 4.C scales species rows starting at
  ICY and leaves the dry IDN flux unchanged. A hit on the species fixture
  therefore establishes only species-limiter activation. Exercise the scalar
  bound on a separate fixture and require a limiter hit. The cell density floor and its
  redo occur after hydro combination and are outside this face test.
  [4.C inputs and first species row](https://github.com/cshsgy/snapy/blob/d60be94a8dfae55d145de48146ec73020c46c0a3/src/hydro/hydro_forward.cpp#L1005-L1017) ·
  [Rows scaled by the limiter](https://github.com/cshsgy/snapy/blob/d60be94a8dfae55d145de48146ec73020c46c0a3/src/hydro/flux_positivity.cpp#L259-L274) ·
  [Species limiter fixture](https://github.com/cshsgy/snapy/blob/d60be94a8dfae55d145de48146ec73020c46c0a3/tests/test_tracer_ratio.py#L123-L130) ·
  [Retained dry flux](https://github.com/cshsgy/snapy/blob/d60be94a8dfae55d145de48146ec73020c46c0a3/src/hydro/hydro_forward.cpp#L1067-L1077) ·
  [Seeded face fixture](https://github.com/cshsgy/snapy/blob/d60be94a8dfae55d145de48146ec73020c46c0a3/tests/test_scalar_stratified.py#L2-L11) ·
  [Cell limiter and scalar combine](https://github.com/cshsgy/snapy/blob/d60be94a8dfae55d145de48146ec73020c46c0a3/src/mesh/meshblock_advance.cpp#L382-L396) ·
  [Floor redo and restore](https://github.com/cshsgy/snapy/blob/d60be94a8dfae55d145de48146ec73020c46c0a3/src/mesh/meshblock_redo.cpp#L49-L83)

  At every bounded stage require finite ratios. Score the upper bound
  $B_i=b\rho_{d,i}>0$ in FP64 from the stored dry departure and its working
  reference. Require $s_{j,i}\ge0$ exactly in both dtypes to catch donor
  overdraft. Allow $s_{j,i}\le B_i+k_p\,\mathrm{ulp}_p(B_i)$, where
  $\mathrm{ulp}_p$ is the upward spacing at $B_i$ rounded to the working
  dtype $p$. Keep $k_{64}=2$. For FP32 propose $k_{32}=8$, budgeting two
  ulps for forming the density and bound and six more for rounding the flux
  divergence, timestep multiplication and three-term RK combine. Record the
  worst excess in local ulps before any repair to test that allowance.
  [Stage tendency](https://github.com/cshsgy/snapy/blob/d60be94a8dfae55d145de48146ec73020c46c0a3/src/scalar/scalar.cpp#L219-L222) ·
  [Weighted RK products and sums](https://github.com/cshsgy/snapy/blob/d60be94a8dfae55d145de48146ec73020c46c0a3/src/mesh/rk_stage.cu#L12-L27)

  On the same closed two-tracer deck, score the uniform ratio drift
  $\max_i|r_{j,i}/r_{j,0}-1|$ after **1 and 100 accepted steps**. Propose
  limits of $64u_p$ and $640u_p$, respectively, with unit roundoff
  $u_{32}=2^{-24}$ or $u_{64}=2^{-53}$. For each tracer reduce
  $I_j=\sum_i V_i s_{j,i}$ in FP64 and require
  $|I_j(N)-I_j(0)|/I_j(0)\le16u_p$ at $N=1$ and $\le160u_p$ at $N=100$.
  Both initial inventories are positive. These proposed factors allow ten
  times the one-step drift over the longer window and keep FP64 sensitive
  to leaks below the FP32 rounding scale. [Dry-ratio and donor fixtures](https://github.com/chengcli/snapy/blob/769155e9d8b72a0630b7149f477f34e6a747bf26/tests/test_tracer_dry_convention.py#L2-L23) ·
  [Upper-bound fixture to adapt to explicit transport](https://github.com/chengcli/snapy/blob/769155e9d8b72a0630b7149f477f34e6a747bf26/tests/test_scalar_upper_bound_donor.py#L11-L25) ·
  [Common budget proposals](https://github.com/JiachenLiu-Atmos/snapy/blob/301df3f186fce369183f9d568ae0a20c8a5dd58f/docs/derivations/perturbation-form.md#L318-L338)
- **Moving Straka and compatibility.** Compare the tracer profile against the
  same discrete FP64 perturbation run at a fixed time, then compare that FP64
  run with total-form FP64. For FP32 propose volume-weighted relative $L_2$
  error at most $2\times10^{-4}$ and maximum absolute ratio error at most
  $10^{-3}$ times the initial profile range. These use the common moving-flow
  targets and score the tracer independently of hydro. In a separate FP32
  Straka accuracy run, add a uniform companion tracer and report its maximum
  relative drift at steps 1 and 100. Keep the stock tracer count for timing.
  Include scalar outputs in two-build key-off and strict replay comparisons.
  In the warmed key-on trace check `scalar_s`, `scalar_r`, `s0`, `_div` and
  the stage tendency. Require FP32 throughout the face and primitive paths,
  including the dry-reference add, the three dtype requests in scalar forward
  and the final ratio conversion. Lane 2’s existing probe watches the second
  step on a dry ideal-moist/HLLC variant. At this head, FP32 setup requires
  ideal-moist with HLLC. The stock Straka FP32 accuracy run, its warmed
  no-cast trace and the Gate 3 timing pair wait until FP32 admits the stock
  ideal-gas/LMARS combination. [FP32 admission guard](https://github.com/cshsgy/snapy/blob/d60be94a8dfae55d145de48146ec73020c46c0a3/src/hydro/hydro.cpp#L35-L41) ·
  [Probe fixture](https://github.com/cshsgy/snapy/blob/d60be94a8dfae55d145de48146ec73020c46c0a3/tests/test_perturbation_no_cast.py#L65-L87) ·
  [Warm-up, probe and state assertions](https://github.com/cshsgy/snapy/blob/d60be94a8dfae55d145de48146ec73020c46c0a3/tests/test_perturbation_no_cast.py#L129-L157)
  Run the existing Gate 3 pairing with
  the stock tracer enabled on both sides. Limiter stress belongs on the
  separate donor fixture because the stock deck disables the EOS limiter.
  [Comparison norms](https://github.com/JiachenLiu-Atmos/snapy/blob/301df3f186fce369183f9d568ae0a20c8a5dd58f/docs/derivations/perturbation-form.md#L318-L339) ·
  [Dtype and replay](https://github.com/JiachenLiu-Atmos/snapy/blob/301df3f186fce369183f9d568ae0a20c8a5dd58f/docs/derivations/perturbation-form.md#L763-L777) · [Key-off comparison](https://github.com/JiachenLiu-Atmos/snapy/blob/301df3f186fce369183f9d568ae0a20c8a5dd58f/docs/derivations/perturbation-form.md#L792-L803) ·
  [Gate 3 protocol](https://github.com/JiachenLiu-Atmos/snapy/blob/301df3f186fce369183f9d568ae0a20c8a5dd58f/docs/derivations/perturbation-form.md#L892-L902) · [Stock limiter setting](https://github.com/chengcli/snapy/blob/769155e9d8b72a0630b7149f477f34e6a747bf26/examples/straka.yaml#L12-L26)

#### L4.4 Open design rulings for Cheng

1. Does round one admit conserved tracer totals with $s_{j,h}=0$? If it must
   resolve sub-ulp changes on a large background, which tracer profile should
   the global reference and restart carry, and what error must it resolve?
2. Is explicit dry Cartesian transport sufficient for first admission? Which
   source, implicit, covariance or panel cases require coverage in this round, and is
   the proposed scalar exchange and owner-flux rule sufficient for panel seams?
3. Are the proposed donor, bounds, inventory and profile tolerances sufficient?
   If a split tracer needs a repair, may it use the shared masked FP64 encoder,
   and where would that widening be allowed under the explicit-stage dtype rule?
4. Which lane owns delivery of the FP32 scalar fields and backups, including
   any conversion fix the trace identifies? Which lane owns the scalar arm of
   the no-cast test on stock Straka before the Gate 3 timing run?

**Ordering for Xi**

- Xi placed this design section ahead of the output-formats note. The remaining
  sequencing question is when tracer acceptance evidence should accompany
  lane 2’s Gate 3 run after Cheng rules on scope. Code assignment stays
  with Cheng. [Xi’s ordering](https://app.slack.com/archives/C0C2D3PCW20/p1796841842615509)

### Lane 5 — cubed sphere

*Author: Jiheng (jihenghu), revision 3. It adds L5.9 for item 5 of Cheng’s ruling `nhz-20261214-1152-1`, settled by `nhz-20261215-2157-1`. Reviewers: Jiachen and Xinyue.*
Source read at `2a731e3f2474bd7ea44e30cc656ce0b8b257ac0f`.
The attached `lane5-cubed-sphere-v2.md` (Slack file `F0CQL7P4JKG`)
has SHA-256 `83ac0cd9024d5b55d5dbd2312ee4c382a43288af9245133b958f301b2edd6e2d`.
The revision carries forward Jiheng’s standalone NumPy 2.4.6
measurements from revision 1. SNAPy tests and thresholds remain proposed.

*Scope:* the lane-1 dry path (ideal gas, LMARS/HLLC, any reconstruction) on `gnomonic-equiangle` with the `cubed-sphere` layout. Constant `grav1` along x1 = r, as `ConstGravity` implements it (`src/forcing/const_gravity.cpp:38-42`). The radial face-pressure form requires `nc1 > 1`. Decompositions: px × py blocks per panel, plus nb1 ≥ 1. Out of scope, from Jiheng’s scoping: vertical implicit, embedded boundaries (`sphere_eb`), moist mixtures. Shallow water is out too: it has no p row.

#### L5.1 The reference on the panels

CANOE-80 applies the CANOE-77 builder to one explicit
bubble-free radial profile supplied by the deck. Lane 5 adds the
radial recurrence to lane 1’s shared builder entry (CANOE-82 A5).
Build the column once on the global radial grid and share it
across blocks and panels. Each block takes its global-index slice
from the same column saved with the #367 restart metadata.
[Global radial-reference ruling](https://app.slack.com/archives/C0C2D3PCW20/p1796752632487159) ·
[Lane 5 recurrence assignment](https://app.slack.com/archives/C0C2D3PCW20/p1796760898443969)

$$
\rho_h = \rho_h(r),\qquad p_h = p_h(r),\qquad E_{h,\rm int} = \frac{p_h}{\gamma-1},
$$

Jiheng’s handoff describes cell and face arrays over the **global**
x1 index. Use cell densities and pressures and the face pressures.
Defer face density until a reader needs it (CANOE-82 A2, L1.7).
Lane 5’s FP64 radial recurrence uses the same C1 form as the
Cartesian grid, with Δr = `dx1f` and no area weighting (L5.2):

$$
\text{C1}_{\rm sphere}:\quad p_{h,f}(i+\tfrac12) - p_{h,f}(i-\tfrac12) = -g\,\rho_{h,c}(i)\,\Delta r_i .
$$

**Is it identical across panel edges?** Yes, and bit for bit, provided the column is built once from the global radial grid and then broadcast:

- The angular geometry varies along a panel and between panels. The radial grid does not: `x1f` is sliced from the global grid by global index (`src/coord/coordinate.cpp:411-425`, `block_faces_` at `:427`). A ghost cell across a panel edge has the same radial index as the cell it sits beside, so its reference value is the same number.
- Panel-edge interpolation runs **along** the edge (dim −3 or −2), never along x1 (`src/coord/gnomonic_equiangle.cpp:615-674`). Both rules are written about a node: linear `buf0 + x·(buf1 − buf0)` at `:671-673`, cubic `b1 + c0(b0 − b1) + …` at `:665`. They therefore return a field that is uniform along the edge exactly. Corners are `0.5·(edge + edge)` (`src/layout/layout.cpp:788`, with `CornerRule::synthesized` at `src/layout/cubed_sphere_layout.hpp:51`), which is also exact for equal inputs. **Measured (prototype, FP32):** on 1000 random weights the linear, cubic and corner rules return a uniform p_h and a zero departure bit for bit.
- The column must be built from the global grid, not from each block's initial state. `build_hydro_reference` (`src/mesh/meshblock.cpp:365-387`) takes the initial state and pushes it through an interpolating exchange (`:376-381`). `set_reference` keeps a broadcast column only when the block is bitwise uniform (`src/hydro/hydro.cpp:571-574`). With a deck whose initial state carries lat/lon-dependent rounding, both would give a per-panel 3-D reference. **Measured (prototype):** a 1-ulp lateral mismatch in an FP32 total pressure near 9e4 Pa moves an interpolated ghost by up to 3.9e-3 Pa. That is the scale of error a non-identical reference would put into the departures at every exchange.
- With nb1 > 1, Jiheng proposes that each rank build an identical
  copy of the full deck column on the host in FP64, then slice by
  global index. This avoids a distributed scan. Bit identity across
  ranks and devices is a hypothesis for T2. The pinned dynamic scan
  uses `_hydro_ref_x1` and can average `pressure_base1` at seams
  (`src/hydro/hydro_forward.cpp:576`, `:722-724`).

[Stretched radial slices](https://github.com/chengcli/snapy/blob/2a731e3f2474bd7ea44e30cc656ce0b8b257ac0f/src/coord/coordinate.cpp#L420-L424) · [Uniform radial slices](https://github.com/chengcli/snapy/blob/2a731e3f2474bd7ea44e30cc656ce0b8b257ac0f/src/coord/coordinate.cpp#L427-L443) · [Along-edge interpolation](https://github.com/chengcli/snapy/blob/2a731e3f2474bd7ea44e30cc656ce0b8b257ac0f/src/coord/gnomonic_equiangle.cpp#L615-L674) · [Corner synthesis](https://github.com/chengcli/snapy/blob/2a731e3f2474bd7ea44e30cc656ce0b8b257ac0f/src/layout/layout.cpp#L775-L792)

#### L5.2 Momentum equations with the split metric terms

In the gnomonic coordinates (r, α, β) with the non-orthogonal angle θ (cos θ = `cosine_cell_kj`, `gnomonic_equiangle.cpp:97-98`), lane 1's rows become

$$
\partial_t(\rho u_r) + \nabla\!\cdot(\rho\mathbf u u_r)_{\rm flux} + \underbrace{\frac{\Delta_r(A_1 p'^*)}{V}}_{\rm flux} - \underbrace{\Big[\frac{\rho\,(v_2 v_{\underline 2} + v_3 v_{\underline 3})}{r} + \frac{\Delta_r(A_1 p'^*)}{V} - \frac{\Delta_r p'^*}{\Delta r}\Big]}_{\text{radial metric, face form}} = -\rho' g
$$

$$
\partial_t(\rho v_{\underline 2}) + \nabla\!\cdot(\ldots)_{\rm flux} + \frac{\Delta_\alpha(A_2\sin\theta_f\,p'_f)}{V} - \underbrace{\Big[x_{ov\,rD}\,p'_c + x_{ov\,rD}\,\rho\,v_3^2\sin^2\theta\Big]}_{\text{lateral metric}} - \underbrace{\frac{m_1 v_{\underline 2}}{r}}_{x_1\text{ mass source}} = 0
$$

and the same for the β row with y_ov_rC, v_2 and the x3 faces. Here ρ = ρ_h,c + ρ'. v_{\underline 2} = v_2 + v_3 cos θ is the covariant component. x_ov_rD = Δ_α(A_2 sin θ_f)/V (`gnomonic_equiangle.cpp:157-163`). m_1 = ρw is the x1 mass flux. The code is `GnomonicEquiangleImpl::forward_split` (`:530-600`): radial at `:556-572`, lateral at `:575-597`, and `x1_mass_source_` at `:602-613`.

**Which terms act on totals and which on p':**

| term | code | acts on |
|---|---|---|
| radial centrifugal ρ(v₂v̲₂ + v₃v̲₃)/r | `:556` | **total** ρ = ρ_h,c + ρ', velocities (velocities are not split) |
| radial pressure metric, face form (ΔA₁p)/V − Δp/Δr | `:557-568` | **p'\*** only (x1 Riemann face pressure) |
| radial pressure metric, cell form 2p/r | `:570` | **not used**: the mode requires nc1 > 1 so that the face form is active (see below) |
| lateral pressure metric x_ov_rD·p, y_ov_rC·p | `:582`, or split at `:585-594` | **p'\_c** only (cell departure) |
| lateral kinetic metric x_ov_rD·ρv₃²sin²θ | `:580`, `:592` | **total** ρ |
| x1 mass source −m₁v̲/r | `:602-613`, called at `hydro_forward.cpp:1375`, `:1394` | **total** m₁ = ρw |
| Coriolis | `hydro_forward.cpp:1082-1090` | total momenta |
| gravity | `const_gravity.cpp:39` (`forward_split` with `rho1 = ρ'`) | **ρ'** on the x1 row, as in lane 1 L1.4 |

Rule: every term that is quadratic in velocity uses totals. The split metric and momentum pressure terms use departures. The solver can still use background plus departure for physical wave speeds and enthalpy without recovering a pressure departure from rounded totals.

**The reference's own metric contribution cancels exactly, and needs no cache, in both directions:**

- **Lateral.** On radial level i the reference p_h,c(r_i) is a single number on every x2/x3 face and cell of the level, on every panel. The lateral pressure flux of the x2 faces is A₂ sin θ_f p_f. That is what the split code subtracts at `:585-590`, and `tests/test_roe_cubed_sphere_rest.py:2-5` documents that the face-local projection makes the x2/x3 pressure flux p sin θ. Its divergence minus the metric source is

  $$
  \frac{\Delta_\alpha(A_2\sin\theta_f\,p_h)}{V} - x_{ov\,rD}\,p_h = p_h\Big[\frac{\Delta_\alpha(A_2\sin\theta_f)}{V} - x_{ov\,rD}\Big] = 0,
  $$

  because x_ov_rD is defined as that difference (`src/coord/gnomonic_equiangle.cpp:157-166`). p_h factors out, so the cancellation is an identity. It is not a balance between two discretizations. In the perturbation form the reference is simply never formed on x2/x3 faces or in the lateral source.
- **Radial.** The flux divergence of the x1 pressure is Δ_r(A₁p_f)/V. The face-form source subtracts Δ_r(A₁p_f)/V − Δ_r p_f/Δr. The net radial pressure force is therefore the **plain face difference** −Δ_r p_f/Δr, with the 2p/r metric absorbed. This is linear in p_f, so the reference part is −Δ_r p_h,f/Δr − ρ_h,c g, which is zero by C1_sphere. It is dropped analytically, as lane 1 drops the Cartesian bracket. On main the split path already does this with `p1 = _face_pressure1 − pressure_base1` (`hydro_forward.cpp:1053-1056`).
- **The cell form needs a cache, so the mode rejects it.** When `_face_pressure1` is undefined (nc1 = 1: `hydro.cpp:234-236`; shallow water: `hydro_forward.cpp:649-651`), the radial source is 2p_c/r (`:570`). That does not cancel the flux divergence of p_h,f exactly: the difference is truncation, not rounding. **Measured (prototype, FP64):** max|2p_h,c/r − [Δ(A₁p_h,f)/V − Δp_h,f/Δr]| = 1.36e-8 N m⁻³ on the test column below. Keeping that path would need a cached static residual. CANOE-85
  confirms the refusal applies to any block with `nx1 == 1` under
  the new key, regardless of the global radial extent (L5.5).

**Axial momentum.** CANOE-85 confirms the CANOE-80 refusal
covers both `transport` and `exact` under the new key until #400
is settled under CANOE-84. Jiheng’s original consistency hypothesis
relied on the lateral pressure flux of uniform $p_h$ summing to zero
and the rotation axis giving no radial contribution. The legacy
spherical path retains its existing behavior.
[Cheng’s CANOE-85 ruling](https://app.slack.com/archives/C0C2D3PCW20/p1796760898630439) ·
[CANOE-84](https://fridica.atlassian.net/browse/CANOE-84) ·
[#400 CUDA graph axial-momentum closure](https://github.com/chengcli/snapy/issues/400)

**Energy.** Lane 1's Scheme B (store E', add the face-mass work) carries over. Φ = −grav1·r depends on r only, so the PE flux through x2/x3 faces, and across panel seams, cancels against −Φ_iΔρ' as in L1.5. On x1 faces the identity is lane 1's with F/Δz replaced by A₁F/V. CANOE-80 enables this face-mass work on the sphere only with the new key. The implementation depends on lane 1’s accepted face-mass and energy flux conventions.

[Gnomonic momentum operators](https://github.com/chengcli/snapy/blob/2a731e3f2474bd7ea44e30cc656ce0b8b257ac0f/src/coord/gnomonic_equiangle.cpp#L530-L613) · [Current split-pressure input](https://github.com/chengcli/snapy/blob/2a731e3f2474bd7ea44e30cc656ce0b8b257ac0f/src/hydro/hydro_forward.cpp#L1045-L1057) · [Axial momentum flux form](https://github.com/chengcli/snapy/blob/2a731e3f2474bd7ea44e30cc656ce0b8b257ac0f/src/forcing/axial_momentum.cpp#L137-L191)

#### L5.3 Panel-edge exchange of departures

What travels today, read at `2a731e3f`:

1. **Cell ghosts** (`exchange_ghost_zones`, `src/mesh/meshblock_exchange.cpp:160-164`). These are the stored conserved rows, which under anomaly storage are already the departures in IDN and IPR. Subdivided panels use two phases, intra-panel first and then cross-panel (`:47-62`). In the cross-panel phase the strip is widened by `cs_interp_margin` = nghost (`src/coord/cubed_sphere_utils.hpp:108`). Momentum is rotated to global Cartesian on send and back on receive, with the metric cosine for conserved rows (`src/layout/cubed_sphere_layout.cpp:195-211`, serialize `:626-719`). `interp_ghost` runs on the received strip in the neighbour's frame (`:796-799`).
2. **Face states** after reconstruction (`hydro_forward.cpp:787-828`): `hydro_wl:+` and `hydro_wr:-`, `cross_panel_only`, `interpolate(false)`. On the FP32 split path there are also two total-pressure companions, `pressure_l:+` and `pressure_r:-` (`:800-803`), whose mean becomes a dynamic lateral background (`sweep.cpp:277-295`; `riemann_solve` at `sweep.cpp:337-338`; `hydro_forward.cpp:880-889`).
3. **Seam fluxes**: `reconcile_panel_seams` takes the owner's face flux (`src/layout/seam_register.cpp:37-59`, called at `hydro_forward.cpp:936`).

[Panel conserved exchange](https://github.com/chengcli/snapy/blob/2a731e3f2474bd7ea44e30cc656ce0b8b257ac0f/src/layout/cubed_sphere_layout.cpp#L565-L805) · [Seam reconstructed states](https://github.com/chengcli/snapy/blob/2a731e3f2474bd7ea44e30cc656ce0b8b257ac0f/src/hydro/hydro_forward.cpp#L787-L828) · [Seam flux owner](https://github.com/chengcli/snapy/blob/2a731e3f2474bd7ea44e30cc656ce0b8b257ac0f/src/layout/seam_register.cpp#L37-L59)

**Proposal for the mode**

- **Cell ghosts:** exchange and interpolate the departure rows ρ', ρ**u** and E' as today. No reference is added or subtracted at a ghost. The along-edge interpolation I is linear, and I(ρ_h) = ρ_h exactly (L5.1), so I(ρ') = I(ρ) − ρ_h in exact arithmetic. Interpolating departures and interpolating totals are therefore **the same scheme**. In FP32 the departure keeps about log₁₀(ρ_h/|ρ'|) ≈ 2-3 more significant digits in every ghost. The existing reference ghost exchange in `build_hydro_reference` (`meshblock.cpp:376-381`) then has nothing to do. I keep it as a test assertion (T2), not as code.
- **Face states:** ship ρ', **u**, p' only. Drop the two total-pressure companions. Lateral faces use lane 1's cell-row reference p_h,c(r_i) as `reference_pressure`. It is the same number on both sides of every seam, so the owner and the receiver solve the same Riemann problem without a shared dynamic gauge.
- **x1 faces:** keep p'* in its own face array. Do not form the public total `face_pressure += background` (`sweep.cpp:351-353`) and then subtract `pressure_base1` again (`hydro_forward.cpp:1053-1054`). At rest that round trip gives (p_h,f + 0) − p_h,f = 0 exactly. Away from rest it rounds at ε·p_h,f. In FP32 that is about ε p_h/Δr ≈ 1.3e-5 N m⁻³, the total-form error in L5.4. The x1 seam companions (`:719-724`) then average p'* only. Totals for implicit and diagnostic consumers are formed on demand, outside the stage.

**What this does to exact rest.** Lane 1's L1.6 chain holds through every cubed-sphere step, because each proposed step maps zero to zero under its stated conditions:

| step | code | at rest |
|---|---|---|
| intra-panel copy, cross-panel copy | `cubed_sphere_layout.cpp:675`, `:752`, `:796` | copies zeros |
| momentum rotation (matrix · 0) | `:210` | 0 (possibly −0.0, see below) |
| along-edge interpolation, linear or cubic | `gnomonic_equiangle.cpp:665`, `:673` | 0 + c·(0 − 0) = 0 |
| corner synthesis | `layout.cpp:788` | 0.5·(0 + 0) = 0 |
| face-local projection and back | `gnomonic_equiangle.cpp:405-441`, `:443-520` | scales of 0 |
| Riemann on p' with p_h,f or p_h,c as reference | lane 1 L1.6 steps 4-5 | 0 |
| seam owner copy | `seam_register.cpp` | copies zeros |
| radial metric (face form, p'*) and centrifugal | `:556-568` | (A·0 − A·0)/V − 0 and ρ·0 |
| lateral metric x_ov_rD·p'_c and kinetic | `:580-597` | 0 |
| x1 mass source and Coriolis | `:602-613`; `hydro_forward.cpp:1082-1090` | products with zero fluxes and momenta |
| −ρ'g; face-mass work; corrected-PE work (`radial_mid`) | `const_gravity.cpp:39`; `gravity_work.hpp:17-29`; `hydro_forward.cpp:1253-1278` | linear in ρ', F and Δρ: 0 |

The derivation predicts **exact numerical zero** at rest for interpolation orders 2 and 4 when the admitted decomposition preserves the same reference and every operator maps zero to zero. This is a derivation. **Measured (prototype)** checks only the interpolation and corner rows on zeros; no snapy run yet. One caveat: a rotation of zero momentum with negative matrix entries can produce −0.0. `torch.equal` and `== 0.0` treat −0.0 as zero, so the gate is unaffected, but a bitwise hash of the state would see it.

With totals in the exchange, rest is exact only if the reference is identical along the strip, which holds by L5.1. Then lateral rest still fails in FP32 through the metric cancellation (L5.4, 8.1e-8 N m⁻³). For comparison, today's total-form rest test on the sphere asserts a tolerance, max|v| < 1e-9 m/s after two cycles (`tests/test_roe_cubed_sphere_rest.py:36`), not exact zero.

#### L5.4 FP32 error budget for the metric source terms

Test column for the prototype: an isothermal 250 K dry-air reference (R = 287, g = 9.8), r₀ = 6.371e6 m, 60 levels of Δr = 500 m, a C48 panel (Δx ≈ 200 km), p_h,f from C1 in FP64 and then cast. ε = 2⁻²⁴ ≈ 6e-8.

| term | in total form (what FP32 would carry if the reference were formed) | in perturbation form | basis |
|---|---|---|---|
| radial pressure + gravity at rest: −Δp/Δr − ρg | **1.34e-5 N m⁻³** (FP64: 1.1e-14) | **0** | measured (prototype) |
| lateral pressure at rest: Δ(A₂ sin θ p)/V − x_ov_rD·p | **8.1e-8 N m⁻³** (FP64: 1.1e-16); the term itself is max\|x_ov_rD p_h\| = 1.47e-2 | **0** | measured (prototype) |
| radial pressure away from rest, p' ~ 100 Pa | ~ε p_h/Δr ≈ 1.2e-5 | ~ε p'/Δr ≈ 1.2e-8 N m⁻³ | estimate, **hypothesis** |
| lateral pressure away from rest | ~ε p_h/Δx ≈ 3e-8 | ~ε p'/Δx ≈ 3e-11 N m⁻³ | estimate, **hypothesis** |
| centrifugal ρU²/r, U = 50 m/s (totals) | 5.5e-4 N m⁻³, rounding ~3e-11 | same | estimate |
| x1 mass source ρwU/r, w = 1 m/s (totals) | 1.1e-5 N m⁻³, rounding ~7e-13 | same | estimate |
| Coriolis 2ΩρU (totals) | 1.0e-2 N m⁻³, rounding ~6e-10 | same | estimate |
| FP32 cast of metric coefficients (x_ov_rD, sin θ, A, V) | relative ε on p_h terms, included in the 8.1e-8 above | relative ε on p' terms | measured / estimate |
| **gravity work, potential-flux form** (non-Cartesian branch, `hydro_forward.cpp:1238-1247`) | **3.9e-3 W m⁻³** max error on max\|work\| = 1.79 W m⁻³ (ρw ~ 0.1) | legacy path only | measured (prototype) |
| **gravity work, face-mass form** (`gravity_work.hpp:17-29`, today Cartesian only, `hydro_forward.cpp:1232-1237`) | comparison only | 1.1e-7 W m⁻³ | measured (prototype) |

The two gravity-work forms agree to 4.9e-12 in FP64 in the prototype, so they are the same algebra. The face-mass form takes the geometry difference grav1·(x1f − x1v) before the cast. The potential-flux form rounds Φ ≈ 6e7 J/kg, which costs 2.2e-3 of the work in FP32. CANOE-80 routes the new-key spherical path through `gravity_work_from_face_mass` with face mass A₁F. Key-off keeps the existing spherical potential-flux path. Changes to non-Cartesian key-off behavior belong to a separate issue.

For scale, 1.34e-5 N m⁻³ on ρ ≈ 1.4 kg m⁻³ is ≈ 1e-5 m s⁻², or ≈ 0.8 m s⁻¹ per day if nothing balanced it. This is a **hypothesis** from the formula, not run. This motivates keeping p′ directly in the pressure-gradient and metric operators through L5.3. Physical totals used for speeds and enthalpy are a separate interface.

**Metric and rotation cache.** CANOE-80 precomputes every
metric product a key-on stage reads once in FP64, then casts
once to the working dtype in lane 2’s cache. Jiheng’s revision 2
lists cell and face trigonometric factors, the lateral divergence
factors, face-local metric products, areas and volume, and the
panel exchange matrices. Key-off uses the existing paths.

| Cache entries in revision 2 | Behavior at the pinned baseline |
| --- | --- |
| Cell and lateral-face sine and cosine, lateral divergence factors | Geometry provides these through the gnomonic metric setup. |
| Face-local metric factors and $A_1$, $A_2\sin\theta_f$, $A_3\sin\theta_f$, $V$ | The face-local setup builds metric products per call and the area and volume accessors recompute their formulas. |
| Cross-panel rotation matrices | The existing cache casts coordinates and the conserved-row cosine to the momentum dtype before computing the matrix. The key-on cache must form the matrix from FP64 inputs first, then cast it. |

The expected FP32 rotation uses the working-dtype path. Changes
in off-rest rounding remain hypotheses until measured in SNAPy.
[Cell, face and lateral metrics](https://github.com/chengcli/snapy/blob/2a731e3f2474bd7ea44e30cc656ce0b8b257ac0f/src/coord/gnomonic_equiangle.cpp#L97-L166) ·
[Area and volume accessors](https://github.com/chengcli/snapy/blob/2a731e3f2474bd7ea44e30cc656ce0b8b257ac0f/src/coord/gnomonic_equiangle.cpp#L272-L300) ·
[Per-call face-metric factors](https://github.com/chengcli/snapy/blob/2a731e3f2474bd7ea44e30cc656ce0b8b257ac0f/src/coord/gnomonic_equiangle.cpp#L339-L366) ·
[Metric rotation and callers](https://github.com/chengcli/snapy/blob/2a731e3f2474bd7ea44e30cc656ce0b8b257ac0f/src/coord/gnomonic_equiangle.cpp#L368-L520) ·
[Exchange rotation cache](https://github.com/chengcli/snapy/blob/2a731e3f2474bd7ea44e30cc656ce0b8b257ac0f/src/layout/cubed_sphere_layout.cpp#L161-L193) ·
[Pinned gravity-work branches](https://github.com/chengcli/snapy/blob/2a731e3f2474bd7ea44e30cc656ce0b8b257ac0f/src/hydro/hydro_forward.cpp#L1231-L1248)

#### L5.5 Admission and reason-specific refusals

Lane 5 proposes extending lane 1’s geometry admission to
`gnomonic-equiangle` with the `cubed-sphere` layout. The
existing spherical anomaly and `perturbation-flux` paths retain
their key-off behavior. Jiheng proposes setup checks in
`HydroImpl`, beside the existing legacy-key checks.

| ID | Configuration with the new key | Diagnostic or scope |
| --- | --- | --- |
| S1 | Any block has `nx1 == 1` | Name the offending radial block and condition even when global `nx1 > 1`. The radial face-pressure form needs more than one radial cell per block. |
| S2 | `dynamics.anomaly: true` | Name the incompatible anomaly flag. |
| S3 | `dynamics.perturbation-flux: true` | Name the incompatible legacy pressure-flux flag. |
| S4 | `conserve-axial-momentum: transport` or `exact` | Name the option and refused mode. Both are refused until #400 is settled under CANOE-84. |
| S5 | `gnomonic-equiangle` with a different layout | Jiheng’s admission proposal names the required `cubed-sphere` layout. |
| S6 | Embedded boundaries on the sphere | Reuse lane 1’s proposed embedded-boundary refusal. |

The pinned coordinate code maps a one-cell block to `nc1 = 1`,
and Hydro allocates no radial face-pressure buffer in that case.
Some decompositions already fail the baseline coordinate guard
for blocks smaller than the ghost width. Verify that the
admission test can exercise the intended diagnostic. The pinned
axial-momentum option lists `off`, `transport` and `exact`.
[Cheng’s CANOE-80 ruling](https://app.slack.com/archives/C0C2D3PCW20/p1796752632487159) ·
[Cheng’s CANOE-85 scope ruling](https://app.slack.com/archives/C0C2D3PCW20/p1796760898630439) ·
[Baseline legacy keys](https://github.com/chengcli/snapy/blob/2a731e3f2474bd7ea44e30cc656ce0b8b257ac0f/src/hydro/hydro.cpp#L121-L137) ·
[Coordinate block-size guard](https://github.com/chengcli/snapy/blob/2a731e3f2474bd7ea44e30cc656ce0b8b257ac0f/src/coord/coordinate.cpp#L174-L185) ·
[One-cell buffer extent](https://github.com/chengcli/snapy/blob/2a731e3f2474bd7ea44e30cc656ce0b8b257ac0f/src/coord/coordinate.hpp#L45-L47) ·
[Radial face-pressure allocation](https://github.com/chengcli/snapy/blob/2a731e3f2474bd7ea44e30cc656ce0b8b257ac0f/src/hydro/hydro.cpp#L234-L239) ·
[Axial-momentum options](https://github.com/chengcli/snapy/blob/2a731e3f2474bd7ea44e30cc656ce0b8b257ac0f/src/options/hydro.yaml#L87-L93) ·
[#400 axial momentum](https://github.com/chengcli/snapy/issues/400)

#### L5.6 Code map and line budget (300 net src lines)

These are source-read estimates. Count net additions minus
removals under `src/` against the lane base, excluding blank
lines, comment-only lines, tests and docs. The PR body includes
the count and command.

| # | Pinned baseline location | Jiheng’s proposed key-on change | Estimated net lines |
| --- | --- | --- | --- |
| 1 | `src/hydro/hydro.cpp:121-137` | Admit gnomonic plus cubed-sphere; report the applicable refusals in L5.5 | +25 |
| 2 | Lane 1 builder, `src/coord/coordinate.cpp:420-443` | Add lane 5’s FP64 radial recurrence at the shared builder entry, and slice one global deck column by index | +20 |
| 3 | `src/coord/gnomonic_equiangle.cpp:530-600` | Use total density for kinetic metrics and pressure departures for pressure metrics | +40 |
| 4 | `gnomonic_equiangle.cpp:97-166`, `:272-300`, `:339-366`; `src/layout/cubed_sphere_layout.cpp:161-193` | Precompute metrics and exchange matrices once in FP64 and give lane 2 their working-dtype copies | +45 |
| 5 | `src/hydro/hydro_forward.cpp:787-828`; `src/hydro/sweep.cpp:228-307` | Exchange departure face rows with the shared cell reference on lateral faces | +25 |
| 6 | `hydro_forward.cpp:719-724`, `:1045-1057`, `:1189-1206`; `sweep.cpp:351-353` | Use a separate x1 face pressure departure and seam averaging of departures | +25 |
| 7 | `src/hydro/hydro_forward.cpp:1232-1248` | Route spherical face-mass gravity work through the new key only | +10 |
| 8 | `hydro_forward.cpp:1390-1394`; `src/mesh/meshblock_exchange.cpp:286-287` | Supply total density to the x1 mass source and reuse the lane 1 boundary admission | +5 |
| | **Estimated total** | Excludes tests; margin ≈ 105 lines | **≈ 195** |

#### L5.7 Proposed tests

- **T1. Exact numerical rest.** With axial-momentum conservation
  off, check zero tendency on each stage and zero departures
  after 100 RK3 steps. Jiheng proposes covering FP32/FP64,
  LMARS/HLLC, interpolation orders 2/4, CPU/CUDA, full and
  split panels, and radial decomposition. The zero criterion
  counts signed zero as zero.
- **T2. Shared reference.** Check that reference exchange
  preserves the broadcast column across panels, corners, ranks
  and devices, with a proposed FP64 C1 residual of at most
  `1e-12 Pa/m`.
- **T3. Refusals.** Jiheng proposes adding cases to lane 1’s
  `test_reference_column` parametrization and checking the
  reason named in each setup refusal. Verify the actual
  parametrization on lane 1’s pushed head. Cover a one-cell
  block with a larger global radial grid and both axial-momentum
  modes under CANOE-85, with the named reason for each refusal.
- **T4. Legacy parity.** Compare key-off outputs bitwise with
  pinned main on CPU, including the legacy anomaly path and
  spherical gravity work. Run the existing `cubed-sphere`
  CTest label on CPU and CUDA. Scope any non-Cartesian key-off
  changes to a separate issue.
- **T5. Moving flow.** The proposed relative pressure-departure
  check is at most `1e-10` over 10 steps against stock FP64.
  The FP32 threshold comes from lane 2. Both await paired runs.
- **T7. Mean wind (item 5, CANOE-138).** Run the item-4 table on
  Cartesian Straka with a uniform 50 m/s x2 wind, on CPU and CUDA,
  under `nhz-20261215-2157-1`. L5.9 gives the deck, the gate and the
  escalation. The lane-5 code PR records no cubed-sphere companion for
  this deck (L5.10).
- **T6. Metric cache.** With the new key on, compare every cached
  value to the single cast of its FP64 source and check the
  pressure operators at zero departures. With the new key off,
  skip creating the new cache.

#### L5.8 Dependencies and follow-ups

- **Lane 1 (Xinyue).** Supply the shared builder entry, total
  density for kinetic metrics, Riemann reference interface and #367
  restart contract. Lane 5 adds the global radial recurrence and
  its C1 face pressures. Confirm the public x1 face-pressure
  representation and shared refusal test layout. Apply A2’s
  demand-build rule if a reader requires x1 face density.
- **Lane 2 (Sihe).** Supply the cast-once metric and rotation
  cache, FP32 `kHydroState`, and the off-rest FP32 accuracy
  threshold. L5.9 uses item 4’s arms of `nhz-20261214-1152-1`
  on main `b95773bf` (v3.2.0). The accepted face-mass and energy flux conventions
  carry over with radial area weighting.
- **Lane 3 (Sihe, Zoey).** Round-one sphere scope is dry.
  For a future moist sphere, apply CANOE-79’s setup equilibration
  and refusal check to the global radial column before slicing.
  Option A’s runtime solve remains after the last stage.
  Per-rank equilibration of replicated copies would need a
  reproducibility check. The builder/Kintera handoff remains
  pending verification.
- **Lane 4.** Jiheng’s revised dry-sphere scope adds no lane 4
  dependency. Lane 4 proposes a zero tracer reference and describes
  the [exchange checks for future panel admission](#l42-stored-row-and-face-transfer).
- **CANOE-85.** The per-block refusal and both axial-momentum
  modes are settled (L5.5). The named diagnostics still need
  verification in the lane 5 implementation.
  [CANOE-85 ruling](https://app.slack.com/archives/C0C2D3PCW20/p1796760898630439)

The admission, cache, test and dependency updates follow
Jiheng’s attached revision 2, lines 68–167. These are source-based
proposals and planned checks. The prototype results below still
come from the revision-1 standalone model.

**Prototype outputs** (standalone NumPy model, CPU, single run on the test column above):

| check | result |
|---|---|
| lateral total-form residual at rest | FP64 1.110e-16, FP32 8.103e-08 N m⁻³ |
| radial + gravity total-form residual at rest | FP64 1.066e-14, FP32 1.335e-05 N m⁻³ |
| same operators on p' = 0, FP32 | 0.0 |
| linear, cubic, corner rules on a uniform p_h and on zeros, FP32 | bitwise equal (all six) |
| 1-ulp lateral mismatch in an FP32 total, interpolated | max ghost error 3.906e-03 Pa |
| gravity work, potential-flux vs face-mass, FP32 | 3.930e-03 vs 1.066e-07 W m⁻³ (max\|work\| 1.790); FP64 agree to 4.9e-12 |
| radial cell form minus face form on the reference, FP64 | 1.356e-08 N m⁻³ |

#### L5.9 Item 5 gate: the item-4 table at a mean wind of 50 m/s (CANOE-138, CANOE-139)

*Thresholds stated before the run; the result is in L5.10. No
number below is a measurement unless it is labelled as one.*

**Rulings.** Item 5 of Cheng’s ruling `nhz-20261214-1152-1` on
[CANOE-138](https://fridica.atlassian.net/browse/CANOE-138) moves to lane 5
the flow-speed concern that motivated option (b) (`5ce3ef3c`):
“the same table on a deck with a mean wind of about 50 m/s. If it misses
the 3x yardstick there, (b) comes back to me.” The yardstick is item 4
of the same ruling, quoted in L2.5. Cheng’s ruling `nhz-20261215-2157-1`
([CANOE-139](https://fridica.atlassian.net/browse/CANOE-139)) settles the
deck, the gating checks and the pass condition below. Under the same
ruling, CANOE-136 is Done, and the record of (b) is `5ce3ef3c`.

**Why a mean wind matters (hypothesis, not run).** In the perturbation
form the momentum rows are totals, not departures, and $E'$ carries the
full kinetic energy $\rho\lvert\mathbf u\rvert^2/2$. Take $U = 50\,{\rm m\,s^{-1}}$
and the dry-air surface density of the Straka deck,
$\rho \approx 1.16\,{\rm kg\,m^{-3}}$ ($p_0/(R_d T_s)$, $R_d = 8.314/0.029$).
The kinetic share is then $\approx 1.45\times10^{3}\,{\rm J\,m^{-3}}$. One
FP32 rounding of that ($\epsilon_{32} = 2^{-23}$) is
$\approx 1.7\times10^{-4}\,{\rm J\,m^{-3}}$. In
$p' = (\gamma-1)(E' - {\rm KE} - \rho' g z)$ that is
$\approx 6.9\times10^{-5}\,{\rm Pa}$. The Straka deck starts at rest, and its
kinetic energy stays in the bubble’s circulation. A mean wind puts that share
in every cell from the first step, so item 4’s table does not exercise it.
This arithmetic only says the deck reaches a regime item 4 does not reach.
The gate measures whether the yardstick holds there.

**Deck (`nhz-20261215-2157-1`, answers 1a and 2a).**

| Setting | Value |
| --- | --- |
| Gating deck | Cartesian Straka with a uniform wind (answer 1a). |
| Run base | The item-5 rerun happens at the lane-5 code PR head, per ruling `nhz-20261216-1403-1`, pinned by full sha in the result. |
| Physics | The same one-species `ideal-moist` + HLLC Straka variant as item 4 and Gate 3. v3.2.0 refuses `float32` on `ideal-gas`/LMARS, so the stock ideal-gas/LMARS deck cannot be used. Bubble and profile as in `examples/straka.yaml` and `examples/straka.cpp`: $T_s=300$ K, $p_0=10^5$ Pa, $\Delta T=-15$ K, $x_r=4$ km, $z_c=3$ km, $z_r=2$ km, $K=75$. |
| Grid, step, mode | 64×256 (x1 × x2), $\Delta t = 0.1$ s, eager. |
| Mean wind | Exactly $u_2 = 50\,{\rm m\,s^{-1}}$ along x2, uniform in every cell of the initial state. The hydrostatic reference carries no velocity and is unchanged. |
| x2 boundaries | Periodic on both x2 faces. |
| Bubble centre | $x_c = 12.8$ km. |
| x1 boundaries | Reflecting, as in the stock deck. |
| Arms | pert64, fp32pert and the storage-only arm. All three run on this deck, base and device. The storage-only arm is re-measured on this deck, not reused from item 4. The scoring paragraph under the gate defines each arm’s table-cell value. |

**Cubed-sphere companion (answer 1a).** The lane-5 code PR (#439) records no
cubed-sphere run with a 50 m/s mean wind. Its only companion arm is the
52-level stock JW06 24 h arm of L5.10, so this companion did not run in
round 1. It does not gate. A clear miss there would also go back to Cheng.

Checks on the deck, from arithmetic only:
- The bubble advects $U t = 5$ km by 100 s and 15 km by 300 s, inside one
  25.6 km periodic length.
- The dry-air x2 acoustic Courant number is
  $(c + U)\Delta t/\Delta x \approx (347 + 50)\times0.1/100 \approx 0.40$,
  with $c = \sqrt{\gamma R_d T_s}$ and $\Delta x = 100$ m.

How far the cold front is from its periodic image at 300 s is a hypothesis
that the first run checks.

**Gate (`nhz-20261215-2157-1`, answers 3b and 4; stated before any run).**

| Check | Rows and times | Backends | Pass condition |
| --- | --- | --- | --- |
| Item-4 table | $\rho'$, $\theta'$, $E'$, $p'$ after 1 step and at 1, 10 and 100 s | CPU and CUDA | Each cell needs $\lvert\text{fp32pert} - \text{pert64}\rvert \le 3\times\max(\text{storage-only arm},\ \text{item-3 floor of that row},\ 8\,\epsilon_{32}\max\lvert\text{departure}\rvert)$, with each term as defined in the scoring paragraph below. |
| Item-3 one-step bound | As item 3 defines it (L2.5) | CPU and CUDA | Gates on this deck (answer 3b). |
| Check (c) | The CANOE-117 maximum difference at 300 s, as ruled in `nhz-20261212-1953-2` (L2.5) | CPU and CUDA | Gates on this deck (answer 3b). |
| Item-4 table at 300 s | Same four rows | CPU and CUDA | Recorded, not gating. |

The item-4 table has 4 rows × 4 times × 2 backends = 32 gating cells. The
gate passes only if all 32 cells, the item-3 one-step bound and check (c)
pass on both backends. A failed or non-finite run on either backend
counts as a miss and is reported as one.

**Lane-5 sphere pass rules.**

- **JW06 FP32.** Score P32 against P64 under the item-5 cell rule. A cell
  is the max over the sphere of ps, T at 850 hPa, u and v, taken at day 1
  and day 3, and it has to satisfy
  $\lvert\text{P32} - \text{P64}\rvert \le 3\times\max(\text{storage-only arm},\ \text{item-3 floor},\ 8\,\epsilon_{32}\max\lvert\text{departure}\rvert)$.
  The storage-only arm and the item-3 floor are re-measured on the JW06 deck
  at each resolution, and $\max\lvert\text{departure}\rvert$ is measured from
  the r-only reference.
- **JW06 P64 against stock.** Run C24, C48 and C96 and require an observed
  order of at least 0.5 at each refinement step.
- **fp32 ctest labels on the sphere.** Apply the CANOE-117 storage criteria:
  at $t=0$ at most 1 ulp, and after one step at most
  $8\,\epsilon_{32}\max\lvert\text{departure}\rvert$, per row.

**Scoring (table-cell reading).** Each of the 32 gating cells is scored
on table-cell values over the 16384 interior points (64×256) of its row,
time and backend:
- $\lvert\text{fp32pert} - \text{pert64}\rvert$ is the table cell’s
  $\max\lvert\text{fp32pert} - \text{pert64}\rvert$ over those points.
- The storage-only arm is the table cell’s
  $\max\lvert\text{storage} - \text{pert64}\rvert$ over the same points.
- The item-3 floor of that row and $8\,\epsilon_{32}\max\lvert\text{departure}\rvert$
  are taken at each checkpoint’s own time (after 1 step, or at 1, 10 or 100 s).
- Check (c) is the CANOE-117 maximum difference at 300 s.

The per-grid-cell reading is recorded, not gating, under Cheng’s ruling `nhz-20261216-1403-1` (CANOE-138), because its verdict depends on a handful of points whose number changes with the GPU (failing grid points: L40S 1 $\rho'$; 5090 2 $\rho'$ + 2 $\theta'$).

**Escalation.** Any gating miss returns option (b) (`5ce3ef3c`) to Cheng
under CANOE-138. Lane 5 does not loosen the yardstick, change the deck
after seeing results, or decide (b) itself.

**Report.** Give one table per backend: rows × times, with
$\lvert\text{fp32pert} - \text{pert64}\rvert$, each of the three terms
inside the max, and the ratio to their maximum. Add the item-3 and
check (c) results. Include the base sha, the device, the exact command
and the deck YAML.

#### L5.10 Lane 5 as merged: the builder fix, the wall-ghost fix and its remainder

Lane 5 landed as [#439](https://github.com/chengcli/snapy/pull/439), merged into
main as `0a0808679acebc75d0510f38490cd109d27e308b` (tag `v3.2.3`), tree
`c163c7abfab388ea6b8ba284cb6d42498f38eeee`; option (b) (CANOE-136, `a630d9cc`)
reaches main with it. L5.1–L5.9 above stay as written; this subsection records
where the merged code differs from them.

**Builder fix (`029c4b51` RED, `9238d191`, `bd4123b4`).** The builder no longer
takes $p_c$ as the mean of its two faces and solves the faces from
$p_{hi}-p_{lo}=\mathrm{grav1}\,\rho_c\,\Delta z$. That face-mean step left $p_c$
$O(\Delta z^2)$ off the point value of the column, and the key-on x1 operator,
which is the key-off one minus that operator applied to the column, carried the
offset as a $t=0$ imbalance. The column is now the exact hydrostatic solution of
$dp/dz=\mathrm{grav1}\,\rho$ with $\rho=p\,a/T$ of the deck profile, as point
values at the faces and at the cell centres: with $s=\ln p$ for a $T$ profile and
$s=p^\kappa$ for a $\theta$ profile, $ds/dz$ depends on $z$ alone, so $s$ is
integrated from the bottom face, split at the table heights, with 8-point
Gauss–Legendre on each smooth piece (`src/hydro/reference_column.cpp`). That file
is compiled with `-ffp-contract=off` under GCC and Clang (`src/CMakeLists.txt`),
so a host that would fuse `a*b+c` cannot change the column's bits. The contract
moves with it: `test_pert_sphere --case reference` asks for $p$ at faces and
centres within `1e-14` of the column's exact solution, in place of a C1 residual
bound.

The trade, measured on a CPU build whose tree is main's: with $p_c$ the centre
point value, the old round-off metrics are no longer round-off.
`test_reference_column` prints the C1 residual $\max|dp+g\rho_c\,dz|/p$ at
`4.32e-08` (uniform) and `1.21e-06` (stretched), against closed-form errors of
`3.66e-15` / `3.72e-15` (faces / centres, uniform) and `6.04e-15` / `5.92e-15`
(stretched). On the JW06 C24 column at 26 levels, $\max|p_c-\text{face mean}|/p_c$
is `4.63e-3`.

**Wall-ghost fill (`07f97f7a` RED, `861d50e3`; the arm #439's tables label
(b), which is not CANOE-136 option (b)).** At a reflecting x1
wall the departure ghosts took $\rho'$ by even parity and $p'$ by even parity of
its non-hydrostatic part, which forces the vertical gradient of $\rho'$ to zero
at the wall. The merged code (`src/hydro/hydro_forward.cpp`, inside
`options->perturbation()`) continues $\rho'$ linearly from the last two cells and
marches $p'$ from the wall cell through the ghosts with the trapezoid rule
$dp'/dz=\mathrm{grav1}\,\rho'$. A state equal to the column has zero departures
and the fill maps zero to zero, so rest stays exact; the key-off path is
untouched. The fill is unguarded: the reconstruction runs with `floor=false`, and
Sihe's probe measured the minimum ghost total $\rho/\rho_{\rm ref}$ at `0.923` at
the bottom wall and `0.849` at the top through 24 h at 26 levels (#439).

The gate is `test_pert_jw06_balance` (JW06 C24, 26 levels, CPU, FP64, one RK3
stage 0): levels 3 to 22 key-on at most key-off, and the bottom wall cell at most
`WALL_BOUND = 5` times key-off. Measured on the same build: levels 3 to 22
`5.5372e-05` against `6.3662e-05` (`0.870×`), and the bottom wall cell
`2.9236e-03` against `1.3540e-03` (`2.159×`); with the even-parity ghosts the
bottom cell was `4.17e-02` against `1.35e-03` (`30.8×`), as the test records.

**Day-1 criterion (#439's criterion change).** #439 replaced the agreed
$t=0$ bounded-ratio criterion with a day-1 one, because no variant bounds the
ratio. On JW06 C24 at 52 levels, P64, $\Delta t = 0.8178684$ s, scored on the
column-weight ps drift: band 1 is (b)/stock $\le 2.19\times$ rms and
$\le 1.92\times$ max at 24 h, and both pass. The gating pairing at 24 h is
(b) 5.76 / 30.60 Pa against stock (Sihe, L40S) 6.099 / 28.86 Pa, that is
`0.94×` / `1.06×`. The non-gating 1080 Ti stock companion at 24 h (step 105641)
is 6.0989 / 28.8581 Pa; paired with (b) 5.7609 / 30.6049 Pa it gives `0.945×`
rms and `1.061×` max. The 52-level ghost positivity is $\ge$ `0.931` at the
bottom wall and $\ge$ `0.842` at the top, against `0.923` / `0.849` at 26 levels.

**Item-5 mean-wind gate (`861d50e3`, carried bitwise to `3eb480cd`).** The
rerun of L5.9's deck is in #439's body, under ruling `nhz-20261216-1403-1`.
At `861d50e3` CPU passes 16/16 gating cells with worst cell `2.658`
($\theta'$, 100 s) and CUDA passes 16/16 with worst `2.546` ($\theta'$, 100 s),
and the item-3 one-step bound passes on every row. Check (c) at 300 s is
`5.44e-4` K / `1.87e-2` Pa on CPU and `5.07e-4` K / `4.84e-2` Pa on CUDA.
Sihe's independent L40S run passes with worst `0.886` (CPU) and `0.849` (CUDA)
on the ruling scale. The per-grid-cell reading, recorded and not gating, is 13
failing grid points on CPU and 21 on CUDA, all at 100 s. The 36/36 state-hash
proof in #439's body carries these results from `861d50e3` to `3eb480cd`.

**Remainder (open).** #439 was merged on 2026-12-18 and is closed, so it no
longer tracks this; the lane-5 review of this note records the remainder as
handed to round 2 as R2-2 (CANOE-72) with gate 6.
[Lane-5 review](https://github.com/chengcli/snapy/pull/419#pullrequestreview-6424995794)
The bottom wall cell is `2.16×` key-off at 26 levels and `17.6×` at 52 levels (my
own 52-level probe gives `1.6470e-03` against `9.3690e-05`, `17.58×`), so it grows
with refinement. The other wall levels are printed, not gated: at 26 levels
`2.914×`, `0.694×`, `3.015×`, `5.811×` and `14.022×` (top cell). The cause is a
local wall-cell flux/source error: the face-pressure difference across the wall
cell does not converge with $\Delta z$ (`3.5e-3` to `3.3e-3` N m⁻³ from 26 to 52
levels) while the next cell converges, and key-off cancels the term with its
well-balanced source. No wall-face variant removes it: $L=R$, a hydrostatic wall
face and second-order near-wall faces were tried. The $\rho'$ fill is linear in
cell index, so it is exact on JW06's uniform x1 grid and first order on a
stretched one.

**L5.5's S6.** Embedded boundaries are refused under the key, but by a
different route than L5.5 states: the check is
`src/mesh/meshblock_eb.cpp:518` with `Hydro::anomaly()`
(`src/hydro/hydro.hpp:252` at `0a080867`), not the `hydro.cpp` admission
block, and it covers the sphere as well.

**Net src lines.** Under the campaign rule (`git diff -U0 <base> <head> --
src`, blank and comment-only lines dropped): lane 5 against `a630d9cc` is
+248 −113 = **135**; option (b) `a630d9cc` against `223b2f85` is +228 −44 =
**184**; the whole PR against `223b2f85` is +424 −105 = **319**. These are
#439's body counts.

**Round 2.** Under Xi Zhang's answer of 12-18, gate 6 (JW06) and lane 4 (tracers, CANOE-71) are round-2 items: lane 4 starts with the near-zero tracer cause check (the positivity hit counter on the FP32 arm), then an author is named and the three #419 gates run on main; gate 6 is scored once, after the surface-pressure definition and the T850 floor are settled. The wall-cell remainder above went to round 2 with gate 6, as R2-2 (CANOE-72).

## Campaign line-budget roll-up

Count net `src/` additions minus removals against each lane
base. Exclude blank lines, comment-only lines, tests and docs.
Each PR body includes its count and command. Compare the
roll-up with the 2,000-line campaign total.

| Lane | Net src evidence | Budget or status |
| --- | --- | --- |
| 1. Cartesian dry core | Lanes 1 and 2 landed together in #435 (`b95773bf`): 513 net `src/` under the ruled filter, 703 by numstat, for both lanes together. The repository does not split them, and Xinyue’s reported 433 is not reproducible from the merged sources. | 700. Measured, with lane 2, in L1/L2 as merged. Earlier source-read estimate ≈575. |
| 2. FP32 and speed | The same merged total as lane 1: 513 net ruled, 703 by numstat, both lanes together | 300. Measured, with lane 1. The gate-3 speed ratio is not in the merged record. |
| 3. Kintera | +92 verified merged net `src/` (+78 for #164, +14 for #165) | 150. Separate cache follow-up excluded from the merged count. |
| 3. SNAPy moisture | 101 net under the ruled filter (153 − 52), 146 by numstat (199 − 53), for #437’s squash `223b2f85` against `629ec1bb` | 300. Measured, in L3 as merged. Deferred sink excluded. |
| 4. Tracers | Design only | Count and command due with a future code PR. |
| 5. Cubed sphere | 135 net under the ruled filter (+248 −113) for lane 5 against `a630d9cc`; #439's whole PR against `223b2f85` is 319, of which option (b) (`a630d9cc` against `223b2f85`) is 184 | 300. Measured, in L5.10. L5.6's ≈195 stays as the source-read estimate it was. |

The measured subtotal from lanes 1 and 2 together (#435, 513 net) and
lane 3 Kintera’s verified 92 is 605 lines against 2,000; adding lane 3’s
SNAPy half (#437, 101 net) gives 706, and adding #439’s 319 (lane 5’s 135
plus option (b)’s 184) gives **1025** of 2,000. Lane 4 is unmeasured.
Xinyue’s reported 433 is not reproducible
from the merged sources and is not used here. Update the subtotal as the
remaining lane PRs supply their ruled counts.
[Sihe’s rev 3 roll-up basis](https://github.com/cshsgy/snapy/blob/01b42553ff29d910ed3186813907cb2d95ad1ad4/docs/derivations/perturbation-form-kintera-section.md#L106-L122)

## Open decisions and follow-ups

- Confirm the stored rows and $E'$ plus final face-mass work. This proposal
  uses an EOS-scale energy increment and makes the face conservation
  identity explicit. Confirm the handling of nonconforming references,
  fallback pressure floors, and which operators own work when they alter
  accepted mass.
- Confirm the FP32 hot-path boundary, the opt-in configuration, total-state
  consumers, and which guard or solver boundaries may widen. The proposed
  FP64 master values protect reference and geometry differences before they
  enter the FP32 step.
- Verify SNAPy’s builder/Kintera integration using the FP64 master
  at setup, during phase calls, and after restart. Xinyue’s
  lane-1 PR raises the dependency floor to Kintera v2.7.0 under
  CANOE-89. Run the two CANOE-78 moist Gate 1 variants with the
  option (b) −0.0 case. Keep captured `forward_increments`
  gated on #170’s merge and release. **Merged:** the floor at main is
  `kintera>=2.7.8` (`CMakeLists.txt:131`, `pyproject.toml:7`),
  which carries #170 as `v2.7.3`; #437 ran both CANOE-78 Gate 1 variants and
  the −0.0 case on CPU and CUDA, and four captured steps take 3 captures
  bitwise with eager, so the capture is no longer gated. What remains is the
  sealed-deck settling budget and the surface sink of §3.3b.
- Run Straka Gate 2 with the stock energy rows. If it shows an
  energy-flux error, bring Cheng the measurements and line cost.
  Count any approved enthalpy split against the roughly 2,000-line
  campaign total and check it through the Riemann and limiter paths.
  Obtain Xinyue’s exact prototype commands and validate paired
  SNAPy accuracy and timings. Lane 1 plans ideal-gas admission
  on the pushed stage-path head. Gate 3 still needs that full
  head and the matching reference-column YAML. **Merged:** the stock
  Riemann energy rows and the `ideal-gas` admission are in #435
  (`b95773bf`), whose key-off parity arm hashes the stock FP64 Straka deck
  against main `20bf2c85` on cpu and cuda, and whose body records the
  Gate 2 storage half as passed under CANOE-138 at `ef39d406`. The
  enthalpy-departure split reached main in #439’s squash `0a080867`
  through `a630d9cc` (L5.10) and is counted there. Not in the merged
  record: the Gate 2 accuracy run’s θ′ fields, front position and drift at
  300, 600 and 900 s, Xinyue’s exact prototype commands, and the gate-3
  speed ratio.
- Reconcile the candidate thresholds with the missing original kickoff and
  campaign gate specifications. Confirm fixtures, norms, backend coverage
  and fallback limits. Gate 3's quotation is preserved in lane 2.
- Verify the CANOE-85 per-block and axial-momentum refusal
  diagnostics, spherical cache, gravity work and legacy parity.
  Revisit axial-momentum support after #400 is settled under
  CANOE-84. Track non-Cartesian key-off changes separately.
- Verify CANOE-82’s face-mean closure and two-ulp bound, and
  report the moist EOS pressure diagnostic on lane 1’s pushed
  implementation. Agree and document the x1 interpolation when a
  face reader needs it. Lane 5 owns the radial recurrence.
  **Merged:** the builder and `tests/test_reference_column.cpp` landed in
  #435, with p_c the mean of its faces on every exit of the cell
  iteration; #439 replaced the face-mean step with the exact hydrostatic
  point values (L5.10), so the two-ulp bound no longer describes the
  merged builder. The x1 interpolation for a face reader and the moist EOS
  pressure diagnostic are not in the merged record.
  [Builder ruling](https://app.slack.com/archives/C0C2D3PCW20/p1796760898443969)

Lane reviewers can review their own sections in the draft PR. The
three-signer gate applies before READY. Assembly still awaits the first
technical kickoff reply and remaining campaign gate text. Lane 4’s
[design questions](#l44-open-design-rulings-for-cheng) are with Cheng.
Code PRs await the design verdicts. Cheng decides the merge.
