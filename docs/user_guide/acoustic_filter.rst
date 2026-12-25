.. _acoustic-filter:

Conservative acoustic filtering in FP32 and FP64
=================================================

Use this option to take longer RK3 steps in low-Mach atmospheric
flows when grid-scale sound limits the step. It reduces the pressure response
to short waves by moving mass, momentum and energy between cells. Long waves
still propagate. If the result depends on acoustic arrival times, shocks or
small-scale symmetry, check the error against an unfiltered run.

The filter is **off by default**. A configured CFL of 0.9 or less in a
plane, or 0.7 or less in a 3D box, bypasses the correction. The largest
accepted CFL is 1.5 (see :ref:`acoustic-filter-limit`). This lengthens the
requested acoustic step by a factor of 1.67 relative to a run at 0.9 for the
same state. Explicit diffusion and particle transport retain their own limits.
The linear stability limit, the number of accepted steps and elapsed
time are separate measurements.

Configuration
-------------

This fragment assumes a Cartesian dry-air deck with the dry species defined
under ``species``. Keep the problem's full geometry, initial conditions and
boundary conditions. The benchmark commands below generate complete decks.

.. code-block:: yaml

   dynamics:
     precision: float32
     perturbation: true
     acoustic-filter: true
     conversion-order: 2
     reference-column: {pressure: 1.e5, potential-temperature: [300.]}
     equation-of-state: {type: ideal-moist, limiter: true}
     reconstruct:
       vertical:   {type: wenoz, scale: false, shock: false}
       horizontal: {type: wenoz, scale: false, shock: false}
     riemann-solver: {type: hllc}
   integration:
     type: rk3
     implicit-scheme: 0
     execution: eager
     redo: true
     cfl: 1.5
   forcing:
     const-gravity: {grav1: -9.8}

For **FP64 perturbations**, change only ``precision`` to ``float64`` and
keep the reference column. For an **FP64 total state**, use the following
dynamics settings with the same reconstruction, solver, gravity and RK3
integration. Omit ``reference-column`` in this case.

.. code-block:: yaml

   dynamics:
     precision: float64
     perturbation: false
     acoustic-filter: true
     equation-of-state: {type: ideal-moist, limiter: true}

Both precisions share the pressure projection, smoothing stencil, donor
limits, tracer transport and energy correction. The CPU and CUDA kernels
use the stage state's precision throughout, including the EOS
coefficients, transmitted values and intermediate sums. A total-state
run evaluates the projection at the current primitive state without
constructing a reference column. The filter needs constant species heat
capacities in either representation.

* Choose ``hllc`` or ``lmars`` and ``weno5`` or ``wenoz`` independently.
  With ``shock: false`` the pressure and velocity traces use CP5. The
  nonlinear WENO choice still affects density and composition.
* Use ``ideal-moist`` even for dry air. For a moist column add the vapor and
  condensate species and supply the reference composition. For example,
  ``temperature: [300.]`` with ``mass-fractions: {H2O: [0.01]}`` describes an
  isothermal column with one percent vapor by mass. Use ``temperature`` in
  place of ``potential-temperature``. Constant potential temperature in the
  dry example gives a stratified temperature profile. Bryan's driver
  supplies its own bubble-free moist column.
* Set ``geometry.cells.nghost`` to 3 and keep at least three owned cells
  per active direction in each block. Perturbation storage supports
  ``cartesian`` and ``gnomonic-equiangle`` on a ``cubed-sphere`` layout.
  FP64 total states also support ``spherical-polar``. On spherical grids
  leave axial momentum conservation off. For a spherical-polar wedge,
  use reflecting azimuthal boundaries. A periodic azimuth assumes a
  full turn so that Cartesian vectors agree across the wrap.
* Use full gravity along negative :math:`x_1` and all active flux directions.
  Use vertical walls because the gravitational potential jumps across a
  periodic vertical boundary.
  Omit the separate ``anomaly`` and ``perturbation-flux`` options. Embedded
  boundaries are unsupported. Use eager execution for Cartesian or
  distributed meshes. A cubed sphere on one GPU can also use strict CUDA
  graph replay as described below.

Vertical implicit correction, diffusion, settling and tracers
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

These options can be enabled separately or together. For a moist deck
with dry air, water vapor, liquid water and the corresponding reaction,
merge the following settings with the configuration above. See
``tests/test_reference_column.yaml`` and ``tests/test_acoustic_coupling.py``
for a complete example with a nonuniform reference profile.

.. code-block:: yaml

   integration:
     type: rk3
     cfl: 1.2
     implicit-scheme: 9
     implicit-precision: auto
     execution: eager
     redo: true
   forcing:
     const-gravity: {grav1: -9.8}
     diffusion: {nu_iso: 100.0, kappa_iso: 100.0}
   sedimentation:
     radius: {}
     density: {}
     const-vsed: {H2O(l): -2.0}
   scalar: {nvar: 2, names: [uniform, dye]}

* Use ``implicit-scheme: 1`` for partial or ``9`` for full vertical
  implicit correction (VIC). Each block must own a complete column
  (``nb1: 1``). Horizontal blocks can be local or distributed. With
  ``implicit-precision: auto``, the cubed sphere uses a double-precision
  column solve. Prognostic departures and tracers keep their state precision.
  This precision selection also applies with the filter off. In a wide
  solve, both the primitive input and the right-hand side use the solve
  dtype. An explicit FP32 column solve still requires Cartesian ideal-moist.
* ``nu_iso`` and ``kappa_iso`` control explicit viscosity and thermal
  diffusion. VIC treats vertical acoustics. The separate radial diffusion
  solve (``implicit_radial``) requires the dry ideal-gas EOS on a cubed
  sphere and is outside this ideal-moist configuration.
* A negative fall speed moves liquid toward the lower wall. The native
  Stokes law can also supply the velocity from particle radius and density.
  Supply passive tracer mixing ratios per unit dry air as ``scalar_r``
  at initialization. Advance the coupled state through ``Mesh`` or
  ``MeshBlock`` so that hydro and tracer transfers share an RK stage.

Moist reactions and kinetics
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The acoustic projection holds the species partition fixed during each
stage. Saturation adjustment runs after the last RK3 update. For a deck
that also specifies kinetic reactions, register them on the mesh before
initialization. For example, with a configured ``deck`` path in Python,

.. code-block:: python

   import kintera
   import snapy

   mesh = snapy.Mesh(snapy.MeshOptions.from_yaml(deck))
   mesh.set_chemistry(kintera.KineticsOptions.from_yaml(deck))

The same call works on a single ``MeshBlock``. In C++ use
``mesh->set_chemistry(*kintera::KineticsOptionsImpl::from_yaml(deck))``.
Registering on the mesh sets up each block. Use eager execution for the
complete step. Without registration the phase adjustment still runs,
but the extra kinetic reactions do not.

For perturbation runs, choose ``dynamics.precision`` in the input deck
before constructing the block. A subsequent ``block.to(device, dtype)``
moves the block to the device and preserves its configured precision.
For example, to store departures in FP32, set ``precision: float32``.
The reference column and the phase solver retain their FP64 tables.
On total-state blocks that allow a blanket FP32 conversion, registered
kinetics keeps separate FP64 tables for the mass-to-mole conversion.

Kinetics runs once per step after saturation adjustment. It uses the
refreshed total primitive state to compute temperature, pressure and mole
fractions. This calculation and the implicit reaction solve use FP64
for both FP32 and FP64 dynamics. Only the resulting species density
increments are added to the stored state. The reference column stays
fixed, so these increments apply directly to the species departures.
Kinetics conserves the gas energy row. The changed composition affects
the next temperature evaluation through the species energy offsets.

From the conservative stage to a pressure increment
---------------------------------------------------

Let :math:`U=(\rho_s,\boldsymbol m,E)` collect the partial densities of
dry air and all other species, momentum density and gas energy density
(including kinetic energy). Write :math:`U=U_0(x_1)+U'`, where the prescribed
hydrostatic reference is fixed in time. Thus :math:`\delta U'=\delta U`.
For total-state storage take :math:`U_0=0` in this identity.
The standard hydro stage computes its Euler increment from face fluxes
and source terms, including the balanced pressure force and gravity work,

.. math::

   \delta U_i = -\frac{\Delta t}{V_i}
       \sum_{f\in\partial i} A_f F_{if} + \Delta t\,S_i .

Here :math:`F_{if}` is outward and includes the horizontal stress
correction described below when VIC and filtering are active at large CFL.
The mass exchange reads the completed native increment after flux limiting,
diffusion, sedimentation and any vertical implicit correction. With
tracers it waits for the matching scalar increment.

With the vertical implicit correction on, the filter's exchange goes through
the same column solve again. Let :math:`X` be the increment after the solve,
:math:`\mathcal F` the filter and :math:`\mathcal V` the solve with this
stage's matrix. The stage uses

.. math::

   X + \mathcal V\left(\mathcal F(X) - X\right) .

Without the second solve the vertical momentum still matches the pressure
before filtering, and in a stratified column that mismatch feeds short
gravity waves at every step. The second solve moves tracers and species with
its vertical mass transfer, and its transfers, clamps and failures are booked
like those of the first. Coriolis and metric terms use the first solve's mass
transfer only.

Each filtered stage therefore solves every column twice, with the same matrix.
With ``implicit-scheme: 9`` the first solve keeps its factors, and the second
only substitutes its own right-hand side. With ``implicit-scheme: 1`` the
second solve assembles and factors the matrix again. Each solve decides on its
own which columns need the FP64 retry of an FP32 solve, and a retried column
always builds its own factors.

User stage forcings and RK combination follow the filter. The last stage
then applies saturation adjustment and any registered kinetics.
Each RK stage uses its own current primitive state.
The stage's Euler candidate becomes :math:`U'_i+\delta U_i+\Delta U_i`,
with the additional exchange :math:`\Delta U_i` defined below. With the
vertical implicit correction on, :math:`\mathcal V(\Delta U)_i` replaces
:math:`\Delta U_i`. The method uses no elliptic solve.

The filter's own exchange is not added to the registered face fluxes in any
direction, so a regional budget based only on face fluxes misses it. The
second column solve does change the registered :math:`x_1` flux. It adds its
vertical transfers of dry air, species and tangential momentum to those of the
first solve. Its changes in vertical momentum and energy are recorded as cell
sources, like the first solve's.

For the ideal-moist EOS, let :math:`Y_s=\rho_s/\rho`,
:math:`\rho=\sum_s\rho_s`, :math:`\boldsymbol u=\boldsymbol m/\rho`
and :math:`K=|\boldsymbol u|^2/2` in an orthonormal frame.
Write :math:`(c_v,R,b)=\sum_sY_s(c_{v,s},R_s,b_s)` for the mixture heat
capacity, gas constant and energy offset. Condensed species have
:math:`R_s=0`. The stage EOS supplies the coefficients. At fixed composition,

.. math::

   p=\rho R T,\qquad E=\rho(c_v T+b+K),\qquad
   H=(c_v+R)T+b+K,\qquad c^2=(1+R/c_v)R T .

The derivative allows each partial density to vary independently. Differentiate
the internal energy and pressure before eliminating :math:`\delta T`,

.. math::

   \begin{aligned}
   \rho c_v\delta T &=
   \delta E-\boldsymbol u\cdot\delta\boldsymbol m + K\delta\rho
   -\sum_s (b_s+T c_{v,s})\delta\rho_s,\\
   \delta p &= \rho R\delta T+T\sum_s R_s\delta\rho_s .
   \end{aligned}

The scalar to exchange has units of density,

.. math::

   r=\frac{\delta p}{c^2} =
   \frac{\delta E-\boldsymbol u\cdot\delta\boldsymbol m+K\delta\rho
   -\sum_s b_s\delta\rho_s+
   T\left[(c_v/R)\sum_s R_s\delta\rho_s-\sum_s c_{v,s}\delta\rho_s\right]}
   {(c_v+R)T} .

This is a frozen-phase derivative. The normal phase adjustment still runs.
Dropping the composition terms would interpret changes of species or binding
energy as compression. In a uniform state the direction
:math:`(Y_s,\boldsymbol u,H)\,d\rho` preserves velocity, composition and
specific entropy to first order, with :math:`dp=c^2 d\rho`. Moving mass
along that direction changes the pressure increment while leaving the linear
contact and shear modes alone. In a stratified or condensing flow the
decomposition is approximate. The filter responds to any source in the
hydro increment that changes the projected pressure.


Riemann flux and pressure precision
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

HLLC and LMARS both use the existing face reconstruction. For FP32 LMARS
let :math:`p'_L,p'_R` be departures from a common face pressure
:math:`p_0` and :math:`Z=\bar\rho\bar c` the acoustic impedance.
Before limiting the horizontal stress, the face velocity and pressure
contribution are

.. math::

   u_* = \frac{u_L+u_R}{2}+\frac{p'_L-p'_R}{2Z},\qquad
   p'_* = \frac{p'_L+p'_R}{2}+\frac{Z}{2}(u_L-u_R).

Computing the jump from departures preserves pressure differences smaller
than one FP32 spacing at :math:`p_0`. The sound speed uses total pressure.
The dry Cartesian energy split transports the common reference enthalpy
density :math:`\gamma p_0/(\gamma-1)` at :math:`u_*` in the high-precision
part of the flux. Moist and spherical runs use the full enthalpy flux.

Spatial response
----------------

Let :math:`C` be the configured CFL, :math:`C_0=0.9` for a vertical plane
and :math:`C_0=0.7` for three active directions. The strength multiplies
the conservative exchange. The ideal uniform-grid operator on :math:`r` is

.. math::

   a(C)=\begin{cases}
      0 & 0<C\le C_0,\\
      \dfrac{1-(C_0/C)^2}{1-(C_0/1.8)^2} & C_0<C\le1.5,
   \end{cases}
   \qquad \mathcal S=I+a(\mathcal T-I).

The ramp follows the inverse square of the desired step since the wave
frequency scales as the square root of the pressure response. A shorter
last step or a retry retains the configured strength. The 1.8 in the ramp
sets the strength and is not a limit. At the largest accepted CFL of 1.5 the
strength is 0.85 in a plane and 0.92 in a box. Set ``acoustic-filter: false``
for an unfiltered control.

.. _acoustic-filter-limit:

Limit on the configured CFL
~~~~~~~~~~~~~~~~~~~~~~~~~~~

The code rejects a configured CFL above 1.5, at every aspect ratio. This is an
interim limit, see `#483 <https://github.com/chengcli/snapy/issues/483>`_ and
`#486 <https://github.com/chengcli/snapy/issues/486>`__. The aspect ratio is the
horizontal cell size divided by the vertical one, :math:`N` is the buoyancy
frequency, and rates are factors per step.

**Tested range.** The limit of 1.5 is set by a wave of about three cells along
each horizontal direction. With VIC, this wave decays at the aspect ratios
tested from 1.25 to 20, in uniform wind at 45 degrees with a total Mach number of
0.5 to 0.64 and :math:`N\Delta t` of 0.05 and 0.2, on CPU in FP64. Other waves can
still grow in this range, see below. At this CFL, wind at an aspect ratio above
20, :math:`N\Delta t` above 0.2 and faster wind were not run. The code does not
check the aspect ratio.

**Below 1.25, three-cell wave only.** With VIC, this wave can grow at the limit.
At a CFL of 1.5, Mach 0.64 and :math:`N\Delta t=0.2` its rate is:

============ ====== ===== =======
Aspect ratio Levels Rate  Result
============ ====== ===== =======
0.5          26     1.037 grows
0.7          13     1.035 grows
1            26     1.008 grows
1.1          40     0.995 decays
1.25         40     0.973 decays
============ ====== ===== =======

"Decays" refers to this wave. Other waves can grow at an aspect ratio of 1.25
and above, see below.

Without the second column solve of
`#480 <https://github.com/chengcli/snapy/pull/480>`_ (main ``26c5f0c8``) the wave
decays in all three growing cases. An earlier check had put the lowest onset
found at low aspect ratio at a CFL of 1.51, just above the limit. The table shows
that the wave can already grow at 1.5. An aspect ratio of 0.25 at
:math:`N\Delta t=0.2` has not been measured, because that column does not stay
steady.

**Wide cells.** At rest, in a column of 26 levels with cells 20 times wider than
high and :math:`N\Delta t\approx0.2`, a wave of three cells along each horizontal
direction grows by 6% per step at a CFL of 1.8 and decays at 1.7.

**Growth in uniform wind, on both codes.** The limit of 1.5 is set by the wave of
three cells. It does not remove a second growth, mostly in waves of about 6 cells,
which occurs with the second column solve (#480) and without it (main).

Setup: aspect ratio 20, :math:`N\Delta t=0.2`, uniform wind, dry isothermal
column, CPU, FP64, #480 at ``68685e3e`` against main ``26c5f0c8``, the same step
on both codes. Each rate is the growth per step (the factor minus 1) of the
fastest wave over the winds run. At 144 and 192 levels only the three fastest
winds were run. The layer thickness depends on the wind; the depth is for the
wind of the #480 column.

====== ========== ====== ====== =====
Levels Depth (km) #480   main   Ratio
====== ========== ====== ====== =====
48     8.3        0.0090 0.0087 1.03
60     9.2        0.021  0.0081 2.63
72     11.1       0.033  0.016  2.12
96     14.8       0.049  0.035  1.40
144    22.1       0.062  0.055  1.14
192    29.5       0.067  0.063  1.07
====== ========== ====== ====== =====

In columns of 60 and 72 levels (9 to 11 km) the second column solve makes the
fastest wave grow more than twice as fast. At 192 levels both codes reach 6 to 7%
per step and the rates were still rising, so this is not an upper bound. Only the
ratio has converged, to about 1.07. At rest, in the same columns of 48, 72 and 96
levels, only main grows, by 0.0012 to 0.0018 per step. The cause is unknown. The
winds were along x2 and at 45 degrees, up to Mach 0.6, see
`this comment on #486 <https://github.com/chengcli/snapy/issues/486#issuecomment-8019233617>`__.

**Growth at aspect ratios of 1.25 to 10.** The growth in uniform wind also occurs
here, with the second column solve (#480) and without it (main). At a CFL of 1.5
and 72 levels, the largest growth per step in percent at each :math:`N\Delta t`
is:

================= ======= ======= ======= ======= ======= =======
:math:`N\Delta t` 0.2             0.1             0.05
----------------- --------------- --------------- ---------------
Aspect ratio      with    without with    without with    without
================= ======= ======= ======= ======= ======= =======
1.25              7.98    7.88    3.41    3.39    1.38    1.38
1.5               7.98    7.89    3.40    3.38    1.37    1.37
2                 7.92    7.80    3.38    3.35    1.36    1.36
3                 7.78    7.64    3.32    3.29    1.33    1.32
5                 7.50    7.24    3.16    3.10    1.24    1.22
10                6.47    5.68    2.55    2.29    0.88    0.80
================= ======= ======= ======= ======= ======= =======

The columns are dry and isothermal, on CPU in FP64, #480 at ``25cf3931`` against
main ``26c5f0c8``. Each rate is the largest over wind at Mach 0.5 and 0.64, along
the grid and at 45 degrees. The fastest waves are about 6 to 10 cells long in
each horizontal direction. Only an aspect ratio of 1.25 was run above 72 levels:
at :math:`N\Delta t=0.2` and 96 levels the rates are 8.06% with and 7.92% without
the second column solve. Taller columns at aspect ratios of 3 to 10 may grow
faster. These are long-term rates, and growth from noise can be faster at first,
about 10% per step in the 72-level column at an aspect ratio of 1.25 and
:math:`N\Delta t=0.2`. The cause is unknown, see
`this scan on #486 <https://github.com/chengcli/snapy/issues/486#issuecomment-8043233944>`__.

**Slow growth at rest.** On a C24 sphere with 8 levels at rest,
:math:`N\Delta t` about 28 and a CFL of 1.5, a small pressure pulse grows by a
factor of 1.033 per step with the second column solve, against 1.019 on main
before it, see `#485 <https://github.com/chengcli/snapy/issues/485>`_.

**Not tested.** Other wind angles, wind at an aspect ratio above 20, wind or
temperature that varies with height, columns from real decks, moisture, rotation,
the sphere with wind, and FP32 and CUDA with wind. Reduce the CFL if retries or
solution differences grow.

Results at a CFL of 1.8 on this page were measured before the limit was
lowered from 1.8 to 1.5. The current code rejects that setting.

Vertical plane
~~~~~~~~~~~~~~

Let :math:`A_{lm}` average the distinct signed permutations of offset
:math:`(l,m)` in cells. With uniform volumes and no limiting,

.. math::

   \mathcal T_2=\frac{49 I +30 A_{10}+17 A_{11}+29 A_{20}
                     +18 A_{21}-15 A_{33}}{128} .

There are four points in each orbit except :math:`A_{21}`, which has eight.
The central coefficient follows from the neighbor differences. The sum is
one and the radial second moment cancels,

.. math::

   30+2(17)+4(29)+5(18)-18(15)=0.

By symmetry :math:`\widehat{\mathcal T}_2=1+O(|\boldsymbol\theta|^4)` at
small grid angle. To evaluate it, replace :math:`A_{lm}` by

.. math::

   \frac{\cos(l\theta_1)\cos(m\theta_2)
        +\cos(m\theta_1)\cos(l\theta_2)}{2} .

The radius is three cells **on the increment**. Reconstruction reads its
own halos first. The combined dependency on the initial state can extend
farther than three cells, so exchanging the newly computed increment is
essential. In a single vertical column the absent horizontal offset collapses
to zero.

Three dimensions and the cubed sphere
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Use only face neighbors :math:`j\sim i`, with volume :math:`V_i`. Define

.. math::

   (Q f)_i=f_i+\mu\sum_{j\sim i}
     \frac{\min(V_i,V_j)}{V_i}(f_j-f_i),\qquad \mu=\frac9{64}.

Start with :math:`g=r` and repeat :math:`g\leftarrow r+Qg` three times.
The final transfer uses :math:`0.9(Q-I)g`, giving

.. math::

   \mathcal T_3=0.1I+0.9Q^4,\qquad
   \widehat{\mathcal T}_3=0.1+0.9
   \left(1-\frac9{16}\sum_{d=1}^{3}\sin^2(\theta_d/2)\right)^4 .

The Fourier expression assumes a periodic uniform cube. The leading
long-wave change is quadratic in grid angle. This is a larger modification
of resolved sound than in a vertical plane. Four successive nearest-neighbor
operations reach four graph edges while requiring only one halo layer per
exchange. A panel corner needs no choice of diagonal neighbor.

.. figure:: ../_static/acoustic/response.png
   :alt: Signed stencil coefficients and pressure response versus grid angle.
   :width: 100%

   Full-strength response for a uniform background. Each nonzero component
   of the grid angle is the same along a given cut. Unity preserves the
   pressure tendency of main. This multiplier acts on one equation of
   the linear system and differs from a wave-speed ratio.


Horizontal filtering with VIC
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The column solve already treats the vertical pressure response. Let
:math:`J_1` be its vertical flux Jacobian in divergence form.
For an RK3 stage with weight :math:`b\in\{1,1/4,2/3\}`, the
linearized column update is

.. math::

   \delta U_{\rm VIC} =
     (I+b\Delta t\,J_1)^{-1}\delta U_{\rm explicit}.

Only the matrix uses the weighted time step. The filter projects the
completed increment, including the column update and subsequent native
sources, and exchanges mass **at fixed height**. A second column solve with
the same matrix then takes this exchange as its right-hand side, so that the
vertical momentum follows the filtered pressure. The RK combination weights
the result. The first solve's vertical transport, its work and its tracer
correction stay in the increment, and the second solve adds its own.

In a vertical plane, sum the coefficients over the vertical offsets.
Writing :math:`L` for a shift by one horizontal cell gives

.. math::

   \mathcal T_{2,h} =
    \frac{314 I+82(L+L^{-1})+47(L^2+L^{-2})-30(L^3+L^{-3})}{512}.

In 3D, restrict :math:`Q` and the final pair transfers to the four
horizontal face neighbors. The original strength ramp still applies.
The response to any purely vertical wave is unity, and a single
column bypasses the filter. The filter itself needs no vertical packet
exchange or gravity work in this mode. The second column solve accounts for
the work of the mass it moves vertically.

Horizontal momentum at large CFL
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

At rest the momentum carried by the filter's mass exchange is quadratic
in the perturbation. The horizontal Riemann pressure still damps jumps in
normal velocity at first order. VIC treats vertical acoustics, while this
horizontal term remains explicit. A large negative real eigenvalue can
therefore cause alternating growth even when pressure waves are stable.

For a horizontal face let :math:`u_L,u_R` be the reconstructed normal
velocities in the local orthonormal frame. The velocity-jump contribution
to the contact pressure is

.. math::

   D=Z_*(u_L-u_R),\qquad
   Z_*=\begin{cases}
       m_L m_R/(m_L+m_R) & \text{HLLC},\\
       \bar\rho\bar c/2 & \text{LMARS}.
   \end{cases}

Here :math:`m_L=\rho_L(u_L-S_L)` and :math:`m_R=\rho_R(S_R-u_R)`
use the original HLLC outer wave speeds. With the acoustic filter and
VIC both enabled, replace :math:`D` by :math:`\beta D` on horizontal
faces. The configured CFL :math:`C` determines the low-Mach value,

.. math::

   \beta_0=\min(1,1.2/C),\qquad
   s=\max\left(
       \frac{\max(|u_L|,|u_R|)}{\bar c},
       \frac{|p_L-p_R|}{\min(p_L,p_R)}\right),\qquad
   \beta=1-(1-\beta_0)\operatorname{clip}(2-20s,0,1).

The pressure ratio uses the jump in departures and the smaller total
pressure. The full reduction applies through :math:`s=0.05`. The original
stress is recovered at :math:`s\geq0.10`, on vertical faces and for
:math:`C\leq1.2`. This empirical cap leaves a margin below the observed
onset of alternating growth near CFL 1.32 in the C48 test. It gives
:math:`\beta_0=0.8` at CFL 1.5, the largest accepted value.

The cap does not depend on ``dynamics.perturbation``: with VIC and the
acoustic filter both on and a configured CFL above 1.2, HLLC and LMARS
results with ``perturbation: false`` also change.

The filter strength and :math:`\beta_0` stay fixed across ranks, RK stages
and retries. A shorter step due to vertical advection, settling, an output
time or a retry reduces the impulse, but retains the same fraction of the
velocity-jump stress. For example, with :math:`C=1.5` and an actual
horizontal acoustic Courant number :math:`C_h=0.9`, the low-Mach stress
contributes :math:`\beta_0 C_h=0.72`. Configuring :math:`C=0.9` instead
would retain the full stress at the same step. For a timestep refinement
study, record the configured CFL and the accepted steps separately.
Holding the CFL fixed while clipping the timestep isolates time integration
error at a fixed spatial operator.

HLLC subtracts :math:`(1-\beta)D` from the contact pressure before the
positivity clamp. With contact weight :math:`s_m`, speed :math:`u_*`
and actual pressure change :math:`\delta p_*`, the flux changes are

.. math::

   \delta F_{m_n}=s_m\delta p_*,\qquad
   \delta F_E=u_*\,\delta F_{m_n}.

LMARS uses :math:`s_m=1` and adds the corresponding work explicitly to
its upwind enthalpy flux. The two cells share the corrected face flux.
Mass, species, tangential advection, contact velocity and characteristic
speeds are unchanged for the same input traces. The calculation uses the
existing face kernel and needs no extra halo or synchronization round.

At a reflecting vertical wall the implicit solve reverses the normal
momentum increment. A perturbation ghost continues the stratified
reference and can have a different density from the interior cell.
Using that ghost as the base state for the wall Jacobian would allow
a change in tangential momentum to drive energy through the wall.
Both VIC matrices now linearize at the interior state and its reflection,
with the same adiabatic index and opposite normal velocity. This local
change applies to perturbation runs with or without filtering and leaves
the stored reference and reconstruction ghosts intact.


Pairwise transfer and energy balance
-------------------------------------

Each pair uses the same volume factor and the same donor on both sides.
For a plane take :math:`g=r` and divide each off-center coefficient of
:math:`\mathcal T_2` by its orbit size to obtain :math:`w_{ij}`. In 3D
use the accumulated :math:`g` and :math:`w_{ij}=0.9\mu`. Define the
available density and the signed mass entering :math:`i` from :math:`j` by

.. math::

   \begin{aligned}
   B_i&=\max\left(0,\min_{s:Y_{s,i}>0}\left[\rho_i+
     \frac{\min(0,\delta\rho_{s,i})}{\max(Y_{s,i},\varepsilon)}\right]\right),
     \qquad \varepsilon=2^{-52}\approx2.2\times10^{-16},\\
   M_{ij}&=a\,|w_{ij}|\min(V_i,V_j)\,
      \operatorname{clip}\left(\operatorname{sgn}(w_{ij})(g_j-g_i),
                              -B_i,B_j\right).
   \end{aligned}

The minimum includes dry air, whose fraction is used without the floor
:math:`\varepsilon`. For :math:`Y_{s,i}\ge\varepsilon` each term is
:math:`(\rho_{s,i}+\delta\rho_{s,i})/Y_{s,i}`, the donor mass that the species
can still accompany. Below :math:`\varepsilon` a species is a rounding
residue, for example of an evaporated cloud, and must not close the donor
for the others. If it is also decreasing, the donor carries
:math:`\max(0,Y_{s,i}+\delta\rho_{s,i}/\rho_i)` of it in place of
:math:`Y_{s,i}`, so it stays nonnegative. The threshold is the same in FP32
and FP64. An FP32 threshold at the FP32 epsilon would also release cells with
a thin real cloud. The floor therefore does not cover larger FP32 residues:
when the reference column itself holds cloud, the saturation write-back of a
``perturbation`` run can leave fractions near :math:`10^{-10}`, about one
FP32 rounding step of the reference cloud. Nor does it cover a share just
above :math:`\varepsilon`, in FP64 as well as FP32. If such a species is
decreasing, it can still limit :math:`B_i` to a small part of
:math:`\rho_i`, or to zero, and so close the cell as a donor. A share of
:math:`5.9\times10^{-16}` has been observed to do so in FP64.

Take the sign of the weight **before** selecting the donor. A positive
:math:`M_{ij}` uses donor :math:`d=j`, a negative one uses :math:`d=i`.
The sum of the absolute outgoing weights is at most :math:`109/128` in a
plane and :math:`6(0.9)\mu` in 3D. Since both bounds are below one, even
simultaneous outflows cannot exhaust a species that had a nonnegative
provisional density. This bound assumes physical mass fractions. It cannot
repair a negative provisional state or guarantee positive internal energy.

For each partner add the following densities, with
:math:`\Phi_i=-g_1(x_{1v,i}-x_{1,\min})` and :math:`g_1<0`,

.. math::

   \begin{aligned}
   V_i\Delta\rho_{s,i} &= \sum_j M_{ij}Y_{s,d},\\
   V_i\Delta\boldsymbol m_i &= \sum_j M_{ij}
                    \frac{\boldsymbol u_i+\boldsymbol u_j}{2},\\
   V_i\Delta E_i^{\rm pair} &= \sum_j M_{ij}
                    \left(H_{ij}+\frac{\Phi_j-\Phi_i}{2}\right).
   \end{aligned}

Dry air receives the residual after all explicit species. For a dry fluid
:math:`H_{ij}=(H_i+H_j)/2`. With additional species use :math:`H_d` so
their offsets travel with their mass. The mean velocity makes the transfer
of momentum consistent with the first variation of kinetic energy at both
ends. In exact arithmetic :math:`M_{ji}=-M_{ij}`. The two gas-energy changes
sum to :math:`M_{ij}(\Phi_j-\Phi_i)`, exactly the negative of the change in
cell-center potential energy.

When the filter includes vertical transfers, SNAPy also accounts for
the variation of density inside a vertical cell.
For the extra density :math:`\Delta\rho_i=\sum_j M_{ij}/V_i`, add the same
moment correction used by gravity,

.. math::

   \Delta E_i=\Delta E_i^{\rm pair}+g_1
      \left[\sigma_i^2 D_1(\Delta\rho)_i+
             (\bar x_{1,i}-x_{1v,i})\Delta\rho_i\right].

Here :math:`D_1` is the centroid slope, and :math:`\bar x_1,\sigma^2` are
the centroid and variance under the cell measure. A uniform Cartesian cell
has variance :math:`\Delta x_1^2/12` and zero centroid shift. On the sphere
the radial measure is :math:`x_1^2\,dx_1`. This term balances the corresponding
subcell contribution to potential energy. The invariant is gas plus
gravitational energy. Pairwise conservation alone says little about the
accuracy of buoyancy, phase changes or the resolved wave spectrum.


Passive transport and limits on the step
----------------------------------------

The scalar solver first transports tracer density :math:`s_\ell` on
the limited dry-air flux. It then applies the implicit dry transfer
and the native dry source carry, if present. Use the **provisional**
mixing ratio per unit dry air for the extra acoustic exchange,

.. math::

   R_{\ell,i}^* =
   \frac{s_{\ell,i}+\delta s_{\ell,i}}
        {\rho_{{\rm dry},i}+\delta\rho_{{\rm dry},i}},\qquad
   V_i\Delta s_{\ell,i} =
     \sum_j M_{ij}\left(1-\sum_{s\ne{\rm dry}}Y_{s,d}\right)R_{\ell,d}^* .

Here the denominator uses total dry density including its reference.
Set the ratio to zero for a nonpositive carrier. Both ends use the same
donor and signed residual dry mass. Consequently a uniform mixing ratio
is preserved by the correction, and every transfer conserves tracer mass
even across a panel seam. If the provisional ratio lies within bounds,
the dry donor limit also bounds the amount of tracer removed. The passive
tracer contributes no pressure, momentum or energy. At reflecting vertical
walls both FP32 and FP64 perturbation runs mirror the mixing ratio and
multiply by the local ghost dry density. For a ghost cell :math:`g` and its
reflected interior partner :math:`i` the boundary condition is

.. math::

   s_{\ell,g} = \rho_{{\rm dry},g}
       \frac{s_{\ell,i}}{\rho_{{\rm dry},i}} .

The dry density departure is reflected while the reference varies through
the ghost layers. Copying total tracer density would therefore introduce
an artificial gradient in the mixing ratio. This boundary condition
applies independently of acoustic filtering.

The native viscous stress, conductive heat flux and particle fluxes of
species, momentum and energy enter the original hydro update once. The
filter acts on their contribution to the pressure increment. It cannot
relax their explicit stability limits. With the option enabled, the
automatic step additionally satisfies

.. math::

   \Delta t \le \min(C,C_0)\min\left[
     \Delta t_{\rm sources},
     \min_i\frac{\Delta x_{1,i}}
      {|u_{1,i}|+\max_s |v_{{\rm sed},s,i}|}\right].

The source bound is the native limit before applying the CFL, including
the geometry correction for diffusion. Omit the second term without
settling. For Stokes settling the bound uses the same slip correction
and speed cap as the face flux, evaluated before upwinding. The particle
limit applies even at a bypass CFL. At fixed step the bypass leaves both
increments unchanged. The usual advective, shear and retry checks still
apply. Drivers supplying a fixed step should check it against
``max_time_step``.


Communication and panel geometry
---------------------------------

Snapy schedules communication automatically on every geometry, for FP32
and FP64, with or without acoustic filtering. The filter has separate
message tags and uses the mesh's panel orientation table and vector
transformations. Turning the filter off removes its allocations and
exchanges. The mesh still schedules the hydro and tracer exchanges.

#. Each block projects owned cells and packs :math:`r`, velocity, enthalpy,
   mass fractions, available density, volume, potential and any tracer
   ratios. In 2D with explicit vertical transport the
   vertical exchange precedes the horizontal one. The latter carries the
   newly filled vertical ghosts, including diagonal partners in a different
   block. Local periodic faces wrap. Physical faces extend the **partner
   index** by reflection, without reversing the partner velocity. This is
   a closed correction at the boundary. The physical flux still uses the
   problem's normal boundary condition.
#. The 3D stencil needs one layer of neighboring cells per operation.
   The solver can combine consecutive operations by exchanging two
   layers as described below. Each block posts its remote horizontal
   requests before waiting for them. Across a panel seam the direction
   may switch from :math:`x_2` to :math:`x_3` and the index along the
   edge may reverse. Each face has a direct partner, including at the
   ends of a panel edge.
#. Form momentum transfers in global Cartesian components. On a panel,
   convert the local contravariant velocity to Cartesian before exchange
   and return the correction to the local covariant momentum basis. In
   the EOS projection contract contravariant velocity with covariant
   momentum. On spherical-polar grids the component basis is orthonormal
   but varies with angle. Rotate to Cartesian before the transfer and
   back into the local spherical basis afterwards.
#. For a vertical partition exchange the extra density row needed by the
   gravity slope. Every exchange uses the mesh's local block transport
   for same-process peers and the process group for remote peers. Run all
   blocks of a mesh together so their stage exchanges can complete.

For example, a Cartesian slab with four blocks uses the following layout
on two processes. Set ``blocks_per_process: 4`` for a single process with
the same global partition.

.. code-block:: yaml

   distribute: {layout: slab, nb2: 4, nb3: 1, blocks_per_process: 2}

For a six-panel grid set ``geometry.type: gnomonic-equiangle``, use the
angular bounds and custom horizontal boundaries of the sphere examples,
and select the following layout for two processes. Use six blocks per
process for a single process.

.. code-block:: yaml

   distribute: {layout: cubed-sphere, nb2: 1, nb3: 1, blocks_per_process: 3}

This two-process layout automatically assigns faces 0, 1, 3 to process 0
and faces 2, 4, 5 to process 1. The three faces on each process meet at
a cube vertex. Each face has two local and two remote neighbors. Six of
the twelve panel edges cross processes. Assigning consecutive faces
would put eight edges between the processes. Other mesh partitions
keep consecutive block assignments.

The global face numbers stay fixed. In Python, identify each block by
its physical face when initializing fields or assembling results.

.. code-block:: python

   for block in mesh.blocks:
       layout = block.get_layout()
       face = layout.loc_of(layout.options.rank())[2]

Automatic communication schedule
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Use the same ``distribute`` settings on every process. The layout and
block counts determine which work can proceed while messages travel.
The following rules also apply when the filter is off.

* **State exchange.** Hydro and passive tracers share one exchange at
  initialization and one per state update. Each field keeps its own
  buffer and precision. On a cubed sphere only velocity or momentum
  rotates across a seam. Tracers follow the same index mapping and
  interpolation. On subdivided panels the solver fills the halos within
  a panel before packing the wider interpolation strips for its edges.
* **Remote requests.** Each block posts its remote sends and receives
  together. UCX can submit them as a batch with one CUDA stream
  synchronization. Each message retains its own tag. Gloo handles
  the same buffers with individual requests. Local neighbors exchange
  data directly.
* **Cubed-sphere fluxes.** An :math:`x_2` edge can meet an :math:`x_3`
  edge. The solver packs each direction separately, posts both in one
  launch and waits once before unpacking. In distributed runs it
  computes the independent vertical flux while the horizontal states
  travel. This applies to both the hydro and passive tracer solvers.
* **Vertically split columns.** When a block exchanges vertical fluxes
  with its neighbors, the hydro solver can reconstruct the horizontal
  faces while waiting for the shared vertical fluxes.

The stage still uses the same fluxes and timestep rule. Holding the
horizontal face states during the vertical sweep can raise peak memory.
The benefit depends on the cost of communication and the amount of
independent work. In eligible CUDA graph runs, the host posts remote
requests between graphs and waits for them after the independent work.

Compact filter strips
~~~~~~~~~~~~~~~~~~~~~

The 3D box stencil moves along one coordinate at a time. A horizontal
neighbor has the same radial level and an owned position along the edge,
even at a panel corner. For a panel with :math:`N` cells per edge,
:math:`L` levels and :math:`g` ghost cells, each channel needs
:math:`NL` values per strip. The former full strip carried
:math:`(N+2g)(L+2g)` values. At C96 with 26 levels and three ghost
cells, the compact strip saves 23.5% of the payload per channel.

The filter can compute interior columns while remote horizontal
requests are outstanding. Once the incoming strips arrive it updates
the one-cell perimeter, counting corners once.

Two filter exchanges per stage
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

In eager distributed 3D runs the filter automatically uses two exchanges
per stage. Each exchange provides enough data for two operations. This
schedule covers rectangular blocks, including split vertical columns,
and whole or subdivided cubed-sphere panels. A single-process mesh keeps
one exchange per operation. The 2D stencil already sends all three
layers together for each split direction.

At full strength and without donor clipping, the three smoothing
iterations and the final transfer are

.. math::

   g_0=r,\qquad g_{k+1}=r+Qg_k\quad(k=0,1,2),\qquad
   \delta r=0.9(Q-I)g_3 .

Each application of :math:`Q` reaches only the next cell. With two
layers of input, a block can reproduce its neighbor's first layer of
output. That gives the next operation all the inputs it needs.

#. **First exchange.** Send the donor data for the nearest layer, plus
   :math:`r` and cell volume for the second layer. Save :math:`r` on the
   owned cells and the first ghost layer. Compute :math:`g_1` on both,
   then :math:`g_2` on owned cells.
#. **Second exchange.** Send two layers of :math:`g_2`. Use the saved
   :math:`r` and volumes to compute :math:`g_3` on owned cells and the
   first ghost layer. Apply the conservative transfer on owned cells
   only. Donor selection, tracer transport and gravity work stay unchanged.

The extra smoothing follows the sending block's coordinate order so
additions occur in the same order on both blocks. Two applications of
:math:`Q` can cross two different block faces. At their intersection the
diagonally adjacent block supplies a line of :math:`r` and volume on the
first exchange and a line of :math:`g_2` on the second. These lines travel
with the face messages. At a cube vertex there are only three panels,
so the perpendicular strip already holds the required value. Reflected
walls and local periodic wraps extend the received strips. VIC omits
radial terms. On a vertically split mesh the subsequent correction of
gravitational energy still exchanges a density row.

Whole panels share the radial grid and potential at each height. The
receiver already has that potential, so its slot can carry the second
layer's :math:`r`. The second layer's volume adds one channel. For dry
flow without tracers, the compact messages therefore carry
:math:`9+2=11` values per edge cell per stage, the same total as
:math:`8+1+1+1` in four rounds. Two grouped ranks each send 36 remote
filter messages per RK3 step instead of 72. The two extra smoothing
passes over the first ghost layer use existing storage within the
three-cell halo.

Linear RK3 stability and long waves
------------------------------------

Consider a uniform resting fluid in one direction. Write
:math:`\theta=k\Delta x`, :math:`x=\sin^2(\theta/2)`. In the smooth limit
the centered derivative and the dissipative part of the upwind derivative
have symbols

.. math::

   \kappa=\sin\theta\left(1+\frac23 x+\frac8{15}x^2\right),
   \qquad \sigma=\frac{16}{15}x^3 .

For variables :math:`(p'/(\rho c),u')` and time measured in units of
:math:`\Delta x/c`, the pressure row is scaled by
:math:`S=\widehat{\mathcal S}`. The eigenvalues solve

.. math::

   \lambda^2+(\beta+S)\sigma\lambda+
         S(\beta\sigma^2+\kappa^2)=0.

Here :math:`\beta=1` for the fully explicit scheme. For a purely
horizontal wave with VIC, use :math:`\beta_0` above. Since
:math:`\sigma=O(\theta^6)`, the change affects high-order numerical
damping and preserves the leading long-wave propagation speed.
At :math:`\theta=\pi` the two roots are :math:`-S\sigma` and
:math:`-\beta\sigma`. Only the second root responds to the stress cap.

Away from strong dissipation the oscillation frequency is approximately
:math:`\sqrt S\,|\kappa|`. Thus the pressure filter slows short acoustic
waves. Its effect on damping also depends on the Riemann flux and the
RK polynomial. A spatially constant increment has :math:`S=1`. Both
operators recover the unmodified long-wave sound speed in the limit.

The script ``docs/derivations/check_acoustic_filter.py`` builds the coupled
pressure and velocity matrix for all directions, adds the contact modes,
and bisects the largest step satisfying

.. math::

   \max_{\boldsymbol\theta,j}
   \left|1+z_j+\frac{z_j^2}{2}+\frac{z_j^3}{6}\right|\le 1,\qquad
   z_j=\lambda_j\Delta t .

The table gives sampled limits in axis CFL :math:`(1+M)c\Delta t/\Delta x`
on a square or cube with equal Mach component :math:`M` in every direction,
:math:`\gamma=1.4` and optimal linear reconstruction. Angle increments are
:math:`\pi/96` in 2D and :math:`\pi/40` in 3D. Each column holds the
operator fixed as the step varies. Main's unfiltered LMARS symbol corresponds
to its FP64 perturbation solver. The nonlinear FP32 benchmarks below use HLLC.

.. csv-table:: Sampled RK3 stability ceilings
   :header: "Grid", "Flux", "M", "Main", "Full strength"

   2D, HLLC, 0.00, 1.0230, 1.9251
   2D, HLLC, 0.05, 1.0023, 1.9184
   2D, HLLC, 0.10, 0.9841, 1.9053
   2D, HLLC, 0.15, 0.9682, 1.8892
   2D, LMARS, 0.00, 1.0230, 1.9251
   2D, LMARS, 0.05, 1.0032, 1.9183
   2D, LMARS, 0.10, 0.9859, 1.9051
   2D, LMARS, 0.15, 0.9706, 1.8890
   3D, HLLC, 0.00, 0.7852, 2.0782
   3D, HLLC, 0.05, 0.8151, 1.9885
   3D, HLLC, 0.10, 0.7892, 1.9091
   3D, HLLC, 0.15, 0.7670, 1.8364
   3D, LMARS, 0.00, 0.7852, 2.0782
   3D, LMARS, 0.05, 0.7706, 1.9885
   3D, LMARS, 0.10, 0.7577, 1.9091
   3D, LMARS, 0.15, 0.7463, 1.8364

At rest in 2D the ratio of the sampled ceilings is 1.88. The CFL of full
strength, 1.8, uses margin relative to the unfiltered working CFL of 0.9.
The script also samples intermediate configured CFLs along the ramp. These
periodic estimates omit gravity, unequal spacing, panel geometry,
nonlinear weights, clipping and phase changes. They give no universal
stability bound for realistic meshes.

With VIC, the three stage matrices differ. The script evaluates their
RK combination directly for a dry resting fluid. It samples 389,376
combinations of wave angles, horizontal CFL, step fraction and grid aspect
ratio in 2D and 3D. The horizontal to vertical cell-width ratios range
from 0.1 to 100. The scan uses full steps at :math:`C_0` and 1.2.
At configured CFL 1.35, 1.5 and 1.8 it also checks steps shortened to
1/8, 1/4, 1/2, 2/3, 3/4, 90% and 95% of the nominal step, holding the
filter coefficients fixed. The maximum spectral radius was one to
within :math:`10^{-11}`. This separate calculation omits
wind, explicit diffusion, particle transport and passive tracers.
It also applies the filter after a single column solve and leaves out the
second one, so its result does not cover the current stage with VIC. With the
second solve, thin cells do grow at 1.8 (see :ref:`acoustic-filter-limit`).

Horizontal momentum regression
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The C48 moist Jupiter test uses six panels, 100 layers of 3 km, FP32
perturbations, WENO5 with shock reconstruction, HLLC and VIC 9.
The initial condition adds uniform random velocity perturbations between
0 and 0.01 m/s to the radial and second velocity components (seed 446).
Saturation adjustment runs on the last RK3 stage. Kinetics and settling
are off. Each run stops at the first retry or its specified step count.
The C48 results in this section and the next were measured before the
second column solve was added, and have not been repeated with it.

.. csv-table:: Moist C48 test on a Quadro RTX 4000
   :header: "CFL", "Before the correction", "With the correction", "Initial step (s)"

   1.5, "24 accepted then retry (9.17 h)", "74 accepted (28.29 h)", 1376
   1.8, "10 accepted then retry (4.59 h)", "168 accepted (77.06 h)", 1651

The comparison uses the pre-correction branch at ``b523c1cd``.
At CFL 1.8 the peak absolute second velocity component in the bottom
four layers after ten steps fell from 318 to 0.0118 m/s. It reached
0.128 m/s at the end of the longer run. The timestep stayed above 1651 s.

The automated dry C24 test isolates the alternating mode. For each
horizontal momentum component divided by the reference density, take
:math:`(u_0-3u_1+3u_2-u_3)/8` over the lowest four layers. The RMS
over both components and the four 4-by-4 corners of each panel fell
from 0.001269 to 0.000636 m/s in 16 steps at CFL 1.5 on CPU and CUDA.
The original solver exceeded twice its initial RMS on step nine. The
regression runs 30 steps at this CFL, after which the RMS is
0.000598 m/s on CPU. The run must take the
expected acoustic step, stay below twice the initial RMS throughout
and end below the initial RMS.

In a separate test, both solvers restarted from the same wind-seeded
moist C48 state at hour 24 and advanced to hour 48. Both used adaptive
timesteps and the same experimental Kintera CUDA equilibrium kernel on
the last RK stage. Each HLLC timing below averages two single-GPU
runs on Quadro RTX 4000 devices with the order reversed.

.. csv-table:: One simulated day of developed flow
   :header: "HLLC with WENO5", "CFL", "Steps", "Seconds per step", "Wall seconds"

   Before, 1.35, 70, 1.822, 127.57
   Updated, 1.8, 56, 1.857, 104.01

Throughput increased by a factor of 1.23. Vertical advection limited
18 of the 56 steps. A separate LMARS run with horizontal WENO-Z at
CFL 1.8 completed the day in 58 steps. At the end of the day the
unweighted RMS difference in the second velocity component relative to
the original HLLC trajectory was 0.124 m/s with updated HLLC at CFL
1.35 and 0.422 m/s at CFL 1.8. These differences measure sensitivity
to the numerical changes. No exact flow solution is available.

Accuracy at larger timesteps
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The timestep that avoids retries can still be too large for a particular
observable. An `independent C48 test
<https://github.com/chengcli/snapy/pull/450#pullrequestreview-6447108308>`_
used a different wind-seeded restart, Kintera 2.7.4, and a small-step
reference at CFL 0.1125. The table reports unweighted RMS differences at
hour 48 after a common restart at hour 24. The species are water vapor
and ammonia vapor mass fractions.

.. csv-table:: Developed moist flow relative to the small-step run
   :header: "Solver", "CFL", "Steps", "Second velocity (m/s)", "Temperature (K)", "Water vapor", "Ammonia vapor"

   Before, 1.35, 72, 0.129, 0.0232, 1.22e-5, 5.25e-6
   Updated, 1.35, 72, 0.129, 0.0233, 1.22e-5, 5.25e-6
   Updated, 1.8, 56, 0.140, 0.0258, 1.71e-5, 7.10e-6

At CFL 1.35 the two water errors agree to the displayed precision.
Raising the configured CFL to 1.8 saves 16 steps but increases the water
error by 40% and the ammonia error by 35%. For moisture-sensitive runs,
start at 1.35 and check the quantities of interest against a smaller step
before adopting a larger one.

To separate the timestep from the configured filter, a second test
advanced the timing benchmark's restart from hour 24 to hour 27. Both
configurations used the same last-stage equilibrium solver and the same
initial state. The reference took 105 steps at CFL 0.1125. A 53-step
run at 0.225 differed from it by 0.00123 m/s in the second velocity
component and :math:`1.75\times10^{-7}` in water vapor.

.. csv-table:: Three-hour C48 RMS differences from the reference
   :header: "Configured CFL", "Step (s)", "Steps", "Second velocity (m/s)", "Water vapor"

   1.35, adaptive, 9, 0.04954, 2.069e-6
   1.5, adaptive, 8, 0.05340, 2.330e-6
   1.65, adaptive, 8, 0.05632, 2.236e-6
   1.8, adaptive, 7, 0.05861, 2.569e-6
   1.35, 1080, 10, 0.04928, 1.981e-6
   1.8, 1080, 10, 0.05808, 2.062e-6
   1.35, 540, 20, 0.04845, 1.333e-6
   1.8, 540, 20, 0.05724, 1.477e-6
   1.35, 270, 40, 0.04824, 1.144e-6
   1.8, 270, 40, 0.05700, 1.317e-6

Going from CFL 1.35 to 1.8 increased the water-vapor RMS difference
by 24% with adaptive steps and 4% with matched 1080 s steps. At 270 s,
the two velocity fields
still differed from one another by 0.0103 m/s RMS. Shortening the step
alone cannot reproduce a change in both the pressure filter and the
horizontal stress. These comparisons measure their combined effect.

The four-level difference also responds to a vertical wind profile with
nonzero third derivative. In the same developed-flow test its RMS at
hour 120 was 0.00194 m/s before the correction and 0.00187 m/s after it
at CFL 1.35, and 0.00223 m/s after it at CFL 1.8. Track this signal
separately from the rapid sign-alternating instability in the dry test.
The long-term cause of the slow increase remains unresolved.

.. warning::

   These finite runs do not establish a general stability or accuracy
   limit. Keep the adaptive timestep checks enabled. In developed flow,
   vertical advection can limit the step. In a separate C48 test with
   settling enabled the particle limit was 1048 s at both CFL 1.35 and 1.8.


Benchmarks against main
-----------------------

The reference is ``main`` at ``0a080867``. Both builds used the same example
drivers for the Robert initial condition and exact final step. The reference
library was built from main without any filter changes. The runs used FP32
perturbations, ideal-moist, HLLC, WENO-Z, explicit eager RK3 with retry
enabled, three ghosts and one Cartesian block. Output was written in FP64.
Each comparison requires identical initial fields, coordinates and final
time. All six runs reached the requested stop with **zero retries**.

.. csv-table:: Accepted steps and mean step size
   :header: "Case", "Horizontal × vertical", "Stop (s)", "Main steps", "Filtered steps", "Main dt (s)", "Filtered dt (s)"

   Straka, 256 × 64, 900, 3751, 1876, 0.239936, 0.479744
   Robert, 200 × 300, 1080, 83817, 41909, 0.012885, 0.025770
   Bryan, 400 × 200, 1000, 7570, 3785, 0.132100, 0.264201

Main used CFL 0.9 and the filtered runs used 1.8. As a separate bypass
check, Straka with the option enabled at 0.9 took 3751 steps and matched
all 18 final NetCDF variables on main exactly. In 3D the bypass ends at
0.7, so a 3D run at 0.9 already applies a correction.

The single-run wall times for main and filtered were 36.47 and 18.20 s
for Straka, 792.86 and 373.14 s for Robert, and 215.94 and 100.63 s for
Bryan. These include initialization and output. Main ran on dart11 and
the filtered version on dart10, both with Quadro RTX 4000 GPUs and other
work running concurrently. The step counts measure the reduction in work
cycles directly. The elapsed times cannot isolate a same-device speedup.

Field differences
~~~~~~~~~~~~~~~~~

For a field :math:`q` the relative difference is
:math:`\|q_{\mathrm{filt}}-q_{\mathrm{main}}\|_2/\|q_{\mathrm{main}}\|_2`.
RMS divides the norm of the difference by the square root of the number
of cells. For Straka and Robert use dry potential temperature minus 300 K
and 303.15 K, respectively. For Bryan use equivalent potential temperature
minus the initial undisturbed edge column at each height. The pressure
comparison uses the change since initialization in pascals.

.. csv-table:: Final differences relative to main at the same physical time
   :header: "Case", "Thermal L2", "Thermal RMS (K)", "Vertical velocity L2", "Velocity RMS (m/s)", "Pressure RMS (Pa)"

   Straka, 0.0306%, 0.000390, 0.268%, 0.01029, 3.099
   Robert, 8.59%, 0.006042, 2.30%, 0.01851, 0.0282
   Bryan, 1.79%, 0.009104, 0.699%, 0.02382, 0.597

.. figure:: ../_static/acoustic/temperature.png
   :alt: Thermal departures on main and with filtering, and their signed differences.
   :width: 100%

   Dry potential temperature departure in the first two rows and moist
   equivalent potential temperature departure in the third. The two
   solutions share a scale. The signed difference has its own scale.

**Robert is the most sensitive case.** Its 0.5 K warm perturbation has a
50 m core and a Gaussian tail of width 100 m. The positive-temperature
centroid rose to 852.68 m on main and 853.06 m with filtering. The small
centroid shift hides local differences up to 0.118 K along the rolled-up
edges. Both solutions have some left-right asymmetry. The norm of the
difference from the reflected field, relative to the field itself, is
7.54% on main and 7.38% with filtering. Check the unfiltered result before
using the larger step for fine structure.

.. figure:: ../_static/acoustic/velocity.png
   :alt: Vertical velocity and signed differences for Straka, Robert and Bryan.
   :width: 100%

   Vertical velocity at the same stops. The Straka difference extends
   across the domain, while the strongest Robert and Bryan differences
   occur near sharp gradients in the rising bubbles.

Straka's cold front reached 15.35 km in both runs. The diagnostic takes
the furthest cell center below or at 1 km with a potential temperature
departure below −1 K. Bryan's maximum updraft changed from 16.067 to
16.043 m/s. Its integrated liquid mass per meter changed from 2,146,597.8
to 2,146,595.0 kg/m. The relative total water drift was
:math:`1.77\times10^{-9}` on main and :math:`7.38\times10^{-10}` with
filtering. The comparison checks that vapor and liquid sum to total water.

.. csv-table:: Signed relative drift from each run's initial integral
   :header: "Case", "Mass on main", "Mass filtered", "Energy on main", "Energy filtered"

   Straka, 2.45e-10, 5.31e-11, 1.05e-7, 1.05e-7
   Robert, 4.96e-11, -7.90e-11, -2.27e-11, 6.08e-11
   Bryan, 5.48e-9, 5.74e-9, 1.42e-9, 1.52e-9

These are cell-area integrals of the output fields, with
:math:`E+\rho\Phi` evaluated at cell centers. The mesh test separately
checks the subcell potential-energy term in the stage correction. The
benchmark differences reflect both the larger RK3 step and the modified
spatial operator. These measurements establish agreement with
main within the reported differences. They do not measure absolute error.

Mesh and solver verification
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* The scalar kernel tests check the dry and moist pressure derivative,
  vanishing species at a cloud edge, conservative transfers and cosine waves.
  A double-precision test distinguishes two projected values separated
  by :math:`2^{-36}` near one, through smoothing and the final transfer.
* The FP64 partition tests include total and perturbation states, a
  spherical-polar wedge and a Cartesian box split along all three axes.
  A separate pulse test compares the filter increments at a periodic
  vertical cut without advancing the gravity-driven flow.
  A 24-block cubed sphere exercises both panel vertices and diagonal
  exchanges within and across panels. The test compares the same
  subdivision on one and two processes.
* At CFL 1.2 the native mesh test exercises HLLC and LMARS with WENO5 and
  WENO-Z on four layouts. It covers two horizontal blocks in a vertical
  plane, four blocks split vertically and horizontally, four blocks in a
  3D Cartesian box and the six panels of a cubed sphere. All 16 combinations
  passed on one process and on two CPU Gloo ranks on one host. The test
  compares owned states after stage one and a complete step. It checks dry
  mass, total water and gas plus corrected potential energy. A pulse on
  panel 1 at edge index 2 must appear on panel 5 at index 5 of eight.
  For the energy exchange :math:`q=\Delta E+\Delta E_{\rm potential}`,
  the test bounds :math:`|\sum Vq|/\sum V|q|` by one FP32 epsilon
  (:math:`1.19\times10^{-7}`) in explicit runs and four with VIC. The
  explicit bound detects omission of either the pair potential difference
  or the subcell moment correction. The FP32 dry-air limit is eight
  epsilons. The water limit is 32 epsilons except in the coupled
  vertical plane with VIC 9, where it is 128 epsilons
  (:math:`1.53\times10^{-5}`). The test recovers a small water transfer
  by subtracting rounded stage states. CPU builds gave residuals from
  :math:`2.80\times10^{-6}` to :math:`5.64\times10^{-6}` for that case.
  The exception leaves a factor of 2.7 above the largest measured value.
* At fixed physical step a 3D box must match the unfiltered state
  exactly at CFL 0.65 and 0.7, and differ at 0.71, 0.8 and 1.2. In
  the coupled 2D test the states must agree at 0.8 and 0.9, with a
  measurable dry-air and dye response at 0.91. Separate checks use
  a purely vertical wave in a plane and a box. The explicit
  filter changes the wave. With either VIC scheme the change stays within
  four FP32 epsilons of each row's maximum magnitude. A horizontally
  varying control must still respond with VIC enabled.
* Three additional configurations use full VIC, diffusion, settling
  and a dye tracer together with HLLC and WENO-Z. The horizontal strip,
  Cartesian box and six-panel sphere passed on local blocks and two
  Gloo ranks. The reversed panel impulse tests tracer transfer directly.
* ``test_perturbation_kinetics.py`` compares registered kinetics with
  saturation adjustment alone in FP32 and FP64, with filtering on and
  off. On the reduced Jupiter deck both runs agree through the first
  two stages. The last stage redistributes water and ammonia among
  vapor, cloud and precipitation while conserving each family. Dry
  density, momentum and gas energy agree exactly between the two runs.
* The coupled moist strip test uses 16 horizontal and 32 vertical cells,
  two tracers, viscosity and thermal diffusivity of 100 m²/s and a
  2 m/s fall speed. It advances 20 adaptive steps with partial and full
  VIC at CFL 1.2 and 1.8 on CPU and CUDA. All eight runs completed
  without a retry. The largest relative drift in integrated dry air,
  total water or either tracer was :math:`2.97\times10^{-8}`. The largest
  relative deviation of the uniform mixing ratio was
  :math:`6.59\times10^{-7}`. Separate tests make diffusion, constant
  terminal speed and Stokes settling each control the step.
* The filtered six-panel rest and edge-pulse tests passed on CPU and CUDA
  with all four explicit solver combinations, partial VIC with LMARS and
  WENO5, and full VIC with HLLC and WENO-Z. A moist six-panel test with
  LMARS, WENO5, full VIC, diffusion and settling also conserved dry air,
  water and two tracers within a relative tolerance of :math:`2\times10^{-6}`
  over three 1 s steps on both devices. The two-block CUDA Straka and Bryan
  runs also passed all combinations through 8 s at CFL 1.8. These are
  short integration checks. Only HLLC with WENO-Z has full-duration
  field comparisons here. The distributed mesh tests used Gloo. At commit
  ``a49593d4`` a reviewer also verified the eager Straka and Bryan runs on
  two GPU ranks over UCX against one rank. The two-host timings below
  cover JW06 only.


CUDA graphs with the filter enabled
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Use a local cubed sphere on one GPU with all panels in one process.
For a deck meeting the other capture requirements, set the integration
options as follows. The 3D filter is active above CFL 0.7.

.. code-block:: yaml

   integration:
     type: rk3
     implicit-scheme: 0
     cfl: 1.2
     execution: cuda-graph
     execution-strict: true
     redo: true

The device graphs pack and unpack the panel edges. Each stage runs four
host exchanges between graphs, one for the projected packet and one per
smoothing pass. The executor retains distinct send and receive tensors for
each exchange. A changing physical step uses the device time step. After
changing the configured CFL or the filter switch, call
``block.bump_config_generation()`` before advancing.

The FP32 and FP64 graph tests use a pressure pulse crossing a panel seam and
four different time steps. Each compares every owned primitive and conserved
value against eager execution after each step, checks that the filter
changes the result, and counts the exchanges. Six blocks require 18 stage
captures and 72 replays. A 24-block mesh requires 72 captures and 288
replays. Both must report zero eager stages. The EOS limiter with passive
tracers still requires eager execution.

JW06 checks with automatic communication
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For each precision, the distributed perturbation run on dart10 and
dart11 used three whole panels per process. The single-GPU reference
used all six panels in one process. Both ran 26 levels for 300 simulated
seconds with a step boundary at 60 seconds.

* Filtered eager runs used CFL 1.8 on C48 and C96.
* Unfiltered strict CUDA graph runs used CFL 0.9 on C48.

In all six comparisons the timestep sequences were identical and the
owned conserved fields on each physical panel matched bit for bit at
the start and end. Each comparison used the same precision on both
sides. The unfiltered C48 speed test on dart10 also passed all nine
pairs, with median times of 5.964 s in FP32 and 8.593 s in FP64 for
100 steps. This test compares the two default JW06 modes on one GPU.

Earlier single-GPU JW06 timings with filtering
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The disturbed JW06 case used six panels, 26 levels, FP32 perturbations,
HLLC and WENO5 on Quadro RTX 4000 GPUs. The two grids ran on different
GPUs on the same host. Each mode ran three times in fresh processes,
rotating the order within each trial. The table gives median wall seconds
for model time 60 to 300 s. The first 60 s included graph capture and
warm-up and were excluded from timing. All runs finished without retries.

.. csv-table:: Time to advance 240 simulated seconds
   :header: "Grid", "Main graph at 0.9 (s)", "Filtered eager at 1.8 (s)", "Filtered graph at 1.8 (s)", "Speedup over main"

   C48, 3.163, 3.026, 2.042, 1.55×
   C96, 10.661, 7.228, 6.257, 1.70×

The filtered runs took 41 timed steps and main took 82. The last column
therefore includes the effect of increasing the CFL. At the same filtered
CFL, graph replay sped up eager execution by 1.48× at C48 and 1.16× at
C96. Each filtered graph run recorded 18 captures, 936 replays including
warm-up and zero eager stages. The first trial saved every owned conserved
field at 300 s. Filtered eager and graph values were bitwise equal on
both grids. Against main at ``0a080867``, the volume-weighted RMS difference
in lowest-level pressure was 0.258 Pa at C48 and 0.079 Pa at C96. These
short runs do not establish long-time accuracy.


Historical JW06 timings on two hosts
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The next three experiments measured successive changes to the exchange
schedule before Snapy made it automatic. The columns describe the
schedules tested at the time. The current solver selects the schedule
from the mesh partition. The measurements apply to the indicated builds
and hardware.

**Overlapping panel exchanges with computation**

Each rank used one Quadro RTX 4000 GPU and three adjacent panels, with
UCX over 1 Gb/s Ethernet between dart10 and dart11. The disturbed JW06
case used 26 levels, FP32 perturbations, HLLC, WENO5 and the acoustic
filter in eager mode at CFL 1.8. Each run warmed up for 60 simulated
seconds, then timed 41 RK3 steps over the next 240 simulated seconds.
The table gives the median of three runs, using the slower rank's time.
The order of the three two-host schedules rotated between trials.

.. csv-table:: Wall seconds and reduction relative to grouped exchange without overlap
   :header: "Grid", "One GPU", "Overlap off", "Vertical only", "Full overlap", "Time saved"

   C48, 2.409, 2.959, 2.848, 2.845, 3.8%
   C96, 6.066, 5.277, 5.124, 5.013, 5.0%
   C192, 21.444, 14.396, 14.043, 13.902, 3.4%

An intermediate build overlapped only the vertical flux with the
panel exchange. The other two columns used the same binary, one
without overlap and one with overlap in both the vertical sweep and
the filter. The implementation is recorded in ``78e15f72``.
Every run reproduced the one-GPU timestep sequence and the initial
and final owned conserved fields on each physical face bit for bit.

At C96 the two hosts reached 1.21× the throughput of one GPU, with
about 7.32 MB sent per host per step in both schedules. At C48, the
vertical sweep accounted for nearly all of the improvement and one
GPU still finished first. With the filter off and strict CUDA graph
execution at CFL 0.9, overlapping the vertical sweep reduced wall time
by 4.5% at C48 and 3.1% at C96. Timings depend on the interconnect and
the work available between posting an exchange and waiting for it.


**Compact filter strips and batched requests**

A separate test on dart10 and dart11 held face placement and overlap
fixed. It compared full strips and separate requests with compact
strips and per-panel batching (``cf7ccd92``). The test used the same filtered
JW06 case and timing window as above. Each row reports three fresh pairs
with alternating execution order. Time saved compares the two-host
medians. Traffic is the mean of the two hosts' outgoing interface byte
counts per step, reported as a median across runs in decimal MB. It
includes the other exchanges and network protocol overhead.

.. csv-table:: Wall seconds and outgoing MB per host per RK3 step
   :header: "Grid", "One GPU", "Batch off", "Batch on", "Time saved", "MB off", "MB on"

   C48, 2.333, 2.904, 2.793, 3.8%, 3.831, 3.434
   C96, 6.043, 5.070, 4.905, 3.2%, 7.325, 6.693
   C192, 21.301, 13.897, 13.533, 2.6%, 14.304, 13.191

All 18 two-host trials reproduced the one-GPU timestep sequence and
initial and final owned conserved fields bit for bit. Batching reduced
elapsed time in eight of nine pairs. C48 had overlapping ranges of
2.819–2.907 s without batching and 2.755–2.836 s with batching. One
GPU still finished first there. At C96 and C192 the two hosts delivered
1.23× and 1.57× the throughput of one GPU.


**Two filter exchanges per stage**

On dart10 and dart11, three alternating pairs per grid used the same
binary (``d5f17cbc``) with adjacent faces, overlap and batching in both
runs. Only the number of filter exchanges varied. The workload and
timing window matched the compact-strip experiment. Times are medians over
41 timed steps, taking the slower rank in each trial.

.. csv-table:: Wall seconds for 240 simulated seconds and speedup over one GPU
   :header: "Grid", "One GPU", "Four rounds", "Two rounds", "Time saved", "Speedup"

   C48, 2.288, 2.809, 2.564, 8.7%, 0.89×
   C96, 6.027, 4.895, 4.720, 3.6%, 1.28×
   C192, 21.305, 13.529, 13.499, 0.2%, 1.58×

All 18 distributed trials matched the single-GPU timestep sequence and
initial and final owned conserved fields bit for bit. All three pairs
improved at C48 and C96. At C192 the median difference was smaller than
the run-to-run variation, and one of the three pairs was slower.

A separate C48 counting run recorded 72 outgoing filter messages per
rank per RK3 step with four exchanges per stage and 36 with two. Both
sent exactly 988,416 bytes of filter data per rank. The smaller grid
benefited most from fewer synchronization points, although one GPU
still finished first at C48.

With both GPUs on dart11, the same paired experiment saved 0.4% at C48
and 0.1% at C96. C192 took 0.1% longer. These differences were within
the spread of the timings. The clearest benefit was on the two smaller
grids when messages crossed the Ethernet link.


Earlier unfiltered cubed-sphere checks
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Before the automatic scheduling change, the unfiltered sphere tests
passed all nine cases, including exact rest for 100 steps with HLLC and
LMARS on CPU and CUDA at both panel interpolation orders. The existing
JW06 C48/L26 speed gate passed all nine pairs in strict CUDA graph mode
with the filter off.

A separate check compared every owned conserved component of the default
JW06 FP32 mode with main after ten 1 s RK3 steps. The results were bitwise
equal at C48/L26 with six blocks and C16/L26 with 24 blocks. Each used
strict CUDA graph replay. These checks protect the existing solver.
They do not establish a speedup for the optional three-dimensional filter.

To check for overhead when filtering is off, the default FP32 benchmark
also ran in nine alternating main and branch pairs on dart11 GPU 0. Each
process used C48/L26, ten warm-ups, 100 timed 1 s RK3 steps, and strict
CUDA graph replay. The medians were 5.9923 s on main and 5.9843 s on the
branch tested at the time. The difference of 0.13% lies within the
observed variation across runs (5.895–6.017 s on main and 5.923–6.011 s
on the branch).

Reproduction
------------

Use the repository build prerequisites, a compatible CUDA toolkit, and
NetCDF. The Python analysis needs PyYAML, NumPy, netCDF4 and Matplotlib.
Use fresh directories for both builds. To reproduce the reference with
identical initial conditions and stopping logic, extract main and copy
only the two example drivers into that scratch tree. Run these commands
from the checkout containing the filter.

.. code-block:: bash

   reference=$(mktemp -d)
   git archive 0a080867 | tar -x -C "$reference"
   cp examples/{straka,bryan}.cpp "$reference/examples/"
   flags=(-DCMAKE_BUILD_TYPE=Release -DBUILD_EXAMPLES=ON -DCUDA=ON
          -DNETCDF=ON -DPNETCDF=OFF -DUCX=OFF)
   cmake -S "$reference" -B build-main "${flags[@]}" -DBUILD_TESTS=OFF
   cmake -S . -B build "${flags[@]}" -DBUILD_TESTS=ON
   cmake --build build-main --target straka.release bryan.release
   cmake --build build --target straka.release bryan.release \
       test_acoustic_filter test_acoustic_mesh.release test_riemann.release

.. code-block:: bash

   for c in straka robert bryan; do
       python docs/derivations/acoustic_cases.py --case "$c" --build build-main \
           --cfl 0.9 --output "runs/main/$c/$c.yaml"
       python docs/derivations/acoustic_cases.py --case "$c" --build build \
           --cfl 1.5 --acoustic-filter --output "runs/filtered/$c/$c.yaml"
       python docs/derivations/compare_acoustic.py --case "$c" \
           --reference runs/main/"$c"/*.00001.nc \
           --candidate runs/filtered/"$c"/*.00001.nc
   done
   python docs/derivations/plot_acoustic.py --runs runs --output docs/_static/acoustic
   python docs/derivations/check_acoustic_filter.py
   python docs/derivations/plot_acoustic_filter.py

The filtered runs reported above used ``--cfl 1.8``, which is now rejected.
At 1.5 these commands take about 20% more filtered steps. Each run writes the
deck, ``run.log``, ``run.json`` and the initial and final snapshots
together. To repeat the bypass check, run the filtered
Straka command at ``--cfl 0.9`` in a separate folder. To repeat the short
two-block tests add ``--blocks 2 --tlim 8`` and select ``--solver lmars``
or ``--solver hllc`` together with ``--recon weno5`` or ``--recon wenoz``.
The field comparison script expects one snapshot per time on a single
global grid. Use the mesh tests for distributed comparisons.

Run the native checks and, with the matching Python extension installed,
the panel regressions and default speed gate.

.. code-block:: bash

   ctest --test-dir build --output-on-failure \
       -R '^(test_acoustic_filter_.*|test_acoustic_mesh.*|test_riemann.release|test_options_pyi)$'
   python tests/test_acoustic_coupling.py
   python tests/test_acoustic_coupling.py --case tracer_walls
   python tests/test_perturbation_kinetics.py
   python tests/test_acoustic_sphere.py
   python tests/test_acoustic_sphere.py --case corner_momentum
   python tests/test_acoustic_sphere.py --case graph
   python tests/test_pert_sphere.py --case rest
   python tests/bench_jw06.py --device cuda --resolution 48

The two-process CTests launch ``torchrun`` with Gloo. A distributed CUDA
deployment needs a UCX-enabled build and environment. The example builds
above intentionally exercise local CUDA and distributed CPU separately.

Implementation map
------------------

* ``src/hydro/hydro_forward.cpp`` applies the correction at the end of
  the hydro stage for tracer-free runs. With tracers,
  ``src/mesh/meshblock_advance.cpp`` applies it once both increments
  are complete. ``src/hydro/acoustic_filter.cpp`` selects the
  operator, exchanges fields, transforms velocities and adds gravity work.
* ``src/hydro/hydro.cpp`` passes the exchange through the second column solve
  and combines the acoustic and source step limits.
  ``src/implicit/implicit_hydro.cpp`` keeps the first solve's factors for it.
  ``src/sedimentation/sed_hydro.cpp`` supplies the terminal speed bound.
* ``src/hydro/acoustic_filter.h`` defines ``AcousticFilter<Real>`` once for
  both precisions and devices. The host selects ``float`` or ``double``
  from the stage tensor. The CPU loop and the CUDA kernels call the same
  cell operations. ``src/hydro/acoustic_filter.cu`` launches the kernels
  on the current device stream.
* ``src/eos/ideal_moist.cpp`` supplies the species coefficients.
  ``src/riemann/riemann.cpp`` and ``src/riemann/riemann_kernels.h`` implement
  pressure departures and reference energy transport.
* ``tests/test_acoustic_filter.cpp`` checks the local algebra.
  ``tests/test_acoustic_mesh.cpp`` compares partitions and conserved budgets.
  ``tests/test_acoustic_coupling.py`` checks coupled transport and step limits.
  ``tests/test_acoustic_sphere.py`` exercises the active six-panel path.
