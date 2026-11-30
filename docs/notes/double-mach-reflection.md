# Mach-10 double Mach reflection

This experiment compares Snapy with the Cartesian shock problem in Wang (2025). It also measures the standard Snapy hydro integrator on the same initial data. The controlled precision comparison uses Snapy's ideal-gas EOS, piecewise linear reconstruction (PLM) and HLLC solver in both directions. [Wang, §IV.3, Figure 9 and Table 1](https://arxiv.org/html/2501.02317v2#S4.SS3)

At 4096 × 1024 the standalone Cartesian mixed-precision driver ran **1.82× faster than its FP64 control**. The production comparison below times full RK2 steps with the moving boundary and matched pressure and redo settings. After 6,554 steps to t = 0.2 the standalone driver's relative L1 density difference was **0.00161%**, with a **3.51%** peak near the initial shock foot. Wang reported a peak of approximately 1% or less. [Wang, §IV.3](https://arxiv.org/html/2501.02317v2#S4.SS3)

## One-GPU performance

Throughput is in millions of interior cell updates per second. Each cell update includes both Heun stages. Speedups divide each throughput by the FP64 throughput in the same row.

| Solver and GPU, 4096 × 1024 | FP64 | Mixed | FP32 | Mixed speedup | FP32 speedup |
|---|---:|---:|---:|---:|---:|
| Snapy Cartesian operator driver, Quadro RTX 4000 | 32.65 | 59.30 | 84.21 | 1.82× | 2.58× |
| Kratos, RTX 2080 Ti | 93 | 690 | 920 | 7.42× | 9.89× |
| Kratos, RTX 4090 | 290 | 1,600 | 2,100 | 5.52× | 7.24× |

The Snapy rates are medians of six 100-step runs after ten warm-up steps, covering all six orders of the three modes on dart10 GPU 0. The ranges were 27.90–32.97 (FP64), 48.33–59.61 (mixed) and 84.12–84.27 (FP32). The clock brackets the time loop with CUDA synchronization and excludes initialization, field diagnostics and file output. Wang reports 100-step averages on different GPUs. The ratios within each row show the precision benefit on that system. [Wang, Table 1](https://arxiv.org/html/2501.02317v2#S4.T1)

### RTX 5090 production RK2 performance by revision

Each revision ran the same 4096 × 1024 Double Mach case on one RTX 5090
on dungeon3 with PLM reconstruction, HLLC, total-pressure fluxes, strict CUDA
graph execution and redo disabled. Each value is the median of six runs with
10 warm-up steps and 100 timed steps. One cell update includes both RK2 stages.

| Revision | Change | FP64 ms/step | Mixed ms/step | FP64 million cells/s | Mixed million cells/s |
|---|---|---:|---:|---:|---:|
| `0fa6b05d` | PR #387 baseline before kernel fusion | 31.82 | 21.26 | 131.8 | 197.3 |
| `2d8e2c38` | Compute both PLM face states in one kernel | 18.64 | 14.93 | 225.0 | 280.9 |
| `af845750` | Fuse flux divergence and RK updates | 13.15 | 9.82 | 318.9 | 427.1 |
| `dfedf883` | PLM remeasured after adding WENO-Z | 13.14 | 9.81 | 319.2 | 427.5 |

From the PR #387 baseline to `dfedf883`, throughput increased **2.42× in
FP64** and **2.17× in mixed precision**. At `dfedf883`, the mixed run
achieved 1.34× the throughput of the FP64 run.
Wang reported 290 million cells/s in FP64 and 1,600 million cells/s in mixed
precision (5.52×) for Kratos on an RTX 4090. The GPU models differ.
[Wang, Table 1](https://arxiv.org/html/2501.02317v2#S4.T1)

To reproduce, copy `examples/double_mach.yaml`, set `integration.redo` to
`false`, `integration.execution` to `cuda-graph` and
`integration.execution-strict` to `true`. Select total pressure with
`dynamics.perturbation-flux: false`. Run from the build's tests directory
with `deck` set to the path of that copy.

```sh
../bin/double_mach.release "$deck" cuda mesh-fp64 1024 100 10 1024
../bin/double_mach.release "$deck" cuda mesh-fp32 1024 100 10 1024
```

### Production RK2 CUDA graphs

Both production modes capture each RK2 stage once with the default CUDA
execution setting. The moving shock boundary is updated before each replay.
The timer includes this update and the host's step-acceptance check.

| Grid | Production precision | Eager ms/step | Graph ms/step | Eager / graph |
|---|---|---:|---:|---:|
| 256 × 64 | FP64 | 6.18 | 2.14 | 2.88× |
| 256 × 64 | Mixed | 7.76 | 2.47 | 3.14× |
| 4096 × 1024 | FP64 | 175.65 | 175.41 | 1.00× |
| 4096 × 1024 | Mixed | 169.10 | 169.15 | 1.00× |

Values are medians of three wall-clock runs per configuration on dart10 GPU 0
(Quadro RTX 4000, 8 GiB). Both grids used one whole block. The smaller grid
used 10 warm-up and 200 timed steps, and the larger grid used 6 warm-up and
30 timed steps. To reproduce, set `integration.execution` to `eager` or
`cuda-graph` in a copy of the deck and run the production driver with
`64 200 10 64` or `1024 30 6 1024` after the precision argument.

### Pressure flux and step acceptance

For the gravity-free mixed-precision shock, set `dynamics.perturbation-flux`
to `false` to reconstruct total pressure. Both directions share one FP32
primitive buffer. HLLC carries pressure in the momentum flux, which removes
the separate background-gradient calculation. Set `integration.redo` to
`false` to skip the per-step acceptance checks. The shock driver uses a fixed
timestep and computes endpoint diagnostics from conserved variables, so it
can also skip the final primitive refresh when there are no configured outputs.

| Total-pressure flux, 4096 × 1024 | Conventional FP64 | Production mixed | FP32 / FP64 speedup | Mixed wins |
|---|---:|---:|---:|---:|
| Redo on | 177.46 ms | 117.81 ms | **1.51×** | 6/6 |
| Redo off | 166.76 ms | 105.76 ms | **1.58×** | 6/6 |

These are median wall-clock milliseconds per complete production RK2 step
at `14f93ae9` on dart10 GPU 0 (Quadro RTX 4000). Six rounds timed each of six
configurations once. Each configuration occupied every position in the run
order once. One 4096 × 1024 block ran six warm-up steps and 30 timed steps.
Each run recorded two captures and 72 replays under strict CUDA graph execution.

With split pressure enabled, mixed took 170.07 ms with redo on and
158.16 ms with redo off. With redo on, using total pressure instead
reduced mixed wall time by 30.7%. Turning redo off then
saved a further 12.05 ms per step. Together the switches gave 1.61×
within mixed precision. The earlier 1.05× production speedup compared
split-pressure mixed with conventional FP64 in eager mode.

To reproduce the GPU comparison, copy `examples/double_mach.yaml`, set
`integration.execution` to `cuda-graph`, `integration.execution-strict` to
`true`, and specify `integration.redo` and `dynamics.perturbation-flux`.
For each setting, run the commands below from the build's tests directory.
The FP64 control uses total pressure throughout. For the two extra
split-pressure samples, run just the mixed command with the split enabled.

```sh
../bin/double_mach.release "$deck" cuda mesh-fp64 1024 30 6 1024
../bin/double_mach.release "$deck" cuda mesh-fp32 1024 30 6 1024
```

On the Apple M1 Max, a 1024 × 256 block used four Torch threads in eager mode.
With redo on, FP64 took 52.71 ms/step and mixed took 42.97 ms/step (1.23×).
With redo off they took 50.92 and 39.74 ms/step (1.28×). Mixed won all four
pairs with each setting. Use the two commands above with `cpu`, `256 30 6 256`,
an eager deck, and `OMP_NUM_THREADS=4 MKL_NUM_THREADS=4` to reproduce.

At 1024 × 256, both mixed configurations completed 1,639 steps to t = 0.2 with redo on.
Against the production FP64 density field, the relative L1 error was
2.17e−7 with split pressure and 1.28e−7 with total pressure. The maximum
pointwise relative errors were 1.29e−4 and 1.75e−5 respectively. Turning
redo off gave the same total-pressure density field bit for bit. On the
128 × 32 CUDA regression grid, split gave a slightly smaller relative L1
error (4.98e−8 split and 5.84e−8 total). The shipped example selects total
pressure for its lower step cost and its accuracy at 1024 × 256.

### Eager production performance

Three rotating rounds on dart11 GPU 0 (Quadro RTX 4000) timed one
4096 × 1024 block for 100 accepted RK2 steps after ten warm-ups. Each
round ran conventional FP64, the preceding production FP32 binary, and
the production Wang-style mixed policy on the same card.

| Production policy | Median seconds | Million cell updates/s |
|---|---:|---:|
| Conventional FP64 | 17.764 | 23.61 |
| Previous FP32 state and RK | 15.456 | 27.14 |
| Wang-style mixed with FP64 state and RK | 16.980 | 24.70 |

The new policy took 9.9% more time than the preceding FP32 policy on this
shock benchmark and ran 1.05× faster than conventional FP64. Its relative
L1 density error at 1024 × 256 decreased by 22.5×. The new binary's FP64
control reproduced the archived production FP64 density field bit for bit
after all 1,639 steps.

### Production controls before FP64 conserved accumulation

At the paper's 4096 × 1024 resolution the ordinary `MeshBlock::forward` path achieved **22.89 M cells/s in FP64 and 27.05 M cells/s in atmospheric `precision=float32` (1.18×)** on dart10 GPU 0. Both modes fit on the device as a single block. At 1024 × 256 the rates were 21.41 and 24.97 M cells/s (1.17×). Both use the standard dry ideal-moist EOS, both RK2 stages and the usual accepted-step check. The atmospheric FP32 mode uses the upstream gas as the anomaly reference and enables perturbation flux. The default CUDA executor reported zero graph replays for RK2 on this revision.

At 1024 × 256 on the same GPU the controlled driver achieved 32.35, 59.88 and 83.74 M cells/s (1.85× mixed and 2.59× FP32). On the Apple M1 Max CPU with four Torch threads it achieved 7.44, 10.12 and 11.91 M cells/s (1.36× and 1.60×). The production controls and the smaller-grid comparisons use the median of three runs per mode. The production and controlled drivers do different amounts of work per step, so each speedup uses its own FP64 baseline.

### Where the mixed step spends time

One warmed RK2 step on dart11 GPU 1 at 4096 × 1024 gave these Nsight Systems measurements. Durations are summed GPU milliseconds. The arithmetic row counts ATen add, multiply and divide functors. The tensor copy row counts ATen direct-copy kernels including dtype conversions. CUDA memcpy events appear in their own row.

| One RK2 step | FP64 | Mixed | FP32 |
|---|---:|---:|---:|
| HLLC flux kernel, 16 launches | 18.34 | 3.89 | 3.86 |
| Cell-centred conserved-to-primitive conversion, 8 launches | 10.26 | 10.45 | 1.18 |
| ATen add, multiply and divide, 301 launches | 65.33 | 33.50 | 28.19 |
| Tensor copy kernels | 11.30 | 11.91 | 5.78 |
| All GPU kernels | 121.77 | 67.81 | 47.07 |
| GPU kernel launches | 605 | 629 | 605 |
| Device-to-device memcpy, 96 transfers | 4.77 | 2.55 | 2.55 |
| Device-to-device volume, MiB | 787.2 | 393.6 | 393.6 |

The mixed HLLC flux kernel ran 4.72× faster and used 5.7% of the mixed kernel time. Its cell-centred primitive recovery still took 10.45 ms in FP64. The 24 extra mixed-mode copy launches narrow the primitive field once and widen each directional face flux once per strip and stage. They account for 4.30 ms, included in the 11.91 ms copy total. The arithmetic and tensor-copy rows together account for two-thirds of the mixed kernel time. These measurements identify costs in Snapy. Quantifying how much of the cross-code gap comes from kernel organization requires running both codes on the same GPU.

## Production RK3 with WENO-Z

This comparison uses one block, total-pressure HLLC fluxes, eager execution
and a fixed timestep. Each cell update covers all three RK3 stages. The moving
inflow is evaluated at stage times 0, 1 and 1/2 in units of the timestep.
Both Snapy modes keep the conserved state and RK accumulation in FP64. The
mixed mode uses FP32 for reconstruction and the face fluxes.

Copy `examples/double_mach.yaml` and set both reconstruction types to
`wenoz` with `shock: true` and `scale: false`. Set `integration.type: rk3`,
`integration.execution: eager`, and `integration.redo: false`. Under
`dynamics.equation-of-state`, set `limiter: true`, `density-floor: 1e-6`,
`pressure-floor: 1e-3`, and `temperature-floor: 1e-8`. Use `weno5` in the
same deck for the Jiang–Shu control. Run from the build's tests directory.

```sh
../bin/double_mach.release "$deck" cuda mesh-fp64 1024 100 10 1024
../bin/double_mach.release "$deck" cuda mesh-fp32 1024 100 10 1024
../bin/double_mach.release "$deck" cuda mesh-fp64 256 0 0 256 density.f64
```

Each configuration ran six times on dungeon3’s RTX 5090 at 4096 × 1024,
with ten warm-up steps and 100 timed steps per run. The tables show medians.
The first table was measured at revision `062bf69b`, when `weno5` still used
the single-face kernel.

| Production solver at `062bf69b` | FP64 ms/step | Mixed ms/step | FP64 MCell/s | Mixed MCell/s |
|---|---:|---:|---:|---:|
| Snapy WENO5-JS | 86.59 | 30.31 | 48.44 | 138.37 |
| Snapy WENO-Z | 30.40 | 25.80 | 137.97 | 162.60 |
| AthenaK WENO-Z | 35.57 | — | 117.91 | — |

At `062bf69b`, WENO-Z improved the full Snapy step by 2.85× in FP64 and
1.18× in mixed precision, and Snapy FP64 ran 1.17× as fast as AthenaK FP64.

Revision `5136373b` moved `weno5` onto the same paired cell kernel, which
made the Jiang–Shu control much faster. The following medians were measured
at `5136373b` on an RTX 5090 (nvcc 12.9.86, torch 2.10.0+cu128) with the
deck and commands above, six rotating rounds per configuration, dropping one
run that shared the GPU with another job. The evidence is in
[review 6107042239 of PR #392](https://github.com/chengcli/snapy/pull/392#pullrequestreview-6107042239).

| Production solver at `5136373b` | FP64 ms/step | Mixed ms/step | FP64 MCell/s | Mixed MCell/s |
|---|---:|---:|---:|---:|
| Snapy WENO5-JS | 57.67 | 26.79 | 72.73 | 156.56 |
| Snapy WENO-Z | 29.67 | 25.91 | 141.37 | 161.88 |

At `5136373b`, WENO-Z improves the full Snapy step by 1.94× in FP64 and
1.03× in mixed precision. The WENO-Z time itself is unchanged within 2.5%
between the two revisions; the smaller ratio comes from the faster
Jiang–Shu control. On an arm64 CPU
with two threads at 256 × 64, Snapy FP64 went from 13.32 to 9.05 ms
(1.47×) and mixed from 13.45 to 10.36 ms (1.30×). CPU medians cover
seven alternating runs with five warm-up and 30 timed steps.

The paired reconstruction kernel shares the three smoothness indicators
between the two faces, writes the ghost faces directly and returns the
cell value on constant stencils. On fully varying random input
(`5 × 1 × 512 × 1024`), two CUDA reconstruction sweeps took 2.133 ms
with Jiang–Shu and 0.933 ms with WENO-Z in FP64 (2.29×). The corresponding
FP32 times were 0.199 and 0.052 ms (3.83×). These are CUDA event medians
for reconstruction alone.

Nsight Systems averaged the following times over eight complete RK3 steps at
4096 × 1024, measured at revision `062bf69b`. The WENO-Z trace recorded six
paired reconstruction launches per step, one per active direction per stage.
The reconstruction row also includes face floors.

| Profiled ms per RK3 step at `062bf69b` | Snapy JS FP64 | Snapy Z FP64 | Snapy Z mixed | AthenaK Z FP64 |
|---|---:|---:|---:|---:|
| Reconstruction | 59.48 | 3.39 | 1.46 | 24.65 |
| Flux divergence, tendency and RK update | 6.66 | 6.67 | 7.38 | 3.56 |
| Face thermodynamics and HLLC | 8.73 | 8.71 | 3.15 | 5.01 |
| Cell thermodynamics | 10.49 | 10.50 | 12.45 | 1.79 |
| Other GPU work | 0.89 | 0.88 | 1.18 | 0.31 |
| Time outside recorded GPU activity | 0.17 | 0.17 | 0.18 | 0.15 |
| Profiled wall time | 86.42 | 30.32 | 25.80 | 35.46 |
| GPU kernel executions per step | 476 | 464 | 500 | 40 |

At `5136373b`, where `weno5` also uses the paired kernel, an
`nsys profile --trace=cuda` run at 4096 × 1024, differenced as (40-step − 20-step) / 20,
gives 446 GPU kernel executions per step for both JS FP64 and Z FP64 and 482 for
both mixed configurations. The JS FP64 reconstruction time falls to 30.26 ms
per step, and the Z FP64 reconstruction plus face floors takes 2.54 ms. These
head values come from
[review 6107042239](https://github.com/chengcli/snapy/pull/392#pullrequestreview-6107042239);
the other rows of the table were not re-profiled at the head.

At 1024 × 256, both WENO-Z precisions reached t = 0.2 in 1,639 steps.
The incident front was within 0.93 cell of the analytic position on both
sampled rows. Upstream density stayed at 1.4. The relative L1 density
difference between Snapy and AthenaK in FP64 was 1.33e-9 with WENO-Z
and 3.31e-3 with Jiang–Shu. Snapy mixed differed from Snapy FP64 by
7.78e-5 with WENO-Z. AthenaK used matching density and pressure floors.
[Upstream WENO-Z implementation](https://github.com/IAS-Astrophysics/athenak/blob/c5a0d7f9155a70149931bf0be5a4ffb673f2532a/src/reconstruct/wenoz.hpp)

After moving all schemes to paired cell reconstruction, the same 4096 × 1024
WENO-Z case ran in 29.291 ms per FP64 RK3 step and 25.670 ms per mixed step.
The previous PR tip (`3cec242c`) took 30.329 and 25.845 ms respectively.
Each precision won six of six alternating pairs on an RTX 5090, using eager
execution, ten warm-up steps and 100 timed steps per run.

## Accuracy at t = 0.2

![FP64 density, mixed-precision density, and their relative difference](figures/double-mach-reflection.png)

Pointwise differences use `abs(rho - rho64) / rho64`. The relative L1 difference uses `sum(abs(rho - rho64)) / sum(rho64)`. Both use every interior cell, including shocks. Wang reports a maximum mixed/FP64 density difference of about 1% or less at 4096 × 1024. Each code compares against its own FP64 field. [Wang, Figure 9](https://arxiv.org/html/2501.02317v2#S4.F9)

| Grid | Mixed maximum | Mixed relative L1 | FP32 maximum | FP32 relative L1 |
|---|---:|---:|---:|---:|
| 256 × 64 | 1.80e−6 | 6.60e−8 | 1.03e−5 | 4.81e−7 |
| 512 × 128 | 1.42e−5 | 1.15e−7 | 5.78e−5 | 1.18e−6 |
| 1024 × 256 | 2.40e−5 | 1.27e−7 | 1.04e−3 | 3.04e−6 |
| 4096 × 1024 | 3.51e−2 | 1.61e−5 | 4.19e−2 | 3.37e−5 |

At full resolution, 99% of cells had a mixed/FP64 difference below 0.0118%. Of 4,194,304 cells, 255 exceeded 1%. The worst was at (0.17139, 0.04053), just above the initial shock foot at x = 1/6. The FP64 density there was 19.4462 and the mixed density was 18.7635. The pure FP32 run reached a 4.19% peak at (0.18604, 0.06006). The near-top FP64 incident front at y = 0.97705 was within one cell of its analytic position. The full FP64, mixed and FP32 evolutions took 845.47, 465.77 and 327.00 seconds, respectively, on individual Quadros on dart10 and dart11. All three endpoint fields had finite conserved variables and positive density and pressure.

At 1024 × 256, the two independent FP64 time updates (controlled and production) agreed to a maximum relative density difference of 2.75e−12 after 1,639 steps. On the original production path with FP32 conserved storage, the difference from production FP64 was 4.90e−4 maximum and 4.88e−6 relative L1.

With FP64 conserved accumulation, the 1024 × 256 production run on dart10
GPU 0 gave the following density differences at t = 0.2. All entries use
the same production FP64 reference and are fractions.

| Implementation | Relative L1 | Maximum relative difference |
|---|---:|---:|
| Previous production FP32 | 4.877e−6 | 4.902e−4 |
| Production Wang-style mixed precision | 2.170e−7 | 1.287e−4 |
| Controlled Wang-style mixed precision | 1.270e−7 | 2.400e−5 |

## Numerical setup

The domain is [0, 4] × [0, 1] with square cells and ideal-gas γ = 1.4. Ahead of the incident shock, (ρ, u, v, p) = (1.4, 0, 0, 1). Behind it the state is (8, 8.25 cos 30°, −8.25 sin 30°, 116.5). At time t the incident front lies at x = 1/6 + (y + 20t)/√3. The bottom boundary imposes the postshock state left of x = 1/6 and reflects the normal momentum to the right. The top ghost cells follow the analytic shock at each stage. The left boundary supplies postshock gas and the right boundary extrapolates.

The fixed timestep is 0.2 / ceil(6.4 × Ny), giving 6,554 steps on the finest grid. Cell-centre initialization and the analytic boundary decision use FP64 coordinates across modes. The controlled solver uses Snapy's harmonic slope limiter. The paper specifies the physical problem and solver family, and leaves some implementation choices, including the timestep for this case, unspecified. The production control uses an equivalent constant-γ dry gas. [Input deck](../../examples/double_mach.yaml) · [Driver](../../examples/double_mach.cpp)

| Operator or storage | FP64 | Mixed | FP32 |
|---|---|---|---|
| Conserved state, primitive recovery and Heun predictor | FP64 | FP64 | FP32 |
| PLM face states and HLLC arithmetic | FP64 | FP32 | FP32 |
| Flux differencing and RK accumulation | FP64 | FP64 | FP32 |

The mixed driver widens the shared face flux before forming the conservative difference. The three controlled modes use the same eager operations and four 256-row strips at the largest resolution. Each strip reads its halo from the global stage state and runs the full stencil on both sides of a shared face. The strips keep the run on one 8 GiB GPU. Kratos keeps reconstruction data in GPU shared memory during flux calculation. The Snapy driver materializes intermediate tensors between PLM, HLLC and differencing. [Wang, §§III.2–III.3](https://arxiv.org/html/2501.02317v2#S3.SS2)

The production `mesh-fp32` mode now uses the mixed column of this table. Its
density and energy are FP64 anomalies relative to the uniform upstream gas.
It uses the dry limit of Snapy's ideal-moist EOS and the production boundary
and RK code. The shipped shock deck selects total pressure and step acceptance.
Older Double Mach decks that omit `perturbation-flux` keep the driver's split-pressure behavior.
The controlled `mixed` driver evolves total conserved variables.

## Reproduce

From a configured build with tests enabled, run from the build's tests directory so kintera can find its `nasa9.dat` resource. Arguments after the deck select device, precision, number of rows, timed steps, warm-up steps, strip height and an optional raw density output. Zero steps and zero warm-ups request the full scientific integration. The output contains native-endian FP64 density in row-major order with x varying fastest.

```sh
cmake --build build --target double_mach.release -j4
ctest --test-dir build -R '^test_double_mach$' --output-on-failure
cd build/tests
for mode in fp64 mixed fp32; do
  ../bin/double_mach.release ../bin/double_mach.yaml cuda "$mode" 1024 100 10 256
  ../bin/double_mach.release ../bin/double_mach.yaml cuda "$mode" 1024 0 0 256 "$mode.f64"
done
for mode in mesh-fp64 mesh-fp32; do
  ../bin/double_mach.release ../bin/double_mach.yaml cuda "$mode" 1024 100 10 1024
done
python ../../docs/notes/analyze_double_mach.py fp64.f64 mixed.f64 --fp32 fp32.f64 --plot reflection.png
python ../../tests/test_double_mach.py ../bin/double_mach.release ../bin/double_mach.yaml --device cuda
```

The CPU and CUDA regression checks advance all five modes to t = 0.2, locate the incident shock, verify reflected compression and undisturbed upstream gas, compare production and controlled RK2, and check that strip boundaries reproduce the whole-grid calculation. The CUDA regression also checks that production FP64 and mixed precision each capture two RK2 stages, replay them 410 times in 205 steps, and reproduce the eager final density field bit for bit. [Regression test](../../tests/test_double_mach.py)

For the kernel profile, run `nsys profile --trace=cuda --sample=none --cpuctxsw=none -o mixed ../bin/double_mach.release ../bin/double_mach.yaml cuda mixed 1024 1 3 256` from the same directory. Repeat with the two other arithmetic modes. Export with `nsys export --type=sqlite mixed.nsys-rep`. The two `cudaDeviceSynchronize` calls in the runtime trace mark the timer boundaries. Select GPU activity starting after the first call returns and finishing by the return of the second call.
