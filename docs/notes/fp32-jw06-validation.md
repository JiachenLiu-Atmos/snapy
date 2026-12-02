# Flat-bottom JW06 cubed-sphere validation

The case uses a reflecting spherical shell from 113 m to 30 km above the JW06 reference radius. Its latitude-dependent pressure, temperature and jets are evaluated at geometric height in FP64. The disturbed run adds the published 1 m/s zonal wind perturbation. The pressure diagnostic samples the lowest cell centre. The 120 s comparisons below test early evolution. The development of the baroclinic wave over several days requires a longer integration. [Jablonowski and Williamson (2006), equations 1–11](https://www.gfdl.noaa.gov/wp-content/uploads/files/user_files/pjp/qj_jablonowski_williamson_2006.pdf)

The benchmark uses the dry ideal-moist EOS, HLLC, WENO5, RK3, constant gravity and traditional Coriolis forcing. All six panels run on one device in one process. FP64 uses conventional total-state fluxes. FP32 uses anomaly storage and split fluxes. Both use the same physical options, timestep and accepted-step checks.

## FP64 conserved accumulation with FP32 face fluxes

The production mixed policy stores FP64 anomalies and uses FP64 area-weighted
flux differences and RK updates. The vertical reference kernel reads those
anomalies directly and evaluates the paired hydrostatic reconstruction in FP64.
The Cartesian shock accuracy comparison uses the same production policy.
[Double Mach reflection](double-mach-reflection.md)

In the six-panel CUDA rest test, the maximum speed divided by sound speed was
4.16e−11 after 20 cycles. A pressure pulse smaller than one FP32 spacing of
the background crossed the panel boundary with 6.79e−8 relative error against
the FP64 pulse response. The short C16/L8 JW06 comparison passed on six and
24 blocks, including bitwise agreement between CUDA graph replay and eager
mixed-precision evolution.

At 120 simulated seconds on dart10, the C48/L26 lowest-cell pressure differed
from conventional FP64 by 1.676e−5 Pa RMS for the disturbed jet and
1.682e−5 Pa for the balanced jet. The corresponding FP64 C48–C96 resolution
differences were 0.5320 and 0.5319 Pa RMS. The earlier FP32-storage policy
gave 9.45e−5 and 9.28e−5 Pa in the same short comparison. Reproduce the two
checks with `python tests/run_jw06_science.py --device cuda --seconds 120`
and the same command with `--balanced`.

### Production speed gate at `14f93ae9`

Each row compares two precision policies of the same binary. Both used
six panels, 26 levels, a 1 s timestep, ten warm-ups and 100 timed RK3 steps.
FP32 retained split pressure, the FP64 vertical reference, wide conserved
accumulation and the usual acceptance checks. Speedups divide the FP64
median wall time by the mixed median over nine alternating pairs.

| Grid and device | Conventional FP64 | Production mixed | FP32 / FP64 speedup | Mixed wins |
|---|---:|---:|---:|---:|
| C48/L26, dart10 GPU 0 | 10.576 s | 7.290 s | **1.45×** | 9/9 |
| C96/L26, dart11 GPU 1 | 38.739 s | 26.015 s | **1.49×** | 9/9 |
| C48/L26, Apple M1 Max CPU | 19.752 s | 18.851 s | **1.05×** | 9/9 |

For JW06 on the tested Quadro RTX 4000 GPUs, use split-pressure mixed precision.
It saved 27–33% of the wall time relative to conventional FP64 and resolved
weak atmospheric pressure gradients. At C48 it saved 31.1% (1.45×) on dart10
GPU 0 and 27.5% (1.38×) on dart11 GPU 1. At C96 it saved 32.8% (1.49×) on
dart11 GPU 1. [dart11 C48 timing](#when-split-face-pressure-helps)
On the M1 Max CPU, the 4.6% saving at C48 makes conventional FP64 a
reasonable first choice. For the
gravity-free GPU shock, use total-pressure mixed precision. With redo enabled,
its speedup over conventional FP64 was 1.51×, compared with 1.04× for
split-pressure mixed precision. [Double Mach timings](double-mach-reflection.md#pressure-flux-and-step-acceptance)

```sh
python tests/bench_jw06.py --device cuda --resolution 48
python tests/bench_jw06.py --device cuda --resolution 96
python tests/bench_jw06.py --device cpu --execution eager --resolution 48
```

The 24-block short JW06 run passed on CPU and CUDA, including bitwise
decomposition agreement. Maximum three-step pressure differences from
conventional FP64 were 2.38e−6 Pa on CPU and 2.99e−6 Pa on CUDA.
The 120 s balanced and disturbed CUDA runs reproduced the RMS errors above.
Eight targeted CPU CTests and four CUDA-build CTests passed. The CPU restart
check also exercised reading older FP32 checkpoints into wide conserved storage.

```sh
python tests/test_jw06.py --device cuda --subdivide 2
python tests/run_jw06_science.py --device cuda --seconds 120
python tests/run_jw06_science.py --device cuda --seconds 120 --balanced
ctest --test-dir /tmp/snapy-mailbox-compare/build --timeout 120 -R '^(test_double_mach|test_(redo_causes|stage_segments|cubed_sphere_seams|check_redo_parallel)\.release|test_(jw06_subdivided|fp32_policy)_python)$' --output-on-failure
ctest --test-dir /tmp/snapy-mailbox-compare/build -R '^test_fp32_restart_python$' --output-on-failure
ctest --test-dir /tmp/snapy-wang.bn37SK/native -R '^(test_double_mach_cuda|test_(stage_segments|redo_causes|cubed_sphere_seams)\.release)$' --output-on-failure
```

### When split face pressure helps

At C48/L26 we changed only `dynamics.perturbation-flux` in the mixed run.
Both arms used FP64 conserved anomalies, the FP64 vertical hydrostatic
reference, and full step acceptance. The science runs used the case's adaptive
RK3 timestep. The pressure errors below are volume-weighted RMS differences
against conventional FP64 at the lowest cell centre after 120 simulated seconds.

| C48/L26 CUDA | Mixed, total pressure | Mixed, split pressure | FP64 C48–C96 resolution difference |
|---|---:|---:|---:|
| Disturbed jet, pressure RMS | 0.004812 Pa | 0.00001676 Pa | 0.5320 Pa |
| Balanced jet, pressure RMS | 0.004802 Pa | 0.00001682 Pa | 0.5319 Pa |

Both policies passed this short resolution check. Split pressure reduced
the pressure error by about 286×. For the disturbed jet, the volume-weighted
RMS radial-velocity error over all interior cells fell from 2.48e−5 to 4.86e−8 m/s.

On dart11 GPU 1 (Quadro RTX 4000), three rotating rounds timed all three
policies on the same card. Each sample timed 100 accepted C48/L26 RK3 steps
under strict CUDA graph replay at a fixed 1 s timestep after ten warm-ups.
The median was 11.9393 s for conventional FP64, 8.6592 s for split mixed
precision and 8.6546 s for total mixed precision. The 0.053% difference
between the two mixed medians was smaller than their run-to-run spread.

The panel-edge pulse isolates the cause. The imposed perturbation is 0.001 Pa
on 100,000 Pa, where adjacent FP32 total pressures are 0.0078125 Pa apart.
We subtracted each policy's unperturbed first-stage horizontal momentum
and compared the response with FP64 total-pressure flux using the same anomaly
storage. On both CPU and CUDA, total-pressure FP32 gave zero response on the
neighbouring panels and 100% maximum error relative to the peak FP64 signal.
Split pressure reproduced that signal to 7.94e−8 relative error on CPU and
9.39e−8 on CUDA. In the separate CUDA isothermal rest test, maximum speed
divided by sound speed after 20 cycles was 2.42e−7 with total pressure and
4.16e−11 with split pressure. The FP64 total-pressure result was 4.08e−11.

The JW06 driver uses split pressure for mixed precision by default. Set
`dynamics.perturbation-flux: false` in a copy of its YAML alongside
`jw06.py` to run the total-pressure control. The FP64 control uses total
pressure in either case. From equivalent checkouts with those settings, run
the science and timing commands below. The panel test exercises both policies
in one invocation.

```sh
python tests/run_jw06_science.py --device cuda --seconds 120
python tests/run_jw06_science.py --device cuda --seconds 120 --balanced
python examples/jw06.py --device cuda --execution cuda-graph --mode fp32 --resolution 48 --levels 26 --warmup 10 --steps 100 --dt 1
python tests/test_cubed_sphere_cell_volume.py --device cpu --split-precision float32
python tests/test_cubed_sphere_cell_volume.py --device cuda --split-precision float32
```

### Earlier C48 accumulation comparison

Each timing below covers 100 accepted C48/L26 RK3 steps at a 1 s timestep,
after ten warm-ups. The GPU ran nine rotating rounds of the three policies
on dart11 GPU 1 (Quadro RTX 4000). GPU process sampling every two seconds
observed only the benchmark jobs on dart11. The CPU ran nine alternating
pairs on the Apple M1 Max. Times are medians.

| C48/L26 | Conventional FP64 | Previous production FP32 | New mixed policy | FP64 time / new time |
|---|---:|---:|---:|---:|
| CUDA graph replay | 11.954 s | 8.279 s | 8.688 s | 1.38× |
| CPU eager | 19.744 s | — | 18.996 s | 1.04× |

The new policy beat conventional FP64 in all nine pairs on each device.
On CUDA it took 4.9% more time than the previous FP32 policy. Median
peak allocation after warm-up was 334.0 MiB for new mixed precision,
325.8 MiB for the previous policy and 350.2 MiB for conventional FP64.
The standard two-policy gate runs with
`python tests/bench_jw06.py --device cuda --resolution 48`. The CPU command
is `python tests/bench_jw06.py --device cpu --execution eager --resolution 48`.

## FP32 traditional Coriolis, direct dry face thermodynamics and radial rotation

These measurements compare `471d98c4` with `59da471c`.

Traditional cubed-sphere Coriolis now evaluates both basis transforms and the cross product in FP32 directly from the FP64 primitive and metric buffers. The timestep product and forcing sum stay in FP64. Dry CUDA HLLC writes both sides’ energy, gamma and sound speed directly into their stage buffers. Radial face rotation evaluates the FP64 metric products in registers and writes the two final FP32 rows directly. The hydrostatic reference and cancellation-sensitive pressure differences stay in FP64.

Nine rotating rounds on Quadro RTX 4000 GPUs compared the preceding FP32 revision and both precision modes of the updated binary. Each sample measured 100 accepted RK3 steps after ten warm-ups under strict CUDA graph replay. The speedup divides the same-build FP64 median by the FP32 median. The CPU used nine alternating eager pairs.

| Grid and device | Conventional FP64 | Optimized FP32 | FP32 / FP64 speedup | FP32 wins |
|---|---:|---:|---:|---:|
| C48/L26, dart10 GPU 0 | 10.700 s | **6.991 s** | **1.53×** | 9/9 |
| C96/L26, dart11 GPU 1 | 39.832 s | **25.085 s** | **1.59×** | 9/9 |
| C48/L26, Apple M1 Max CPU | 20.358 s | 17.997 s | 1.13× | 9/9 |

Against the preceding FP32 revision (`471d98c4`), the median went from 7.691 to 6.991 s at C48 (9.1% less wall time, 9/9 wins) and from 27.787 to 25.085 s at C96 (9.7% less wall time, 9/9 wins).

On dart11 GPU 1 an independent four-way C48 control measured 9.116 s for the preceding revision, 8.680 s for Coriolis alone (4.8% less, 9/9 wins), 9.001 s for HLLC face thermodynamics alone (1.3% less, 9/9 wins), and 8.495 s for the two together (6.8% less, 9/9 wins). A separate C48 control on dart10 GPU 0 added only radial face rotation to the other two changes. Median time went from 7.577 to 7.205 s (4.9% less, 6/9 wins). Repeating that isolated comparison on dart11 GPU 0 gave 7.025 and 6.944 s (1.2% less, 9/9 wins). The full PR speed gate uses the combined changes at both resolutions.

| One C48/L26 RK3 step | Conventional FP64 | Optimized FP32 |
|---|---:|---:|
| HLLC flux, summed kernel-ms | 8.02 | 1.65 |
| Radial reference, summed kernel-ms | 16.26 | 10.53 |
| Diagnostic mask counts, summed kernel-ms | 1.18 | 1.26 |
| ATen FP64 add, multiply and divide, summed kernel-ms | 92.11 | 43.34 |
| ATen copies, summed kernel-ms | 6.16 | 11.60 |
| Cast-enabled copies, summed kernel-ms (included above) | 0.16 | 6.98 |
| ATen copy kernel executions | 1,116 | 1,938 |
| Cast-enabled copy kernel executions | 90 | 930 |
| CUDA device-to-device transfers | 2,178 | 1,086 |
| CUDA device-to-device transfer volume, MiB | 1,381.2 | 421.0 |
| GPU kernel executions | 17,942 | 16,952 |

The profile covers one warmed RK3 step on dart10 GPU 1. Each entry is the median of five captures, with durations summed over six overlapping streams. The HLLC row counts the 54 flux solves. The new dry face thermodynamics kernel takes 0.73 summed kernel-ms across 54 launches at C48 and 2.37 at C96. Device-to-device transfers are CUDA memcpy events measured separately from ATen copy kernels. The cast-enabled row is a subset of ATen copies. The FP64 arithmetic row counts only ATen symbols containing `CUDAFunctor_add<double>`, `MulFunctor<double>` or `DivFunctor<double>`. Mixed kernels can use both precisions.

| FP32 change vs. preceding PR head | C48 before → after | C96 before → after |
|---|---:|---:|
| Summed FP64 add/multiply/divide kernel-ms | 53.08 → 43.34 | 154.52 → 127.74 |
| FP64 add/multiply/divide launches | 8,568 → 7,866 | 8,568 → 7,866 |
| ATen copies, summed kernel-ms | 12.47 → 11.60 | 32.62 → 31.19 |
| Cast-enabled copy launches | 966 → 930 | 966 → 930 |
| CUDA device-to-device transfers | 1,590 → 1,086 | 2,076 → 1,140 |
| CUDA device-to-device transfer volume, MiB | 800.7 → 421.0 | 3,781.6 → 1,600.5 |
| GPU kernel launches | 18,500 → 16,952 | 18,500 → 16,952 |

Zoey reported 59% (C48) and 56% (C96) in double kernels on an RTX 5090 at an earlier revision. On these Quadros, counting demangled symbols containing the word `double` and lacking the word `float` gave 75.95 → 65.92 kernel-ms at C48 and 204.54 → 177.90 at C96. The median within-trace shares moved from 55.47% to 54.57% and from 52.56% to 51.05%, respectively. This symbol-based measure includes storage types, such as the double energy-offset argument to the FP32 face thermodynamics kernel. Measuring FP64 instructions would require hardware counters. [Zoey’s RTX 5090 measurements](https://github.com/chengcli/snapy/pull/387#pullrequestreview-6101014996)

To locate the remaining work, a separate C96 eager build used NVTX ranges inside the C++ block workers. Each CUDA kernel was matched to its runtime launch and the innermost active range on that thread. Across three captures the cubed-sphere metric source accounted for 1,368 FP64 add/multiply/divide launches per step. Finer ranges placed 828 in the lateral metric terms, 378 in the radial pressure term and 162 in the radial kinetic term. The EOS perturbation calculation alone accounted for 468 launches and 15.34 summed kernel-ms. Of 930 cast-enabled copies, horizontal face reconstruction issued 72 (2.76 kernel-ms) and panel flux reconciliation issued 324 (1.40 kernel-ms). Reconstruction builds a narrow primitive tensor for each horizontal sweep and then overwrites its pressure row using the wide gauge subtraction. These timings are eager attribution measurements. The wall-time gate and kernel tables use uninstrumented binaries with CUDA graph replay.

At 120 simulated seconds the disturbed and balanced FP32 runs differed from conventional FP64 by 9.45e-5 and 9.28e-5 Pa RMS in lowest-cell pressure. The corresponding FP64 C48–C96 resolution differences were both 0.532 Pa RMS. The three-step C16 field comparison against the preceding FP32 revision found maxima of 1.63e-9 Pa in pressure and 8.84e-10 m/s in velocity on both six and 24 blocks. Adding radial rotation to the other two changes gave bitwise-identical results for all five fields on both decompositions. On CPU the two precision errors were 9.56e-05 and 9.38e-05 Pa RMS.

The M1 Max FP32 CTest suite passed 41/41 and the native coordinate, forcing and Riemann executables passed 3/3. The dart10 coordinate, forcing and Riemann executables passed 164 cases. The Riemann suite skipped its two FP32 parametrizations of the FP64 angular-momentum deck test. The native oracles covered CPU and CUDA, both face dtypes, strided rotation views and all six panels. The CUDA JW06 decomposition, graph replay and cell-volume checks passed.

Deploy matching Snapy host and CUDA libraries for the new dispatch entries. The solution uses the existing LibTorch and Kintera dependencies and preserves the Python API, input decks, halo payloads and restart representation.

```sh
for grid in 48 96; do
  for mode in fp32 fp64; do
    python examples/jw06.py --resolution "$grid" --mode "$mode" --device cuda --execution cuda-graph --warmup 10 --steps 100 --dt 1
  done
done
python tests/bench_jw06.py --device cpu --execution eager --resolution 48
python tests/test_jw06.py --device cuda --subdivide 2
for device in cpu cuda; do
  python tests/run_jw06_science.py --device "$device" --seconds 120
  python tests/run_jw06_science.py --device "$device" --seconds 120 --balanced
done
python tests/test_cubed_sphere_cell_volume.py --device cuda --split-precision float32 --yaml tests/test_cubed_sphere_cell_volume.yaml
test_coordinate
test_forcing
test_riemann
env PYTHONPATH=/tmp/jw06-python:/tmp/snapy-cv.yhXZqv/packages DYLD_LIBRARY_PATH=/tmp/snapy-mailbox-compare/build/lib GLOO_SOCKET_IFNAME=lo0 ctest --test-dir /tmp/snapy-mailbox-compare/build -L 'fp32-foundations|fp32-compute' -j2 --output-on-failure
env PYTHONPATH=/tmp/jw06-python:/tmp/snapy-cv.yhXZqv/packages DYLD_LIBRARY_PATH=/tmp/snapy-mailbox-compare/build/lib GLOO_SOCKET_IFNAME=lo0 ctest --test-dir /tmp/snapy-mailbox-compare/build -R '^(test_coordinate|test_forcing|test_riemann)\.release$' --output-on-failure
```

## CUDA mask counts and dry face covariance

The CUDA diagnostic now counts sliced face masks in parallel, writing one integer subtotal per block into the stage's existing diagnostic buffer. In the reviewed C48 trace, 126 of 198 counts used one CUDA block each. The optimized solver groups the left and right radial floors by quantity and uses 60–169 CUDA blocks per count at C48. The dry horizontal covariance stencil also writes all five flux rows in one kernel per panel, direction and stage. It reuses the two neighbouring mass fluxes and evaluates the pressure correction in FP64.

Zoey identified the cost of strided mask reductions in her RTX 5090 profile of `f3df9276`. The measurements below compare that revision with `4b283bb0` on Quadro RTX 4000 GPUs. [Zoey’s profile](https://github.com/chengcli/snapy/pull/387#pullrequestreview-6101014996)

Nine rounds on each Quadro RTX 4000 rotated through the reviewed FP32 solver and the updated solver in FP32 and conventional FP64. Each sample timed 100 accepted RK3 steps after ten warm-ups under strict CUDA graph replay. The speedup divides the FP64 median by the FP32 median from the same build. The CPU ran nine alternating precision pairs in eager mode.

| Grid and device | Conventional FP64 | Optimized FP32 | FP32 / FP64 speedup | FP32 wins |
|---|---:|---:|---:|---:|
| C48/L26, dart10 GPU 0 | 10.686 s | **7.867 s** | **1.36×** | 9/9 |
| C96/L26, dart11 GPU 0 | 37.372 s | **25.883 s** | **1.44×** | 9/9 |
| C48/L26, Apple M1 Max CPU | 20.079 s | 18.879 s | 1.06× | 9/9 |

Compared with the reviewed FP32 revision (`f3df9276`), the median fell from 8.064 to 7.867 s at C48 (2.5% less wall time, 8/9 wins) and from 27.100 to 25.883 s at C96 (4.5% less wall time, 9/9 wins). Within individual rounds, the median FP32 wall-time savings were 4.3% at C48 and 4.5% at C96. The GPU gate required a lower median and at least seven wins out of nine at both resolutions.

A separate dart10 GPU 1 control isolated mask counting at C48. Both arms used the same CUDA library and fused covariance stencil. The host selected either a single total or per-block subtotals for each of the 162 sliced masks. Nine alternating FP32 pairs took 9.306 and 9.277 s per 100 steps, respectively. The parallel count reduced median wall time by 0.3% and was faster in 7/9 pairs.

| One C48/L26 RK3 step | Conventional FP64 | Optimized FP32 |
|---|---:|---:|
| HLLC, summed kernel-ms | 8.12 | 1.82 |
| Radial reference, summed kernel-ms | 16.39 | 10.53 |
| Diagnostic mask counts, summed kernel-ms | 1.24 | 1.28 |
| ATen copies, summed kernel-ms | 6.88 | 13.88 |
| Cast-enabled copies, summed kernel-ms (included above) | 0.15 | 8.65 |
| ATen copy kernel executions | 1,116 | 1,974 |
| Cast-enabled copy kernel executions | 90 | 966 |
| GPU kernel executions | 17,942 | 18,500 |

The kernel table gives medians from five matched sets on dart10 GPU 1. Each Nsight Systems trace covers the eleventh accepted C48 step. Durations sum over six overlapping streams. Diagnostic mask counts fell from 7.69 to 1.28 summed kernel-ms (83% less). The update removed 2,232 kernel launches per step, including 216 ATen copies, of which 72 were cast-enabled. ATen FP64 add, multiply and divide kernels together went from 9,396 to 8,568 launches and from 64.80 to 61.26 summed kernel-ms. These counts include the ATen kernels whose symbols name `CUDAFunctor_add<double>`, `MulFunctor<double>` or `DivFunctor<double>`.

The CUDA covariance test matched the tensor stencil bitwise for every flux row, both horizontal directions and three radial lengths. The CUDA register suite passed 33/33, including sliced, broadcast and transposed masks, repeated posts and rollback. After three C16 steps, all five primitive fields matched the reviewed FP32 solver bitwise with both six and 24 blocks. The 120-second disturbed and balanced GPU runs differed from conventional FP64 by 9.43e-5 and 9.26e-5 Pa RMS in lowest-cell pressure. The C48–C96 FP64 resolution difference was 0.532 Pa RMS. The CPU precision and targeted suites passed 41/41 and 6/6. Deploy matching Snapy host and CUDA libraries. The new kernels use the existing LibTorch native CUDA interfaces and preserve the Python, deck, restart and exchange formats.

The timing command below was run with each library and mode in the rotating GPU benchmark. The CPU command runs all nine pairs.

```sh
for grid in 48 96; do
  for mode in fp32 fp64; do
    python examples/jw06.py --resolution "$grid" --mode "$mode" --device cuda --execution cuda-graph --warmup 10 --steps 100 --dt 1
  done
done
python tests/bench_jw06.py --device cpu --execution eager --resolution 48
python tests/test_jw06.py --device cuda --subdivide 2
python tests/run_jw06_science.py --device cuda --seconds 120
python tests/run_jw06_science.py --device cuda --seconds 120 --balanced
python tests/test_cubed_sphere_cell_volume.py --device cuda --split-precision float32 --yaml tests/test_cubed_sphere_cell_volume.yaml
test_dry_flux_covariance
test_flux_register
env PYTHONPATH=/tmp/jw06-python:/tmp/snapy-cv.yhXZqv/packages DYLD_LIBRARY_PATH=/tmp/snapy-mailbox-compare/build/lib GLOO_SOCKET_IFNAME=lo0 ctest --test-dir /tmp/snapy-mailbox-compare/build -L 'fp32-foundations|fp32-compute' -j2 --output-on-failure
env PYTHONPATH=/tmp/jw06-python:/tmp/snapy-cv.yhXZqv/packages DYLD_LIBRARY_PATH=/tmp/snapy-mailbox-compare/build/lib GLOO_SOCKET_IFNAME=lo0 ctest --test-dir /tmp/snapy-mailbox-compare/build -R '^(test_flux_register|test_weno|test_graph_monitor_amounts)\.release$|test_flux_covariance' --output-on-failure
```

## Direct writes in reconstruction and horizontal fluxes

The CUDA WENO and polynomial stencils now write the ghost faces while the
boundary value is still in a register. The radial split solver restores face
pressure and density and evaluates both floor masks in the same kernel. It
uses the FP64 hydrostatic reference for the sums and comparisons and rounds
the final face values to FP32. The diagnostic reduction counts boolean masks
directly into an int64 slot. The horizontal sweep writes the pressure anomaly
and all three momentum covariance rows directly into their destination views.
The reconstruction, radial and mask changes removed 702 copy launches per
C48 step. The horizontal changes removed another 144.

Five sets of Nsight Systems traces on dart10 GPU 1 (Quadro RTX 4000) each
covered the eleventh accepted C48/L26 RK3 step, with three stages, 18 radial
evaluations and 54 HLLC solves. The preceding draft used `0c14355e` and the
updated solver used `8cdc1ed4`. Each set included conventional FP64 from the
updated build. Execution order varied across sets.

| One C48/L26 RK3 step | Conventional FP64 | Previous FP32 | Updated FP32 |
|---|---:|---:|---:|
| HLLC, summed kernel-ms | 8.13 | 1.78 | 1.80 |
| Radial reference, summed kernel-ms | 16.51 | 10.83 | 10.85 |
| ATen copies, summed kernel-ms | 6.80 | 23.36 | 15.18 |
| Cast-enabled copies, summed kernel-ms (included above) | 0.15 | 10.77 | 9.21 |
| ATen copy kernel executions | 1,116 | 3,036 | 2,190 |
| Cast-enabled copy kernel executions | 90 | 1,182 | 1,038 |
| GPU kernel executions | 17,942 | 22,298 | 20,732 |

The difference between the FP32 medians was 8.18 kernel-ms (35.0%). The
median of the five paired savings was 7.76 kernel-ms, with a range of 2.97
to 8.78. Cast-enabled copies accounted for 1.56 kernel-ms of the reduction.
The earlier 22.62 kernel-ms result for the previous draft is in the historical
table below. Remeasuring that binary gave the 23.36 kernel-ms baseline here.
The six block streams overlap, so total RK3 elapsed time was measured
separately with profiling disabled.

| 100 FP32 steps | Previous (s) | Updated (s) | Wall-time change | Faster pairs |
|---|---:|---:|---:|---:|
| C48/L26, dart10 GPU 0 | 11.453 | 11.125 | -2.9% | 8/9 |
| C96/L26, dart11 GPU 0 | 28.355 | 27.124 | -4.3% | 9/9 |
| C48/L26, Apple M1 Max CPU | 18.487 | 18.686 | +1.1% | 4/9 |

Successive pairs alternated the order of the two FP32 binaries. Each sample
timed 100 accepted steps at a one-second timestep after ten warm-ups.
The two GPU grids used strict CUDA graph replay and passed the gate of a
lower median and at least seven faster pairs. The CPU used eager execution.

After three C16/L8 steps the six- and 24-block CUDA primitive fields each
matched the corresponding previous FP32 result bitwise. Strict CUDA graph
replay matched eager execution at every step of the four ten-step capture
tests. After 120 s the disturbed and balanced JW06 runs differed from
conventional FP64 by 9.43e-05 and 9.26e-05 Pa RMS in lowest-cell
pressure, respectively. The C48–C96 FP64 difference was 0.532 Pa RMS.
A separate sub-ulp panel-edge pressure pulse had relative error 6.046e-08.

The CPU precision suite passed 41/41 and the targeted CPU suite passed 6/6.
The five native CUDA reconstruction and radial-face tests passed, including
FP32 and FP64 at 1,024 and 1,025 cells. The strided and broadcast mask
reduction test passed in the full native register suite (32/32). The 24-block
JW06 analytic and evolution checks also passed. Both native libraries must
come from the same build. The CUDA mask reducer uses native ATen headers
from the pinned LibTorch release. Both versions accept the same Python calls,
decks, exchange payloads and restarts.

```sh
python examples/jw06.py --resolution 48 --mode fp32 --device cuda --execution cuda-graph --warmup 10 --steps 100 --dt 1
python examples/jw06.py --resolution 96 --mode fp32 --device cuda --execution cuda-graph --warmup 10 --steps 100 --dt 1
python examples/jw06.py --resolution 48 --device cpu --execution eager --mode fp32 --warmup 10 --steps 100 --dt 1
python tests/test_jw06.py --device cuda --subdivide 2
python tests/test_cubed_sphere_capture.py
python tests/run_jw06_science.py --device cuda --seconds 120
python tests/run_jw06_science.py --device cuda --seconds 120 --balanced
python tests/test_cubed_sphere_cell_volume.py --device cuda --split-precision float32 --yaml tests/test_cubed_sphere_cell_volume.yaml
test_weno5_cuda_line
test_flux_register
env PYTHONPATH=/tmp/jw06-python:/tmp/snapy-cv.yhXZqv/packages DYLD_LIBRARY_PATH=/tmp/snapy-mailbox-compare/build/lib GLOO_SOCKET_IFNAME=lo0 ctest --test-dir /tmp/snapy-mailbox-compare/build -L 'fp32-foundations|fp32-compute' -j2 --output-on-failure
env PYTHONPATH=/tmp/jw06-python:/tmp/snapy-cv.yhXZqv/packages DYLD_LIBRARY_PATH=/tmp/snapy-mailbox-compare/build/lib GLOO_SOCKET_IFNAME=lo0 ctest --test-dir /tmp/snapy-mailbox-compare/build -R '^(test_flux_register|test_weno|test_graph_monitor_amounts)\.release$|test_flux_covariance' --output-on-failure
```

## Fused horizontal rotations and panel-edge flux accounting

The CPU and CUDA rotations for FP32 fields with FP64 geometry read both
horizontal components, apply the metric in FP64, round the intermediate fluxes
to FP32 before lowering the index and write both outputs directly. Each
receiving panel copies the owner's flux and kept components into its edge
strip. Its conservation diagnostic widens the old and new values on that strip
and sums their difference with the face areas in FP64.

The combined solver (`9a8f326f`) and the preceding draft (`128da070`)
alternated on one Quadro RTX 4000 per resolution. Each sample timed 100
accepted RK3 steps after ten warm-ups. CUDA used strict graph replay. The
elapsed-time gate required a lower median and seven wins out of nine pairs at
each resolution. The CPU measurements used eager execution.

| Grid and device | Previous FP32 (s) | Combined FP32 (s) | Time saved | Faster pairs |
|---|---:|---:|---:|---:|
| C48/L26, dart10 GPU 0 | 9.238 | 8.371 | 9.4% | 9/9 |
| C96/L26, dart11 GPU 1 | 33.188 | 30.387 | 8.4% | 9/9 |
| C48/L26, CPU | 20.114 | 18.678 | 7.1% | 3/3 |

Peak allocated GPU memory during those runs fell from 409.6 to 325.8 MiB at
C48 and from 1,426.3 to 1,132.1 MiB at C96.

Conventional FP64 also uses the strip update. Nine alternating precision pairs
per device measured its wall time against split FP32 in the same binary.

| Grid and device | Conventional FP64 (s) | Split FP32 (s) | FP32 speedup | FP32 wins |
|---|---:|---:|---:|---:|
| C48/L26, dart10 GPU 0 | 10.833 | 8.344 | 1.30× | 9/9 |
| C48/L26, dart10 GPU 1 | 14.281 | 12.233 | 1.17× | 9/9 |
| C96/L26, dart11 GPU 0 | 37.900 | 28.339 | 1.34× | 9/9 |

Four additional C48 rounds on dart10 GPU 0 rotated the execution order across
four builds. Each number is a median for the same 100-step workload.

| C48 configuration | Median seconds |
|---|---:|
| Previous draft | 10.101 |
| Fused rotations only | 9.533 |
| Panel strips only | 9.707 |
| Both changes | 9.494 |

Five sets of Nsight Systems traces on dart10 GPU 1 each measured one warmed
C48 RK3 step. The timings sum kernel durations across six overlapping streams.
The conventional FP64 column was profiled in the same build as combined FP32.

| One C48 RK3 step | Previous FP32 | Combined FP32 | Current conventional FP64 |
|---|---:|---:|---:|
| HLLC, summed kernel-ms | 1.94 | 1.83 | 8.20 |
| Radial reference, summed kernel-ms | 10.89 | 10.72 | 16.45 |
| ATen copies, summed kernel-ms | 28.28 | 22.62 | 12.93 |
| Cast-enabled copies, summed kernel-ms | 15.85 | 10.53 | 0.94 |
| ATen copy kernel executions | 3,516 | 3,036 | 1,782 |
| Cast launches at the single-field size | 882 | 378 | 0 |
| Cast launches at the five-field size | 162 | 114 | 0 |
| GPU kernel executions | 23,642 | 22,298 | 18,968 |
| Fused rotation kernels | 0 | 180 | 0 |
| Device-to-device copies, MiB | 1,150.0 | 805.3 | 1,379.5 |

The two changes reduced summed FP32 copy-kernel time by 20.0%. The remaining
difference from current conventional FP64 is 9.69 summed kernel-ms per step.
The wall-time comparisons above measure the end-to-end effect with tracing
disabled.

GPU pressure differences from conventional FP64 after 120 s were 9.43e-05 Pa
RMS (disturbed) and 9.26e-05 Pa RMS (balanced). The C48–C96 FP64 resolution
difference was 0.532 Pa RMS in both cases. The six- and 24-block GPU primitive
fields matched the previous FP32 solver bitwise after three steps. The
two-process Gloo pressure-pulse run matched the six-local-panel result bitwise
after one full RK3 step. The independent rotation tests passed for CPU and
CUDA in both precisions. The FP32 strip-budget oracle matched the dense-mask
register within its FP64 summation tolerance.

Strict CUDA graph replay matched eager execution bitwise after each of ten
steps in all four capture cases. The CPU precision suite passed 41/41 tests
and the targeted release suite passed 7/7. Both register-monitor and
seam-cache tests passed. The host and CUDA native libraries are a matched
build. The exchange payload, Python API, YAML and restart formats are
compatible with the previous draft. Timing and validation used the following
commands.

```sh
python examples/jw06.py --resolution 48 --mode fp32 --device cuda --execution cuda-graph --warmup 10 --steps 100 --dt 1
python examples/jw06.py --resolution 96 --mode fp32 --device cuda --execution cuda-graph --warmup 10 --steps 100 --dt 1
python tests/bench_jw06.py --resolution 48
python tests/bench_jw06.py --resolution 96
python tests/test_jw06.py --device cuda --subdivide 2
python tests/test_cubed_sphere_cell_volume.py --device cuda --split-precision float32
python tests/test_cubed_sphere_capture.py
python tests/run_jw06_science.py --device cuda --seconds 120
python tests/run_jw06_science.py --device cuda --seconds 120 --balanced
env PYTHONPATH=/tmp/jw06-python:/tmp/snapy-cv.yhXZqv/packages DYLD_LIBRARY_PATH=/tmp/snapy-mailbox-compare/build/lib GLOO_SOCKET_IFNAME=lo0 ctest --test-dir /tmp/snapy-mailbox-compare/build -L 'fp32-foundations|fp32-compute' -j2 --output-on-failure
```

## FP32 horizontal face states

The cubed-sphere FP32 solver keeps density, velocities, and species in FP32
from horizontal reconstruction through the panel exchange, face-flux covariance
and HLLC solve. Each panel sends its reconstructed total pressure as one
additional FP64 row in the existing exchange. After both sides arrive, their
mean is the FP64 pressure reference used by the metric source. Subtracting
that reference before rounding gives HLLC an FP32 pressure residual. The
vertical hydrostatic reference and the radial pressure derivative used by the
centroid correction retain FP64 arithmetic. Radial distances used by the
covariance are differenced before conversion to the working precision.

Wang's Kratos scheme uses single precision for reconstruction and Riemann
fluxes and double precision for the conserved variables. Snapy's stored
conserved anomalies and its RK3 stage arithmetic use FP32. Cell-centred
thermodynamics and the forcing sum also use FP64 in this case. [Wang, section III.2.2](https://arxiv.org/html/2501.02317v2#S3.SS2.SSS2)

The panel-edge regression applies a 0.001 Pa pulse at 100,000 Pa, where FP32
total pressure has a spacing of 0.0078125 Pa. On CPU and CUDA the maximum
horizontal momentum error relative to the peak FP64 response was 6.05e-8.
Rounding the pressure total to FP32 before subtracting the reference made
the relative error 1.0. A complete RK3 step with six local panels also agreed
bit for bit with two CPU processes running three panels each over Gloo.
The additional pressure row requires all ranks to run the same Snapy build.

The revision comparison used the draft `240db0ba` as the FP32 baseline and
`93442c8a` as the updated solver. The table gives medians for 100 accepted RK3
steps after 10 warm-up steps. Each Quadro RTX 4000 ran nine alternating pairs
using CUDA graph replay. CPU eager used three alternating pairs.

| Grid and device | Prior FP32 (s) | Updated FP32 (s) | Time saved | Updated wins |
|---|---:|---:|---:|---:|
| C48/L26, dart10 GPU 1 | 11.505 | 10.959 | 4.7% | 9/9 |
| C96/L26, dart11 GPU 1 | 35.721 | 33.235 | 7.0% | 9/9 |
| C48/L26, CPU | 21.603 | 19.935 | 7.7% | 3/3 |

Peak CUDA allocation fell from 414.6 to 409.6 MiB at C48 and rose from 1,425.8
to 1,426.3 MiB at C96.

With the same updated binary, conventional FP64 and split FP32 ran on GPU 0 of
each host. C48 on dart10 took 11.211 s in FP64 and 9.116 s in FP32 (1.23×, 9/9
FP32 wins). C96 on dart11 took 39.404 s in FP64 and 31.113 s in FP32 (1.27×,
9/9 FP32 wins).

Five alternating pairs of Nsight Systems traces on dart10 GPU 1 covered one
warmed C48/L26 RK3 step. The durations are medians of summed kernel times
across six streams.

| C48 GPU profile | Prior FP32 | Updated FP32 |
|---|---:|---:|
| GPU kernel executions | 23,006 | 23,642 |
| HLLC, kernel-ms | 1.92 | 1.94 |
| Radial reference, kernel-ms | 11.00 | 10.92 |
| ATen copy executions | 3,264 | 3,516 |
| ATen copies, kernel-ms | 29.01 | 28.26 |
| Type-converting copies, kernel-ms | 17.00 | 15.81 |
| Type conversions at the full face-pair launch size | 72 | 0 |
| CUDA device-to-device copies, MiB | 1,259.6 | 1,149.3 |

The scalar pressure exchange adds small copies. The two full horizontal face
tensors stay in FP32. The disturbed and balanced 120 s pressure errors
relative to conventional FP64 were 9.43e-5 Pa RMS and 9.26e-5 Pa RMS,
respectively. The corresponding C48–C96 FP64 resolution differences were both
0.532 Pa RMS.

### Accumulation experiments

Each variant changes one arithmetic choice relative to the updated horizontal
solver. All three retain FP32 conserved anomalies between RK stages. The wider
RK variant promotes the three hydro inputs before their weighted sum and
rounds once into the FP32 state. The timing uses nine C48 rounds with rotating
variant order on dart10 GPU 0. The accuracy measurements use the balanced 120
s run.

| Forcing sum / hydro RK sum | Median (s) | Faster rounds vs production | Pressure error (Pa RMS) | Relative mass change |
|---|---:|---:|---:|---:|
| FP64 / FP32 (production) | 9.132 | — | 9.26e-5 | -7.18e-14 |
| FP32 / FP32 | 9.107 | 7/9 | 9.26e-5 | -7.18e-14 |
| FP64 / FP64 | 9.366 | 0/9 | 5.23e-5 | 6.66e-15 |

Widening only the RK sum reduced the short-run pressure error by 44% and
increased median wall time by 2.6%. Narrowing the forcing accumulator saved
0.27% at C48 and produced the same reported pressure and mass diagnostics for
this dry deck. Production retains the FP64 accumulator for general sources and
FP32 RK arithmetic.

Both CUDA speed gates and both 120 s science checks passed. The CPU release
build passed all 41 tests in the FP32 labels and the reference-pressure seam
test.

```sh
python examples/jw06.py --resolution 48 --mode fp32 --device cuda --execution cuda-graph --warmup 10 --steps 100 --dt 1
python examples/jw06.py --resolution 96 --mode fp32 --device cuda --execution cuda-graph --warmup 10 --steps 100 --dt 1
python tests/bench_jw06.py --resolution 48
python tests/bench_jw06.py --resolution 96
python tests/test_cubed_sphere_cell_volume.py --device cuda --split-precision float32
python tests/run_jw06_science.py --device cuda --seconds 120
python tests/run_jw06_science.py --device cuda --seconds 120 --balanced
env PYTHONPATH=/tmp/jw06-python:/tmp/snapy-cv.yhXZqv/packages DYLD_LIBRARY_PATH=/tmp/snapy-mailbox-compare/build/lib GLOO_SOCKET_IFNAME=lo0 ctest --test-dir /tmp/snapy-mailbox-compare/build -L 'fp32-foundations|fp32-compute' -j2 --output-on-failure
ctest --test-dir /tmp/snapy-mailbox-compare/build -R '^test_pref_local_seam.release$' --output-on-failure
```

## Tensor copies in the flux rotation and diagnostic counters

The x2 and x3 gnomonic flux rotations now retain the two intermediate
momentum rows and round each to the flux dtype before lowering its index.
The diagnostic register reduces each posted mask or count vector into one
int64 slot. The stage still publishes counts at its flush, and a rejected
step discards its pending counts.

A matched Nsight Systems capture on dart10 GPU 1 covered one complete C48/L26
FP32 RK3 step after ten warm-up steps. The CUDA runtime recorded 1,818
device-to-device copies totaling 1,385.2 MiB on the baseline and 1,602
totaling 1,257.2 MiB with these changes. ATen copy kernels fell from 3,390
to 3,264 executions. Their summed durations were 30.75 and 28.71 kernel-ms
across six overlapping block streams. The elapsed times below were measured
with tracing disabled.

Each GPU pair compared FP32 on the prior draft (`5f8bc5f4`) and `ab2575bf`
on the same Quadro RTX 4000. The binaries used the same Python binding,
deck and CUDA kernels. Run order alternated across nine pairs per grid.
The table gives medians for 100 accepted RK3 steps after ten warm-up steps.

| Grid | Host, GPU | Prior (s) | Updated (s) | Time saved | Updated wins | Peak allocated MiB, prior → updated |
|---|---|---:|---:|---:|---:|---:|
| C48/L26 | dart11, GPU 1 | 11.561 | 11.356 | 1.8% | 9/9 | 469.8 → 414.6 |
| C96/L26 | dart10, GPU 1 | 36.427 | 35.787 | 1.8% | 8/9 | 1,631.6 → 1,425.8 |

On the development CPU, C48 eager FP32 medians were 22.949 s before and
21.661 s after across three alternating pairs. The existing C48 precision
gate on dart10 GPU 0 also passed with the updated code in both modes. FP32
took 9.825 s and conventional FP64 took 11.159 s
(9/9 FP32 wins).

For the revision comparison, run the following command against each build,
using `--resolution 96` for C96. The CPU measurements used
`--device cpu --execution eager`.

```sh
python examples/jw06.py --resolution 48 --mode fp32 --device cuda --execution cuda-graph --warmup 10 --steps 100 --dt 1
```

At C16/L8, the reconstructed primitive fields after three accepted GPU steps
were bitwise equal to the prior build for both six and 24 blocks. The final
120 s GPU pressure differences between FP32 and FP64 were 9.46e-5 Pa RMS
(disturbed) and 9.28e-5 Pa RMS (balanced). The corresponding C48–C96
differences rounded to 0.532 Pa RMS.

The local release build passed all 12 selected CTest entries. On dart10,
nine native tests passed across the register, CUDA graph save/rollback and
horizontal flux rounding cases. The science checks and FP64 speed gate used
the following commands.

```sh
ctest --test-dir /tmp/snapy-mailbox-compare/build -R 'test_(coordinate|flux_register|face_floor|graph_monitor_amounts|riemann|cubed_sphere_exchange|cubed_sphere_seams).release|test_cubed_sphere_fp32_rest_python|test_jw06.*python|test_fp32_(face_floor_counts|horizontal_sweep)_python' --output-on-failure
python tests/test_jw06.py --device cuda --subdivide 2
python tests/run_jw06_science.py --device cuda --seconds 120
python tests/run_jw06_science.py --device cuda --seconds 120 --balanced
python tests/bench_jw06.py --resolution 48
```

## Optimized GPU speed gate

The release build of `8bc11ceb` ran on GPU 0 of each Quadro RTX 4000 host.
The two hosts used identical native libraries. Each pair compares 100 complete
accepted RK3 steps after ten warm-up steps. Both modes used strict CUDA graph
replay. Precision order alternated across nine pairs per host and resolution.

| Grid | Host | FP64 median, s | FP32 median, s | Wall time saved | FP32 wins |
|---|---|---:|---:|---:|---:|
| C48/L26 | dart10 | 11.427 | 10.034 | 12.2% | 9/9 |
| C48/L26 | dart11 | 11.403 | 10.076 | 11.6% | 9/9 |
| C96/L26 | dart10 | 39.797 | 34.199 | 14.1% | 9/9 |
| C96/L26 | dart11 | 39.984 | 34.331 | 14.1% | 9/9 |

```sh
python tests/bench_jw06.py --resolution 48
python tests/bench_jw06.py --resolution 96
```

## Correctness

The CPU and both Quadro RTX 4000 hosts passed the six-block and 24-block comparisons, including a check that subdivision preserves the panel solution. The test compares both split FP64 and FP32 against conventional FP64. On CUDA it also compares FP32 graph replay to eager execution with zero tolerance. The independent FP32 rest test measured a maximum velocity of 4.13e-11 times the sound speed after 20 cycles.

```sh
python tests/test_jw06.py --device cpu
python tests/test_jw06.py --device cpu --subdivide 2
python tests/test_cubed_sphere_cell_volume.py --split-precision float32
python tests/test_jw06.py --device cuda
python tests/test_jw06.py --device cuda --subdivide 2
python tests/test_cubed_sphere_cell_volume.py --device cuda --split-precision float32
```

The science driver compares C48 FP32 and FP64 pressure at identical model times, and restricts the C96 FP64 field to C48 with cell-volume weights. At 120 s on CPU the disturbed run gave a precision difference of 9.46e-5 Pa RMS and a resolution difference of 0.532 Pa RMS. The corresponding unperturbed values were 9.29e-5 Pa and 0.532 Pa.

```sh
python tests/run_jw06_science.py --device cpu --seconds 120
python tests/run_jw06_science.py --device cpu --seconds 120 --balanced
```

## Throughput before the optimization

Each GPU sample times 100 complete accepted RK3 steps at dt = 1 s after 10 warm-up steps. The executable synchronizes CUDA at both timing boundaries and checks graph replay and final state validity. The two modes run in separate processes on the same GPU, in alternating order across nine pairs. Acceptance requires seven FP32 wins and a lower FP32 median on each host. Both hosts ran identical native libraries and Python bindings with Torch 2.10.0+cu128 and Kintera 2.6.14. The feature commit is `2213d8b3` and the benchmark replay check is `a2c7828b`.

On the development CPU one C48/L26 matched pair took 21.27 s in FP64 and 25.48 s in FP32. CPU timing is informational.

```sh
for mode in fp64 fp32; do
  python examples/jw06.py --mode "$mode" --steps 100 --warmup 10 --dt 1
done
python tests/bench_jw06.py
python tests/bench_jw06.py --resolution 96
```

| C48/L26, seconds per 100 steps | dart10 | dart11 |
|---|---:|---:|
| FP64 graph, nine-pair median | 11.343 | 11.417 |
| FP32 split graph, nine-pair median | 13.555 | 13.606 |
| FP32 wins | 0/9 | 0/9 |
| FP64 split graph, one control sample | 15.533 | 15.642 |
| FP64 eager, one control sample | 11.988 | 12.058 |
| FP32 split eager, one control sample | 14.331 | 14.349 |

| C96/L26, seconds per 100 steps | dart10 | dart11 |
|---|---:|---:|
| FP64 graph, nine-pair median | 39.764 | 40.014 |
| FP32 split graph, nine-pair median | 47.353 | 47.620 |
| FP32 wins | 0/9 | 0/9 |

FP32 took 19.5% longer on dart10 and 19.2% longer on dart11 at C48. Narrowing the split algorithm recovered some time relative to split FP64. Conventional FP64 still had the lowest elapsed time on both GPUs.

```sh
python examples/jw06.py --mode split64 --device cuda --execution cuda-graph --warmup 10 --steps 100 --dt 1
for mode in fp64 fp32; do
  python examples/jw06.py --mode "$mode" --device cuda --execution eager --warmup 10 --steps 100 --dt 1
done
```

For the 120 s GPU science checks, dart10 ran the disturbed case and dart11 ran the unperturbed case. The FP32 precision differences were 9.43e-5 Pa and 9.27e-5 Pa RMS, respectively. The corresponding FP64 resolution differences were both 0.532 Pa RMS.

```sh
python tests/run_jw06_science.py --device cuda --seconds 120
python tests/run_jw06_science.py --device cuda --seconds 120 --balanced
```

## Comparison with Kratos

Wang reports a 7.2× full-single and 5.5× mixed-precision speedup over double precision on the RTX 4090 for 2-D double Mach reflection. Kratos keeps conserved state in double precision in mixed mode and uses single precision for reconstruction and the Riemann solve. Its GPU implementation reuses face data in shared memory. Snapy's JW06 gate changes the stored representation as well as arithmetic precision. Its split-FP64 control measures the extra cost of that algorithm on the same atmosphere and GPU. The timings here give the combined effect of those changes. [Wang (2025), sections 3.2–3.3 and Tables 1–2](https://arxiv.org/html/2501.02317v2)

A post-benchmark Nsight Systems capture on dart10 covered one accepted C48 RK3 step after ten warm-up steps, with CUDA graph node tracing. Durations below sum individual kernel execution intervals across six block streams. Overlap and profiler instrumentation make those sums different from uninstrumented wall time.

| Per profiled RK3 step | Conventional FP64 | Split FP64 | Split FP32 |
|---|---:|---:|---:|
| GPU kernel executions | 18,932 | 21,782 | 23,996 |
| HLLC kernels, summed ms | 8.05 | 8.99 | 1.85 |
| Radial hydrostatic reference kernels, summed ms | 16.23 | 40.56 | 40.22 |
| ATen copy kernels, summed ms | 14.41 | 18.54 | 33.91 |
| All GPU kernels, summed ms | 217.38 | 284.23 | 261.01 |

All three paths executed 54 HLLC kernels. FP32 reduced their summed time by a factor of 4.35 relative to conventional FP64. Both split paths still used the paired radial reference kernel. Its summed time and the additional copy work account for much of the difference in the kernel totals. The copy category covers kernels with `copy_kernel` or `direct_copy` in their symbols and includes data movement within device memory.

## Four-field radial reference

For a uniform column of 6–128 cells that fits in 32 KiB of scratch and has no radial neighbour,
the CPU and CUDA operators read background density and pressure in FP64 and
their stored increments in FP32. Each column evaluates the original nonlinear
pressure scan once, using paired FP64 arithmetic for the anchor, pressure floor
and reference stencils. It writes the five totals and four pressure components
directly. On CUDA the workers for a column share the face pressures and smoothed
density-to-pressure ratios in shared memory. Stretched, vertically decomposed
and longer columns continue to use the general paired operator.

The horizontal cubed-sphere solve exchanges total face pressure before forming
the shared gauge. The radial reconstruction forms the pressure and density
differences in FP64 before narrowing its working state. The conserved state
and restart representation retain their configured precision.

The direct-operator regression compares each returned field with the packed
operator, including pressure increments below one FP64 ulp and a pressure floor.
The JW06 timing record also reports the peak CUDA allocation in bytes, measured
from the end of warm-up through the last timed synchronization.

The kernel computes each cell's hydrostatic pressure drop and each
extrapolated wall sample once per column. The scan still accumulates from the
upper anchor in the original order. Dry FP32 HLLC reads the total pressure and
density for its thermodynamics and retains the residual pressure for the flux.
A regression with a nonzero internal-energy offset checks the face energy,
adiabatic index and sound speed against the same EOS evaluated on total states.

The local CPU regression command selects the native reference and HLLC oracles,
the split-column exchange, reconstruction floors, perturbation fluxes, restart
and JW06 checks.

```sh
ctest --test-dir /tmp/snapy-mailbox-compare/build -R 'test_(eos|riemann|hydro_ref_x1|split_reference).release|test_cubed_sphere_fp32_rest_python|test_jw06.*python|test_fp32_(split|face_floor_counts|restart|horizontal_sweep)_python|test_perturbation_flux.*python|test_x1_seam_split.release' --output-on-failure
```

All 15 tests passed. One C48 CPU sample took 21.38 s in conventional FP64 and
23.30 s in optimized FP32, compared with the earlier 25.48 s FP32 sample.

On dart10 the native oracle ran on both CPU and CUDA. Fourteen reference
tests and all four dry-face tests passed. The two FP64 cases of the FP32-only
wall-stencil test were skipped. At 120 model seconds the final GPU pressure
differences were 9.46e-5 Pa RMS for the disturbed case on dart10 and 9.28e-5
Pa RMS for the unperturbed case on dart11. Both resolution differences were
0.532 Pa RMS. The six- and 24-block tests also compare strict graph execution
with eager execution on the same initial state.

### Effect of the changes

On dart11's second GPU, two C48 samples per variant ran in forward and reverse
order. The initial four-field implementation took 12.60 and 12.90 s per 100
steps. Reusing the pressure drops and extended wall stencil took 11.39 and
11.44 s. Removing dry face thermodynamic staging alone took 12.28 and 12.57 s.
Enabling both took 11.27 and 11.31 s.

On dart10's second GPU, three alternating old/new FP32 pairs per resolution
used the same Python binding and deck. Median C48 time fell from 14.879 s to
11.266 s. Median C96 time fell from 51.066 s to 36.417 s. These comparisons
use the saved pre-optimization libraries and the production build of
`8bc11ceb`.

| One C48/L26 RK3 step, dart10 GPU 1 | Conventional FP64 | Initial split FP32 | FP32 after radial optimization | FP32 after copy optimization | FP32 with horizontal face states | Fused rotation and panel strips (FP32) | Direct face and covariance writes (FP32) |
|---|---:|---:|---:|---:|---:|---:|---:|
| HLLC, summed kernel-ms | 7.78 | 1.88 | 1.90 | 1.92 | 1.94 | 1.83 | 1.80 |
| Radial reference, summed kernel-ms | 15.91 | 41.72 | 10.53 | 11.00 | 10.92 | 10.72 | 10.85 |
| ATen copies, summed kernel-ms | 13.90 | 33.97 | 30.48 | 29.01 | 28.26 | 22.62 | 15.18 |
| GPU kernel executions | 18,932 | 23,996 | 22,862 | 23,006 | 23,642 | 22,298 | 20,732 |

The first three columns are individual traces. The next two are medians from
five alternating trace pairs comparing the copy optimization (`ab2575bf`)
with the horizontal face change (`93442c8a`). The last two columns each give
the median of five traces, for `9a8f326f` and `8cdc1ed4` respectively.
The direct-write section above gives the matched comparison for `8cdc1ed4`.
Every trace covers one warmed step with 18 radial evaluations and 54 HLLC
solves. Kernel times sum work across six overlapping block streams. With
profiling disabled, the horizontal
change reduced C48 wall time by 4.7% across nine paired runs.

| Peak CUDA allocation after warm-up, MiB | Conventional FP64 | Previous FP32 | Optimized FP32 |
|---|---:|---:|---:|
| C48/L26 | 462.1 | 467.3 | 469.8 |
| C96/L26 | 1,572.7 | 1,639.0 | 1,631.6 |

The split solver on those revisions stored conserved fields in FP32 and kept
FP64 reference fields and work buffers. Its peak allocation exceeded conventional
FP64 at both sizes.

Additional C48 controls on dart10 GPU 1 took 17.30 s for split FP64 with
graph replay, 19.64 s for eager FP32 and 19.01 s for eager conventional
FP64. These were single samples while GPU 0 ran the gate. The paired speed gate uses graph replay.
