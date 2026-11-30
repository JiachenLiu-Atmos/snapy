# Test suites

Pull requests run the Linux core suite, including Straka, multi-block and slab
halo exchange, and restart regressions. macOS builds the library and Python
extension, then checks EOS, reconstruction, Gloo messaging, and the installed
Python import path.

Pushes to main and **Run workflow** on Continuous Integration run the full
Linux suite and the broader macOS suite. Use a manual run before a release
or when changing distributed behavior. The existing test_shallow_xy_decomp
exclusion remains in place.

For a local build with the matching Python package installed:

~~~sh
cmake -S . -B build -DBUILD_TESTS=ON -DFULL_TESTS=OFF
cmake --build build --parallel 4
ctest --test-dir build/tests --output-on-failure
~~~

Set FULL_TESTS=ON for the additional reference examples and decomposition matrix.
CUDA checks require a CUDA build and a suitable GPU. Set
SNAPY_TEST_PYTHONPATH to the directory containing the matching installed
snapy package when testing outside CI.

Keep a regression in the smallest existing test that exercises the public
behavior. Large uniform grids, print-only demos, and copies of production
algorithms do not belong in the core suite.

## Straka and Bryan reconstruction speed gate

Build `straka.release` and `bryan.release` in each checkout with matching
release flags and dependencies. Reserve the same CPU cores or GPU for both
builds. For example, on a single GPU, run

~~~sh
CUDA_VISIBLE_DEVICES=0 python tests/bench_straka_bryan.py \
    --baseline-build /path/to/baseline/build --candidate-build /path/to/candidate/build --device cuda
~~~

The gate runs the checked-in Straka density current and Bryan moist bubble
in FP64 with PLM and WENO5. Straka uses two local blocks, including its
passive tracer, and Bryan uses one block with moist reactions. Each pair
uses the same decks, CFL controller and RK3 steps with file outputs disabled.
Elapsed time spans synchronized cycle diagnostics after ten warm-up steps,
including the diagnostic work during 50 accepted steps. PLM logs every
attempt because the stock cases retry at their prescribed CFL. Each pair
must agree on retry causes, cycle numbers, times and timesteps. Bryan uses
the baseline build's `tests/nasa9.dat` for both arms (`--nasa9` overrides it).
Each case and scheme must have a lower candidate median and at least seven wins in
nine alternating pairs. The command emits per-pair and summary JSON lines
and exits nonzero on failure. Use `--device cpu` on CPU hosts or `--smoke`
for one pair to verify setup.

The PLM and WENO5 implementation at `3cec242c` measured the following median
milliseconds per accepted step against `e50c0866`. Wins are the number of
pairs in which the new build was faster.

| Case | Scheme | M1 Max baseline → new (ms) | CPU wins | RTX 5090 baseline → new (ms) | GPU wins |
|---|---|---:|---:|---:|---:|
| Straka | PLM | 13.944 → 12.199 | 9/9 | 3.912 → 3.886 | 8/9 |
| Straka | WENO5 | 12.942 → 12.477 | 9/9 | 2.625 → 2.571 | 9/9 |
| Bryan | PLM | 175.985 → 165.862 | 9/9 | 12.978 → 12.817 | 7/9 |
| Bryan | WENO5 | 152.180 → 151.393 | 6/9 | 9.961 → 9.765 | 7/9 |

Seven of eight gates passed. CPU Bryan WENO5 improved its median by 0.5%
and won six pairs. The gate requires seven.

The follow-up that removed the remaining line kernels used `3cec242c` as the
baseline. PLM and WENO5 already used paired reconstruction in that revision.
The same nine-pair gate gave these median milliseconds per accepted FP64 step.

| Case | Scheme | M1 Max baseline → unified (ms) | CPU wins | RTX 5090 baseline → unified (ms) | GPU wins |
|---|---|---:|---:|---:|---:|
| Straka | PLM | 13.527 → 13.537 | 4/9 | 3.894 → 3.892 | 5/9 |
| Straka | WENO5 | 13.555 → 13.634 | 1/9 | 2.565 → 2.566 | 4/9 |
| Bryan | PLM | 168.720 → 168.753 | 6/9 | 12.635 → 12.669 | 4/9 |
| Bryan | WENO5 | 152.673 → 153.702 | 0/9 | 9.530 → 9.270 | 7/9 |

GPU Bryan WENO5 passed. The other seven comparisons missed the speed gate.
