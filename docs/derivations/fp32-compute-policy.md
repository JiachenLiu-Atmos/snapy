# M4 FP32 compute policy

This note covers `anomaly: true` with `perturbation-flux: true`, which
requires HLLC and keeps the conserved state in FP64. To store FP32
departures from a prescribed hydrostatic column, select `perturbation: true`
with `precision: float32`, `ideal-moist` and either `hllc` or `lmars`.
Omit both anomaly switches in that case. See the
[Bryan deck](../../examples/bryan_perturbation.yaml) for a complete example.

This example selects mixed precision for the Cartesian ideal-moist HLLC
perturbation-flux path.

```yaml
dynamics:
  anomaly: true
  perturbation-flux: true
  precision: float32
  riemann-solver:
    type: hllc
integration:
  implicit-scheme: 9
  implicit-precision: auto
  implicit-fallback-fp64: true
```

The default dynamics policy remains `float64`. `implicit-precision: auto`
follows the dynamics policy; `float32` and `float64` explicitly select the
vertical solve precision. Vertical implicit correction still requires one
block along x1. FP32 implicit correction supports Cartesian ideal-moist EOS.

## Dtype boundaries

The CPU and CUDA paths use Wang's split between low-precision face solves
and high-precision conserved state. [Wang (2025), §III.2.2](https://arxiv.org/html/2501.02317v2#S3.SS2.SSS2)

| Quantity or operation | Precision |
|---|---|
| Conserved density and energy anomalies, momentum, species and passive scalars | FP64 |
| Cell-centred primitive recovery and EOS, chemistry and forcing accumulation | FP64 |
| Reconstruction inputs after background subtraction, face states, HLLC arithmetic and advective face fluxes | FP32 |
| Face area times flux, flux differences, volume division and RK predictors, backups and accumulation | FP64 |
| Geometry, hydrostatic reference, pressure gauges and total radial face pressure | FP64 |

Each pair of adjacent cells uses the same rounded face flux. Multiplying by
the FP64 face area promotes it before subtraction. The RK integrator adds the
resulting tendency and forcing to its FP64 state. Uniform and stretched
reconstruction coefficients match the reconstruction input. A Python
`MeshBlock.to(dtype)` call preserves the configured mixed precision.

Before x1 FP32 reconstruction, subtract a constant pressure gauge from the
paired hydrostatic residual. Relay that gauge with the existing reference
anchor across vertical seams. Horizontal and gravity-free sweeps subtract a
static pressure gauge before FP32 reconstruction and restore it in FP64 before
forming the shared HLLC face gauge. The existing total-pressure energy and
wave-speed semantics are retained. Static background residual forces remain
active, including deliberately unbalanced initial states.

## Vertical implicit correction

Assembly, the block tridiagonal solve and constituent transport use the
selected implicit precision. An FP32 solve applies its increment to the
original FP64 right-hand side. Energy-offset removal and restoration use FP64.
With fallback enabled, each column that fails its FP32 checks retries in
FP64 from its original right-hand side. The int64
`hydro.icorr.fp64_fallbacks` buffer counts retried columns. A failed retry
rejects the timestep and restores the saved state.

## Validation scope

`ctest --test-dir build --output-on-failure -L fp32-foundations` includes dtype
contracts, FP64 comparisons, balanced rest, stretched grids, outflow, exact
restart/rollback, vertical seam comparisons and implicit stress/fallback tests.
`ctest --test-dir build --output-on-failure -L fp32-acceptance` runs 1000-step
moist explicit/implicit cases and a reduced Jupiter fixture with H2O/NH3
kinetics, sedimentation, heat/cooling, diffusion and scalar transport.

The reduced Jupiter fixture derives from the repository example. Cubed-sphere
JW06 covers the explicit gravity path. [JW06 validation](../notes/fp32-jw06-validation.md)
