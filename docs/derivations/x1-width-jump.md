# Conversion order 4 at an x1 cell-width jump

The key-4 conversion (`src/recon/conversion.cpp`) maps cell averages to point values with

    u(x_i) = ā_i − L ā_i,   L ā_i = (h_i² / 24) · D2_i ,

and maps back with the same L, as `w = W(ā − L ā) + L W(ā)`.

**Why 4th order needs D2 to second order.** Expand u about the centre x_i of cell i, which has width h_i. The odd
moments vanish about a cell's own centre, so for any width

    ā_i = u(x_i) + (h_i² / 24) u''(x_i) + (h_i⁴ / 1920) u''''(x_i) + O(h⁶).

The conversion is therefore 4th order exactly when D2_i = u''(x_i) + O(h²).

## The three-point operator

`conv4_rows` gives L as `kp (ā_{i+1} − ā_i) − km (ā_i − ā_{i−1})`, with

    c  = h_i² / (4 (h_{i−1} + h_i + h_{i+1})),
    kp = c / (h_i + h_{i+1}),
    km = c / (h_{i−1} + h_i).

- **Uniform widths:** it reduces to (ā_{i+1} − 2ā_i + ā_{i−1}) / 24. That is h²/24 times the second derivative of
  the quadratic through the three averages, and by symmetry this is u'' + O(h²).
- **Smoothly stretched widths:** the neighbour widths differ by O(h²) and the operator stays 4th order.
- **Abrupt jump:** at a jump the neighbour widths differ by O(1) relative, for example 1.5×. Its D2 error is then
  O(h), not O(h²). The one-way point value is 3rd order in the two cells touching the jump (a numpy check). The
  key-4 round trip `W(ā − Lā) + L W(ā)` measured 2nd order in those two cells, and about 3rd in the global L1 error
  (tests/test_conversion_width_jump.py at 1ee179e0).

## The width-aware weights (moment matching)

Work in y = (x − x_i)/h_i, so the weights are dimensionless and stay well conditioned. Let

    A_{jk} = ⟨y^k⟩_j ,  the exact average of y^k over cell j.

Two polynomial fits are made:

1. **The quadratic q** through the averages of cells i−1, i, i+1, from A (3×3, k = 0..2). Its second derivative is
   `q'' = Σ_j 2 (A⁻¹)_{2j} ā_j`.
2. **The quartic p** through cells i−2..i+2, from A (5×5, k = 0..4). Its third derivative is
   `T3 = Σ_j 6 (A⁻¹)_{3j} ā_j`, which approximates u'''(x_i) to O(h²).

Because the quadratic fit is linear and exact for quadratics, its second derivative has the form
`q'' = u'' + α u''' + O(h²)`. The coefficient α is q'' applied to the averages of y³/6:

    α = Σ_j 2 (A⁻¹)_{2j} ⟨y³⟩_j / 6.

α is O(h) when the neighbour widths differ, and zero when h_{i−1} = h_{i+1}.

The corrected second derivative is

    D2 = q'' − α · T3 = u'' + O(h²),

so in y the operator is

    L ā_i = (q'' − α T3) / 24.

## The back conversion needs a point-value operator

The back conversion `L W(ā)` applies an average-based operator to W(ā), which is close to the point values but not
equal to them.

- **Away from jumps:** W(ā) differs from the point values by an O(h²) offset proportional to the local h². That offset
  is smooth on uniform or smoothly stretched grids, so L of it is O(h⁴).
- **At an abrupt jump:** the offset jumps with the width, and L of it is O(h²) in the cells whose stencil crosses the
  jump. Applying the corrected average operator to the point values instead does not help: the average-vs-point
  difference h_j² u''/24 changes with the width as well.
- **What the jump cells need:** an operator built for point values. The average is the point value plus h_i²/24 times
  u''(x_i), with u'' taken from the quartic through the point values at the five cell centres y_j:

      Lp p_i = (1/24) · 2 (V⁻¹)_{2j} p_j ,   V_{jk} = y_j^k ,  j = i−2..i+2.

  The back conversion uses it on W(ā − L ā), in the cells `conv4_corr` flags.

Measured on the 1.5× jump grid (numpy model and snapy agree), error in the two jump cells at N = 320 → 1280:

| back conversion | error N 320 | error N 1280 | order |
|---|---|---|---|
| L W(ā) with the corrected L only | 3.7e-9 / 6.4e-9 | 2.3e-10 / 4.0e-10 | 2 |
| corrected L on W(ā − L ā) | 5.9e-10 / 1.2e-9 | 3.9e-11 / 7.2e-11 | 2 |
| point operator on W(ā − L ā) | 6.7e-12 / 1.9e-11 | 2.7e-14 / 7.1e-14 | 4 |

## How it reduces to the uniform weights

- **Uniform widths:** q'' equals the three-point second difference and α = 0 by symmetry, so the average operator is
  exactly the three-point L.
- **Which cells get the treatment:** only cells at a width jump, where the widths' second difference
  |h_{i+1} − 2h_i + h_{i−1}| exceeds 0.1 h_i. At a jump that ratio is O(1): 0.5 and 0.33 in the two cells at a 1.5×
  jump. On a resolved stretch it is O(h²): for x = s + 0.8 sin(2πs)/(2π) it is 0.038 at N = 64 and 0.0024 at N = 256.
  Applying the new operators to every cell of such a smooth grid keeps 4th order but raises the error constant by
  1.2-1.5× (measured at N = 64…512), so smooth grids stay on the three-point code path. A jump with a width ratio
  below about 1.1 is left to the three-point operator, whose error there scales with the jump size.
- **Implementation:** `conv4_corr` stores, for those cells, the difference between these weights and conv4_rows'
  (rows 0-4) and the point operator (rows 5-9), where the difference exceeds 10⁻¹² of `kp`.
- **Grids with no jump:** if no cell is flagged, `Conversion` keeps no correction rows. `lap` and the back conversion
  then run the untouched three-point code, which is bitwise the old result. That covers every uniform grid and any
  grid whose neighbour widths agree to round-off.
- **Smoothly stretched grids:** no cell passes the jump gate, so they are bitwise the old result as well.

## Wall and ghost-fill versions

The five-cell correction reads cells i±2.

- **Interior and block edges:** the operator is evaluated on cells 2..nc1−3. With nghost ≥ 3, which key 4 already
  requires, every owned cell has its full stencil. Block-edge cells read the ghost averages that the boundary
  condition or the exchange left, exactly as the three-point L reads i±1.
- **Reflecting walls:** `wall4_rows` fills every ghost layer (ng ≥ 3) from the cubic whose averages match the four
  owned wall cells, with the parity constraint per row. Those ghost averages are exact for cubics, so the correction
  reads them at no loss of order, and `wall4_rows` is unchanged.
- **Mirrored ghost faces:** at a wall the first ghost width equals the wall cell's width. The wall cell's neighbour
  widths therefore agree whenever the first two owned cells agree, so a jump only adds a correction where it really
  lies.
- **Ghost-fill path:** the ghost-cell conversions are recomputed with the same rows but are then overwritten by the
  exchange and the boundary conditions, as before.
