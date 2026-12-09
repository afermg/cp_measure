# Unreleased

## Corrected integer overlap coefficients

Overlap, K1 and K2 now widen selected integer and boolean pixels to float64 before
products and sums in both NumPy and Numba, regardless of `precision`. Thresholds
and comparisons still use the original values; floating-point behavior is unchanged.
This intentionally corrects results affected by integer overflow. Recompute any
previously generated overlap/K1/K2 features affected by that overflow.
