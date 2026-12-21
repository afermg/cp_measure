---
orphan: true
---

# Object colocalization at CellProfiler f4f7a371

The Costes joint numerator follows CP f4f7a371 by default; Overlap/K needs an opt-in.

- **Costes:** pass `scope="image"`, `precision="input"` and `fast_costes="Faster"`
  to `get_correlation_costes` (or in `correlation_costes_params`), with the
  acquisition scale, 65535 for this audit. In CP's
  `cellprofiler_library/functions/measurement.py`,
  `get_costes_thresholded_pixels_and_mask` intersects two `>=` masks for the
  joint numerator; CellProfiler 4.2.8 intersected two `>` masks. Both
  denominators already used `>=`. cp_measure uses `>=` on every Costes path,
  in either scope, precision and search mode, on NumPy and Numba. The rule changes
  neither the `<` background search nor division by zero.
- **Overlap/K:** pass `empty_intersection="object_set"` to
  `get_correlation_overlap`. CP's `measure_overlap_coefficient_from_objects`
  returns zeros if **no object** has a joint pixel; otherwise it divides the
  per-label sums. An individual empty intersection then yields three `0/0`
  results. The default returns three zeros for that object. The opt-in tracks
  whether pixels were selected, not whether a coefficient is zero or nonfinite.
  It preserves directional zeros, signed infinities from nonzero products over
  zero squared sums, and missing data. NumPy and Numba keep their original
  product arithmetic and share the empty-selection check. Overlap/K is not
  part of the fused correlation featurizer.

## Fixed-mask evidence

71 Shata fields, ten unordered channel pairs, Cells/Cytoplasm/Nuclei; original
positive object IDs checked against the pinned native `mask-main` profiles.
Inputs were the repacked uint16 planes divided by 65535 in float32. Results
refer only to these fields and this CP commit, not historical CP releases.

| Compared with native                        | Coefficients | Finite outside tolerance | Nonfinite mismatches | Max finite absolute error |
| ------------------------------------------- | -----------: | -----------------------: | -------------------: | ------------------------: |
| Costes, historical fit and strict numerator |    1,034,700 |                  163,358 |                    0 |                         1 |
| Costes, same fit and inclusive numerator    |    1,034,700 |                        0 |                    0 |                         0 |
| NumPy Overlap/K, per-object empty rule      |    1,552,050 |                        0 |                    9 |                  4.44e-16 |
| NumPy Overlap/K, object-set empty rule      |    1,552,050 |                        0 |                    0 |                  4.44e-16 |
| Numba Overlap/K, per-object empty rule      |    1,552,050 |                        0 |                    9 |                   7.68e-6 |
| Numba Overlap/K, object-set empty rule      |    1,552,050 |                        0 |                    0 |                   7.68e-6 |

Tolerance: `rtol=1e-5, atol=1e-7`, native on the right. The fused multi-mask
Numba path reproduced both Costes rows across all 71 fields. Strict Costes had
163,360 unequal finite values. For Overlap/K, 295,984 finite NumPy values and
1,552,041 finite Numba values differed by roundoff under either rule. The Numba
kernel widens products; the empty rule deliberately leaves this alone. Native
had nine NaNs and no infinities
or exact zeros in these Overlap/K vectors. All nine CPM zeros were accounted
for: CHSY1_01 object 119, DNA/Mito, Cells and Cytoplasm; CAPN15_02 object 276,
ER/Mito, Cytoplasm. Each contributed Overlap and both directions of K.

**Fit versus cutoff:** each whole-plane pair was also fitted with the pinned
`bisection_costes` under its native NumPy 2.5.4/SciPy 1.18.1. All 710 first
thresholds agreed. All 710 second thresholds differed (maximum absolute
difference `4.11e-8`): the pinned regression keeps float32 scalar arithmetic
where CPM's historical compatibility fit widens the covariance. The pinned
search also calls its installed SciPy Pearson, not the historical float64
implementation. Applying either fitted pair inclusively gave exactly the
same native coefficients here. This is not evidence of identical floating-point
fits on arbitrary images, or a reason to add a new fit mode.

Before adding options, both existing precision settings were exercised on
fixed masks. For example, ADAM12_01 AGP/DNA Cells had 326 outside tolerance
with input precision, 446 with float64 (980 coefficients). Neither precision
setting restored the three empty-intersection cases.

`test/test_colocalization_f4f7a371.py` includes small pinned coefficient and
category controls. To also compare complete real coefficient vectors on both
installed backends, set `CP_MEASURE_SHATA_F4F7A371` to the artifact directory
containing `repacked/` and `mask-main/`, then run
`pytest test/test_colocalization_f4f7a371.py test/test_featurizer_correlation.py`.
