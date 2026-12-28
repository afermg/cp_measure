# Measurement notes

Implementation notes for contributors. For differences from CellProfiler and how to match them, see [Differences from CellProfiler](cellprofiler.md).

## Matching CellProfiler

See [Differences from CellProfiler](cellprofiler.md) for the options that restore CellProfiler's behavior.

## Feature coverage policy

Maximize valid feature coverage: prefer 3D measurements; where unavailable for singleton 3D inputs, generate supported 2D features. Apply fallback per measurement family, retain 2D feature names and meanings, and keep schemas consistent across backends and empty/nonempty inputs.

## 3D size and shape

The featurizer supports both single- and multichannel volumes with `is_3d=True`. Both images `(B, C, Z, Y, X)` and masks `(B, M, Z, Y, X)` must have all five axes, with matching batch size and spatial dimensions. A 2D mask stack is rejected; singleton spatial axes are not stretched.

To use a 2D mask through a volume, the caller must explicitly repeat it before calling `featurize`, for example `masks_3d = np.repeat(masks_2d[:, :, None], image.shape[2], axis=2)`. Each repeated label becomes one 3D object, so intensity and shape measurements use the entire volume rather than separate 2D measurements per slice. The featurizer does not perform this conversion or modify its inputs.

For `Z=1`, size/shape measures the sole plane in both backends, including through the bulk wrappers and featurizer. It returns 2D feature names and pixel-based values. The 2D schema has 25 features by default and 78 with `calculate_advanced=True`, and the 3D schema has 19 and 224. All-background raw masks use the same 2D schema with zero-length arrays. This replaces the previous nonempty-input error and changes the previous empty singleton-Z schema. As for explicit 2D inputs, `spacing` does not scale these measurements.

For `Z>1`, size/shape retains its 3D implementation and spacing convention. `SurfaceArea` is measured on each object's bounding box with one background voxel added on every side. The surface is therefore closed at the volume faces, and a volume with a singleton X or Y axis is measured in 3D. `border_surface_policy="open"` restores CellProfiler's surface, which is open where the object touches a volume face. With that option, an object that fills the volume and a volume with a singleton X or Y axis raise `ValueError`. Raw size/shape calls remain per-image, not batch APIs.

## Numba size and shape

With `set_accelerator(backend="numba")`, size/shape compiles convex-hull construction and rasterization, the perimeter/Euler reductions, the per-object bounding-box pass (bounding box, centroid, filled area and distance-transform radii) and the spatial moment sums for 2D and singleton-Z inputs. Euler output stays integer; returned values are not rounded or clipped.

2D moment comparisons use object-local scaling: raw/central moments of total order k are divided by `Area**(1+k/2)` and compared with `rtol=1e-7, atol=1e-12`. Normalized and Hu moments use the same tolerance directly. Orientations are compared modulo 180 degrees with absolute tolerance `1e-8` degrees. These are test comparison rules only; other geometry, dtype and nonfinite checks are unchanged.

Both raw functions require contiguous labels. The featurizer and default bulk wrappers sanitize arbitrary positive IDs without modifying inputs. Multi-slice volumes use the NumPy backend, except for the convex volume. Warmed gains depend on object size and density; first calls also pay compilation cost.

## Featurizer batch execution

`featurize` calls each enabled measurement once per mask type over the supplied FOVs and channels or channel pairs. Numba can schedule these items together and reuse per-mask preparation; NumPy measures them serially through the shared batch wrappers. Shape-only calls with no image channels skip channel measurements. Output remains a C-contiguous float64 matrix, with rows ordered by image, mask type and original label.

With the Numba backend and float32 or float64 images, `featurize` measures Pearson, Manders fold, RWC and Costes of one mask type in one private call when their parameters allow it (Manders and RWC with the same threshold at `precision="input"`; Costes once per unordered pair at its default Faster search, object scope and float64 precision). Each image's mask is grouped by object once and each channel gathered, ranked and summed once; each unordered channel pair then runs one kernel pass, and Costes runs on the same grouped pixels. Pearson's reversed channel order comes from the same sums. The output is bit-identical to calling the families separately. The fused call runs one task per image; when a batch has fewer images than worker threads, each image's channel pairs are split over several tasks, which gather their channels again. A fused task holds its image's grouped channels, sums and ranks, so its memory grows with the channel count.

With the Numba backend, 2D images and more than one mask type, `featurize` measures granularity of all mask types in one private call. The subsampled image, its background and the spectrum steps depend only on the image, so they run once per image and channel, and each step is read back for every mask type. The output is bit-identical to measuring each mask type separately. The call keeps the readback tables of every mask type in the batch at once, so its mask memory grows with the number of mask types.

Larger batches expose more parallel work but retain more intermediate results and worker scratch, especially with many channel pairs. Split large workloads into smaller calls to limit peak memory, passing explicit `image_ids` to preserve provenance. The batch layout alone does not establish a speedup over the current `main` implementation; the original PR's whole-stack timings used an older baseline.

## Featurizer Costes pair mode

Since 0.4.2, `featurize` fits Costes once per unordered channel pair, oriented by channel order (image axis 1), and keeps both coefficients from that fit. The 0.4.1 featurizer also fitted the reverse order, which added extra coefficients. Pass `costes_pair_mode="ordered"` to `make_featurizer_config` to keep them. Other correlation measurements are unchanged.

## Numba intensity batches

The direct Numba `get_intensity` function accepts matching 2D or 3D images and returns one feature dictionary. Matching `(B, Z, Y, X)` arrays or lists/tuples of equally shaped 2D/3D images return a list of dictionaries. A 3D array is one image, never an implicit batch. Empty or ragged batches and mismatched input ranks/shapes are rejected; masks are not broadcast or repeated.

`edge_measurements` applies to every image. Batch items run on a thread pool with per-item views. For 2D items, each distinct mask's row-run layout is built once (on the same pool) and shared by every image measured with it. The NumPy direct function accepts the same batch forms and measures each item in turn; featurizer input conventions are unchanged.

Both intensity backends require matching label and image shapes. The NumPy function previously broadcast a 2D mask across a 3D image; callers who want that measurement can now pass `np.broadcast_to(mask_2d, pixels_3d.shape)` explicitly. Each repeated label is measured as one object across the volume.

Both backends sum an object's pixels in float64 whatever the pixel dtype, as CellProfiler's `scipy.ndimage.sum` does, so float32 images give the same intensity values on both, to float64 rounding.

When finite pixels sum to zero, both backends return NaN for the three intensity-weighted centroid coordinates and `Intensity_MassDisplacement` by default. Opt in with `get_intensity(..., ieee_zero_mass=True)` or `intensity_params={"ieee_zero_mass": True}` to divide each weighted coordinate sum by the computed mass as CellProfiler does. On all-zero pixels this still gives NaN. With cancellation, individual coordinates can be signed infinity; displacement is NaN if any coordinate is NaN, otherwise infinity. This does not change filtering, empty-object behavior or nonzero-mass reductions.

For tied maximum intensities, both backends default to the last maximum pixel in raster (C) order. `indexed_maximum=True` uses SciPy's indexed reduction over the full finite foreground instead; it changes locations, not intensity values. See the [pinned comparison and environment limits](tutorials/shata-intensity.md).

The Numba backend measures 2D images by reading the quartiles, median and MAD from a histogram of each object's values instead of `np.partition`; the values are the same. When an object holds both `-0.0` and `0.0` pixels, a quartile, median or MAD of zero can differ in its sign between the two, because `np.partition` returns either zero.

## Numba granularity batches

Batch images should share one dtype. A same-dtype batch (including any `(B, Z, Y, X)` array) gives the same values as measuring each image separately. Mixed-dtype lists or tuples are the caller's responsibility: they are not checked or rejected, and their results are not guaranteed. Currently granularity measures such a batch at its common dtype, so a mixed float32/float64 list uses float64 arithmetic even with `precision="input"`. The `precision="float64"` option widens any remaining float16/float32 data before arithmetic. To preserve each input dtype, measure the images in separate calls.

## Granularity intermediate precision

The Numba granularity backend preserves the input dtype through background opening, background resampling and subtraction, matching the NumPy path (#123). The extrema kernels may compute in float64 internally, but their selected values are restored to the incoming background dtype before interpolation. Without that boundary conversion, float32 inputs could produce small but observable backend differences (approximately `6.5e-6` in the real-image pilot). Float64 behavior is unchanged; this is not arbitrary rounding of final measurements or a relaxed comparison tolerance. Integer images are measured as their exact float64 values, so the background subtraction cannot wrap around.

For 2D float16 images with `subsample_size=1`, the Numba backend retains its historical float64 widening, including when the background is resampled. This exception also applies to same-dtype batches with `precision="input"`; float32 and float64 arithmetic is unchanged. Float16 image subsampling still requires `precision="float64"`.

3D volumes use the same numba scheme as 2D (ball opening, 6-connectivity reconstruction) and follow the NumPy path's upsampling and per-object means voxel by voxel, so results are bit-identical to NumPy, including its float32 rounding of the upsampled reconstruction.

Kernel bit-parity checks require identical dtype, shape, NaN locations, and all non-NaN bits (including signed zeros and infinities). NaN sign and payload encodings are excluded: CI observed different NaN signs between SciPy and Numba for the same non-finite interpolation inputs, without differences in NaN locations or non-NaN values.

## Granularity resampling

Granularity measures the spectrum on a subsampled image (`subsample_size`, default 0.25) and maps each step back to the original pixels to take per-object means; the background is estimated on a further subsampled grid (`image_sample_size`, default 0.25). Both backends take `ceil(n * size)` samples per axis, as CellProfiler does. With the default `resampling="exact"`, original pixel `i` reads subsampled coordinate `i * subsample_size`, the inverse of the subsampling, and the background maps back the same way. Coordinates past the last sample are clamped to it. Moving an object together with its surroundings by a multiple of `1 / (subsample_size * image_sample_size)` pixels (16 at the defaults) keeps its values.

CellProfiler 4.2.8 instead maps pixel `n - 1` onto `n * subsample_size - 1`, a stretch: on a 1080-pixel axis at the default size, pixel 1076 reads 268.25 instead of 269. On six JUMP fields this moved about 60% of objects by more than one percentage point. In 3D it also samples the background on the subsample grid instead of the background grid. Pass `resampling="cellprofiler"` (or `granularity_params={"resampling": "cellprofiler"}` to the featurizer) to reproduce CellProfiler, for example to compare with existing CellProfiler profiles. It matches CellProfiler exactly when `subsample_size` and `image_sample_size` are both `1 / m` for a whole `m`, as the defaults are. Otherwise the last samples can fall past the image edge, where CellProfiler also masks the background, and values may differ.

Migrating from earlier cp_measure versions: they took `floor(n * subsample_size)` samples, so `resampling="cellprofiler"` restores their values only where `n * subsample_size` is whole. Axes of 5-7 pixels (or Z slices) at the default size now take 2 samples and give finite values instead of NaN.

## Granularity of objects without signal

Each `Granularity_k` is a percentage of the object's raw mean intensity, so both backends return NaN for an object whose raw mean is at or below float64 eps (#132). CellProfiler's MeasureGranularity floors that mean at eps instead. With the floor, an object without signal gets 0 when nothing leaks into it, and values around 1e15 when the bilinear upsampling of each spectrum step spreads intensity from a bright neighbour into its border pixels. Pass `zero_signal_policy="epsilon_floor"` to either backend, or `granularity_params={"zero_signal_policy": "epsilon_floor"}` to the featurizer, to restore CellProfiler's floor.

The upsampling leak itself is unchanged, so a dim object next to a bright one can still get values outside 0 to 100. For example, an object at 1% of its neighbour's brightness gets `Granularity_1` near -57. With `subsample_size=1` there is no upsampling and no leak.

## Texture quantization

Intensities use a fixed image-wide mapping, not per-object min/max scaling. Integer images are scaled by the range of their dtype first, as in the featurizer, so the mapping does not depend on the values in the image. Dim variation can disappear, and pairs containing zero are excluded. See the [#100 explanation](https://github.com/afermg/cp_measure/issues/100#issuecomment-5939719548) and [`get_texture` Notes](../src/cp_measure/core/measuretexture.py) for CellProfiler compatibility and zero/NaN behavior.

## RWC ranking scope

`get_correlation_rwc` defaults to `rank_scope="object"`: each object's channel intensities are ranked independently. This preserves existing results and keeps an object's RWC independent of other objects in the image.

Use `rank_scope="object_set"` for CellProfiler 4.2.8's ranking definition: compute zero-based dense ranks over all foreground pixels of the supplied object set, excluding background, then reduce the weighted intensities per object. The maximum rank count is shared across the object set, so changing other objects can change an object's coefficient. This is **not** image-wide ranking that includes background, nor a change to the default.

The option is available through the bulk function and `make_featurizer_config(..., correlation_rwc_params={"rank_scope": "object_set"})`. Each supplied mask type/image is its own object set. The binary single-mask API has only one object and needs no scope selection. Raw multi-label calls expect contiguous IDs; the bulk/featurizer sanitization handles noncontiguous labels.

Object-set mode requires finite foreground intensities (nonfinite background is ignored). Existing CPM conventions remain: absent objects or objects with no jointly above-threshold pixels return zero; a zero total signal with qualifying pixels yields NaN. This mode reproduces CP's ranking definition for ordinary finite inputs, not all of its image-mask or degenerate-export policies. The existing object-local threshold path is unchanged by this option; #122 separately addresses float32 threshold precision.

## Intensity quantiles

The quartiles and median follow CellProfiler, so quantile `q` of an object's `n` sorted pixel values interpolates linearly at position `n * q` (counting from 0), clamped to the largest value. For `[0, 1, 2, 3, 5]` this gives quartiles 1.25 and 4.5 and median 2.5. The MAD is the ordinary median of the absolute deviations from that median, 1.5 here, in 2D and 3D, as in CellProfiler main. CellProfiler 4.2.8 interpolated the deviations at `n / 2` in 2D and `n / 3` in 3D instead, which gives 2.0 here. cp_measure has no option for that MAD or for NumPy's linear `(n - 1) * q` quartiles, the earlier default.

## Zernike boundary compatibility

Shape `get_zernike` and intensity-weighted `get_radial_zernikes` include pixels on the enclosing circle by default, allowing a squared normalized radius up to `1 + 1e-9`. This avoids dropping boundary pixels solely because of floating-point rounding when an unchanged object moves in the image. It changes some historical measurements, not the feature names or normalization.

Pass `legacy_boundary=True` to either function to restore the previous strict `r² > 1` exclusion. In the Numba backend this also restores CellProfiler's enclosing-circle calculation, which the NumPy backend always uses: changing only the cutoff while using a different circle algorithm would not reproduce the same boundary membership. Legacy mode retains compiled moment evaluation and batch support, but its coordinate preparation is not the new GIL-free kernel. The flag applies to single images, singleton-Z volumes, and every item in a batch.

For the featurizer, use `zernike_params={"legacy_boundary": True}` and/or `radial_zernikes_params={"legacy_boundary": True}`. Omitting the flag, or setting it to `False`, keeps the boundary-rounding fix. Legacy compatibility is to the previous numerical convention, not a promise of bit-identical floating-point results across backends, library versions, or ill-defined near-zero Zernike phases.

## Costes scale

**Breaking correction.** Float inputs to `get_correlation_costes` and `get_correlation_costes_ind` must be normalized to `[0, 1]` **and** specify `scale_max` (e.g. `65535` for normalized 16-bit data). It controls the threshold grid; it is not the observed image maximum. Both matching unsigned-integer dtypes infer their storage maximum and are normalized internally. For 12-bit data stored in `uint16`, pass `scale_max=4095` explicitly; signed or mixed-dtype arrays also require a scale. The featurizer sets `scale_max` itself for integer images; for float images, pass `correlation_costes_params={"scale_max": ...}` with the value you divided by.

## Costes integer-to-float normalization

For integer images, Costes divides by `scale_max`; normalized floats require the same scale explicitly. Equivalent floating-point expressions such as `level / scale_max` and `level * (1 / scale_max)` can differ at round-off, which can otherwise change threshold decisions substantially (see [#117](https://github.com/afermg/cp_measure/issues/117)).

By default, both public Costes functions recognize **exact** reciprocal-multiply encodings of integer acquisition-grid levels, as produced by `img_as_float`, and float32 division encodings, as produced by CellProfiler's loader and the featurizer (for scales below `2**24`, where float32 levels are distinct), and map them to the existing division encoding before fitting thresholds and computing coefficients. This is performed per object, without modifying caller inputs. Other float values are left unchanged: there is no blanket quantization or epsilon-based snapping of nearby values. Explicit lower-bit-depth scales, such as `4095` for 12-bit images in `uint16`, use the same rule. The explicit compatibility path below does not apply this canonicalization.

This normalization correction resolves conversion-path differences for these grid encodings; it does not promise continuity for genuinely different pixel values, identical results across floating-point precisions, or equivalence between different Costes search modes. It does not itself change threshold comparisons or NaN rules. The separate boundary-policy rollback is described below.

## Costes search mode performance

See the `get_correlation_costes` docstring for guidance on choosing a search
mode and [#139](https://github.com/afermg/cp_measure/issues/139) for examples of
how the results can differ. Runtime depends on the workload and on `scale_max`
in both backends, because `Fast` and `Accurate` test up to one threshold per
grid level. The test field was one synthetic 1,080 px image with 300 cells and float32
pixels, with two channels of median per-object Pearson 0.75, run on an Apple M1
Pro. At `scale_max=65535` the Numba backend took 34 ms for `Faster`, 154 ms for
`Fast` and 320 ms for `Accurate`, and at `scale_max=255` it took 27, 49 and
149 ms. The NumPy backend took 0.15, 3.3 and 13 s at `scale_max=65535`, and
0.12, 0.12 and 0.22 s at `scale_max=255`.

## Costes boundary results and downstream quality control

NumPy and Numba retain CellProfiler-style numerical boundary results instead of
vetoing them based on the final background subset. This selectively reverses the
background-search safeguards added in #110, not its acquisition-scale correction:

- Neither search rechecks final background size, variation or correlation before
  returning its thresholds. A final background with 0–2 pixels or a constant
  channel can therefore produce finite coefficients, including zero or one.
- Faster/bisection retains the `valid=1` fallback: if no nonnegative candidate is
  found, the thresholds are `(0, fitted_intercept)`. During the search, subsets
  with at most two pixels still move the lower bound; a constant subset leaves
  the bounds unchanged, matching CP's numerical comparisons.
- Fast/Accurate linear searches accept two-pixel correlations. Fewer than two
  pixels end the search at the current thresholds; constant subsets follow the
  ordinary one-step descent rather than causing an explicit NaN veto.

Finite results are **not** a confidence or quality flag; filtering belongs to the
caller. This does not promise the absence of NaNs: empty/missing labels,
nonfinite/constant/insufficient input signals (including fewer than three usable
input pairs), undefined or ill-conditioned regressions, nonconvergence, and zero
coefficient denominators retain their existing diagnostics. Constant background
subsets are handled without calling SciPy, so CP's incidental constant-input
warnings are not reproduced. No NaNs are imputed or replaced after calculation.

The label APIs of both backends emit one `RuntimeWarning` per undefined reason
for each image, with the number of objects, e.g. `Undefined Costes result for 412
objects: constant channel in the regression subset`. The reasons come in the
order of the first object that has them, and a batch warns for each image. If a
call raises, for example for pixels outside [0, 1], it emits no such summary. The
single-object functions (`get_correlation_costes_ind`, `linear_costes` and
`bisection_costes`) still warn with `Undefined Costes result: <reason>`.

Per-object threshold fitting, scale validation, normalization, coefficient
formulas and input immutability are unchanged. CP's object workflow still fits
thresholds image-wide, so this rollback does not establish full CP/CPM pipeline
equivalence. Historical NaN rates and timings must not be reused as measurements
of this new policy.

## Explicit CellProfiler Costes compatibility

The defaults are **per-object threshold fitting and float64 arithmetic** on both
backends. Fitting scope and arithmetic precision are independent controls:

- `scope="object"` (default) fits each object independently. `scope="image"`
  fits once over the whole image, including label-zero background. Coefficients
  remain per-object; changing background or other objects can affect them only
  with image-wide fitting.
- `precision="float64"` (default) keeps the native float64, normalization and
  undefined-result policies. `precision="input"` selects the historical
  arithmetic described below **without changing scope**. Using it with object
  scope does not reproduce CellProfiler's image-wide measurement definition.
  Input precision does not mean every intermediate uses that dtype: Pearson
  still uses float64, and integer inputs normalize to float32. This uses the
  same option names as other colocalization APIs, but Costes defaults to
  `"float64"` rather than `"input"`.

In every scope, precision and search mode, the coefficients count a pixel in the
joint numerator when it is at or above both thresholds (`>=`), as the
denominators do, following CellProfiler f4f7a371's
`get_costes_thresholded_pixels_and_mask`. CellProfiler 4.2.8 used `>` for the
numerator only, so results differ from 4.2.8 where a pixel sits exactly on a
threshold.

To reproduce the tested **CellProfiler normalized-float32 workflow**, use
image scope, float32 input images and the compatibility arithmetic together:

```python
import numpy

from cp_measure.core.measurecolocalization import get_correlation_costes

rng = numpy.random.default_rng(0)
first, second = rng.random((2, 32, 32))  # normalized to [0, 1]
labels = numpy.zeros((32, 32), dtype=numpy.int32)
labels[4:28, 4:28] = 1

get_correlation_costes(
    first.astype(numpy.float32),
    second.astype(numpy.float32),
    labels,
    scale_max=65535,
    scope="image",
    precision="input",
)
```

Here `first` and `second` are already normalized to [0, 1]; casting raw integers
to float32 does not normalize them. Alternatively, pass integer images directly
with the correct acquisition scale. Through the featurizer, use
`correlation_costes_params={"scale_max": 65535, "scope": "image", "precision": "input"}`
with matching input images. Image scope alone, or float32 input alone on the
native path, is insufficient for compatibility. Casting previously rounded
float64 data cannot reconstruct the original loader's float32 values.

The compatibility arithmetic has these rules:

- Target **CellProfiler 4.2.8 with NumPy 1.x / SciPy 1.9** arithmetic. Preserve
  float32/float64 regression reductions, historical scalar promotions and
  threshold-search comparisons, and the SciPy 1.9 Pearson coefficient calculation.
  These rules are explicit so NumPy 2 does not silently change the policy.
- Normalize integer inputs to float32 using the acquisition scale. Already
  normalized float32/float64 arrays retain their values and dtype; no grid
  canonicalization, epsilon snapping or output rounding is applied. Other float
  precisions are rejected rather than silently treated as a reference format.
- Return the same values and warnings from NumPy and Numba, including for
  batches and volumes. `scipy_ties` has no effect in this mode, because the
  compatibility search always makes the historical Pearson decisions.
- Numba runs the image-scope Faster search compiled, one image per thread, and
  measures an image with the serial reference when it cannot decide a step like
  SciPy (r within rounding error of zero, or a nearly constant background) or the
  regression is degenerate. Object scope, the Fast and Accurate searches, and
  calls whose NumPy error policy does not ignore underflow use the serial
  reference. Other error policies, e.g. `np.seterr(all="ignore")`, keep the
  compiled search and apply to its final division as in the reference.
- Keep the current feature keys and float64 output arrays. Reference boundary
  outcomes can include zeros for undefined regressions or an empty joint
  threshold mask, and NaNs for individual zero denominators. Do not interpret
  finite values as quality guarantees. Repeated identical warnings are emitted
  once per image; CellProfiler's warning counts/text are not an API promise.

Both scopes work with either arithmetic policy. Native image scope also uses
the shared serial reference, always with float64 and current SciPy decisions;
it is not the fused Numba object kernel. Native image-wide fits retain the
native invalid-signal guards, so a nonfinite background pixel can invalidate
the fit for all objects. Compatibility fitting excludes NaN pairs instead.
Compatibility object scope leaves missing labels and objects with fewer than
two usable paired pixels as NaN and aggregates their warnings per image.

Matching acquisition scale and normalized input values is necessary. This is
not a CellProfiler pipeline or image-loader emulator: caller inputs must have
matching shapes, labels must be nonnegative, and CellProfiler's separate image
masks and cropping are not modeled. NaNs are excluded from threshold fitting;
infinities and out-of-range signals are rejected. Array dtype alone does not
identify an acquisition scale for normalized floats, so `scale_max` remains
required. Compatibility does not imply bit-identical results on every BLAS,
platform or dependency version, nor a speedup over the ordinary path.

Live CellProfiler comparisons and their input/environment provenance belong in
`cpm_benchmark` (`benchmarks/extract_costes_compatibility.py` and
`benchmarks/compare_costes_compatibility.py`), not a CellProfiler dependency or
fixture generator in this package's tests.

## Singleton-Z measurement eligibility

The 2D-only families (`radial_distribution`, `radial_zernikes`, shape `zernike`, and `feret`) use their 2D calculations when there is exactly one Z slice. They are not computed when there is more than one Z slice.

- Matching `(Y, X)` inputs use the 2D measurements as usual.
- Matching `(1, Y, X)` inputs use the 2D measurements on their sole slice.
- Matching `(Z, Y, X)` inputs with `Z > 1` return an empty result (`{}`).
- Apply the same rule per image in list/tuple and `(B, Z, Y, X)` batches: `Z=1` is measured; `Z>1` is not.

The same eligibility rule applies in both backends and through the featurizer. NumPy raw functions remain per-image APIs; Numba also accepts batches. Labels and intensities must match for intensity-dependent features; do not repeat masks through Z or select the first slice of a multi-slice volume.

Size/shape also uses 2D measurements for singleton-Z inputs, as described above. In direct calls, intensity, texture, granularity and colocalization retain their 3D input and existing conventions. Granularity's Numba backend uses the NumPy 3D path for singleton-Z volumes instead of silently selecting its 2D kernel.

The 3D texture and granularity calculations return NaN for every object of a singleton-Z volume. The featurizer therefore passes the sole slice of such a volume to every family as a 2D image. The columns are the 2D ones. Intensity and colocalization give the same values for the slice and for the singleton-Z volume.

## Radial-distribution centers

A radial center is a pixel farthest from the object's edge. If several pixels
tie, cp_measure picks the first in row-major order. This is an arbitrary but
predictable rule: it does not depend on other objects in the field, though
rotating or mirroring the object can change which pixel wins. CellProfiler
4.2.8 picks the last tied pixel in a legacy whole-image sort, so a crop or a
change to another object can move the center and change the radial features.
Keep the default for new analyses; use the legacy tie-break to reproduce
existing CellProfiler 4.2.8 results. See [#22](https://github.com/afermg/cp_measure/issues/22)
and the `get_radial_distribution` docstrings for input and binning requirements.

To match CellProfiler 4.2.8 radial bins centered on the measured objects, pass
`center_tie_break="global_quicksort"`, `precision="input"` and
`include_bin_number=False` to `get_radial_distribution`, or set them in
`radial_distribution_params` in `make_featurizer_config`. The first option
changes only tied-center selection; the second preserves float32 accumulation
for float32 images; the third drops the BinNumber columns, which 4.2.8 does not
write. Use the original full-field masks and the same normalized float32
intensities as CellProfiler. On the Numba backend,
`center_tie_break="global_quicksort"` uses the slower NumPy path; the other
options do not.
None of these options affects radial Zernikes.

For the self-centered bins in **CellProfiler `f4f7a371`**, use the same
full-field masks and image normalization, but pass these family options:

```python
radial_distribution_params = dict(center_tie_break="scipy", precision="input")
```

This revision calls `centriole.cpmorphology.maximum_position_of_labels`, which
passes the full distance image, label image and a **sequence** of label IDs to
`scipy.ndimage.maximum_position`. The installed NumPy/SciPy sort can permute
equal distances differently from the scalar quicksort used for 4.2.8. Match
the reference runtime when exact ties matter; even changing the crop can change
the answer. The Numba backend takes the tied centers from the same SciPy call
on the full distance image. With `center_tie_break="scipy"`,
`precision="input"` or both, it returns the NumPy backend's values bit for bit
when every label from 1 to N is present. `featurize` relabels the masks to
`1..N`, so this always holds there. In a direct family call, a label ID without
pixels (a gap in the IDs) gets 0 in `FracAtD` and `MeanFrac` from the Numba
kernel and NaN from the NumPy backend. This is the same with the default
options.

With the default options, the two backends add an object's bin sums to its
total in different orders. The Numba backend adds them one after another.
NumPy adds eight or more values pairwise, and the total has `bin_count + 1`
terms: the bins and the overflow bin. For `bin_count >= 7`, `FracAtD` and
`MeanFrac`, which is computed from it, can therefore differ between the
backends by a few units in the last place, for any image dtype whose sums are
not exact. With `precision="input"` or `center_tie_break="scipy"`, the Numba
backend adds the bins in NumPy's order.

`center_tie_break="scipy"` needs working memory for the whole image. On the
Numba backend, each mask being measured holds a float64 distance image, a
64-bit integer copy of the labels (no copy if the labels already have that
dtype) and the temporaries of SciPy's sort: the pixel positions, the sort
order, and the sorted distances, labels and positions. Together this is about
56 bytes per pixel: 77 MB for a 1080 x 1280 image and about 15 GB for a
16,384 x 16,384 image. The channels that share a mask share this memory, but
every worker thread that measures such a mask at the same time holds its own
set. `featurize` has no argument that limits the number of threads. To use
fewer, set `NUMBA_NUM_THREADS` or run the process on fewer CPUs, as described
in [Backends](backends.md#threads).

`include_bin_number` controls schema independently of geometry and precision.
It is on by default, as in CellProfiler `f4f7a371`. Pinned CP's `record_bin_measurements` repeats the one-based bin ordinal for
every object, even if that bin has no pixels. Unscaled `Overflow` is ordinal
`bin_count + 1`. These are not pixel counts; no missing objects or intensity
values are filled. For example, CP's `RadialDistribution_BinNumber_OrigDNA_1of4`
corresponds to featurizer column `RadialDistribution_BinNumber_1of4__DNA`
when the channel is named `DNA`. Pass `include_bin_number=False` for 4.2.8.

## Radial Zernike inputs and phases

See the `get_radial_zernikes` docstrings for input shapes and phase conventions.
The Numba backend evaluates the Zernike basis for blocks of pixels, with the azimuthal
powers by recurrence, and sums each object's pixels in vectorized runs, so its shape
and radial sums equal the NumPy backend's to rounding but not bit for bit (they also
differ in the last bits from releases before this change, and can differ in the last
bits between CPU types). A moment whose real part is zero by symmetry, as for a
mirror-symmetric object of constant intensity, can then report a phase of `pi` where
the other gives `-pi`, so compare phases modulo `2*pi`. With the Numba
backend, `featurize` measures shape `zernike` as one more weight row of ones in the
`radial_zernikes` pass when both use the same degree and boundary mode; the result
equals separate calls exactly.

Backend parity tests compare finite moments' phases only when their magnitude exceeds `1e-9` times the largest finite magnitude **of the same object**, with wrapped angular tolerance `1e-6` radians. This object-local threshold prevents a bright or nonfinite object from hiding phase errors in another object. Magnitudes and phase NaN patterns are checked regardless of the threshold. These are comparison rules only: returned phases are not rounded, zeroed, or masked.

## Percentage-of-maximum colocalization thresholds

See the `get_correlation_manders_fold`, `get_correlation_overlap`, and
`get_correlation_rwc` docstrings for the `precision` contract. The default
`"input"` path keeps thresholds and comparisons in the pixel dtype, as CellProfiler does,
and sums in float64 (since #256; before, float32 pixels were summed in float32).

In the documented float32 fixture, `precision="float64"` changes the Manders
coefficient from approximately 1/3 to 1. It removes NumPy 1.x/2.x promotion
ambiguities at the threshold and can avoid float32 product overflow or underflow
without changing the genuinely undefined or zero-denominator conventions.

## Granularity precision option

Granularity accepts the same keyword-only `precision` option. The default `"input"` uses each backend’s usual arithmetic. For 2D float16 input, Numba widens to float64 at `subsample_size=1`; image subsampling requires `precision="float64"`. See [Granularity intermediate precision](#granularity-intermediate-precision). This setting does not promise CellProfiler parity.

With `precision="float64"`, both backends widen float16/float32 inputs before the first resampling, background morphology, interpolation or subtraction. This is not a final-output cast. The option also reaches the NumPy 3D fallback. Original dimensional dispatch, singleton-axis undefined spectra, and integer-pixel handling are unchanged. No new shape-validation policy is bundled here.

Higher precision does not recover acquisition information or establish biological accuracy. It reduces arithmetic rounding and float32 overflow/underflow, at the cost of float64 working buffers (eight bytes per promoted pixel, possibly alongside retained source arrays) and workload-dependent runtime. Numba batch promotion is per image, not a whole-batch float64 stack. Float64 mode intentionally does not reproduce all CellProfiler float32 outputs.

### Granularity readback

`readback="direct"` restores each reconstruction to the original image size at
the reconstruction dtype **before** computing per-label means, as CellProfiler
`f4f7a371` does. The default (`"optimized"`) can combine those operations in
2D, which skips per-pixel rounding and can change small float32 spectrum values.
For that CP version's readback and the settings used in the Shata audit, pass
`granularity_params={"readback": "direct", "resampling": "cellprofiler", "precision": "input", "zero_signal_policy": "epsilon_floor"}`.
These are independent options; direct readback alone does not change coordinates,
widen the input, or floor zero means.

On the Numba backend, 2D direct readback runs in compiled kernels and returns
the NumPy/SciPy path's values bit for bit for float32, float64 and integer
images, also when `featurize` measures several mask types in one call. It
interpolates every object pixel at every step, so it is slower than the default.
Float16 images follow the Numba backend's float16 rule here too: with
`subsample_size >= 1` they are measured as float64, where the NumPy/SciPy path
raises. 3D volumes are measured by the NumPy/SciPy path. It is a compatibility
option, not a speed optimization.

:::{note}
Direct readback on the Numba backend needs more memory than the default. While
an image is measured, its worker thread keeps `granular_spectrum_length` step
images of the working grid, in the dtype the image is measured in. At
`subsample_size >= 1` the working grid is the full-resolution image. With the
default length of 16, a 16,384 x 16,384 px float64 image then takes
16 x 16,384 x 16,384 x 8 bytes, about 34 GB, and a 1,080 x 1,280 px float32
field takes about 88 MB. A batch holds this amount once
per worker thread. At the default `subsample_size=0.25` the working grid has
about one sixteenth of the image's pixels, so the 16 step images together take
about as much memory as the image itself. cp_measure does not check the size
before it allocates.
:::

For float32 images, this bit-identity rests on the arithmetic of
`scipy.ndimage.map_coordinates(order=1)`, which sums the four weighted
neighbours of each sample in float64 and stores the sum as float32; that
arithmetic was pinned by measurement against SciPy 1.18.1 only, while
`pyproject.toml` allows `scipy>=1.11.2`.

Outside the label contract (contiguous integer labels `1..N`), compiled direct
readback differs from the NumPy/SciPy path in two more ways. Both were measured
with NumPy 2.5.5 and SciPy 1.18.1.

- Label gaps: for labels 1 and 3 without label 2, both paths return NaN for the
  absent label and identical values for the other two. The NumPy/SciPy path also
  emits NumPy's `RuntimeWarning: invalid value encountered in divide`, because
  `scipy.ndimage.mean` divides 0 by 0 for the absent label. The Numba backend
  emits no warning, with either readback.
- Fractional float labels: the Numba backend truncates them to their integer
  part (0.5 becomes background) and measures those integer labels. For labels
  1.5 and 2.7 it returned two values per feature, bit-identical to those of
  integer labels 1 and 2. The NumPy/SciPy path compares the float labels with
  the whole numbers up to the largest label, so a fractional label matches none
  of them: for the same mask it returned three NaN values per feature. Float
  labels with whole values (1.0 and 2.0) gave identical results on both paths.

### Selecting and recording precision

Direct and bulk calls accept the option, for example `get_granularity(mask, pixels, precision="float64")`. Through the featurizer, use the existing per-feature parameter dictionaries:

```python
from cp_measure.featurizer import make_featurizer_config

config = make_featurizer_config(
    channels=["DNA", "AGP"],
    granularity_params={"precision": "float64"},
    correlation_manders_fold_params={"precision": "float64"},
    correlation_rwc_params={"precision": "float64"},
)
```

`make_featurizer_config` records an explicit `"input"` default in these dictionaries when the option is omitted, without modifying caller-owned dictionaries. Save the config alongside results, package/dependency versions, backend and input provenance. Existing manually constructed configs without this key still use input mode. No output columns or global accelerator settings are changed. Overlap remains direct-API-only.

## Floating-point differences

Some features differ by approximately `1e-16` when using one versus multiple masks. See the [#18 explanation](https://github.com/afermg/cp_measure/issues/18#issuecomment-4593709963) for the upstream centrosome discrepancy.

### Non-native byte order

Convert at the operation that requires native byte order, not globally in the
featurizer. Shared label sanitization converts non-native sparse masks before
calling the relabeler; dense masks still pass through without copying. Native
byte order required by compiled measurement kernels remains the responsibility
of the backend boundary (for example, Numba Feret), so supported raw and bulk
calls use the same conversion. No conversion modifies caller-owned arrays.

## Numba colocalization

Pearson, Manders and RWC keep the same default bulk feature names and ordering as
NumPy. Overlap/K remains available through the direct module API only. RWC ranks
pixels independently within each object; changing another object's signal does
not change these ranks.

The accelerated path groups paired pixels once per measurement and uses a fused
float64 kernel. Pearson retains NumPy's mean reductions, including their behavior
for nonconstant signals. Pearson returns NaN for singleton objects or a constant
first channel, including for the slope. With a varying first channel and a
constant second channel, the slope is zero even though the correlation is
undefined. With `precision="float64"`, percentage-threshold metrics
promote float16/float32 inputs per image and use the same float64 kernel.

The per-object Slope is a cp_measure extension: CellProfiler 4.2.8 reports a
slope only per image, from a least-squares fit. NumPy derives both Pearson and
slope from one covariance matrix (at least float64). Earlier NumPy-backend
versions divided by a separate variance computed in the predictor's input dtype;
pin the earlier cp_measure version if you need those slopes. On a float32
predictor with a large offset and little variation, the difference can be large.
Numba's float32/float64 kernel already uses double-precision moments.
For objects whose channel is
constant up to floating-point rounding, both backends return NaN for the
correlation, where CellProfiler's formula returns a finite value produced by
that rounding.

Float32 inputs, including one float32 channel paired with a float64 one, are also
accelerated with `precision="input"`. A float32 channel's percentage threshold is
computed with the reference's own expression on float32 maxima, so
the same pixels pass each threshold as in NumPy. Both backends sum in float64, as
CellProfiler's `scipy.ndimage.sum` does, so Manders and RWC agree to float64 rounding. On the
#129 boundary fixture both reproduce CellProfiler's stored Manders value exactly. For Overlap and K,
both backends form each float32 channel's squares in float32. Cross-products use float32 only
when both channels are float32. The products are summed in float64.

Float16, integer and wider-float inputs retain the reference path. For accelerated
float32/float64 Pearson, Manders, RWC and Overlap/K, undefined objects keep the
kernel's NaN results without replaying the image or the object through NumPy.
Incidental NumPy runtime warnings from those calculations are therefore no longer
guaranteed. For a nonempty
combined threshold region, a zero channel gives NaN for overlap and that channel's
K; the other channel's K is zero if its denominator is nonzero. If both channels
are zero, all three values are NaN. These undefined divisions do not raise
`ZeroDivisionError`. An empty combined threshold region still returns three zeros.
Reference fallbacks are not advertised as accelerated. These changes do not alter
the separate Costes warning policy.

All three inputs must have matching spatial ranks and extents. A 2D mask is not
broadcast over Z, nor is the first intensity plane selected implicitly. Matching
singleton-Z inputs are supported. Direct functions require contiguous labels;
bulk sanitation handles arbitrary IDs. Missing raw label slots retain NumPy's
zero values.

Both backends' float64 mode is checked against independent scalar-double
calculations on the same stored float32 boundary values. Default/input mode is
checked against the historical boundary behavior. The original CellProfiler
fixture remains unchanged; the float64 expectation is a separate oracle, not a
rewritten reference. No separate JIT threshold policy is introduced.

Both backends accept `rank_scope="object_set"`, with equal results. Numba ranks
each channel's foreground once per mask and shares the ranks between the channel
pairs of a batch; it does not rank across batch items. The default `rank_scope="object"` retains
its accelerated object-local calculation. Bulk and featurizer calls forward
the explicit scope without changing the default.

Both scopes accept `precision="input"` (default) or `precision="float64"`.
Object-set float64 mode widens stored float16/float32 values before ranking,
thresholding and reduction; it does not promise CellProfiler float32 parity.

### Costes

The Numba Costes wrapper accepts the same `scale_max`, `fast_costes` and unused
`thr` parameters as NumPy. Normalized floats require an explicit acquisition
maximum; same-dtype unsigned integers infer their storage maximum. Integer
normalization uses the shared NumPy preparation, not the old dtype-derived
`scale=1` float shortcut. All three search modes are supported.

One compiled pass measures every object: canonicalization, validation, the
regression line, the threshold search and the coefficients. The regression and
coefficient sums reproduce NumPy's pairwise summation exactly (including the
buffer-sized chunks NumPy used before 2.3), because even last-bit changes in the
fitted line can change which pixels count and so the result. Constant/nonfinite
or insufficient signals retain NaN results and standard `RuntimeWarning`
diagnostics, emitted by the wrapper with the reference's messages. Missing raw
Costes labels likewise yield NaN and warnings, unlike the zero-valued slots of
the other colocalization metrics. Small/constant search backgrounds use the
permissive boundary policy above, not an output veto. Near-constant subsets and
correlations within a reduction-error bound of a search decision are
replayed per object by the reference when `scipy_ties=True` to preserve its
diagnostics. Ill-conditioned regressions retain their reference fallback
independently of this flag; no correlation is rounded or search cutoff moved.

Some search steps are ties: the background correlation is within rounding of
a decision point (r = 0, or Fast mode's 0.25/0.35/0.45), which on small
integer-grid objects is often exactly 0, or the subset is nearly constant. The
NumPy backend's answer there follows SciPy's last bits (its sums and dot
product), not the data. By default the numba backend decides these steps with
its own arithmetic, so the backends can differ on such objects (8 of 6000
randomized test images), and it does not emit SciPy's
`NearConstantInputWarning`. With `scipy_ties=True` the numba backend asks SciPy
for exactly those steps and resumes its own search, so results and warnings
are bit-identical to the NumPy backend.

The default remains `scipy_ties=False` to avoid SciPy callbacks for ambiguous
steps in the compiled search, not because an overall speedup was established.
The tested real-image workload showed no meaningful timing advantage. Use
`True` when agreement with the NumPy backend matters. Revisit the default if
further workloads show large numerical discrepancies, a speed penalty, or no
useful speedup from keeping these steps in Numba. This setting neither removes
SciPy as a dependency nor disables unrelated exceptional-case reference fallbacks.

The fused searches share #167's exact positive-slope entry calculation: a
pixel joins the sorted background at the first representable threshold that
satisfies the original strict comparisons. For positive slopes, Bisection
answers its steps from a grid over each object's own entry steps (binned so it
has at most one row per pixel) for objects with at least 64 pixels and an
acquisition scale up to 2**20; other objects use its one-pass moment scan. The
float32-rounded thresholds of the image-wide CellProfiler recipe need
full-scale tables, so there the grid needs at least 32768 pixels and an
acquisition scale small enough relative to the object's size.
Sorting ordinary objects slowed Faster mode relative to the fused scan in
matched tests, so that #167 dispatch is deliberately not carried over.
Long linear searches retain
their delayed sort and guarded negative-slope sweep. All paths use the same
rounding guard, mode-specific cutoffs and `scipy_ties` replay policy; acceleration
does not change the policy or introduce image-wide thresholds. Sorted scratch
is capped at 2^22 pixels and grid scratch at scale 2^20; larger inputs scan when
neither bounded path is eligible. Dispatch constants are frozen in Numba's
compiled kernels, not runtime tuning parameters.

Both backends apply the same per-object normalization canonicalization before
validation, regression and threshold search. Exact reciprocal-multiply
acquisition-grid encodings therefore follow the same division encoding in the
NumPy and Numba paths; arbitrary off-grid floats are unchanged. This is the
normalization rule described above, not an epsilon-based threshold adjustment.

There is no public `get_correlation_all` dispatch: each public function measures
its own family. Only `featurize` fuses them privately (see Featurizer batch
execution). Costes supports matching
2D, singleton-Z and true 3D inputs, and the existing explicit batch convention;
it does not repeat masks or select an intensity plane implicitly.
