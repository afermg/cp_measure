# Changelog

Notable user-facing changes are documented here.

## [Unreleased]

- Speed up the numba backend for the colocalization settings that match
  CellProfiler 4.2.8: Costes with `scope="image"`, `precision="input"` and the
  default Faster search, and RWC with `rank_scope="object_set"`. The numba
  backend used to call the serial reference for these settings. It now runs them
  compiled and in parallel across a batch, with the same values as the NumPy
  backend. A NumPy error policy that traps underflow keeps the serial reference.

- Speed up the default numba colocalization, with unchanged results: Costes
  computes the bisection steps above an object's maximum intensity once, RWC
  ranks objects of 256 or more pixels with a radix sort, and batches group each
  image's channels by object once instead of once per channel pair.

- Fix `neighbors` (#183, #184): expanded neighbor counts use the expanded
  boundaries, while closest-object IDs and distances use the original centroids.
  Empty masks return empty results, and missing closest distances or undefined
  angles return NaN. Sparse labels produce one result per present reference
  label; closest-object IDs refer to the original neighbor-mask labels.

## [0.4.2] - 2026-11-24

This patch reduces default featurizer Costes work and fixes undefined/extreme-scale
Overlap/K calculations. The Costes default changes output coverage; use the
ordered mode below for compatibility.

- Return NaN for undefined overlap/K coefficients from zero-intensity channels
  instead of raising `ZeroDivisionError`.
- Normalize overlap sequentially in both backends to avoid overflow/underflow
  from multiplying squared sums. Individual products and reductions still follow
  the selected precision policy; ordinary scores can change by roundoff.
- The 0.4.1 featurizer produced extra reverse-fit Costes coefficients. The default
  now fits each unordered channel pair once and retains both coefficients. Use
  `costes_pair_mode="ordered"` to retain the extra coefficients. Pair orientation
  follows channel-axis order; other correlation measurements are unchanged.
- Reduce NumPy Costes threshold-search overhead with statistic-only background
  correlations, SciPy fallbacks for delicate numerical cases, reuse of unchanged
  background subsets, and a fast path for thresholds selecting every pixel.
- Use a single-key argsort for per-object RWC dense ranks without changing ties.

## [0.4.1] - 2026-11-22

This release accelerates batched profile generation and adds measurement
compatibility controls. Despite the patch version, it includes API and numerical
changes; review the migration notes below before upgrading.

### Performance

- In the 300-field, eight-core full-profile benchmark including Costes, Numba
  was 1.76× faster than this candidate's NumPy backend with CP-matched parameters
  (1.83× faster than CellProfiler 4.2.8). With current CPM default measurement
  semantics, Numba was 20.14× faster than same-policy NumPy. These are warmed,
  workload-specific backend comparisons, not a release-to-release speedup or a
  numerical-equivalence guarantee. CP-matched parameters still leave extra CPM
  computations and exports, so CP ratios compare configured workflows, not
  identical workloads. Matched colocalization alone was slower than CellProfiler.
  See the [full report and limitations](docs/releases/0.4.1.md#benchmark-report).

### Added

- Costes accepts independent `scope="image"` and `precision="input"` options.
  Defaults remain per-object fitting and native float64 arithmetic. The tested
  CellProfiler 4.2.8 workflow requires both options, matching normalized float32
  images and acquisition scale. NumPy and Numba share the serial reference for
  these opt-in paths; coefficient outputs remain per-object float64 arrays.
- Explicit `rank_scope="object_set"` for RWC, using CellProfiler-style foreground
  object-set ranks. The default remains independent per-object ranking (#121).
- Shape and radial Zernike values no longer depend on where an object sits in
  the image. The minimum enclosing circle passes exactly through two or three
  boundary pixels; a strict `r^2 > 1` cutoff let float rounding, which changes
  with the absolute coordinates, drop them. They now always count (cutoff
  `r^2 > 1 + 1e-9`, both backends). Values change for objects whose on-circle
  pixels were dropped (about 40-50% of real nuclei; a few percent per moment),
  and differ from CellProfiler only in those pixels. Pass `legacy_boundary=True`
  to shape or radial Zernike measurements to restore the historical strict cutoff
  and centrosome coordinate calculation; the rounding fix remains the default.

### Changed

- NumPy granularity widens integer inputs before background subtraction, matching
  Numba and preventing unsigned wraparound. NumPy intensity now resolves tied
  maximum locations to the last raster pixel, matching Numba; only tied-location
  coordinates change.
- Numba Pearson, Manders and RWC keep kernel NaNs for degenerate objects instead
  of replaying entire images. Incidental NumPy warnings are no longer guaranteed;
  Overlap/K still replays nonfinite objects to preserve its denominator errors.
- NumPy size/shape, Feret, radial distribution and radial Zernike accept a batch
  (a list/tuple of images or a 4D `(B, Z, Y, X)` array) and return one result per
  image. The numba backend measures these batches on threads and shares per-mask
  work (Zernike coordinates and basis, radial crops and distance transforms)
  between images that use the same mask.
- Numba Feret computes the convex hull and diameters in Numba instead of
  centrosome, so batch images run fully in parallel. Results are bit-identical.
- Numba size/shape computes the 2D spatial moments in one GIL-free kernel, so
  batch images scale across threads. Raw moments are unchanged; the
  inertia-derived features (inertia tensor, eigenvalues, axis lengths,
  eccentricity) match NumPy within 1e-12.
- **Return type change:** the colocalization label APIs (`get_correlation_pearson`,
  `get_correlation_manders_fold`, `get_correlation_rwc`, `get_correlation_costes`
  and `get_correlation_overlap`, NumPy and Numba, single image and batch) return
  each feature as a 1D float64 NumPy array, one value per label, instead of a
  Python list. The values are unchanged. Every other family already returns
  arrays. Code that compares results with `==` or checks for `list` needs
  `numpy.array_equal` or `numpy.ndarray`. The single-object `_ind` functions
  still return scalars.
- `featurize` measures each feature once over the whole batch (every FOV,
  channel and channel pair of a mask), so the numba backend runs them on threads
  and shares per-mask work. Shape-only runs (no channels) skip the channel
  features. Output rows retain image, mask-type and label order.
- Numba Pearson, Manders, overlap/K and RWC accelerate float32 inputs in the
  default `precision="input"` mode instead of falling back to the NumPy
  reference (1.3 to 5 times faster). Percentage thresholds keep NumPy's float32
  rounding, so the same pixels count; sums are float64, so values differ from
  the NumPy backend's float32 sums by about 1e-7 relative. See the measurement
  notes.
- NumPy colocalization functions accept a batch and return one result per
  image; the numba backend measures batches on threads, with Costes in one
  compiled pass per image.
- Fused Numba Costes reuses exact positive-slope entry thresholds and bounded
  grid buckets from #167, while retaining mode-specific tie handling, SciPy
  replay and the delayed negative-slope linear sweep.
- The numba backend's Costes decides every threshold-search step itself. When a
  step's background correlation is within rounding of a decision point (often
  exactly 0 on small integer-grid objects) or the subset is nearly constant, the
  NumPy backend's result depends on SciPy's last bits, so the two backends can
  differ on those objects, and the numba backend does not emit SciPy's
  `NearConstantInputWarning`. In randomized tests 8 of 6000 images had a
  differing value. `scipy_ties=True` (accepted by both backends; no effect in
  the NumPy backend) restores SciPy decisions and bit-identical results. See
  [measurement notes](docs/measurement-notes.md#costes).
- Costes label APIs (NumPy and Numba) emit one `RuntimeWarning` per undefined
  reason for each image, with the number of objects, e.g. `Undefined Costes
  result for 412 objects: <reason>`, instead of one warning per object. The
  category and the `Undefined Costes result` prefix are unchanged, so existing
  warning filters still match. See the
  [measurement notes](docs/measurement-notes.md#costes-boundary-results-and-downstream-quality-control).
- NumPy `intensity` accepts a batch (a list/tuple of images or a 4D
  `(B, Z, Y, X)` array) and returns one result per image.
- Numba `granularity` measures 3D volumes with numba kernels, bit-identical to
  NumPy (about 45 times faster on cells3d volumes), and batches on threads. NumPy
  `granularity` accepts a batch (a list/tuple of images or a 4D `(B, Z, Y, X)`
  array) and returns one result per image.
- Numba intensity accepts `(B, Z, Y, X)` arrays and equal-shape lists/tuples,
  returning one dictionary per item. Intensity normalizes batch items as views
  and measures them on a thread pool.
- NumPy `texture` accepts a batch (a list/tuple of images or a 4D
  `(B, Z, Y, X)` array) and returns one result per image. Numba texture builds
  every object's crop in one kernel call and measures batches on threads.
- **Breaking:** NumPy intensity now requires matching label/image shapes instead
  of broadcasting a 2D mask over a 3D image. To retain that measurement, pass
  `numpy.broadcast_to(mask_2d, pixels_3d.shape)` explicitly.

### Fixed

- NumPy `granularity` opens the background with edge padding. A background grid
  with only 2 samples along an axis (3D volumes with 8 to 11 slices at default
  sizes) made SciPy's reflect padding read outside the array, so results were
  wrong and changed between identical calls. Other inputs are unchanged.
- Numba `granularity` keeps float32 backgrounds in float32, as NumPy does (#123),
  measures integer images as float64 (no wraparound), and rejects masks and
  pixels of different shapes instead of reading outside the image.
- `granularity` returns NaN in every `Granularity_k` for objects without signal,
  meaning a raw mean intensity at or below float64 eps (#132). The change
  applies to both backends, in 2D and 3D. Granularity is a percentage of the
  object's signal, so it is undefined when there is no signal. CellProfiler
  floors the mean at eps instead, and the old values were 0 when no signal
  leaked in from a neighbour (always the case with `subsample_size >= 1`).
  When upsampling spread some intensity from a bright neighbour into the
  object, dividing by eps gave finite values around 1e15. Objects with signal
  are unchanged. Pass `zero_signal_policy="epsilon_floor"` (or
  `granularity_params={"zero_signal_policy": "epsilon_floor"}` in the featurizer) to
  restore the eps floor. Objects with a positive mean just above eps can still
  get very large values next to a bright neighbour, because the upsampling leak
  is unchanged.
- Numba radial Zernike accepts float16 intensity images in single-image and
  batch calls, widening them before compiled coordinate extraction.
- Numba `intensity` skips non-finite pixels as NumPy does: an object without a
  finite pixel gets zeros (not NaN or +-inf), and edge features use only finite
  edge pixels. Values change only for images with NaN/inf pixels.
- 3D size/shape with `calculate_advanced=True` and `new_features=True` now
  exports the 12 missing `(0, 3, r)` moments (`SpatialMoment_0_3_r`,
  `CentralMoment_0_3_r`, `NormalizedMoment_0_3_r` for `r` in 0–3). The 3D schema
  grows from 212 to 224 features. Existing columns keep their names and values;
  the new columns appear in index order after the `0_2_3` moments.

### Migration

- Colocalization label APIs now return NumPy arrays, not lists. Use
  `numpy.array_equal(..., equal_nan=True)` for equality or `.tolist()` when a
  downstream consumer requires lists.
- NumPy intensity rejects mismatched image/mask shapes. Broadcast an intentionally
  shared 2D mask explicitly before measuring a 3D image.
- Zero-signal granularity now returns NaN; choose
  `zero_signal_policy="epsilon_floor"` to retain the old denominator floor.
- Zernike boundary handling is translation-stable by default; choose
  `legacy_boundary=True` when historical boundary behavior is required.
- Choose `scipy_ties=True` for Costes when SciPy's near-boundary decisions must
  be reproduced. For the tested CellProfiler image-scope workflow, also use
  `scope="image"`, `precision="input"`, and the acquisition scale. These opt-in
  compatibility paths do not promise the default Numba speedup.
- Advanced 3D size/shape adds 12 columns. Match features by name rather than
  assuming the previous 212-column schema.
- See [measurement notes](docs/measurement-notes.md) for numerical differences
  and the [release preparation notes](docs/releases/0.4.1.md) for benchmark scope
  and publishing requirements.

## [0.4.0] - 2026-11-19

### Performance

- Expand the optional Numba backend with granularity (#56), shape and radial
  Zernikes (#58), colocalization (#60), Costes (#62), radial distribution (#63),
  and 2D size/shape geometry (#127). Existing intensity, texture, and Feret
  acceleration remains available. This release contains the changes already
  merged into `main`; it does not depend on the remaining open acceleration PRs.
- Enable acceleration with `pip install "cp-measure[numba]"` and
  `set_accelerator("numba")` before constructing a featurizer configuration or
  fetching bulk functions. NumPy/SciPy remains the default, and some operations
  retain reference paths. The first call includes JIT compilation; performance
  depends on the workload, so this release makes no universal speedup claim.

### Changed

- Costes permits threshold-boundary results in NumPy and Numba; scale validation
  and invalid-input, regression and zero-denominator checks remain.
- Size/shape measures singleton-Z volumes as 2D in both backends, returning
  the 2D schema for empty and nonempty inputs. Multi-slice behavior is unchanged.
  Numba accelerates 2D convex-hull and perimeter/Euler calculations; Euler
  output remains integer and the existing moment implementation is retained.
- Manders, overlap/K, RWC and granularity accept keyword-only `precision="input"`
  (default, preserves pre-#129 arithmetic paths) or `precision="float64"` (opt-in
  widening of float16/float32 before arithmetic in both backends). Opting in can
  change threshold membership and granularity rounding; original arrays and
  stored values are preserved. Featurizer parameter dictionaries record the
  selected mode. Integer pixel dtypes and other measurement families are unchanged. See
  [measurement notes](docs/measurement-notes.md#percentage-of-maximum-colocalization-thresholds).
- **Breaking:** require Python 3.11 or newer. Remove the project's Python upper
  bound; CI covers Python 3.11–3.14 on Ubuntu and macOS.

### Fixed

- `radial_distribution` sums intensities in float64. Integer images no longer
  wrap around (uint8/uint16 results were wrong), and float32 results gain
  precision (relative changes up to ~2e-4).
- Accept read-only sparse label arrays without changing the dense-label no-copy
  path, and normalize non-native label byte order at Numba colocalization boundaries.
- Costes now maps exact reciprocal-normalized integer-grid values (including
  `img_as_float` outputs) to the existing division encoding, preventing round-off
  from changing coefficients solely because of the normalization path (#117).
  Other float intensities, threshold-search rules and NaN handling are unchanged.

## [0.3.0]

### Added

- Experimental Numba Feret backend, selected with `set_accelerator("numba")`. It preserves
  NumPy's 2D results and raw 3D behavior (`{}`), including single-slice volumes.
  Byte-order normalization remains at the backend boundary; #111 tracks a
  possible shared normalization layer.

### Changed

- **Breaking:** `featurize` now takes explicit batches: images `(B, C, Y, X)`
  and masks `(B, M, Y, X)`, or `(B, C, Z, Y, X)` / `(B, M, Z, Y, X)` with
  `is_3d=True`. `M` counts mask types, not labelled objects. Single images still
  require `B=1`. Batch size and all spatial dimensions must match; masks are
  never repeated or broadcast automatically.
- **Breaking:** replace `image_id` with `image_ids`, one identifier per batch
  item. Omitted IDs now produce zero-based batch indices instead of `None`.
- Empty batch items are skipped with a warning while retaining the remaining
  items' IDs; an entirely empty batch raises `ValueError`.
- Require centrosome 1.3.4 or newer, which removes its undeclared `six` dependency;
  test and benchmark environments no longer install `six` as a workaround.

### Fixed

- Exclude generated Python/Numba cache files from built packages.
- Costes now separates acquisition scale from normalized float dtype. Both public
  APIs accept keyword-only `scale_max`, normalize integer pixels internally, and
  reject float inputs without an explicit scale instead of silently searching a
  one-step grid. Matching unsigned integer dtypes infer their storage maximum;
  lower-bit-depth data in larger containers need an explicit override.
- Undefined Costes regressions and zero signal denominators
  warn with `RuntimeWarning` and return NaN.
- Added integer/float, 2D/3D, bulk/featurizer and degenerate-input regressions,
  plus 18 fixtures from pinned CellProfiler threshold methods. This does not
  establish full CellProfiler pipeline equivalence.

### Migration

- For a formerly unbatched image/mask pair, use
  `featurize(image[None], masks[None], config)`. For volumes, also pass
  `is_3d=True`. Replace `image_id="sample"` with `image_ids=["sample"]`.
  Supply caller-unique IDs when combining results from separate calls.
- If intentionally applying a 2D mask throughout a volume, explicitly create
  `masks_3d = np.repeat(masks_2d[:, :, None], image.shape[2], axis=2)` before
  calling `featurize` with a 5D image. The featurizer does not add or repeat Z.
- **Breaking:** normalized float callers must supply `scale_max` to Costes, or set
  `correlation_costes_params={"scale_max": ...}` in the featurizer. Use the
  acquisition maximum (e.g. 65535 for 16-bit), not an observed image maximum.
  Missing scale raises ValueError; other correlation families are unchanged.

### Credits

- Tim Treis (@timtreis) authored the batched-featurizer and Numba Feret
  implementations (#106 and #65). Alán F. Muñoz (@afermg) authored the maintainer
  review follow-ups, compatibility tests/documentation, and v0.3.0 preparation.

## [0.2.0] - 2026-08-13

### Added

- Public bulk and featurizer entry points now accept arbitrary positive label IDs;
  labels are sanitized internally without mutating the input, while featurizer rows
  retain the original IDs.
- Added `legacy=True` support for the historical CellProfiler/cp_measure intensity
  percentile and MAD conventions.
- Added a dedicated 3D measurement registry so the featurizer skips unsupported 2D
  features correctly for volumetric input.
- Added initial experimental Numba/backend scaffolding. It is not yet a supported
  accelerator.
- Added a self-contained PR benchmark workflow.

### Changed

- Intensity quartiles now default to NumPy's `(n - 1) * q` linear percentile
  convention, and MAD defaults to the textbook median absolute deviation. Use
  `legacy=True` for the previous convention.
- Radial distribution now resolves tied center pixels deterministically using the
  first position in C order. This makes each object's result independent of other
  labels; symmetric objects may differ from historical unstable results.

### Fixed

- Fixed 3D feature dispatch in the featurizer.
- Fixed granularity behavior when subsampling collapses an image axis.
- Fixed radial-distribution measurements changing when unrelated labels were added
  or removed.

### Performance

- Reworked intensity, colocalization, Feret, size/shape, Zernike, radial Zernike,
  granularity, and mask-conversion paths to reduce per-object Python/SciPy work.
- In the synthetic release benchmark, median speedups across the image/object matrix
  ranged from **1.28x** for radial distribution to **28.07x** for intensity.
  Granularity improved **2.16x**, shape Zernikes **3.89x**, radial Zernikes **3.41x**,
  Pearson **3.26x**, and Feret **4.49x** at the median benchmark cell.
- Texture was broadly unchanged, with results ranging from 0.92x to 1.15x.
- See the full methodology, per-cell results, incremental CI measurements, and raw
  data in [`benchmarks/releases/v0.2.0.md`](benchmarks/releases/v0.2.0.md).
