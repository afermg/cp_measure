# Measurement functions

Use these when you need one family, want to run your own loop, or need `neighbors`, which the [featurizer](featurizer.md) doesn't run.

## Bulk registries

Each getter returns a dict of name to function. The core and correlation functions take one image (2D, or 3D for `get_core_measurements_3d`) and return a dict of feature name to one value per object. `neighbors` takes two label images.

```python
import numpy as np
from cp_measure.bulk import get_core_measurements, get_correlation_measurements

rng = np.random.default_rng(0)
pixels = rng.random((128, 128))
pixels_2 = rng.random((128, 128))
masks = np.zeros((128, 128), dtype=np.int32)
masks[20:60, 20:60] = 1
masks[70:110, 70:110] = 2

features = {}
for name, func in get_core_measurements().items():
    features |= func(masks, pixels)  # core: (masks, pixels)
for name, func in get_correlation_measurements().items():
    if name == "costes":
        features |= func(pixels, pixels_2, masks, scale_max=255)
    else:
        features |= func(pixels, pixels_2, masks)  # correlation: (pixels_1, pixels_2, masks)

assert features["Area"].shape == (2,)
```

By default the registries relabel non-contiguous IDs for you. With `sanitize=False` they call the raw functions, which need contiguous labels `1..N`.

| Getter                           | Families                                                                                                         |
| -------------------------------- | ---------------------------------------------------------------------------------------------------------------- |
| `get_core_measurements()`        | `intensity`, `sizeshape`, `texture`, `granularity`, `radial_distribution`, `radial_zernikes`, `zernike`, `feret` |
| `get_core_measurements_3d()`     | `intensity`, `sizeshape`, `texture`, `granularity`                                                               |
| `get_correlation_measurements()` | `pearson`, `costes`, `manders_fold`, `rwc`, `overlap`                                                            |
| `get_multimask_measurements()`   | `neighbors` (two mask images, no pixels)                                                                         |

## Families

| Family                | CellProfiler module                | Measures                                                                      | Main options                                                    |
| --------------------- | ---------------------------------- | ----------------------------------------------------------------------------- | --------------------------------------------------------------- |
| `intensity`           | MeasureObjectIntensity             | Sum, mean, spread, quartiles and locations of pixel intensities               | `edge_measurements`, `ieee_zero_mass`, `indexed_maximum`        |
| `sizeshape`           | MeasureObjectSizeShape             | Area, perimeter, axes, eccentricity, solidity and other shape descriptors     | `calculate_advanced` (off), `new_features` (on), `spacing` (3D) |
| `texture`             | MeasureTexture                     | Haralick features of the grey-level co-occurrence matrix                      | `scale`, `gray_levels`                                          |
| `granularity`         | MeasureGranularity                 | Size spectrum from repeated morphological openings                            | `subsample_size`, `element_size`, `granular_spectrum_length`    |
| `radial_distribution` | MeasureObjectIntensityDistribution | Intensity in rings from the object centre to its edge                         | `bin_count`, `maximum_radius`                                   |
| `radial_zernikes`     | MeasureObjectIntensityDistribution | Zernike moments of the intensity                                              | `zernike_degree`                                                |
| `zernike`             | MeasureObjectSizeShape             | Zernike moments of the object shape                                           | `zernike_degree`                                                |
| `feret`               | MeasureObjectSizeShape             | Minimum and maximum Feret diameters                                           |                                                                 |
| `pearson`             | MeasureColocalization              | Pearson correlation and slope between two channels                            |                                                                 |
| `costes`              | MeasureColocalization              | Manders coefficients above automatically fitted Costes thresholds             | `scale_max` (needed for float images), `fast_costes`            |
| `overlap`             | MeasureColocalization              | Overlap coefficient and directional K1/K2 for two channels within each object | `thr`, `precision`                                              |
| `manders_fold`        | MeasureColocalization              | Manders coefficients at a fixed threshold                                     | `thr`                                                           |
| `rwc`                 | MeasureColocalization              | Rank-weighted colocalization                                                  | `thr`, `rank_scope`                                             |
| `neighbors`           | MeasureObjectNeighbors             | Neighbor counts and distances between objects                                 | `distance_method`, `distance`                                   |

`granularity` and every colocalization family except `pearson` also take `precision`. `"float64"` widens float16 and float32 pixels before the calculation. `"input"` uses the backend’s usual arithmetic and is the default except for `costes`. For the Numba float16 exception, see [Granularity intermediate precision](https://github.com/afermg/cp_measure/blob/main/docs/measurement-notes.md#granularity-intermediate-precision).

## 2D and 3D

| Family                                                       | 2D  | Volumes (`Z > 1`) |
| ------------------------------------------------------------ | --- | ----------------- |
| `intensity`, `sizeshape`, `texture`, `granularity`           | Yes | Yes               |
| `pearson`, `costes`, `manders_fold`, `rwc`, `overlap`        | Yes | Yes               |
| `radial_distribution`, `radial_zernikes`, `zernike`, `feret` | Yes | No, returns `{}`  |

For a volume with `Z = 1`, the 2D-only families and `sizeshape` measure the sole slice in 2D. The other families keep their 3D calculation. The 3D texture and granularity calculations return NaN for every object of such a volume, so pass these two functions the 2D slice. The featurizer does that for every family. "Yes" means the family runs, not that every feature is defined for every object. Constant intensities and tiny objects can give NaN. In 3D, `ConvexArea` and `Solidity` are NaN for a flat object, a line or a single voxel, which have no 3D convex hull. In 2D, `FormFactor` is `+inf` for objects of one or two pixels, because their perimeter is 0. Raw functions have no common rule for empty masks, e.g. raw Feret raises `ValueError` on an all-background mask.

## Single functions

Every family can also be imported directly: `cp_measure.core` for single-mask families, `cp_measure.multimask` for `neighbors`. The `cp_measure.core.measure*` and `cp_measure.multimask` modules always use the NumPy backend. The `cp_measure.core.measure*` functions need contiguous labels `1..N`, and `measureobjectneighbors` relabels internally. Use `correlation_overlap_params` in the featurizer to set the percentage threshold (`thr`, default 15) or `precision` for Overlap and K.

```python
import numpy as np
from cp_measure.core.measureobjectsizeshape import get_sizeshape

mask = np.zeros((50, 50), dtype=np.int32)
mask[5:-6, 5:-6] = 1
features = get_sizeshape(mask, None)
assert features["Area"][0] == 39 * 39
```

Full signatures are in the [API reference](api.md).
