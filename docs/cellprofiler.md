# Differences from CellProfiler 4.2.8

Some cp_measure defaults intentionally differ from CellProfiler 4.2.8. Each difference in the table below has an option that restores CellProfiler's behavior. The featurizer's top-level `legacy=True` covers **only** the intensity percentiles; set the others yourself.

One CellProfiler option is not available at all: `measureobjectoverlap` picks its Earth mover's distance points only by skeleton ("Skeleton" in CellProfiler). CellProfiler's default point selection, "K Means", is not implemented.

To match CellProfiler, pass float32 images scaled to `[0, 1]` by the bit depth, as CellProfiler loads them: `pixels.astype(np.float32) / np.float32(65535)` for 16-bit data, or 4095 if the file metadata declares 12 bits. Keeping the images in float64 gives slightly different Costes and radial values. Beyond that:

| Measurement                                                 | cp_measure default                                                                | To match CellProfiler                                                                                                                | Why the default differs                                                                                                                                               |
| ----------------------------------------------------------- | --------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Intensity percentiles      | `legacy=False`: standard linear quantiles, `(n - 1) * q`                          | `legacy=True`: CellProfiler's `n * q`                                                                                                | Standard quantiles match NumPy. CellProfiler's 3D MAD also has a bug: it uses the ⅓ quantile instead of the median. `legacy=True` reproduces that bug.                |
| Granularity       | `zero_signal_policy="nan"`: NaN for objects without signal                        | `zero_signal_policy="epsilon_floor"`                                                                                                 | CellProfiler floors the object's mean at machine epsilon, giving 0, or values around 1e15 when a bright neighbor's signal leaks in. NaN marks the value as undefined. |
| Costes       | `scope="object"`, `precision="float64"`: thresholds fitted per object, in float64 | `scope="image"`, `precision="input"`, `scale_max` matching the data                                                                  | With per-object thresholds, an object's values stay the same when other objects are added. float64 reduces rounding.                                                  |
| RWC                                   | `rank_scope="object"`: each object ranked on its own                              | `rank_scope="object_set"`: ranks shared across all objects                                                                           | An object's coefficient stays the same when other objects are added.                                                                                                  |
| Radial distribution         | `center_tie_break="first"`, `accumulation_dtype="float64"`                        | `center_tie_break="global_quicksort"`, `accumulation_dtype="input"` with the original full-field masks and normalized float32 images | The first tied pixel in row-major order doesn't depend on other objects. Float64 reduces rounding during accumulation.                                                |
| Zernike, radial Zernikes | `legacy_boundary=False`: includes pixels on the enclosing circle                  | `legacy_boundary=True`: strict `r² > 1` cutoff                                                                                       | The strict cutoff drops boundary pixels depending on float rounding, so values change when an unchanged object moves in the image.                                    |

Also use your pipeline's own module settings, e.g. texture `scale`. Through the featurizer:

```python
from cp_measure.featurizer import make_featurizer_config

channels = ["DNA", "ER"]  # your channel names
config = make_featurizer_config(
    channels,
    legacy=True,  # intensity percentiles only
    granularity_params={"zero_signal_policy": "epsilon_floor"},
    correlation_costes_params={"scope": "image", "precision": "input", "scale_max": 65535},
    correlation_rwc_params={"rank_scope": "object_set"},
    radial_distribution_params={
        "center_tie_break": "global_quicksort",
        "accumulation_dtype": "input",
    },
    zernike_params={"legacy_boundary": True},
    radial_zernikes_params={"legacy_boundary": True},
    texture_params={"scale": 15},  # your pipeline's setting
)
```

Granularity and Costes have been compared directly with CellProfiler 4.2.8 on real images (in [cpm_benchmark](https://github.com/afermg/cpm_benchmark)) and agree within numerical tolerance, not bit for bit.

The table above lists the options that restore CellProfiler's behavior. Other differences, e.g. NaN where CellProfiler returns ±inf, the per-object Pearson slope, and features CellProfiler doesn't have, are described in the [measurement notes](https://github.com/afermg/cp_measure/blob/main/docs/measurement-notes.md) until they move to this page.
