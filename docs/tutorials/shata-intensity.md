---
orphan: true
---

# Replaying Shata intensity measurements

For the fixed-mask CellProfiler `f4f7a371` comparison, pass `intensity_params={"indexed_maximum": True, "ieee_zero_mass": True}` to `make_featurizer_config`. Both backends also accept these keywords directly on `get_intensity`. Each defaults to `False`.

- **MAD:** the default quartiles, median and MAD follow `f4f7a371`. For `[0,1,2,3,5]` the median/MAD is `2.5/1.5`, as in the pin; native 4.2.8 gives `2.5/2`.
- **Maximum location:** apply `scipy.ndimage.maximum_position` once to the original-dtype foreground vector, with all positive labels and their index vector together. Map the returned offsets back to field coordinates; do not crop each object or use `argmax`. In the two-label synthetic control the second object's maxima have flat offsets 1, 7 and 13: native 4.2.8 selected 1, the pin selected 7, and both CPM backends selected 13. This is a tie, not an axis swap. For exact replay, use the producer's NumPy/SciPy builds, not a universal first/last rule.
- **Mass displacement:** retain the existing widened sums (#256); there is no precision setting to add. Zero total intensity is a separate case: both native versions agree on the signed division described in the intensity notes. It is opt-in and not the explanation for the historical Shata residuals.

## Direct featurizer check

The [intensity-only check](../../benchmarks/shata_intensity_dispatch.py) measures both complete fields with the options above and edge features enabled. It compares every returned column by original object ID across Cells, Cytoplasm and Nuclei and all five channels. No profile values are replaced. These are supplied masks, not a segmentation or full-profile comparison.

| Field       | All intensity/location values | Outside `atol=1e-7, rtol=1e-5` |   Exact MAD/X/Y |
| ----------- | ----------------------------: | -----------------------------: | --------------: |
| AASDHPPT_02 |                         5,040 |                              0 |       720 / 720 |
| CES4A_02    |                       156,555 |                              0 | 22,365 / 22,365 |

Reproduce with `python benchmarks/shata_intensity_dispatch.py "$ROOT" numpy AASDHPPT_02 CES4A_02`, then repeat with `numba`. Both backends (compiled Numba 0.68.1) gave the counts above on the comparison host with NumPy 2.5.5/SciPy 1.18.1. NumPy dispatch also passed in the producer environment (NumPy 2.5.4/SciPy 1.18.1; Numba not installed). Indexed ties use the installed SciPy/NumPy sort, not an emulation of a particular release. Keep the full field, foreground order and float32 pixel dtype; do not assume the same choice on different builds or other fields.

## Earlier diagnostic check (options off)

This check predates the `f4f7a371` MAD default; its MAD row used the 4.2.8 convention. Compared `2191841` to `mask-main` (supplied masks, not published segmentation profiles) for `AASDHPPT_01`, `AASDHPPT_02`, `ACOT11_01`: all five channels, Cells/Cytoplasm/Nuclei, 5,400 object/channel rows per feature, matched by `ObjectNumber`. The pilot's raw and label gates verified the independent repack; use uint16 → float32 / 65535. Counts outside `atol=1e-8, rtol=1e-6`:

| Feature                | Recorded NumPy `88bf2f6` | Current NumPy | Current Numba |
| ---------------------- | -----------------------: | ------------: | ------------: |
| MassDisplacement       |                    4,383 |             0 |             0 |
| MADIntensity (legacy)  |                    2,137 |         2,137 |         2,137 |
| MaxIntensity X / Y / Z |              13 / 13 / 0 |   13 / 13 / 0 |   13 / 13 / 0 |

For `AASDHPPT_01`, Cells/AGP object 6: legacy MAD `0.0020675985142588615` vs native `0.002059970051050186`. Cells/DNA object 44: CPM max `(574,351)` vs native `(578,347)`; both are maxima of that object. The MAD recipe had zero failures on both backends. With NumPy 1.26.4/SciPy 1.14.1 the coordinate recipe still differed on 8 X and 6 Y values. With the pin's NumPy 2.5.4/SciPy 1.18.1 it reproduced every coordinate. These are three fields, not a full-dataset claim.

Run from the checkout with `ROOT` pointing to `shata-main-f4f7a371-20261216`. Use each version's own interpreter; confirm the CPM import points to the checkout. `native-median` uses the archived median as input in the pin's environment; the backend runs independently check their median against it exactly.

```sh
fields='AASDHPPT_01 AASDHPPT_02 ACOT11_01'
for backend in numpy numba; do
    python benchmarks/shata_intensity.py "$ROOT" "$backend" $fields
done
"$CP_MAIN_PY" benchmarks/shata_intensity.py "$ROOT" native-median $fields
PYTHONPATH="$CP_MAIN_SRC/src/frontend" "$CP_MAIN_PY" benchmarks/shata_intensity_native.py f4f7a371
"$CP428_PY" benchmarks/shata_intensity_native.py 4.2.8
```
