---
orphan: true
---

# Replaying Shata intensity measurements

Use `intensity_params={"legacy": True}` for CellProfiler's `n*q` quartiles. It does **not** reproduce every intensity feature of CellProfiler `f4f7a371`. For a finite, unmasked 2D plane, the [read-only recipe](../../benchmarks/shata_intensity.py) takes its mask, normalized pixels and the legacy median vector (sorted present IDs) and returns **MAD, max X, max Y**. Max Z is already zero. Nothing is changed in the original profile.

- **MAD:** the pin takes the ordinary median of deviations about its `n*q` median. For `[0,1,2,3,5]` the default CPM median/MAD is `2/1`, historical CPM and native 4.2.8 give `2.5/2`, and the pin gives `2.5/1.5`. Neither CPM switch alone selects the last pair.
- **Maximum location:** apply `scipy.ndimage.maximum_position` once to the original-dtype foreground vector, with all positive labels and their index vector together. Map the returned offsets back to field coordinates; do not crop each object or use `argmax`. In the two-label synthetic control the second object's maxima have flat offsets 1, 7 and 13: native 4.2.8 selected 1, the pin selected 7, and both CPM backends selected 13. This is a tie, not an axis swap. For exact replay, use the producer's NumPy/SciPy builds, not a universal first/last rule.
- **Mass displacement:** retain the existing widened sums (#256); there is no precision setting to add. Zero total intensity is a separate case: both native versions agree on the signed division described in the intensity notes. It is opt-in and not the explanation for the historical Shata residuals.

## Fixed-input check

Compared `2191841` to `mask-main` (supplied masks, not published segmentation profiles) for `AASDHPPT_01`, `AASDHPPT_02`, `ACOT11_01`: all five channels, Cells/Cytoplasm/Nuclei, 5,400 object/channel rows per feature, matched by `ObjectNumber`. The pilot's raw and label gates verified the independent repack; use uint16 → float32 / 65535. Counts outside `atol=1e-8, rtol=1e-6`:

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
