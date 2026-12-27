# The featurizer

`featurize` measures every enabled feature family for a batch of images and masks in one call, and returns one table. It's the recommended way to use cp_measure at any dataset size.

## Why use it instead of the single functions

- One call covers all single-mask families, all channels, all channel pairs and all mask types. `neighbors` compares two label images and is only in the [bulk getters](functions.md).
- The columns are the same for every image, backend and batch, including images where a mask type is empty.
- Labels are relabeled internally, empty masks give no rows instead of errors, and your arrays are never modified.
- Work shared between families is done once, and the results are identical to calling the families one by one.

## Inputs

| Input      | Rule                                                                                                                                                                                                                                                                                                                                                                                                                                                       |
| ---------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Images     | `uint8` or `uint16` as read from the files; the featurizer divides them by 255 or 65535, as CellProfiler does when the file doesn't declare a lower maximum, and maps other 8- to 32-bit integers to `[0, 1]` like CellProfiler 5. Or float, already scaled to `[0, 1]` (e.g. 12-bit data divided by 4095), with `correlation_costes_params={"scale_max": 4095}` set to what you divided by. Shape `(B, C, Y, X)`, or `(B, C, Z, Y, X)` with `is_3d=True`. |
| Masks      | Integer label images, `0` for background, one positive ID per object. Shape `(B, M, Y, X)` or `(B, M, Z, Y, X)`, where `M` is the number of mask types (e.g. nuclei and cells).                                                                                                                                                                                                                                                                            |
| Batch      | `B` images of the same shape. A single image still needs `B=1`.                                                                                                                                                                                                                                                                                                                                                                                            |
| Dimensions | Declared with `is_3d`, never guessed from the shape.                                                                                                                                                                                                                                                                                                                                                                                                       |

The featurizer relabels non-contiguous IDs internally, reports your original IDs, and never modifies your arrays. Labels in different mask types are not linked, so nucleus 3 and cell 3 belong together only if your segmentation made them match.

cp_measure measures the arrays it gets, so do illumination correction and other preprocessing first.

## Output

`featurize` returns plain NumPy and lists:

- `data`: an array with one row per object and one column per feature.
- `columns`: feature names, e.g. `Intensity_MeanIntensity__DNA`.
- `rows`: `(image_id, object_name, label)` for each row, e.g. `(0, "nuclei", 1)`.

Column names follow `Feature[_settings]__Channel[__Channel2]`, e.g. `Contrast_3_00_256__DNA` (texture at scale 3, angle 0, 256 grey levels) or `Correlation_Pearson__DNA__ER`. Shape columns such as `Area` have no channel. The object type is in `rows`, not in the column name.

Some features are undefined for some objects, e.g. a correlation inside a constant region. The result can be NaN without a `RuntimeWarning`; check the returned values rather than relying on a warning. A NaN or infinite pixel makes granularity NaN for every object of its image, because background removal spans the image. Manders and RWC are NaN for the object that holds the pixel.

The [quickstart](tutorials/quickstart.ipynb) shows how to turn the three outputs into one pandas table.

## Configure

`make_featurizer_config` returns a plain dict, so you can save it next to your results. Channel names apply to axis 1 of the image in order and appear in the column names, e.g. `Intensity_MeanIntensity__DNA`.

```python
import numpy as np
from cp_measure.featurizer import featurize, make_featurizer_config

image = np.random.default_rng(0).random((1, 2, 128, 128))  # B, C, Y, X in [0, 1]
masks = np.zeros((1, 1, 128, 128), dtype=np.int32)  # B, M, Y, X
masks[0, 0, 20:60, 20:60] = 1
masks[0, 0, 70:110, 70:110] = 2

config = make_featurizer_config(
    channels=["DNA", "ER"],
    texture=False,  # turn a family off
    granularity_params={"subsample_size": 0.5},  # pass options to a family
    correlation_costes_params={"scale_max": 255},
)
data, columns, rows = featurize(image=image, masks=masks, config=config)
assert rows == [(0, "object", 1), (0, "object", 2)]
```

Every family has an on/off switch, and most also take a `<family>_params` dict. See {func}`~cp_measure.featurizer.make_featurizer_config` for the full list.

## Several mask types

Stack the masks on axis 1 and name them with `objects`. Rows are ordered by image, then mask type, then label.

```python
import numpy as np
from cp_measure.featurizer import featurize, make_featurizer_config

image = np.random.default_rng(0).random((1, 2, 128, 128))
masks = np.zeros((1, 2, 128, 128), dtype=np.int32)
masks[0, 0, 30:50, 30:50] = 1  # nucleus 1
masks[0, 1, 20:60, 20:60] = 1  # cell 1
masks[0, 1, 70:110, 70:110] = 2  # cell 2, no nucleus

config = make_featurizer_config(
    channels=["DNA", "ER"], objects=["nuclei", "cells"], correlation_costes_params={"scale_max": 255}
)
data, columns, rows = featurize(image=image, masks=masks, config=config)
assert rows == [(0, "nuclei", 1), (0, "cells", 1), (0, "cells", 2)]
```

## Batches

Pass several images of the same shape at once. `image_ids` replaces the default batch index in `rows`. Larger batches give the numba backend more parallel work but hold more intermediate results, so split very large datasets into several calls.

```python
import numpy as np
from cp_measure.featurizer import featurize, make_featurizer_config

images = np.random.default_rng(0).random((3, 1, 64, 64))
masks = np.zeros((3, 1, 64, 64), dtype=np.int32)
masks[:, 0, 10:40, 10:40] = 1

config = make_featurizer_config(channels=["DNA"])
data, columns, rows = featurize(image=images, masks=masks, config=config, image_ids=["a", "b", "c"])
assert [r[0] for r in rows] == ["a", "b", "c"]
```

## Volumes

Pass `(B, C, Z, Y, X)` images and `(B, M, Z, Y, X)` masks with `is_3d=True`. The featurizer never stretches a 2D mask through a volume, so repeat it yourself. Each repeated label is then one 3D object. Families that only exist in 2D (`feret`, `zernike`, `radial_distribution`, `radial_zernikes`) are skipped with a warning when `Z > 1`. A volume with one Z slice is measured as the 2D image of that slice. Every family runs and returns its 2D columns.

```python
import numpy as np
from cp_measure.featurizer import featurize, make_featurizer_config

volume = np.random.default_rng(0).random((1, 1, 4, 32, 32))
masks_2d = np.zeros((1, 1, 32, 32), dtype=np.int32)
masks_2d[0, 0, 8:24, 12:20] = 42
masks_3d = np.repeat(masks_2d[:, :, None], volume.shape[2], axis=2)

data, columns, rows = featurize(image=volume, masks=masks_3d, config=make_featurizer_config(channels=["DNA"]), is_3d=True)
assert rows == [(0, "object", 42)]
```

## Empty images and missing channels

- A mask type with no labels gives no rows; the other mask types in that image still do. One warning lists the images with no labels at all. A batch with no labels anywhere gives no rows and the same columns as a batch with objects, so the tables of separate calls still stack.
- If a family can't run on the input (e.g. correlations with one channel), the others still run.

## Costes channel pairs

Costes is fitted once per channel pair, in the order of the channel axis, and keeps both coefficients. Swapping the channel order can change the fitted thresholds. `costes_pair_mode="ordered"` also fits the reverse order, as cp_measure 0.4.1 did.
