# cp_measure

cp_measure computes CellProfiler's object measurements from NumPy arrays, so you can profile images from Python without building a CellProfiler pipeline. Read it top to bottom to go from install to a feature table in about 10 minutes.

## Install

Python 3.11 or newer.

```bash
pip install cp-measure            # NumPy/SciPy backend
pip install "cp-measure[numba]"   # optional, faster backend (see Backends)
```

## Inputs

| Input      | Rule                                                                                                                                                                                                                                                                                                                                                                                                                                                       |
| ---------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Images     | `uint8` or `uint16` as read from the files; the featurizer divides them by 255 or 65535, as CellProfiler does when the file doesn't declare a lower maximum, and maps other 8- to 32-bit integers to `[0, 1]` like CellProfiler 5. Or float, already scaled to `[0, 1]` (e.g. 12-bit data divided by 4095), with `correlation_costes_params={"scale_max": 4095}` set to what you divided by. Shape `(B, C, Y, X)`, or `(B, C, Z, Y, X)` with `is_3d=True`. |
| Masks      | Integer label images, `0` for background, one positive ID per object. Shape `(B, M, Y, X)` or `(B, M, Z, Y, X)`, where `M` is the number of mask types (e.g. nuclei and cells).                                                                                                                                                                                                                                                                            |
| Batch      | `B` images of the same shape. A single image still needs `B=1`.                                                                                                                                                                                                                                                                                                                                                                                            |
| Dimensions | Declared with `is_3d`, never guessed from the shape.                                                                                                                                                                                                                                                                                                                                                                                                       |

The featurizer relabels non-contiguous IDs internally, reports your original IDs, and never modifies your arrays. Labels in different mask types are not linked: nucleus 3 and cell 3 belong together only if your segmentation made them match.

The featurizer divides `uint8` and `uint16` images by 255 or 65535, as CellProfiler does when the file doesn't declare a lower maximum. cp_measure measures the arrays it gets, so do illumination correction and other preprocessing first.

## Measure one image

The demo file is a 512 x 512 crop of one Cell Painting field (DNA, ER and Mito) with nuclei and cell masks. The block downloads it once and keeps it in `~/.cache/cp_measure`.

```python
import hashlib
import urllib.request
from pathlib import Path

import numpy as np
from cp_measure.featurizer import featurize, make_featurizer_config

URL = "https://raw.githubusercontent.com/afermg/cp_measure/main/docs/_static/cpm_demo_v1.npz"
SHA256 = "1cf1f7c570b432bdc5a20a6aab2925ef4b4146e9950ddf22336178a65af94f5c"
path = Path.home() / ".cache" / "cp_measure" / "cpm_demo_v1.npz"
if not path.exists():
    path.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(URL, path)
digest = hashlib.sha256(path.read_bytes()).hexdigest()
if digest != SHA256:
    raise RuntimeError(f"demo file checksum mismatch: {path} has {digest}")

demo = np.load(path)
image = demo["pixels"]  # (1, 3, 512, 512), uint16
masks = np.stack([demo["nuclei"], demo["cells"]], axis=1)  # (1, 2, 512, 512)

config = make_featurizer_config(
    ["DNA", "ER", "Mito"],
    objects=["nuclei", "cells"],
)
data, columns, rows = featurize(image, masks, config)

print(data.shape)
print(columns[:3])
print(rows[:2])
```

The result is plain NumPy and lists:

- `data`: an array with one row per object and one column per feature.
- `columns`: feature names, e.g. `Intensity_MeanIntensity__DNA`.
- `rows`: `(image_id, object_name, label)` for each row, e.g. `(0, "nuclei", 1)`.

Column names follow `Feature[_settings]__Channel[__Channel2]`, e.g. `Contrast_3_00_256__DNA` (texture at scale 3, angle 0, 256 grey levels) or `Correlation_Pearson__DNA__ER`. Shape columns such as `Area` have no channel. The object type is in `rows`, not in the column name.

Some features are undefined for some objects, e.g. a correlation inside a constant region. They come back as NaN, usually with a `RuntimeWarning`; the demo prints a few.

To keep nuclei and cells apart in pandas, index by `rows`:

```python notest
import pandas as pd

df = pd.DataFrame(data, columns=columns, index=pd.MultiIndex.from_tuples(rows, names=["image", "object", "label"]))
nuclei = df.xs("nuclei", level="object")
```

## Your own images

Stack the channels of one field on a new first axis, add the batch axis, and do the same for each mask type. Overlay a mask on its image once to check the orientation, because a transposed square mask is not caught.

```python notest
image = np.stack([dna, er, mito])[None]  # (1, C, Y, X), as read from the files
masks = np.stack([nuclei_labels, cell_labels])[None]  # (1, M, Y, X)
```

## Next

- [The featurizer](featurizer.md): options, several masks, 3D and batches.
- [Measurement functions](functions.md): call one measurement family directly.
- [Backends](backends.md): use numba for speed.
- [Scaling](scaling.md): batch size, field size and threads for large datasets.
- [Differences from CellProfiler 4.2.8](cellprofiler.md): the options that restore CellProfiler's behavior.

## Citation

```bibtex
@article{munoz2025cpmeasure,
  title={cp\_measure: API-first feature extraction for image-based profiling workflows},
  author={Mu{\~n}oz, Al{\'a}n F and Treis, Tim and Kalinin, Alexandr A and Dasgupta, Shatavisha and Theis, Fabian and Carpenter, Anne E and Singh, Shantanu},
  journal={arXiv preprint arXiv:2507.01163},
  year={2025}
}
```

Demo data: Cell Painting Gallery `cpg0016-jump`, source_4, plate BR00117035, well r02c02, field 1 (CC0 1.0). Masks made with Otsu thresholding and watershed.

```{toctree}
:hidden:
:caption: Guides

featurizer
functions
backends
scaling
```

```{toctree}
:hidden:
:caption: Reference

cellprofiler
glossary
api
```
