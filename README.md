<div align="center">
<img src="https://raw.githubusercontent.com/afermg/cp_measure/main/logos/cpm.svg" width="150px">
</div>

# cp_measure: Morphological features for imaging data

[![Tests](https://github.com/afermg/cp_measure/actions/workflows/tests.yml/badge.svg)](https://github.com/afermg/cp_measure/actions/workflows/tests.yml)
[![Code coverage on main](https://codecov.io/gh/afermg/cp_measure/branch/main/graph/badge.svg)](https://app.codecov.io/gh/afermg/cp_measure)
[![PyPI](https://img.shields.io/pypi/v/cp-measure.svg)](https://pypi.org/project/cp-measure/)

Do you need to use [CellProfiler](https://github.com/CellProfiler) features, but you want to do it in a programmatic way? Look no more, this package was developed by and for the click-a-phobic scientists.

### Preprint

[Here](https://arxiv.org/abs/2507.01163) is the preprint. Published as a workshop paper for ICML 2025's CODEML.

<details>
<summary>Please cite using the following .bib entry</summary>

```
@article{munoz2025cpmeasure,
  title={cp\_measure: API-first feature extraction for image-based profiling workflows},
  author={Mu{\~n}oz, Al{\'a}n F and Treis, Tim and Kalinin, Alexandr A and Dasgupta, Shatavisha and Theis, Fabian and Carpenter, Anne E and Singh, Shantanu},
  journal={arXiv preprint arXiv:2507.01163},
  year={2025}
}
```

</details>

## Install

Python 3.11 or newer.

```bash
pip install cp-measure            # NumPy/SciPy backend
pip install "cp-measure[numba]"   # optional, faster backend
```

## Quick start

`featurize` measures CellProfiler's per-object features (all families except overlap and neighbors) for a batch of images and masks in one call. The example below runs on a 512 x 512 Cell Painting crop with nuclei and cell masks.

```python
import urllib.request
from pathlib import Path

import numpy as np
from cp_measure.featurizer import featurize, make_featurizer_config

url = "https://raw.githubusercontent.com/afermg/cp_measure/main/docs/_static/cpm_demo_v1.npz"
path = Path.home() / ".cache" / "cp_measure" / "cpm_demo_v1.npz"
if not path.exists():
    path.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(url, path)

demo = np.load(path)
image = demo["pixels"] / 65535  # (batch, channel, Y, X), scaled to [0, 1]
masks = np.stack([demo["nuclei"], demo["cells"]], axis=1)  # (batch, mask type, Y, X)

config = make_featurizer_config(
    ["DNA", "ER", "Mito"],
    objects=["nuclei", "cells"],
    correlation_costes_params={"scale_max": 65535},
)
data, columns, rows = featurize(image, masks, config)
# data: one row per object, one column per feature
# columns: feature names, e.g. "Intensity_MeanIntensity__DNA"
# rows: (image_id, object_name, label) per row
```

## Documentation

- [cp_measure in 10 minutes](https://cp-measure.readthedocs.io): inputs and a first feature table
- [The featurizer](https://cp-measure.readthedocs.io/en/latest/featurizer.html): options, several masks, batches and volumes
- [Measurement functions](https://cp-measure.readthedocs.io/en/latest/functions.html): call one family directly
- [Backends](https://cp-measure.readthedocs.io/en/latest/backends.html): numba and threads
- [Differences from CellProfiler 4.2.8](https://cp-measure.readthedocs.io/en/latest/cellprofiler.html): how to match CellProfiler

## Similar projects

- [spacr](https://github.com/EinarOlafsson/spacr): Library to analyse screens, it provides measurements (independent implementation) and a GUI.
- [ScaleFEX](https://github.com/NYSCF/ScaleFEx): Python pipeline that includes measurements, designed for the cloud.
- [CharmFeatures](https://gitlab.com/iggman/charm-features): Library, Python module, and command-line utility for extracting Wnd-Charm image features from large TIFF collections.
- [thyme](https://github.com/tomouellette/thyme): Rust library to extract a subset of CellProfiler's features efficiently (independent implementation).
- [CellProfiler Library](https://github.com/CellProfiler/CellProfiler/tree/main/src/subpackages/library): WIP library that isolates CellProfiler image-processing functions from its frontend.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for details.
