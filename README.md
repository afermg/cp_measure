<div align="center">
<img src="https://raw.githubusercontent.com/afermg/cp_measure/main/logos/cpm.svg" width="150px">
</div>

# cp_measure: Cell features from microscopy images

[![Tests](https://github.com/afermg/cp_measure/actions/workflows/tests.yml/badge.svg)](https://github.com/afermg/cp_measure/actions/workflows/tests.yml)
[![Code coverage on main](https://codecov.io/gh/afermg/cp_measure/branch/main/graph/badge.svg)](https://app.codecov.io/gh/afermg/cp_measure)
[![PyPI](https://img.shields.io/pypi/v/cp-measure.svg)](https://pypi.org/project/cp-measure/)
[![Docs](https://app.readthedocs.org/projects/cp-measure/badge/)](https://cp-measure.readthedocs.io)

cp_measure measures cells in microscopy images the way [CellProfiler](https://cellprofiler.org) does: size and shape, intensity, texture, granularity, radial distribution and colocalization, for every cell and every channel. You give it images and segmentation masks as arrays, and it returns a table with one row per cell, so you don't need to build a CellProfiler pipeline. It is described in our [paper](https://arxiv.org/abs/2507.01163) (ICML 2025 CODEML workshop).

[![cp_measure measures every object in every channel and channel pair, and returns one table for the whole experiment](docs/_static/paper/fig1_overview.png)](https://arxiv.org/abs/2507.01163)

## Install

```bash
pip install "cp-measure[numba]"
```

## Measure an image

<details>
<summary>Load the demo image: A subset of a cell painting image with DNA, ER and Mito channels and nucleus and cell masks</summary>

```python
import urllib.request
from pathlib import Path

import numpy as np

url = "https://raw.githubusercontent.com/afermg/cp_measure/main/docs/_static/cpm_demo_v1.npz"
path = Path.home() / ".cache" / "cp_measure" / "cpm_demo_v1.npz"
if not path.exists():
    path.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(url, path)

demo = np.load(path)
image = demo["pixels"]  # 1 image, 3 channels, 512 x 512 pixels
masks = np.stack([demo["nuclei"], demo["cells"]], axis=1)  # 1 image, 2 masks
```

</details>

```python continuation
from cp_measure.featurizer import featurize, make_featurizer_config

config = make_featurizer_config(
    ["DNA", "ER", "Mito"],
    objects=["nuclei", "cells"],
)

data, columns, rows = featurize(
    image,
    masks,
    config,
)
```

`data` has one row per cell or nucleus and one column per feature, and `columns` names the features, e.g. `Intensity_MeanIntensity__DNA`. `rows` says which image, mask and label each row belongs to. The [quickstart](https://cp-measure.readthedocs.io/en/latest/tutorials/quickstart.html) shows the output and turns it into a table.

## Documentation

The [documentation](https://cp-measure.readthedocs.io) has tutorials and a list of every known [difference from CellProfiler](https://cp-measure.readthedocs.io/en/latest/cellprofiler.html), both CellProfiler 5 and 4.2.8.

## Citation

```bibtex
@article{munoz2025cpmeasure,
  title={cp\_measure: API-first feature extraction for image-based profiling workflows},
  author={Mu{\~n}oz, Al{\'a}n F and Treis, Tim and Kalinin, Alexandr A and Dasgupta, Shatavisha and Theis, Fabian and Carpenter, Anne E and Singh, Shantanu},
  journal={arXiv preprint arXiv:2507.01163},
  year={2025}
}
```

## Similar projects

- [spacr](https://github.com/EinarOlafsson/spacr): Library to analyse screens, it provides measurements (independent implementation) and a GUI.
- [ScaleFEX](https://github.com/NYSCF/ScaleFEx): Python pipeline that includes measurements, designed for the cloud.
- [CharmFeatures](https://gitlab.com/iggman/charm-features): Library, Python module, and command-line utility for extracting Wnd-Charm image features from large TIFF collections.
- [thyme](https://github.com/tomouellette/thyme): Rust library to extract a subset of CellProfiler's features efficiently (independent implementation).
- [CellProfiler Library](https://github.com/CellProfiler/CellProfiler/tree/main/src/subpackages/library): WIP library that isolates CellProfiler image-processing functions from its frontend.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for details.
