"""The CellProfiler column-name table in docs/cellprofiler.md names real featurize columns."""

import re
from pathlib import Path

import numpy as np

from cp_measure.featurizer import featurize, make_featurizer_config

PAGE = Path(__file__).parents[1] / "docs" / "cellprofiler.md"


def _documented_names() -> set[str]:
    section = PAGE.read_text().split("## Feature names", 1)[1].split("\n## ", 1)[0]
    rows = [line for line in section.splitlines() if line.startswith("|")][2:]
    return {
        name for row in rows for name in re.findall(r"`([^`]+)`", row.split("|")[2])
    }


def test_documented_cp_measure_names_exist():
    rng = np.random.default_rng(0)
    image = rng.random((1, 2, 96, 96))
    masks = np.zeros((1, 1, 96, 96), dtype=np.int32)
    masks[0, 0, 10:40, 10:40] = 1
    masks[0, 0, 50:90, 45:85] = 2
    config = make_featurizer_config(
        ["DNA", "ER"],
        correlation_costes_params={"scale_max": 255},
        sizeshape_params={"calculate_advanced": True},
        radial_zernikes=True,
    )
    _, columns, _ = featurize(image, masks, config)

    documented = _documented_names()
    assert documented, "no cp_measure names found in the Feature names table"
    assert documented <= set(columns), sorted(documented - set(columns))
