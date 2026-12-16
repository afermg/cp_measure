"""The private synthetic image generator is deterministic and its labels are consistent."""

import numpy as np
import pytest

from cp_measure._synth import _generate


def test_generate():
    image, labels, _ = _generate(256, 12, seed=3)
    image_again, labels_again, _ = _generate(256, 12, seed=3)

    np.testing.assert_array_equal(image, image_again)
    np.testing.assert_array_equal(labels, labels_again)
    assert image.dtype == np.uint16
    assert image.shape == (5, 256, 256)
    cells, nuclei = labels
    assert ((nuclei == 0) | (nuclei == cells)).all(), "every nucleus inside its cell"
    assert np.array_equal(np.unique(nuclei), np.unique(cells)), (
        "every cell has a nucleus"
    )
    assert cells.max() <= 12


def test_needs_two_cells():
    with pytest.raises(ValueError, match="n_cells must be >= 2"):
        _generate(64, 1)


@pytest.mark.parametrize("seed", range(3))
def test_every_cell_has_a_nucleus(seed):
    (cells, nuclei), meta = _generate(512, 28, seed=seed)[1:]

    assert np.array_equal(np.unique(nuclei), np.unique(cells))
    n = meta["cells_made"]
    assert np.array_equal(np.unique(cells[cells > 0]), np.arange(1, n + 1))
    assert meta["cells_made"] == len(np.unique(cells)) - 1
