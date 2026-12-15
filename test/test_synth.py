"""The private synthetic image generator is deterministic and its labels are consistent."""

import numpy as np
import pytest

from cp_measure._synth import generate


def test_generate():
    image, labels, _ = generate(256, 12, seed=3)
    image_again, labels_again, _ = generate(256, 12, seed=3)

    np.testing.assert_array_equal(image, image_again)
    np.testing.assert_array_equal(labels, labels_again)
    assert image.dtype == np.uint16
    assert image.shape == (5, 256, 256)
    cells, nuclei = labels
    assert ((nuclei == 0) | (nuclei == cells)).all(), "every nucleus inside its cell"
    assert cells.max() <= 12


def test_needs_two_cells():
    with pytest.raises(ValueError, match="n_cells must be >= 2"):
        generate(64, 1)
