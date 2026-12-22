"""Feret diameters on both backends equal centrosome's, which CellProfiler uses."""

import centrosome.cpmorphology
import numpy as np
import pytest
from conftest import get_rng

from cp_measure.bulk import get_core_measurements
from cp_measure.utils import masks_to_ijv


@pytest.fixture
def feret(accelerator):
    # Unsanitized, so absent labels keep their (zero) rows.
    return get_core_measurements(sanitize=False)["feret"]


def _centrosome_feret(masks):
    """Centrosome's hull and Feret diameters on every labelled pixel."""
    masks = masks.astype(np.int32)
    index = np.arange(1, int(masks.max()) + 1)
    hulls, counts = centrosome.cpmorphology.convex_hull_ijv(masks_to_ijv(masks), index)
    return centrosome.cpmorphology.feret_diameter(hulls, counts, index)


def _assert_matches_centrosome(got, masks):
    expected_min, expected_max = _centrosome_feret(masks)
    np.testing.assert_array_equal(got["MinFeretDiameter"], expected_min)
    np.testing.assert_array_equal(got["MaxFeretDiameter"], expected_max)


def _stamp(*objects):
    """A 12x12 mask with one label per ``(rows, cols)`` index (None = absent)."""
    m = np.zeros((12, 12), np.int32)
    for label, region in enumerate(objects, start=1):
        if region is not None:
            m[region] = label
    return m


def _rich_mask():
    m = np.zeros((80, 80), np.int32)
    m[2:20, 2:20] = 1  # touches the top-left edge
    yy, xx = np.mgrid[0:80, 0:80]
    m[(yy - 40) ** 2 + (xx - 25) ** 2 <= 100] = 2
    m[10:40, 50:55] = 3
    m[50:70, 30:60] = 4
    m[55:65, 40:50] = 0  # concave
    m[70:75, 70:75] = 5  # touches the bottom-right edge
    m[60, 70] = 6
    return m


_DIAG = (np.arange(2, 7), np.arange(3, 8))
_SHAPES = {
    "rich": _rich_mask(),
    "bool": _rich_mask() == 4,
    "single_pixel": _stamp((5, 5)),
    "two_pixels": _stamp((1, slice(1, 3)), (slice(4, 6), 1), ([8, 9], [8, 9])),
    "collinear": _stamp(
        (1, slice(0, 9)), (slice(3, 11), 2), _DIAG, (_DIAG[0], _DIAG[1][::-1] + 2)
    ),
    # Centrosome's antipodal walk skips a pair on squares; the port must too.
    "squares": _stamp(
        (slice(0, 2), slice(0, 2)),
        (slice(3, 6), slice(0, 3)),
        (slice(7, 11), slice(4, 12)),
    ),
    "absent_labels": _stamp(None, (slice(2, 5), slice(2, 9)), None, (8, 8), None),
}


@pytest.mark.parametrize("name", list(_SHAPES))
def test_matches_centrosome(feret, name):
    masks = _SHAPES[name]
    _assert_matches_centrosome(feret(masks, None), masks)


def test_matches_centrosome_on_random_labels(feret):
    """Scattered (disconnected) and blobby labels, many small hulls."""
    rng = get_rng(11)
    for trial in range(300):
        side = int(rng.integers(3, 32))
        n = int(rng.integers(1, 8))
        masks = rng.integers(0, n + 1, size=(side, side)).astype(np.int32)
        if trial % 2:  # blobs: each pixel takes its nearest centre's label
            yy, xx = np.mgrid[0:side, 0:side]
            c = rng.integers(0, side, size=(n, 2))
            d = (yy[..., None] - c[:, 0]) ** 2 + (xx[..., None] - c[:, 1]) ** 2
            masks = (d.argmin(-1) + 1).astype(np.int32)
        masks[rng.random((side, side)) < rng.random()] = 0
        if masks.max() == 0:
            continue
        _assert_matches_centrosome(feret(masks, None), masks)


def test_empty_mask_raises(feret):
    with pytest.raises(ValueError):
        feret(np.zeros((16, 16), np.int32), None)


def test_numpy_memory_is_bounded_within_one_hull():
    """One 1,600-vertex hull used to hold all 2.6M vertex pairs (about 195 MiB);
    edges are now measured in blocks. Values equal the all-pairs computation."""
    import tracemalloc

    from cp_measure.core.measureobjectsizeshape import _feret_diameters

    angle = np.sort(np.random.default_rng(0).uniform(0, 2 * np.pi, 1600))
    hull = np.round(1e5 * np.c_[np.sin(angle), np.cos(angle)])
    # A repeated vertex is a zero-length edge: its width is 0 / 0 and the minimum NaN.
    hull = hull[np.r_[True, (np.diff(hull, axis=0) != 0).any(1)]]
    delta = hull[np.newaxis] - hull[:, np.newaxis]
    edge = np.roll(hull, -1, axis=0) - hull
    cross = edge[:, 0, None] * delta[..., 1] - edge[:, 1, None] * delta[..., 0]
    width2 = (cross**2 / (edge**2).sum(1)[:, None]).max(1)
    expected = np.sqrt(width2.min()), np.sqrt((delta**2).sum(2).max())

    tracemalloc.start()
    got = _feret_diameters(hull, np.array([len(hull)]))
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert peak < 20 * 2**20
    assert np.isfinite(expected).all()
    np.testing.assert_array_equal(np.concatenate(got), expected)
