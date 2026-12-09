"""Unit tests for the radial_distribution numba kernels."""

import centrosome.cpmorphology
import centrosome.propagate
import numpy as np
import pytest
import scipy.ndimage

from cp_measure._detect import HAS_NUMBA

requires_numba = pytest.mark.skipif(not HAS_NUMBA, reason="numba not installed")


def _shapes():
    sq = np.zeros((60, 60), bool)
    sq[5:55, 5:55] = True
    L = np.zeros((60, 60), bool)
    L[5:55, 5:25] = True
    L[35:55, 5:55] = True
    U = np.zeros((60, 60), bool)
    U[5:55, 5:55] = True
    U[5:40, 20:40] = False
    yy, xx = np.mgrid[0:80, 0:80]
    r = np.sqrt((yy - 40) ** 2 + (xx - 40) ** 2)
    ring = (r > 20) & (r < 35)
    tiny = np.zeros((5, 5), bool)
    tiny[2, 2] = True
    return {"square": sq, "L": L, "U": U, "ring": ring, "tiny": tiny}


def _seed(m):
    d = scipy.ndimage.distance_transform_edt(m)
    i, j = centrosome.cpmorphology.maximum_position_of_labels(
        d, m.astype(np.int32), indices=np.array([1])
    )
    return int(i[0]), int(j[0])


@pytest.mark.parametrize("seed", range(3))
def test_numpy_center_distances_match_centrosome(seed):
    """Touching objects, a label split in two parts, a single pixel and objects on
    the image edge: the NumPy backend's distances equal centrosome's."""
    from skimage.measure import label
    from skimage.segmentation import expand_labels

    from cp_measure.core.measureobjectintensitydistribution import _center_distances

    rng = np.random.default_rng(seed)
    smooth = scipy.ndimage.gaussian_filter(rng.random((120, 120)), 4)
    labels = expand_labels(label(smooth > 0.5), 3)
    labels[labels == 1] = 0
    labels[0:5, 0:5] = 1
    labels[110:115, 110:115] = 1
    labels[60, 60] = labels.max() + 1
    n = int(labels.max())

    d_to_edge = centrosome.cpmorphology.distance_to_edge(labels)
    # First maximum in C order per object
    first = [np.argmax(np.where(labels == k, d_to_edge, -1)) for k in range(1, n + 1)]
    i, j = np.unravel_index(first, labels.shape)
    centers = np.zeros(labels.shape, int)
    centers[i, j] = labels[i, j]
    colors = centrosome.cpmorphology.color_labels(labels)
    d_from_center = np.zeros(labels.shape)
    cl = np.zeros(labels.shape, int)
    for color in range(1, colors.max() + 1):
        mask = colors == color
        l_, d = centrosome.propagate.propagate(np.zeros(labels.shape), centers, mask, 1)
        d_from_center[mask] = d[mask]
        cl[mask] = l_[mask]

    got_d_to_edge, got_centers, got_d_from_center, got_cl = _center_distances(labels, n)
    np.testing.assert_array_equal(got_d_to_edge, d_to_edge)
    np.testing.assert_array_equal(got_centers, (i, j))
    np.testing.assert_array_equal(got_cl, cl)
    np.testing.assert_array_equal(got_d_from_center[cl > 0], d_from_center[cl > 0])


@requires_numba
@pytest.mark.parametrize("name", ["square", "L", "U", "ring", "tiny"])
def test_geodesic_matches_centrosome_propagate(name):
    """The numba chamfer geodesic is bit-exact vs centrosome propagate."""
    from cp_measure.core.numba._radial import geodesic_chamfer_fifo

    m = _shapes()[name]
    si, sj = _seed(m)
    d_numba = geodesic_chamfer_fifo(np.ascontiguousarray(m), si, sj)
    center = np.zeros(m.shape, int)
    center[si, sj] = 1
    _, d_cent = centrosome.propagate.propagate(np.zeros(m.shape), center, m, 1)
    np.testing.assert_array_equal(d_numba[m], d_cent[m])


@requires_numba
def test_geodesic_leaves_disconnected_unreached():
    from cp_measure.core.numba._radial import UNREACHED, geodesic_chamfer_fifo

    m = np.zeros((20, 20), bool)
    m[2:8, 2:8] = True  # component A (holds the seed)
    m[12:18, 12:18] = True  # component B (disconnected)
    d = geodesic_chamfer_fifo(np.ascontiguousarray(m), 4, 4)
    assert d[4, 4] == 0.0
    assert np.all(d[12:18, 12:18] >= UNREACHED)  # never reached


@requires_numba
def test_radial_object_uses_first_c_order_center_on_plateau():
    """A subpixel first bin contains only the first of four tied EDT maxima."""
    from cp_measure.core.numba._radial import radial_object

    mask = np.zeros((8, 8), dtype=bool)
    mask[1:7, 1:7] = True
    distance = scipy.ndimage.distance_transform_edt(mask)
    np.testing.assert_array_equal(
        np.argwhere(distance == distance.max()), [[3, 3], [3, 4], [4, 3], [4, 4]]
    )
    pixels = np.arange(1, 65, dtype=np.float64).reshape(8, 8)
    frac, mean, sums, counts = radial_object(mask, pixels, distance, False, 1, 0.5)
    assert frac[0] == pixels[3, 3] / pixels[mask].sum()
    assert mean[0] > 0
    assert sums[0, 0] == pixels[3, 3]
    assert counts[0, 0] == counts[0].sum() == 1


@requires_numba
@pytest.mark.parametrize("maximum_radius", [0.0, np.nan])
def test_radial_object_rejects_nonfinite_bins_before_indexing(maximum_radius):
    """The host delegates these radii; direct unchecked-kernel calls remain safe."""
    from cp_measure.core.numba._radial import radial_object

    mask = np.ones((3, 3), dtype=bool)
    pixels = np.ones(mask.shape)
    distance = np.ones(mask.shape)
    with pytest.raises(ValueError, match="non-finite radial bin"):
        radial_object(mask, pixels, distance, False, 4, maximum_radius)


@requires_numba
@pytest.mark.parametrize("seed", range(4))
def test_distance_transform_edt_matches_scipy_exactly(seed):
    """Masks touching every edge (no implicit background outside the array), single
    background pixels, thin shapes, and the all-foreground scipy fallback."""
    from cp_measure.primitives._edt_numba import distance_transform_edt

    rng = np.random.default_rng(seed)
    for _ in range(200):
        h, w = rng.integers(1, 40, 2)
        mask = rng.random((h, w)) < rng.uniform(0.3, 0.995)
        if rng.random() < 0.2:
            mask[:] = True
            mask.flat[rng.integers(mask.size)] = False
        np.testing.assert_array_equal(
            distance_transform_edt(mask), scipy.ndimage.distance_transform_edt(mask)
        )
    full = np.ones((4, 5), bool)
    np.testing.assert_array_equal(
        distance_transform_edt(full), scipy.ndimage.distance_transform_edt(full)
    )


@requires_numba
def test_radial_cv_matches_numpy_ma_bitwise():
    """RadialCV against the reference's numpy.ma expression, bit for bit: a ring with
    no pixels, a single pixel (one wedge), a zero-mean ring, overflowing and
    non-finite sums, and random rows with empty wedges."""
    from cp_measure.core.numba._radial import radial_cv
    from cp_measure.primitives._segment_numba import numpy_sum_chunk

    rng = np.random.default_rng(0)
    counts = rng.integers(0, 3, (500, 2, 8)).astype(float)
    sums = rng.normal(size=counts.shape) * counts
    counts[0, 0] = 0  # no pixels in the ring
    counts[1, 0] = 0
    counts[1, 0, 3], sums[1, 0, 3] = 1, 2.5  # a single pixel
    counts[2, 0], sums[2, 0] = 2, np.arange(8.0) - 3.5  # zero mean
    counts[3, 0], sums[3, 0] = 1, [1e308] * 8  # the mean sum overflows
    sums[4, 0, 0], sums[5, 0, 0] = np.nan, np.inf

    expected = np.zeros(counts.shape[:2])
    with np.errstate(all="ignore"):
        for b in range(counts.shape[1]):
            mask = counts[:, b] == 0
            means = np.ma.MaskedArray(sums[:, b] / counts[:, b], mask)
            cv = np.std(means, 1) / np.mean(means, 1)
            cv[np.sum(~mask, 1) == 0] = 0
            expected[:, b] = np.array(cv)
    got = radial_cv(sums, counts, numpy_sum_chunk())
    np.testing.assert_array_equal(got.view(np.uint64), expected.view(np.uint64))
