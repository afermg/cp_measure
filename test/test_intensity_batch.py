"""Numba intensity batches: every item equals its own call, from any thread."""

import subprocess
import sys

import numpy as np
import pytest
from conftest import SIZE_2D, _stamp_objects_2d, get_rng

pytest.importorskip("numba")

from cp_measure.core.numba.measureobjectintensity import get_intensity  # noqa: E402


def _batch(counts):
    rng = get_rng()
    masks, pix = [], []
    for n in counts:
        m = np.zeros((SIZE_2D, SIZE_2D), np.int32)
        if n > 0:
            _stamp_objects_2d(m, n_objects=n)
        masks.append(m)
        pix.append(rng.random((SIZE_2D, SIZE_2D)))
    return masks, pix


@pytest.mark.parametrize("shape", [(5, 7, 9), (5, 1, 9), (5, 7, 1)])
def test_volume_edge_statistics_match_skimage(shape):
    from skimage.segmentation import find_boundaries

    from cp_measure.primitives._segment_numba import inner_boundary_3d

    labels = np.ones(shape, dtype=np.int32)
    labels[2:] = 2
    labels[-1, -1, -1] = 0
    labels = labels[:, :, ::-1]
    labels.flags.writeable = False
    edge = find_boundaries(labels, mode="inner")
    np.testing.assert_array_equal(inner_boundary_3d(labels), edge)
    pixels = np.arange(labels.size, dtype=np.float64).reshape(shape)
    pixels[1, 0, 0] = np.inf
    pixels.flags.writeable = False
    result = get_intensity(labels, pixels)
    for label in (1, 2):
        values = pixels[(labels == label) & edge & np.isfinite(pixels)]
        for name, reducer in [
            ("Integrated", np.sum),
            ("Mean", np.mean),
            ("Std", np.std),
            ("Min", np.min),
            ("Max", np.max),
        ]:
            np.testing.assert_allclose(
                result[f"Intensity_{name}IntensityEdge"][label - 1], reducer(values)
            )


@pytest.mark.parametrize("as_bool", [False, True], ids=["int", "bool"])
def test_batch_with_empty_and_all_nan_images_matches_single_calls(as_bool):
    masks, pix = _batch([3, 0, 1])
    pix[2] = np.full_like(pix[2], np.nan)
    if as_bool:
        masks = [m > 0 for m in masks]
    batch = get_intensity(masks, pix)
    assert isinstance(batch, list) and len(batch) == len(masks)
    for got, m, p in zip(batch, masks, pix):
        ref = get_intensity(m, p)
        assert got.keys() == ref.keys()
        for key in ref:
            np.testing.assert_array_equal(got[key], ref[key], err_msg=key)


def test_batches_from_python_threads_do_not_crash():
    """Callers (dask, napari, thread pools) may run batches concurrently. A crash
    aborts the interpreter, so this runs in a subprocess."""
    code = """
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from cp_measure.core.numba.measureobjectintensity import get_intensity
m = np.zeros((64, 64), np.int32); m[5:20, 5:20] = 1; m[30:50, 30:60] = 2
p = np.random.default_rng(0).random((64, 64))
with ThreadPoolExecutor(4) as pool:
    list(pool.map(lambda _: get_intensity([m] * 8, [p] * 8), range(16)))
"""
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr[-2000:]


@pytest.mark.parametrize("depth", [0, 3], ids=["2d", "3d"])
def test_non_finite_pixels_and_zero_mass_match_numpy(depth):
    """Non-finite pixels are skipped; finite intensities that cancel give NaN centroids."""
    from cp_measure.core.measureobjectintensity import get_intensity as reference

    masks, pix = _batch([4])
    mask, image = masks[0], pix[0].copy()
    if depth:
        mask = np.repeat(mask[None], depth, 0)
        # distinct planes: the backends break ties in the max location differently
        image = image[None] * np.arange(1, depth + 1)[:, None, None]
    labels = sorted(set(np.unique(mask)) - {0})
    image[mask == labels[0]] = np.nan  # an all-NaN object
    rows, cols = np.nonzero(mask[..., :, :].reshape(-1, mask.shape[-1]) == labels[1])
    flat = image.reshape(-1, image.shape[-1])
    flat[rows[0], cols[0]] = np.nan  # NaN on the boundary
    flat[rows[len(rows) // 2], cols[len(cols) // 2]] = np.inf  # +inf inside
    zero_mass = mask == labels[-1]
    image[zero_mass] = 0
    indices = np.flatnonzero(zero_mass)
    image.flat[indices[[0, -1]]] = [1, -1]
    expected = reference(mask, image)
    single = get_intensity(mask, image)
    batch = get_intensity([mask, mask], [image, image])
    for got in (single, *batch):
        for axis in "XYZ":
            assert np.isnan(got[f"Location_CenterMassIntensity_{axis}"][-1])
        assert np.isnan(got["Intensity_MassDisplacement"][-1])
        for key in expected:
            np.testing.assert_allclose(
                got[key], expected[key], rtol=1e-12, atol=1e-12, err_msg=key
            )


@pytest.mark.parametrize("depth", [0, 3], ids=["2d", "3d"])
@pytest.mark.parametrize("edge", [False, True], ids=["noedge", "edge"])
def test_float32_pixels_are_summed_in_float64(depth, edge):
    """Both backends sum float32 pixels in float64, as CellProfiler's ndimage sums do,
    so they agree to float64 rounding on every column."""
    from cp_measure.core.measureobjectintensity import get_intensity as reference

    masks, pix = _batch([6])
    mask, image = masks[0], pix[0].astype(np.float32)
    if depth:
        mask = np.repeat(mask[None], depth, 0)
        image = image[None] * np.arange(1, depth + 1, dtype=np.float32)[:, None, None]
    expected = reference(mask, image, edge_measurements=edge)
    actual = get_intensity(mask, image, edge_measurements=edge)
    for key in expected:
        np.testing.assert_allclose(
            actual[key], expected[key], rtol=1e-12, atol=0, err_msg=key
        )


def test_brightest_pixel_uses_the_original_dtype():
    """float64 rounds 2**53 + 1 to 2**53, so argmax runs on the original pixels."""
    from cp_measure.core.measureobjectintensity import get_intensity as reference

    image = np.array([[2**53 + 1, 2**53]], dtype=np.uint64)
    out = reference(np.ones((1, 2), dtype=np.int32), image)
    assert out["Location_MaxIntensity_X"][0] == 0


@pytest.mark.parametrize(
    "shape, dtype, residual",
    [
        ((2, 4), np.float64, 0),
        ((2, 4), np.float64, 1e-12),
        ((2, 2, 2), np.float64, 0),
        ((2, 2, 2), np.float64, 1e-12),
        ((2, 4), np.float32, 0),
        ((2, 4), np.float16, 0),
        ((2, 4), np.float16, 2**-24),
    ],
)
def test_decimal_cancellation_matches_numpy(shape, dtype, residual):
    from cp_measure.core.measureobjectintensity import get_intensity as reference

    pixels = np.array([0.1, 0.2, -0.1, -0.2, 0, 0, 0, residual], dtype=dtype).reshape(
        shape
    )
    masks = np.ones(shape, np.int32)
    expected = reference(masks, pixels)
    actual = get_intensity(masks, pixels)
    assert bool(expected["Intensity_IntegratedIntensity"][0]) == bool(residual)
    centroids = (
        "Intensity_MassDisplacement",
        *(f"Location_CenterMassIntensity_{axis}" for axis in "XYZ"),
    )
    mass = actual["Intensity_IntegratedIntensity"]
    mean = actual["Intensity_MeanIntensity"]
    if not residual:
        # Exact zero: no tolerance, NaN centroids as in NumPy.
        np.testing.assert_array_equal(mass, 0)
        np.testing.assert_array_equal(mean, 0)
        for key in centroids:
            assert np.isnan(actual[key]).all() and np.isnan(expected[key]).all()
        return
    assert (mass != 0).all()
    for key in centroids:
        assert np.isfinite(actual[key]).all() and np.isfinite(expected[key]).all()
    if dtype == np.float16:
        return  # float16 only has to agree on zero versus nonzero
    # A near-cancelling mass is only known to gamma_n * sum|v| / |sum v|, so both
    # backends are valid within that; the centroids only need to be finite.
    tol = _cancellation_tolerance(pixels)
    for key in ("Intensity_IntegratedIntensity", "Intensity_MeanIntensity"):
        np.testing.assert_allclose(actual[key], expected[key], rtol=tol)


def _cancellation_tolerance(pixels):
    """``2 gamma_n sum|v| / |sum v|`` of the finite pixels, with Higham's
    ``gamma_n = n u / (1 - n u)`` for their dtype, as the numba kernel bounds it."""
    values = pixels[np.isfinite(pixels)].astype(np.float64)
    nu = values.size * np.finfo(pixels.dtype).eps / 2
    gamma = nu / (1 - nu)
    return 2 * gamma * np.abs(values).sum() / abs(values.sum())


def test_negative_labels_in_a_volume_are_background():
    """A negative label is not an edge voxel of the object its index wraps onto."""
    masks, pix = _batch([3])
    mask, image = np.repeat(masks[0][None], 4, 0), np.repeat(pix[0][None], 4, 0)
    expected = get_intensity(mask, image)
    mask = mask.copy()
    mask[0, 0, :2] = -1
    assert not expected["Intensity_IntegratedIntensityEdge"].size == 0
    got = get_intensity(mask, image)
    for key in expected:
        np.testing.assert_array_equal(got[key], expected[key], err_msg=key)


@pytest.mark.parametrize("label_dtype", [np.int32, np.uint64])
@pytest.mark.parametrize("edge", [False, True], ids=["noedge", "edge"])
def test_2d_kernel_equals_serial_path(edge, label_dtype):
    """The 2D kernel (run layout, histogram selection of the quartiles and MAD) gives
    the serial path's values, sign bits included, on objects that stress it:
    non-finite pixels, ties, constant and single-pixel objects, negative values, a far
    outlier, spans that overflow or underflow the histogram scale, and signed zeros.
    One mask measured with several channels shares its layout."""
    from cp_measure.core.numba.measureobjectintensity import _intensity_volume

    rng = get_rng(7)
    mask = np.zeros((96, 96), label_dtype)
    mask[2:30, 3:40] = 1
    mask[35:60, 5:25] = 2
    mask[35:60, 25:50] = 3  # touches object 2
    mask[65:90, 10:70] = 4
    mask[5:25, 60:90] = 5
    mask[40, 80] = 6  # a single pixel
    mask[50:58, 75:90] = 7
    mask[0:3, 93:96] = 8  # at the image border
    mask[62:64, 75:95] = 9
    index = np.arange(96 * 96).reshape(96, 96)
    image = np.round(rng.random((3, 96, 96)), 3)  # many ties
    image[0][mask == 1] = np.nan  # no finite pixel
    image[0][(mask == 2) & (index % 3 == 0)] = np.nan
    image[0][(mask == 3) & (index % 7 == 0)] = np.inf
    image[0][(mask == 4) & (index % 97 == 0)] = 1e6  # far outliers
    image[1][mask == 4] = 0.25  # constant
    image[1][mask == 5] *= -1.0  # negative
    big = np.finfo(np.float64).max
    image[1][(mask == 9) & (index % 2 == 0)] = big  # the span overflows
    image[1][(mask == 9) & (index % 4 == 1)] = -big
    image[2][mask == 9] = 5e-324 * (index[mask == 9] % 3)  # subnormal span
    image[2][mask == 3] = 0.5  # ties everywhere, including the maximum
    image[2][mask == 7] = np.where(index[mask == 7] % 2 == 0, 0.0, -0.0)
    expected = [
        _intensity_volume(mask[None].astype(np.int32), p[None], edge) for p in image
    ]
    got = get_intensity([mask] * 3, list(image), edge_measurements=edge)
    mixed_zeros = np.arange(1, 10) == 7  # np.partition picks either zero there
    for g, e in zip(got, expected):
        assert g.keys() == e.keys()
        for key in e:
            np.testing.assert_array_equal(g[key], e[key], err_msg=key)
            np.testing.assert_array_equal(
                np.signbit(g[key])[~mixed_zeros],
                np.signbit(e[key])[~mixed_zeros],
                err_msg=key,
            )
