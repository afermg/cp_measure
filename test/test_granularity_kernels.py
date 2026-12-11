"""Numba granularity kernels bit for bit against scipy/skimage, at the inputs (ties,
hot borders, inf/NaN edge taps, long geodesics) the public 2D path reaches only
to rounding. NaN payloads and signs may differ."""

import math

import numpy
import pytest
import scipy.ndimage
import skimage.morphology as M

kernels = pytest.importorskip("cp_measure.core.numba._granularity")


def disk_reduce(image, radius, dilate):
    a = numpy.ascontiguousarray(image, dtype=numpy.float64)
    padded = kernels._pad_edge(a, radius)
    halfwidths = kernels._disk_halfwidths(radius)
    return kernels._disk_reduce(padded, radius, halfwidths, *a.shape, dilate)


def plus_reduce(image, dilate):
    a = numpy.ascontiguousarray(image, dtype=numpy.float64)
    return kernels._plus_reduce(kernels._pad_edge(a, 1), *a.shape, dilate)


def ball_reduce(volume, radius, dilate):
    a = numpy.ascontiguousarray(volume, dtype=numpy.float64)
    padded = kernels._pad_edge_3d(a, radius)
    return kernels._ball_reduce(
        padded, radius, kernels._ball_halfwidths(radius), dilate
    )


def cross_erosion_3d(volume):
    a = numpy.ascontiguousarray(volume, dtype=numpy.float64)
    return kernels._cross_min_3d(kernels._pad_edge_3d(a, 1))


def assert_same_bits(got, expected):
    """Same dtype, shape, NaN locations and all non-NaN bits, including signed zero."""
    assert got.dtype == expected.dtype
    assert got.shape == expected.shape
    is_nan = numpy.isnan(expected)
    numpy.testing.assert_array_equal(numpy.isnan(got), is_nan)
    width = numpy.uint32 if got.dtype == numpy.float32 else numpy.uint64
    numpy.testing.assert_array_equal(
        got.view(width)[~is_nan], expected.view(width)[~is_nan]
    )


def images(seed, shape):
    rng = numpy.random.default_rng(seed)
    hot = numpy.zeros(shape)
    for axis in range(len(shape)):
        numpy.moveaxis(hot, axis, 0)[[0, -1]] = 7.0
    spike = numpy.zeros(shape)
    spike[tuple(n // 2 for n in shape)] = 5.0
    return {
        "random": rng.random(shape),
        "int_ties": rng.integers(0, 5, size=shape).astype(numpy.float64),
        "gradient": numpy.indices(shape).sum(0).astype(float),
        "border_hot": hot,
        "single_spike": spike,
    }


NAMES = ["random", "int_ties", "gradient", "border_hot", "single_spike"]


@pytest.mark.parametrize("radius", [1, 3, 10])
@pytest.mark.parametrize("name", NAMES)
def test_disk_erosion_and_dilation(radius, name):
    image = images(radius, (23, 19))[name]
    footprint = M.disk(radius)
    numpy.testing.assert_array_equal(
        disk_reduce(image, radius, False), M.erosion(image, footprint)
    )
    numpy.testing.assert_array_equal(
        disk_reduce(image, radius, True), M.dilation(image, footprint)
    )


@pytest.mark.parametrize("name", NAMES)
def test_cross_erosion_and_dilation(name):
    image = images(0, (23, 19))[name]
    numpy.testing.assert_array_equal(
        plus_reduce(image, False), M.erosion(image, M.disk(1))
    )
    numpy.testing.assert_array_equal(
        plus_reduce(image, True), M.dilation(image, M.disk(1))
    )


@pytest.mark.parametrize("name", ["random", "int_ties", "gradient", "single_spike"])
def test_reconstruction_cascade(name):
    """Each spectrum step reconstructs under the previous step's result."""
    pixels = images(3, (25, 25))[name]
    eroded, mask = pixels, pixels
    for _ in range(5):
        eroded = plus_reduce(eroded, False)
        got = kernels.reconstruction_by_dilation_2d(eroded, mask)
        expected = M.reconstruction(eroded, mask, footprint=M.disk(1))
        numpy.testing.assert_array_equal(got, expected)
        mask = got


@pytest.mark.parametrize("offset", [(0, 0), (65536, 0), (0, 65536)])
def test_reconstruction_long_geodesic(offset):
    """A serpentine corridor forces FIFO propagation, also past 16-bit coordinates."""
    size = 41
    mask = numpy.zeros((size, size))
    mask[1:-1, 1:-1] = 9.0
    for i in range(2, size - 2, 2):  # walls from alternating sides
        if (i // 2) % 2 == 0:
            mask[i, 1:-2] = 0.0
        else:
            mask[i, 2:-1] = 0.0
    seed = numpy.zeros((size, size))
    seed[1, 1] = 9.0
    padding = ((offset[0], 0), (offset[1], 0))
    mask, seed = numpy.pad(mask, padding), numpy.pad(seed, padding)
    numpy.testing.assert_array_equal(
        kernels.reconstruction_by_dilation_2d(seed, mask),
        M.reconstruction(seed, mask, footprint=M.disk(1)),
    )


def grid_values(shape, dtype, seed, non_finite):
    values = numpy.random.default_rng(seed).normal(size=shape).astype(dtype)
    if non_finite:
        # The zero-weight tap past the last sample mirrors onto the second-to-last
        # one, so inf there turns edge samples into NaN.
        last = [n - 2 if n > 1 else 0 for n in shape]
        if len(shape) == 2:
            values[last[0], 0] = numpy.inf
            values[0, last[1]] = -numpy.inf
        else:
            values[last[0], 0, :] = numpy.inf
            values[:, last[1], 0] = -numpy.inf
            values[0, :, last[2]] = numpy.inf
        values[tuple(n // 2 for n in shape)] = numpy.nan
    return values


@pytest.mark.parametrize("non_finite", [False, True])
@pytest.mark.parametrize("dtype", [numpy.float32, numpy.float64])
@pytest.mark.parametrize(
    "shape,factor",
    [
        ((64, 80), 0.25),
        ((160, 161), 0.4),
        ((9, 31), 0.7),
        ((8, 8), 0.25),
        ((3, 17), 0.1),
    ],
)
def test_bilinear_resample_2d(shape, factor, dtype, non_finite):
    """Order-1 ``map_coordinates`` on the subsample grid (``int(n * f)`` samples),
    the background grid (``ceil(n * f)``, from ``mgrid``'s float bounds) and the
    upsample back; the last two may collapse to 1 or 2 samples."""
    image = grid_values(shape, dtype, 0, non_finite)

    rows, cols = (int(n * factor) for n in shape)
    if min(rows, cols) >= 1:
        i, j = numpy.mgrid[0:rows, 0:cols].astype(float) / factor
        expected = scipy.ndimage.map_coordinates(image, (i, j), order=1)
        got = kernels.bilinear_resample_2d(image, rows, cols, factor, factor, True)
        assert_same_bits(got, expected)

    back = numpy.array(shape) * factor
    i, j = numpy.mgrid[0 : back[0], 0 : back[1]].astype(float) / factor
    expected = scipy.ndimage.map_coordinates(image, (i, j), order=1)
    got = kernels.bilinear_resample_2d(
        image, math.ceil(back[0]), math.ceil(back[1]), factor, factor, True
    )
    assert_same_bits(got, expected)

    grid = grid_values(expected.shape, dtype, 1, non_finite)
    scale_y = float(back[0] - 1) / float(shape[0] - 1)
    scale_x = float(back[1] - 1) / float(shape[1] - 1)
    i, j = numpy.mgrid[0 : shape[0], 0 : shape[1]].astype(float)
    expected = scipy.ndimage.map_coordinates(grid, (i * scale_y, j * scale_x), order=1)
    got = kernels.bilinear_resample_2d(grid, *shape, scale_y, scale_x, False)
    assert_same_bits(got, expected)


@pytest.mark.parametrize("dtype", [numpy.float32, numpy.float64])
@pytest.mark.parametrize(
    "shape,radius,sample_size",
    [((64, 80), 10, 0.25), ((41, 37), 3, 0.3), ((40, 40), 2, 1.0), ((9, 31), 4, 0.1)],
)
def test_subtract_background_2d(shape, radius, sample_size, dtype):
    """Resample, disk opening, resample back and clamped subtraction, in the input
    dtype, as the NumPy backend does them."""
    rng = numpy.random.default_rng(2)
    pixels = (rng.random(shape) + 2 * rng.random(shape) ** 8).astype(dtype)
    back_shape = numpy.array(shape) * sample_size
    scales = [float(b - 1) / float(n - 1) for b, n in zip(back_shape, shape)]
    got = kernels.subtract_background_2d(
        pixels, radius, sample_size, *(math.ceil(b) for b in back_shape), *scales
    )

    back = pixels
    if sample_size < 1:
        i, j = numpy.mgrid[0 : back_shape[0], 0 : back_shape[1]].astype(float)
        back = scipy.ndimage.map_coordinates(
            pixels, (i / sample_size, j / sample_size), order=1
        )
    opened = disk_reduce(disk_reduce(back, radius, False), radius, True)
    back = opened.astype(dtype)
    if sample_size < 1:
        i, j = numpy.mgrid[0 : shape[0], 0 : shape[1]].astype(float)
        back = scipy.ndimage.map_coordinates(
            back, (i * scales[0], j * scales[1]), order=1
        )
    expected = pixels - back
    expected[expected < 0] = 0
    assert_same_bits(got, expected)


@pytest.mark.parametrize("radius", [1, 3])
@pytest.mark.parametrize("shape", [(5, 17, 15), (1, 12, 13)])
@pytest.mark.parametrize("name", NAMES)
def test_ball_erosion_and_dilation(radius, shape, name):
    volume = images(radius, shape)[name]
    footprint = M.ball(radius)
    numpy.testing.assert_array_equal(
        ball_reduce(volume, radius, False), M.erosion(volume, footprint)
    )
    numpy.testing.assert_array_equal(
        ball_reduce(volume, radius, True), M.dilation(volume, footprint)
    )


@pytest.mark.parametrize("name", NAMES)
def test_cross_erosion_3d(name):
    volume = images(0, (5, 17, 15))[name]
    numpy.testing.assert_array_equal(
        cross_erosion_3d(volume), M.erosion(volume, M.ball(1))
    )


def volume_grids():
    """(input shape, output shape, factors, divide) for the 3D path's subsample, its
    background downsample (which reuses the subsample grid, as CellProfiler does)
    and the upsample back; plus 1- and 2-sample grids."""
    cases = []
    for shape, sub, sample in [((9, 48, 40), 0.5, 0.25), ((5, 23, 41), 0.4, 0.3)]:
        new = tuple(int(n * sub) for n in shape)
        up = tuple((n * sample - 1) / (n - 1) for n in new)
        cases += [(shape, new, (sub,) * 3, True), (new, new, (sub,) * 3, True)]
        cases.append((new, new, up, False))
    cases.append(((1, 2, 5), (3, 4, 9), (0.0, 1 / 3, 0.5), False))
    cases.append(((2, 1, 3), (2, 1, 3), (1.0, 1.0, 1.0), True))
    cases.append(((2, 2, 2), (5, 5, 5), (0.25, 0.25, 0.25), False))
    return cases


@pytest.mark.parametrize("non_finite", [False, True])
@pytest.mark.parametrize("dtype", [numpy.float32, numpy.float64])
@pytest.mark.parametrize("case", volume_grids())
def test_trilinear_resample_3d(case, dtype, non_finite):
    """Order-1 ``map_coordinates`` on ``mgrid`` coordinates divided (subsample) or
    multiplied (upsample) by the factors, including 1- and 2-sample axes."""
    in_shape, out_shape, factors, divide = case
    volume = grid_values(in_shape, dtype, 3, non_finite)
    coords = list(numpy.mgrid[tuple(slice(0, n) for n in out_shape)].astype(float))
    for axis, factor in enumerate(factors):
        coords[axis] = coords[axis] / factor if divide else coords[axis] * factor
    expected = scipy.ndimage.map_coordinates(volume, coords, order=1)
    got = kernels.trilinear_resample_3d(volume, *out_shape, *factors, divide)
    assert_same_bits(got, expected)
