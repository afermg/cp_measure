"""Numba granularity kernels bit for bit against scipy/skimage, at the inputs (ties,
hot borders, inf/NaN edge taps, plateaus) the public 2D path reaches only to
rounding. NaN payloads and signs may differ."""

import math

import numpy
import pytest
import scipy.ndimage
import skimage.morphology as M
from conftest import requires_jit

numba = pytest.importorskip("numba")
kernels = pytest.importorskip("cp_measure.core.numba._granularity")


def disk_reduce(image, radius, dilate):
    a = numpy.ascontiguousarray(image, dtype=numpy.float64)
    padded = kernels._pad_edge(a, radius)
    halfwidths = kernels._disk_halfwidths(radius)
    return kernels._disk_reduce(padded, radius, halfwidths, *a.shape, dilate)


def cross_erode(image):
    out = numpy.empty_like(image)
    kernels._cross_erode(image, out)
    return out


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


@pytest.mark.parametrize("shape", [(23, 19), (1, 19), (23, 1), (1, 1)])
@pytest.mark.parametrize("name", NAMES)
def test_cross_erosion(shape, name):
    image = images(0, shape)[name]
    numpy.testing.assert_array_equal(cross_erode(image), M.erosion(image, M.disk(1)))


def neighbours(image, fill):
    """The images of the four neighbours of each pixel, ``fill`` past the border."""
    padded = numpy.pad(image, 1, constant_values=fill)
    return padded[:-2, 1:-1], padded[2:, 1:-1], padded[1:-1, :-2], padded[1:-1, 2:]


def geodesic_reconstruction(seed, mask):
    """Reconstruction by dilation (4-connectivity) in plain NumPy: geodesic dilations
    of ``min(seed, mask)`` under ``mask`` until nothing changes. Comparisons with NaN
    are false, so a NaN pixel of ``mask`` stays NaN and passes nothing on."""
    out = numpy.where(seed < mask, seed, mask)
    while True:
        grown = out
        for neighbour in neighbours(out, -numpy.inf):
            grown = numpy.where(neighbour > grown, neighbour, grown)
        grown = numpy.where(grown > mask, mask, grown)
        if numpy.array_equal(grown, out, equal_nan=True):
            return out
        out = grown


def skimage_reconstruction(seed, mask):
    return M.reconstruction(seed, mask, footprint=M.disk(1))


def cascade_sums(pixels, ng, starts, cells, values, reconstruct):
    """The spectrum sums step by step: a cross erosion (a NaN pixel stays NaN and is
    never a neighbour's minimum), ``reconstruct(erosion, previous reconstruction)``
    and the per-label sums of the readback tables, added in table order."""
    labels = numpy.repeat(numpy.arange(starts.size - 1), numpy.diff(starts))
    out = numpy.zeros((ng, starts.size - 1))
    eroded = reconstructed = pixels
    for step in range(ng):
        for neighbour in neighbours(eroded, numpy.inf):
            eroded = numpy.where(neighbour < eroded, neighbour, eroded)
        reconstructed = reconstruct(eroded, reconstructed)
        weighted = values * reconstructed.ravel()[cells]
        out[step] = numpy.bincount(labels, weighted, minlength=starts.size - 1)
    return out


def every_pixel_tables(size, rng):
    """Readback tables of one label per pixel (weight 1), whose sums are the
    reconstructions themselves, and one label over all pixels with random weights."""
    starts = numpy.concatenate([[0], numpy.arange(size + 1), [2 * size]])
    cells = numpy.tile(numpy.arange(size), 2)
    values = numpy.concatenate([numpy.ones(size), rng.random(size) + 0.5])
    return starts, cells, values


SHAPE = (17, 23)
SPECTRUM_IMAGES = {
    "few_levels": lambda rng: [rng.integers(0, 3, SHAPE)],
    "plateaus": lambda rng: [
        numpy.kron(rng.integers(0, 4, (4, 5)), numpy.ones((5, 4)))
        + numpy.indices((20, 20)).sum(0) / 100
    ],
    "constant": lambda rng: [numpy.full(SHAPE, 3.5)],
    "equal_neighbours": lambda rng: [
        numpy.repeat(rng.integers(0, 3, (17, 12)), 2, axis=1),  # equal pairs
        numpy.indices(SHAPE).sum(0) % 2,  # two levels, no equal neighbours
        numpy.abs(numpy.indices(SHAPE) - 8).max(0) // 2,  # nested square rings
        numpy.pad(numpy.kron([[5, 3, 5], [1, 1, 1], [5, 3, 5]], numpy.ones((3, 4))), 2),
    ],
    "bright_pixel": lambda rng: [images(0, SHAPE)["single_spike"]],
    "negative_noise": lambda rng: [rng.normal(size=SHAPE)],
    "signed_zeros": lambda rng: [
        numpy.where(rng.random(SHAPE) < 0.5, -0.0, rng.integers(0, 2, SHAPE))
    ],
    "nan": lambda rng: [
        numpy.where(rng.random(SHAPE) < 0.15, numpy.nan, rng.integers(0, 4, SHAPE))
    ],
    "all_nan": lambda rng: [
        numpy.full(SHAPE, numpy.nan),
        numpy.full((1, 1), numpy.nan),
    ],
    "nan_beside_negative_zero": lambda rng: [
        numpy.array([[numpy.nan, -0.0], [-0.0, numpy.nan]]),
        numpy.array([[-0.0, numpy.nan, 0.0, numpy.nan, -0.0, 1.0]]),
        numpy.where(numpy.indices(SHAPE).sum(0) % 2, numpy.nan, -0.0),
        numpy.where(
            rng.random(SHAPE) < 0.3, numpy.nan, rng.choice([-0.0, 0.0, 1.0], SHAPE)
        ),
    ],
    "inf": lambda rng: [rng.choice([-numpy.inf, -1.0, 0.0, 2.0, numpy.inf], SHAPE)],
    "thin": lambda rng: [rng.integers(0, 3, s) for s in [(1, 1), (1, 19), (19, 1)]],
    "random": lambda rng: [
        rng.integers(0, rng.integers(2, 9), rng.integers(1, 12, 2)) for _ in range(100)
    ],
}


@pytest.mark.parametrize("dtype", [numpy.float32, numpy.float64])
@pytest.mark.parametrize("name", SPECTRUM_IMAGES)
def test_spectrum_sums_match_reconstruction_cascade(name, dtype):
    """The max-tree spectrum against the step-by-step cascade, bit for bit, where
    ties, plateaus, borders or non-finite pixels decide the reconstruction. A zero's
    sign may differ between the two reconstructions (``signed_zeros``), never a sum."""
    rng = numpy.random.default_rng(5)
    for image in SPECTRUM_IMAGES[name](rng):
        pixels = image.astype(dtype)
        tables = every_pixel_tables(pixels.size, rng)
        with numpy.errstate(invalid="ignore"):  # inf - inf in the all-pixel sum
            expected = cascade_sums(pixels, 5, *tables, geodesic_reconstruction)
        assert_same_bits(kernels.spectrum_sums_2d(pixels, 5, *tables), expected)


@pytest.mark.parametrize("resampling", ["exact", "cellprofiler"])
def test_granularity_matches_reconstruction_cascade(monkeypatch, resampling):
    """``get_granularity`` of a non-square image with the default sizes, against the
    same call with skimage's reconstruction, step by step, in place of the max-tree
    spectrum."""
    from cp_measure.core.numba import measuregranularity as backend

    rng = numpy.random.default_rng(6)
    pixels = scipy.ndimage.gaussian_filter(rng.random((150, 93)), 2)
    pixels = (pixels + 0.2 * rng.random(pixels.shape)).astype(numpy.float32)
    mask = numpy.zeros(pixels.shape, numpy.int32)
    mask[10:60, 5:40], mask[50:95, 45:90], mask[100:149, 20:70] = 1, 2, 3
    got = backend.get_granularity(mask, pixels, resampling=resampling)

    calls = []

    def cascade_spectrum(
        pixels, ng, mask, orig_pixels, counts, starts, cells, values, epsilon_floor
    ):
        calls.append(ng)
        sums = kernels.label_sums(mask, orig_pixels, counts.size)
        steps = cascade_sums(pixels, ng, starts, cells, values, skimage_reconstruction)
        return kernels._spectrum_values(sums, steps, counts, epsilon_floor)

    monkeypatch.setattr(backend, "granularity_spectrum_2d", cascade_spectrum)
    expected = backend.get_granularity(mask, pixels, resampling=resampling)
    assert calls == [16]
    for name in expected:
        assert numpy.isfinite(expected[name]).all()
        assert_same_bits(got[name], expected[name])


@pytest.mark.parametrize("dtype", [numpy.float32, numpy.float64])
@pytest.mark.parametrize("name", [n for n in SPECTRUM_IMAGES if "nan" not in n])
def test_spectrum_sums_match_skimage_reconstruction(name, dtype):
    """The max-tree spectrum against scikit-image's ``reconstruction`` applied step
    by step, bit for bit, on every image without NaN, which that function cannot
    take: plateaus, equal neighbours and few grey levels among them."""
    rng = numpy.random.default_rng(8)
    for image in SPECTRUM_IMAGES[name](rng):
        pixels = image.astype(dtype)
        tables = every_pixel_tables(pixels.size, rng)
        with numpy.errstate(invalid="ignore"):  # inf - inf in the all-pixel sum
            expected = cascade_sums(pixels, 5, *tables, skimage_reconstruction)
        assert_same_bits(kernels.spectrum_sums_2d(pixels, 5, *tables), expected)


def spectrum_with_limits(monkeypatch, steps, nbytes, compiled):
    """``spectrum_sums_2d`` under other sweep limits. Numba reads module constants
    when it compiles, so the kernel itself keeps the shipped ones. Its Python body
    sees the patched ones, as it is or (``compiled``) compiled again on its first
    call; that variant stays out of the on-disk cache, which is the kernel's."""
    monkeypatch.setattr(kernels, "_SWEEP_STEPS", steps)
    monkeypatch.setattr(kernels, "_SWEEP_BYTES", nbytes)
    body = getattr(kernels.spectrum_sums_2d, "py_func", kernels.spectrum_sums_2d)
    return numba.njit(nogil=True)(body) if compiled else body


@pytest.mark.parametrize("compiled", [False, pytest.param(True, marks=requires_jit)])
@pytest.mark.parametrize(
    "ng, steps, columns",
    [
        (1, 1, 8),
        (5, 1, 8),
        (5, 3, 8),
        (17, 4, 8),
        (17, 9, 4),
        (17, 9, 2.5),
        (5, 4, 0.5),
    ],
)
def test_spectrum_sums_are_swept_in_blocks(monkeypatch, ng, steps, columns, compiled):
    """The steps are swept ``steps`` at a time (17 = 4 + 4 + 4 + 4 + 1), or as many
    as fit ``columns`` values per pixel (at least one), NaN pixels included,
    whatever the width, by the kernel's Python body and by its compiled code."""
    rng = numpy.random.default_rng(7)
    pixels = rng.integers(0, 6, (31, 29)).astype(numpy.float32)
    pixels[rng.random(pixels.shape) < 0.05] = numpy.nan
    spectrum = spectrum_with_limits(
        monkeypatch, steps, int(columns * pixels.nbytes), compiled
    )
    tables = every_pixel_tables(pixels.size, rng)
    expected = cascade_sums(pixels, ng, *tables, geodesic_reconstruction)
    assert_same_bits(spectrum(pixels, ng, *tables), expected)


@requires_jit
def test_recompiled_spectrum_takes_the_patched_limits(monkeypatch):
    """The compiled variant of :func:`spectrum_with_limits` sweeps under the patched
    limits: with 0 steps per block its loop over the blocks has a zero stride, which
    raises. The kernel itself still sweeps under its own."""
    spectrum = spectrum_with_limits(monkeypatch, 0, 1 << 20, True)
    pixels = numpy.ones((2, 2), numpy.float32)
    tables = every_pixel_tables(pixels.size, numpy.random.default_rng(0))
    with pytest.raises(ValueError, match="must not be zero"):
        spectrum(pixels, 3, *tables)
    expected = cascade_sums(pixels, 3, *tables, geodesic_reconstruction)
    assert_same_bits(kernels.spectrum_sums_2d(pixels, 3, *tables), expected)


def test_spectrum_rejects_more_pixels_than_int32():
    pixels = numpy.broadcast_to(numpy.float32(0), (46341, 46341))  # no memory behind
    tables = every_pixel_tables(0, numpy.random.default_rng(0))
    with pytest.raises(ValueError, match="exceeds 2\\*\\*31 - 1 pixels"):
        kernels.spectrum_sums_2d(pixels, 1, *tables)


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
