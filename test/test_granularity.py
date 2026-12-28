"""Granularity: frozen and CellProfiler references, regressions, and backend edge cases."""

import hashlib
import json
import threading
from pathlib import Path

import numpy
import pytest
import scipy.ndimage
import skimage.morphology

from conftest import ALL_OFF, assert_results_equal, forbid, requires_numba
from cp_measure import set_accelerator
from cp_measure.bulk import get_core_measurements
from cp_measure.core.measuregranularity import get_granularity as numpy_granularity
from cp_measure.featurizer import featurize, make_featurizer_config
from make_granularity_reference import CASES, RESAMPLINGS, case_inputs, sha256

DATA = Path(__file__).parent / "data"
# (rtol, atol) against NumPy-made values; Numba sums in another order.
TOLERANCE = {None: (1e-9, 1e-9), "numba": (1e-7, 1e-10)}


def granularity(*args, **kwargs):
    """``get_granularity`` of the selected backend."""
    return get_core_measurements(sanitize=False)["granularity"](*args, **kwargs)


def _assert_close(got, expected, accelerator):
    rtol, atol = TOLERANCE[accelerator]
    assert_results_equal(got, expected, rtol=rtol, atol=atol)


def _scene(seed=0):
    """A textured 80 x 80 image and four 12 x 12 objects."""
    rng = numpy.random.default_rng(seed)
    pixels = rng.random((80, 80)) + 0.3 * numpy.add.outer(
        numpy.sin(numpy.arange(80) / 4), numpy.cos(numpy.arange(80) / 5)
    )
    mask = numpy.zeros((80, 80), numpy.int32)
    for k in range(4):
        mask[16 * k + 10 : 16 * k + 22, 8 + 15 * k : 20 + 15 * k] = k + 1
    return mask, pixels


def _volume(depth=9, seed=0):
    """A textured volume whose objects touch every face; label 3 is absent."""
    rng = numpy.random.default_rng(seed)
    z, y, x = numpy.indices((depth, 48, 40))
    pixels = rng.random(z.shape) + 0.3 * numpy.sin(z / 2 + y / 4) * numpy.cos(x / 5)
    mask = numpy.zeros(z.shape, numpy.int32)
    mask[:, 5:20, 4:16] = 1
    mask[2:, 30:, 20:] = 2
    mask[0:3, 0:6, 30:] = 4
    return mask, pixels


@pytest.mark.parametrize("resampling", RESAMPLINGS)
@pytest.mark.parametrize("case", CASES, ids=[case[0] for case in CASES])
def test_matches_frozen_reference(accelerator, case, resampling):
    name, shape, objects, options = case
    reference = json.loads((DATA / "granularity_reference.json").read_text())
    stored = next(c for c in reference["cases"] if c["name"] == name)
    labels, pixels = case_inputs(shape, objects)
    assert sha256(labels) == stored["labels_sha256"]
    assert sha256(pixels) == stored["pixels_sha256"]
    expected = {
        key: numpy.array(values, dtype=float)  # None -> NaN
        for key, values in stored["expected"][resampling].items()
    }
    got = granularity(labels, pixels, **options, resampling=resampling)
    _assert_close(got, expected, accelerator)


@pytest.mark.parametrize(
    "case_index",
    range(3),
    ids=["resample-both", "resample-background", "no-background-resampling"],
)
def test_float32_matches_cellprofiler(accelerator, case_index):
    reference = json.loads(
        (DATA / "granularity_float32_cellprofiler_reference.json").read_text()
    )
    y, x = numpy.indices((64, 80))
    raw = ((73 * y + 157 * x + ((13 * x + 29 * y) % 31) * 101) % 40000 + 1000).astype(
        numpy.uint16
    )
    pixels = raw.astype(numpy.float32) / numpy.float32(65535)
    labels = numpy.zeros(raw.shape, numpy.int32)
    labels[8:28, 8:28] = 1
    labels[32:58, 37:68] = 2
    assert hashlib.sha256(pixels.tobytes()).hexdigest() == reference["pixels_sha256"]
    assert hashlib.sha256(labels.tobytes()).hexdigest() == reference["labels_sha256"]
    case = reference["cases"][case_index]
    before = pixels.copy()
    got = granularity(
        labels,
        pixels,
        subsample_size=case["subsample_size"],
        image_sample_size=case["image_sample_size"],
        element_size=2,
        granular_spectrum_length=6,
        resampling="cellprofiler",
    )
    expected = {key: numpy.array(value) for key, value in case["expected"].items()}
    assert_results_equal(got, expected, rtol=1e-7, atol=1e-10)
    numpy.testing.assert_array_equal(pixels, before)


def _cellprofiler_428(labels, pixel_data, s=0.25, sb=0.25, element_size=10, ng=16):
    """CellProfiler 4.2.8 ``MeasureGranularity.run_on_image_setting``, 2D per-object
    part, transcribed for an all-True image mask (skimage ``selem`` is now
    ``footprint``). ``new_shape`` stays a float shape, so ``mgrid`` takes
    ``ceil(n * s)`` samples and the way back maps pixel ``n - 1`` onto ``n * s - 1``.
    """
    new_shape = numpy.array(pixel_data.shape) * s
    i, j = numpy.mgrid[0 : new_shape[0], 0 : new_shape[1]].astype(float) / s
    pixels = scipy.ndimage.map_coordinates(pixel_data, (i, j), order=1)
    back_shape = new_shape * sb
    i, j = numpy.mgrid[0 : back_shape[0], 0 : back_shape[1]].astype(float) / sb
    back_pixels = scipy.ndimage.map_coordinates(pixels, (i, j), order=1)
    footprint = skimage.morphology.disk(element_size, dtype=bool)
    back_pixels = skimage.morphology.erosion(back_pixels, footprint=footprint)
    back_pixels = skimage.morphology.dilation(back_pixels, footprint=footprint)
    i, j = numpy.mgrid[0 : pixels.shape[0], 0 : pixels.shape[1]].astype(float)
    i *= float(back_shape[0] - 1) / float(new_shape[0] - 1)
    j *= float(back_shape[1] - 1) / float(new_shape[1] - 1)
    pixels -= scipy.ndimage.map_coordinates(back_pixels, (i, j), order=1)
    pixels[pixels < 0] = 0

    index = numpy.arange(1, labels.max() + 1)
    current_mean = numpy.asarray(scipy.ndimage.mean(pixel_data, labels, index))
    start_mean = numpy.maximum(current_mean, numpy.finfo(float).eps)
    footprint = skimage.morphology.disk(1, dtype=bool)
    i, j = numpy.mgrid[0 : labels.shape[0], 0 : labels.shape[1]].astype(float)
    i *= float(new_shape[0] - 1) / float(labels.shape[0] - 1)
    j *= float(new_shape[1] - 1) / float(labels.shape[1] - 1)
    ero = pixels.copy()
    out = {}
    for g in range(1, ng + 1):
        ero = skimage.morphology.erosion(ero, footprint=footprint)
        rec = skimage.morphology.reconstruction(ero, pixels, footprint=footprint)
        rec = scipy.ndimage.map_coordinates(rec, (i, j), order=1)
        new_mean = numpy.asarray(scipy.ndimage.mean(rec, labels, index))
        out[f"Granularity_{g}"] = (current_mean - new_mean) * 100 / start_mean
        current_mean = new_mean
    return out


@pytest.mark.parametrize("shape", [(130, 133), (517, 519)])
def test_cellprofiler_resampling_matches_cellprofiler_428(accelerator, shape):
    # n * 0.25 is not whole: CellProfiler samples ceil(n * s) rows and columns.
    rng = numpy.random.default_rng(0)
    pixels = scipy.ndimage.gaussian_filter(rng.random(shape), 1.5)
    pixels += 0.3 * rng.random(shape)
    labels, _ = scipy.ndimage.label(
        scipy.ndimage.gaussian_filter(rng.random(shape), 4) > 0.52
    )
    got = granularity(labels, pixels, resampling="cellprofiler")
    _assert_close(got, _cellprofiler_428(labels, pixels), accelerator)


def test_direct_readback_before_label_mean(accelerator):
    labels, pixels = _scene()
    pixels = pixels.astype(numpy.float32)
    params = dict(resampling="cellprofiler", element_size=2, granular_spectrum_length=4)
    expected = _cellprofiler_428(labels, pixels, element_size=2, ng=4)
    direct = granularity(labels, pixels, readback="direct", **params)
    assert_results_equal(direct, expected)
    default = granularity(labels, pixels, **params)
    assert_results_equal(
        default, granularity(labels, pixels, readback="optimized", **params)
    )
    assert any(not numpy.array_equal(default[key], direct[key]) for key in direct)

    second = numpy.flip(labels, axis=1)
    config = make_featurizer_config(
        ["DNA"],
        objects=["first", "second"],
        granularity_params={**params, "readback": "direct"},
        **{**ALL_OFF, "granularity": True},
    )
    data, columns, rows = featurize(
        pixels[None, None], numpy.stack([labels, second])[None], config
    )
    references = {
        "first": expected,
        "second": _cellprofiler_428(second, pixels, element_size=2, ng=4),
    }
    for col, name in enumerate(columns):
        key = name.removesuffix("__DNA")
        numpy.testing.assert_array_equal(
            data[:, col], [references[obj][key][label - 1] for _, obj, label in rows]
        )


def test_invalid_readback(accelerator):
    with pytest.raises(ValueError, match="readback must be"):
        granularity(*_scene(), readback="unknown")


def test_exact_resampling_is_shift_equivariant(accelerator):
    # The background grid samples every 1 / (subsample_size * image_sample_size)
    # = 16 pixels, so moving an object and its surroundings by 16 pixels moves both
    # grids by whole samples and keeps its values. CellProfiler's stretch maps the
    # moved object onto other fractional positions.
    shape, step = (256, 252), 16
    texture = 0.2 + numpy.random.default_rng(1).random((24, 24))
    y, x = numpy.indices(shape)
    values = {}
    for move in [0, step]:
        center = 100 + move
        pixels = 0.5 * numpy.exp(-((y - center) ** 2 + (x - center) ** 2) / 800)
        mask = numpy.zeros(shape, numpy.int32)
        where = (slice(center - 12, center + 12),) * 2
        pixels[where] += texture
        mask[where] = 1
        for resampling in ["exact", "cellprofiler"]:
            values[move, resampling] = granularity(
                mask,
                pixels,
                element_size=2,
                granular_spectrum_length=6,
                resampling=resampling,
            )
    assert_results_equal(
        values[step, "exact"], values[0, "exact"], rtol=1e-12, atol=1e-12
    )
    with pytest.raises(AssertionError):
        assert_results_equal(
            values[step, "cellprofiler"], values[0, "cellprofiler"], atol=1e-6
        )


@pytest.mark.parametrize("resampling", ["exact", "cellprofiler"])
@pytest.mark.parametrize("ndim", [2, 3])
def test_objects_without_signal_are_nan(accelerator, ndim, resampling):
    # #132: object 2 has no signal but touches textured object 1, whose signal
    # leaks into it through bilinear upsampling (object 1 ends between two
    # subsampled rows); object 3 has no signal and is isolated.
    # Both are NaN; "epsilon_floor" restores CellProfiler's ~1e15 and 0.
    rng = numpy.random.default_rng(0)
    pixels = numpy.zeros((128, 128), numpy.float32)
    pixels[10:42, 10:40] = rng.random((32, 30))
    mask = numpy.zeros((128, 128), numpy.int32)
    mask[10:42, 10:40] = 1
    mask[42:60, 10:40] = 2
    mask[70:90, 10:40] = 3
    if ndim == 3:
        mask, pixels = numpy.stack([mask] * 12), numpy.stack([pixels] * 12)
    new = granularity(mask, pixels, resampling=resampling)
    new = numpy.stack(list(new.values()))
    old = granularity(
        mask, pixels, zero_signal_policy="epsilon_floor", resampling=resampling
    )
    old = numpy.stack(list(old.values()))
    assert numpy.isnan(new[:, 1:]).all()
    numpy.testing.assert_array_equal(new[:, 0], old[:, 0])
    assert numpy.abs(old[:, 1]).max() > 1e14
    assert (old[:, 2] == 0).all()


@pytest.mark.parametrize("value", [numpy.nan, numpy.inf])
@pytest.mark.parametrize("ndim", [2, 3])
def test_non_finite_pixel_makes_the_image_nan(accelerator, ndim, value):
    """Background removal and reconstruction span the image, so one non-finite
    pixel, even in the background, leaves no object of that image measurable.
    NumPy used to hang or crash in skimage's reconstruction."""
    mask, pixels = _scene() if ndim == 2 else _volume()
    spoiled = pixels.copy()
    spoiled[(0,) * ndim] = value
    bad, good = granularity([mask, mask], [spoiled, pixels], granular_spectrum_length=3)
    assert list(bad) == list(good) == [f"Granularity_{i}" for i in (1, 2, 3)]
    for name in bad:
        assert bad[name].shape == good[name].shape
        assert numpy.isnan(bad[name]).all()
    _assert_close(
        good, granularity(mask, pixels, granular_spectrum_length=3), accelerator
    )


def test_nan_when_subsampling_collapses_an_axis(accelerator):
    # #91: 4 * 0.25 leaves fewer than the 2 samples bilinear interpolation needs.
    mask = numpy.zeros((4, 17), dtype=int)
    mask[:, 1:-1] = 1
    for values in granularity(mask, numpy.ones((4, 17))).values():
        assert numpy.isnan(values).all()


@requires_numba
@pytest.mark.parametrize("resampling", ["exact", "cellprofiler"])
@pytest.mark.parametrize("shape", [(5, 17), (7, 17), (5, 12, 16)])
def test_five_to_seven_pixel_axes_are_measured(shape, resampling):
    # ceil(n * 0.25) = 2 samples, as in CellProfiler: finite, and equal in both backends.
    mask = numpy.zeros(shape, numpy.int32)
    mask[..., 1:-1] = 1
    pixels = numpy.random.default_rng(0).random(shape)
    assert all(
        numpy.isfinite(v).all()
        for v in numpy_granularity(mask, pixels, resampling=resampling).values()
    )
    _assert_numba_matches_numpy(
        mask, pixels, exact=len(shape) == 3, resampling=resampling
    )


def test_absent_label_is_nan(accelerator):
    mask = numpy.zeros((50, 50), numpy.int32)
    mask[5:15, 5:15] = 1
    mask[30:40, 30:40] = 3
    pixels = numpy.random.default_rng(3).random((50, 50))
    for values in granularity(mask, pixels).values():
        assert values.shape == (3,)
        assert numpy.isnan(values[1]) and not numpy.isnan(values[[0, 2]]).any()


@pytest.mark.parametrize("depth", [0, 6], ids=["2d", "3d"])
@pytest.mark.parametrize("sample_size", [1.0, 0.5])
def test_integer_images_measure_as_float64(accelerator, depth, sample_size):
    # Sparse bright spots make the background exceed some pixels: the subtraction
    # must not wrap around (or round) in the integer dtype.
    mask = _volume(depth * 2, seed=3)[0] if depth else _scene(seed=3)[0]
    rng = numpy.random.default_rng(3)
    pixels = rng.integers(500, 1500, mask.shape).astype(numpy.uint16)
    pixels[rng.random(mask.shape) < 0.01] = 60000
    params = dict(
        subsample_size=sample_size, image_sample_size=sample_size, element_size=2
    )
    assert_results_equal(
        granularity(mask, pixels, **params),
        granularity(mask, pixels.astype(numpy.float64), **params),
    )


@pytest.mark.parametrize("dtype", [numpy.float16, numpy.float32])
@pytest.mark.parametrize("sample_size", [1.0, 0.25])
def test_float64_precision_measures_widened_input(accelerator, dtype, sample_size):
    mask, pixels = _scene()
    pixels = pixels.astype(dtype)
    params = dict(
        subsample_size=sample_size, image_sample_size=sample_size, precision="float64"
    )
    got = granularity(mask, pixels, **params)
    expected = numpy_granularity(mask, pixels.astype(numpy.float64), **params)
    if accelerator is None:
        assert_results_equal(got, expected)
    else:
        _assert_close(got, expected, accelerator)


def test_thin_volume_background_is_deterministic(accelerator):
    # CellProfiler's 3D background reuses the subsample grid, so 8 slices at the
    # default sizes leave a 2-sample background grid along Z; the opening must not
    # read outside it.
    pixels = numpy.random.default_rng(0).random((8, 16, 16))
    mask = numpy.ones(pixels.shape, numpy.int32)
    mask[:, :8] = 2
    expected = numpy_granularity(mask, pixels, resampling="cellprofiler")
    for _ in range(3):
        got = granularity(mask, pixels, resampling="cellprofiler")
        assert_results_equal(got, expected)


@pytest.mark.parametrize("policy", ["nan", "epsilon_floor"])
def test_zero_signal_policy_in_batches_and_featurizer(accelerator, policy):
    mask = numpy.ones((32, 32), dtype=numpy.int32)
    pixels = numpy.zeros((32, 32), dtype=numpy.float32)
    params = dict(
        zero_signal_policy=policy,
        granular_spectrum_length=2,
        element_size=2,
        subsample_size=1,
        image_sample_size=1,
    )
    config = make_featurizer_config(
        ["DNA"], granularity_params=params, **{**ALL_OFF, "granularity": True}
    )
    values, _, _ = featurize(
        numpy.stack([pixels, pixels])[:, None],
        numpy.stack([mask, mask])[:, None],
        config,
    )
    batch = granularity([mask, mask], [pixels, pixels], **params)
    values = [values, *(v for result in batch for v in result.values())]
    for value in values:
        assert (numpy.isnan(value) if policy == "nan" else value == 0).all()


@pytest.mark.parametrize("policy,batched", [("zero", False), (None, True)])
def test_invalid_zero_signal_policy(accelerator, policy, batched):
    mask, pixels = numpy.ones((16, 16), dtype=numpy.int32), numpy.zeros((16, 16))
    if batched:
        mask, pixels = [mask, mask], [pixels, pixels]
    with pytest.raises(ValueError, match="zero_signal_policy must be"):
        granularity(mask, pixels, zero_signal_policy=policy)


@pytest.mark.parametrize("batched", [False, True])
def test_invalid_resampling(accelerator, batched):
    mask, pixels = numpy.ones((16, 16), dtype=numpy.int32), numpy.zeros((16, 16))
    if batched:
        mask, pixels = [mask, mask], [pixels, pixels]
    with pytest.raises(ValueError, match="resampling must be"):
        granularity(mask, pixels, resampling="nearest")


@pytest.mark.parametrize("resampling", ["exact", "cellprofiler"])
def test_numpy_float_sizes_match_python_floats(accelerator, resampling):
    # 110 * float32(0.3) rounds to 33.0 in float32 but is 33.0000013 in float64,
    # which takes 34 samples, as CellProfiler does.
    mask = numpy.zeros((100, 110), numpy.int32)
    mask[20:80, 10:100] = 1
    pixels = numpy.random.default_rng(2).random((100, 110))
    params = dict(element_size=2, granular_spectrum_length=4, resampling=resampling)
    assert_results_equal(
        granularity(mask, pixels, numpy.float32(0.3), numpy.float32(0.75), **params),
        granularity(mask, pixels, float(numpy.float32(0.3)), 0.75, **params),
    )


def _assert_numba_matches_numpy(mask, pixels, exact, **params):
    """Numba gives NumPy's values, or raises NumPy's error."""
    try:
        expected = numpy_granularity(mask, pixels, **params)
    except Exception as error:
        set_accelerator("numba")
        with pytest.raises(type(error), match=str(error)):
            granularity(mask, pixels, **params)
        return
    set_accelerator("numba")
    got = granularity(mask, pixels, **params)
    if exact:
        assert_results_equal(got, expected)
    else:
        _assert_close(got, expected, "numba")


@requires_numba
@pytest.mark.parametrize(
    "shape,label,element_size",
    [
        ((0, 17), 1, 1),
        ((1, 17), 1, 1),
        ((7, 17), 1, 1),
        ((17, 7), 1, 1),
        ((17, 7), 0, 1),
        ((17, 7), 1, 0),
        ((1, 17, 15), 1, 1),
        ((2, 17, 15), 1, 1),
        ((3, 1, 15), 1, 1),
        ((4, 17, 15), 0, 1),
        ((4, 17, 15), 1, 0),
    ],
)
@pytest.mark.parametrize("subsample_size", [0.25, 0.5, 1.0])
def test_numba_small_and_collapsing_shapes(shape, label, element_size, subsample_size):
    """Thin, empty, collapsing and singleton-Z images, and no background opening."""
    mask = numpy.full(shape, label, dtype=numpy.int32)
    pixels = numpy.random.default_rng(0).random(shape)
    params = dict(
        subsample_size=subsample_size, image_sample_size=1.0, element_size=element_size
    )
    _assert_numba_matches_numpy(mask, pixels, exact=len(shape) == 3, **params)


@requires_numba
@pytest.mark.parametrize(
    "subsample_size,image_sample_size,dtype,precision",
    [
        (1.0, 1.0, numpy.float64, "input"),
        (0.5, 0.5, numpy.float32, "input"),
        (0.5, 0.25, numpy.float64, "input"),
        (0.25, 1.0, numpy.float32, "float64"),
        (1.0, 0.5, numpy.float32, "input"),
        (0.5, 0.5, numpy.float16, "float64"),
        (1.0, 0.5, numpy.float16, "input"),
    ],
)
def test_numba_3d_matches_numpy_bit_for_bit(
    subsample_size, image_sample_size, dtype, precision
):
    mask, pixels = _volume(depth=12 if subsample_size < 0.5 else 9)
    _assert_numba_matches_numpy(
        mask,
        pixels.astype(dtype),
        exact=True,
        subsample_size=subsample_size,
        image_sample_size=image_sample_size,
        element_size=2,
        granular_spectrum_length=6,
        precision=precision,
    )


@requires_numba
@pytest.mark.parametrize("resampling", ["exact", "cellprofiler"])
@pytest.mark.parametrize("subsample_size", [0.25, 0.3])
@pytest.mark.parametrize("ndim", [2, 3])
def test_numba_matches_numpy_for_each_resampling(ndim, subsample_size, resampling):
    # Shapes whose subsampled and background grids are not whole; 0.3 also puts
    # the last subsampled coordinate past the original grid.
    if ndim == 2:
        mask, pixels = (a[:79, :77] for a in _scene())
    else:
        mask, pixels = (a[:, :47, :39] for a in _volume(depth=13))
    _assert_numba_matches_numpy(
        mask,
        pixels,
        exact=ndim == 3,
        subsample_size=subsample_size,
        image_sample_size=0.3,
        element_size=2,
        granular_spectrum_length=6,
        resampling=resampling,
    )


@requires_numba
@pytest.mark.parametrize("ndim", [2, 3])
@pytest.mark.parametrize("dtype", [numpy.uint8, numpy.uint64, ">i4"])
def test_numba_label_dtypes_match_int32(ndim, dtype):
    set_accelerator("numba")
    mask, pixels = _scene() if ndim == 2 else _volume()
    assert_results_equal(
        granularity(mask.astype(dtype), pixels), granularity(mask, pixels)
    )


@requires_numba
@pytest.mark.parametrize("readback", ["optimized", "direct"])
@pytest.mark.parametrize("image_sample_size", [1.0, 0.5])
def test_numba_float16_input_precision(image_sample_size, readback):
    # Without subsampling numba measures float16 as float64, where NumPy raises;
    # the direct readback then gives the float64 image's values bit for bit.
    mask, pixels = _scene()
    mask, pixels = mask[::2, ::2], pixels.astype(numpy.float16)[::2, ::2]
    params = dict(
        subsample_size=1.0,
        image_sample_size=image_sample_size,
        element_size=1,
        granular_spectrum_length=3,
        precision="input",
        readback=readback,
    )
    with pytest.raises(RuntimeError, match="type not supported"):
        numpy_granularity(mask, pixels, **params)
    expected = numpy_granularity(mask, pixels.astype(numpy.float64), **params)
    set_accelerator("numba")
    got = granularity(mask, pixels, **params)
    if readback == "direct":
        assert_results_equal(got, expected)
    else:
        _assert_close(got, expected, "numba")


@requires_numba
@pytest.mark.parametrize("readback", ["optimized", "direct"])
def test_numba_float16_subsampling_is_unsupported(readback, monkeypatch):
    # The NumPy path's error, raised without calling that path.
    import cp_measure.core.numba.measuregranularity as numba_granularity

    mask, pixels = _scene()
    pixels = pixels.astype(numpy.float16)
    params = dict(subsample_size=0.5, readback=readback)
    with pytest.raises(RuntimeError, match="data type not supported") as reference:
        numpy_granularity(mask, pixels, **params)
    set_accelerator("numba")
    forbid(monkeypatch, numba_granularity, "numpy_granularity")
    with pytest.raises(RuntimeError) as error:
        granularity(mask, pixels, **params)
    assert str(error.value) == str(reference.value)


@requires_numba
@pytest.mark.parametrize("precision", ["input", "float64"])
def test_numba_mixed_dtype_batch_uses_common_precision(precision):
    y, x = numpy.mgrid[:80, :80]
    first = (0.5 + 0.4 * numpy.sin(x / 11) * numpy.cos(y / 13)).astype(numpy.float32)
    pixels = [first, first.astype(numpy.float64)]
    mask = numpy.ones(first.shape, numpy.int32)
    params = dict(subsample_size=0.3, element_size=2, precision=precision)
    set_accelerator("numba")
    batch = granularity([mask, mask], pixels, **params)
    expected = granularity(mask, pixels[1], **params)
    for result in batch:
        assert_results_equal(result, expected)
        assert all(result[key].dtype == expected[key].dtype for key in expected)
    if precision == "input":
        # The float32 item is measured in float64, unlike a call on its own.
        alone = granularity(mask, first, **params)
        assert any(not numpy.array_equal(batch[0][k], alone[k]) for k in alone)


def _direct_masks():
    """Three 53 x 50 masks: objects on every border, two one-pixel objects (one in
    the last corner), a label in two patches and an absent label; one object
    covering the image; no objects."""
    objects = numpy.zeros((53, 50), numpy.int32)
    objects[0:9, 0:12] = 1
    objects[20:31, 38:50] = 2
    objects[44:53, 10:30] = 3
    objects[15, 15] = 4
    objects[52, 49] = 5
    objects[12:18, 20:26] = objects[35:40, 2:8] = 6
    objects[25:35, 12:30] = 8
    return [objects, numpy.ones_like(objects), numpy.zeros_like(objects)]


def _direct_image(kind):
    """A 53 x 50 image, a size that no subsampling here divides; object 3 of
    :func:`_direct_masks` has no signal."""
    rng = numpy.random.default_rng(5)
    texture = scipy.ndimage.gaussian_filter(rng.random((53, 50)), 1)
    texture += 0.5 * rng.random(texture.shape)
    texture[44:53, 8:32] = 0
    if kind == "float64":
        return texture
    if kind == "uint16-derived":  # as featurize scales uint16 images
        raw = (30000 * texture).astype(numpy.uint16)
        return raw.astype(numpy.float32) / numpy.float32(65535)
    pixels = texture.astype(numpy.float32)
    if kind in ("constant", "zero"):
        pixels[:] = 0.25 if kind == "constant" else 0
    elif kind != "float32":
        pixels[30, 3] = float(kind)
    return pixels


@requires_numba
@pytest.mark.parametrize(
    "options",
    [
        dict(),
        dict(resampling="cellprofiler", zero_signal_policy="epsilon_floor"),
        dict(resampling="cellprofiler", subsample_size=0.3, image_sample_size=0.4),
        dict(
            zero_signal_policy="epsilon_floor",
            subsample_size=0.5,
            image_sample_size=1.0,
            element_size=1,
            granular_spectrum_length=7,
        ),
        dict(subsample_size=1.0, image_sample_size=0.5, element_size=3),
    ],
    ids=["defaults", "matched", "cellprofiler-0.3", "floor-0.5", "no-subsampling"],
)
@pytest.mark.parametrize(
    "kind", ["float32", "float64", "uint16-derived", "constant", "zero", "nan", "inf"]
)
def test_numba_direct_readback_matches_numpy_bit_for_bit(kind, options, monkeypatch):
    import cp_measure.core.numba.measuregranularity as numba_granularity

    masks, pixels = _direct_masks(), _direct_image(kind)
    params = dict(element_size=2, granular_spectrum_length=4, readback="direct")
    params.update(options)
    expected = [numpy_granularity(mask, pixels, **params) for mask in masks]
    set_accelerator("numba")
    forbid(monkeypatch, numba_granularity, "numpy_granularity")
    got = granularity(masks, [pixels] * len(masks), **params)
    for result, reference in zip(got, expected, strict=True):
        assert_results_equal(result, reference)


@requires_numba
def test_numba_direct_readback_through_featurize(monkeypatch):
    """Three mask types read back the spectrum steps of each image and channel;
    the second image has no objects of the second type."""
    import cp_measure.core.numba.measuregranularity as numba_granularity

    params = dict(
        resampling="cellprofiler",
        zero_signal_policy="epsilon_floor",
        readback="direct",
        element_size=2,
        granular_spectrum_length=4,
    )
    objects, full, empty = _direct_masks()
    masks = numpy.stack(
        [[objects, full, numpy.flip(objects, 1)], [full, empty, objects]]
    )
    channels = numpy.stack([_direct_image("uint16-derived"), _direct_image("float32")])
    image = numpy.stack([channels, numpy.flip(channels, 1)])
    names = ["cells", "nuclei", "cytoplasm"]
    config = make_featurizer_config(
        ["DNA", "ER"],
        objects=names,
        granularity_params=params,
        **{**ALL_OFF, "granularity": True},
    )
    reference = {
        (b, name, channel): numpy_granularity(masks[b, j], image[b, c], **params)
        for b in range(2)
        for j, name in enumerate(names)
        for c, channel in enumerate(["DNA", "ER"])
    }
    set_accelerator("numba")
    forbid(monkeypatch, numba_granularity, "numpy_granularity")
    steps, calls = numba_granularity.spectrum_steps_2d, []
    monkeypatch.setattr(
        numba_granularity,
        "spectrum_steps_2d",
        lambda *args: calls.append(args) or steps(*args),
    )
    data, columns, rows = featurize(image, masks, config)
    assert len(calls) == 4  # once per image and channel, not per mask type
    assert len(rows) == 7 + 1 + 7 + 1 + 7 and len(columns) == 8
    for col, column in enumerate(columns):
        key, channel = column.split("__")
        numpy.testing.assert_array_equal(
            data[:, col],
            [reference[b, name, channel][key][label - 1] for b, name, label in rows],
        )


@requires_numba
@pytest.mark.parametrize("subsample_size", [1.0, 0.5])
def test_numba_direct_readback_of_non_finite_steps(subsample_size, monkeypatch):
    # 5 x 5 blobs of +3e38 on -3e38: subtracting the opened background (the
    # element is larger than the blobs) overflows float32 to inf, which the first
    # steps keep. SciPy also evaluates the zero-weight taps beside an inf
    # (0 * inf = NaN), at whole coordinates too.
    import cp_measure.core.numba.measuregranularity as numba_granularity

    pixels = numpy.full((40, 44), -3e38, numpy.float32)
    for y, x in [(5, 6), (20, 30), (33, 12), (12, 40)]:
        pixels[y : y + 5, x : x + 5] = 3e38
    mask = numpy.zeros(pixels.shape, numpy.int32)
    mask[2:12, 2:14] = 1
    mask[16:28, 24:40] = 2
    mask[30:40, 0:20] = 3
    mask[8:16, 36:44] = 4
    params = dict(
        subsample_size=subsample_size,
        element_size=6,
        granular_spectrum_length=4,
        zero_signal_policy="epsilon_floor",
        readback="direct",
    )
    expected = numpy_granularity(mask, pixels, **params)
    assert numpy.isnan(numpy.stack(list(expected.values()))).any()
    set_accelerator("numba")
    forbid(monkeypatch, numba_granularity, "numpy_granularity")
    assert_results_equal(granularity(mask, pixels, **params), expected)


@requires_numba
def test_numba_direct_readback_outside_the_grid(monkeypatch):
    # CellProfiler's stretch puts row and column 79 one ULP past the last of the
    # 16 samples, where SciPy reads 0.
    import cp_measure.core.numba.measuregranularity as numba_granularity

    assert 79 * (15 / 79) > 15
    pixels = _scene()[1].astype(numpy.float32)
    mask = numpy.ones(pixels.shape, numpy.int32)
    mask[60:, 60:] = 2
    params = dict(
        subsample_size=0.2,
        resampling="cellprofiler",
        element_size=2,
        granular_spectrum_length=3,
        readback="direct",
    )
    expected = numpy_granularity(mask, pixels, **params)
    set_accelerator("numba")
    forbid(monkeypatch, numba_granularity, "numpy_granularity")
    assert_results_equal(granularity(mask, pixels, **params), expected)


@requires_numba
@pytest.mark.parametrize("subsample_size", [0.25, 1.0])
@pytest.mark.parametrize("label", [-1, -2])
def test_numba_direct_readback_without_positive_labels(label, subsample_size):
    # Outside the label contract, but the NumPy path returns empty arrays.
    mask = numpy.full((40, 44), label)
    pixels = numpy.random.default_rng(0).random(mask.shape)
    params = dict(subsample_size=subsample_size, element_size=2, readback="direct")
    expected = numpy_granularity(mask, pixels, **params)
    assert all(values.shape == (0,) for values in expected.values())
    set_accelerator("numba")
    assert_results_equal(granularity(mask, pixels, **params), expected)


@requires_numba
@pytest.mark.parametrize(
    "options",
    [dict(), dict(subsample_size=1.0, image_sample_size=0.5)],
    ids=["defaults", "no-subsampling"],
)
@pytest.mark.parametrize(
    "form", ["uint8", "uint16", "float32-as-float64", "strided", "reversed"]
)
def test_numba_direct_readback_of_input_forms(form, options, monkeypatch):
    """Raw integer images, a float32 image widened by ``precision="float64"``, and
    views of the image and the mask that are not contiguous."""
    import cp_measure.core.numba.measuregranularity as numba_granularity

    mask, pixels = _direct_masks()[0], _direct_image("float32")
    params = dict(element_size=2, granular_spectrum_length=4, readback="direct")
    params.update(options)
    if form in ("uint8", "uint16"):
        pixels = (numpy.iinfo(form).max * pixels / pixels.max()).astype(form)
    elif form == "float32-as-float64":
        narrow = numpy_granularity(mask, pixels, **params)
        params["precision"] = "float64"
    elif form == "strided":  # every second row and third column of larger arrays
        mask = numpy.repeat(numpy.repeat(mask, 2, axis=0), 3, axis=1)[::2, ::3]
        pixels = numpy.repeat(numpy.repeat(pixels, 2, axis=0), 3, axis=1)[::2, ::3]
    else:  # negative strides
        mask = numpy.ascontiguousarray(mask[::-1, ::-1])[::-1, ::-1]
        pixels = numpy.ascontiguousarray(pixels[::-1, ::-1])[::-1, ::-1]
    expected = numpy_granularity(
        numpy.ascontiguousarray(mask), numpy.ascontiguousarray(pixels), **params
    )
    if form == "float32-as-float64":  # the float32 steps round every pixel
        assert any(
            not numpy.array_equal(expected[key], narrow[key], equal_nan=True)
            for key in expected
        )
    if form in ("strided", "reversed"):
        assert not mask.flags.c_contiguous and not pixels.flags.c_contiguous
    set_accelerator("numba")
    forbid(monkeypatch, numba_granularity, "numpy_granularity")
    assert_results_equal(granularity(mask, pixels, **params), expected)


@requires_numba
def test_numba_direct_readback_through_featurize_with_one_mask_type(monkeypatch):
    import cp_measure.core.numba.measuregranularity as numba_granularity

    params = dict(
        readback="direct",
        subsample_size=0.5,
        image_sample_size=0.5,
        element_size=2,
        granular_spectrum_length=4,
    )
    objects = _direct_masks()[0]
    masks = numpy.stack([objects, numpy.flip(objects, 0)])[:, None]
    channels = numpy.stack([_direct_image("uint16-derived"), _direct_image("float32")])
    image = numpy.stack([channels, numpy.flip(channels, 2)])
    config = make_featurizer_config(
        ["DNA", "ER"], granularity_params=params, **{**ALL_OFF, "granularity": True}
    )
    reference = {
        (b, channel): numpy_granularity(masks[b, 0], image[b, c], **params)
        for b in range(2)
        for c, channel in enumerate(["DNA", "ER"])
    }
    set_accelerator("numba")
    forbid(monkeypatch, numba_granularity, "numpy_granularity")
    data, columns, rows = featurize(image, masks, config)
    assert len(rows) == 7 + 7 and len(columns) == 8
    for col, column in enumerate(columns):
        key, channel = column.split("__")
        numpy.testing.assert_array_equal(
            data[:, col],
            [reference[b, channel][key][label - 1] for b, _, label in rows],
        )


@requires_numba
def test_numba_direct_readback_of_a_batch_on_the_thread_pool(monkeypatch):
    """Six images with their own masks (one without objects), measured by pool
    threads that each keep the steps of their image."""
    import cp_measure.core.numba.measuregranularity as numba_granularity

    objects, full, empty = _direct_masks()
    masks = [
        objects,
        full,
        numpy.flip(objects, 0),
        empty,
        numpy.flip(objects, 1),
        numpy.where(objects == 2, 0, objects),
    ]
    base = _direct_image("float32")
    pixels = [numpy.roll(base, 7 * i, axis=1) for i in range(len(masks))]
    params = dict(
        subsample_size=0.5,
        element_size=2,
        granular_spectrum_length=4,
        readback="direct",
    )
    expected = [numpy_granularity(m, p, **params) for m, p in zip(masks, pixels)]
    set_accelerator("numba")
    forbid(monkeypatch, numba_granularity, "numpy_granularity")
    steps, threads = numba_granularity.spectrum_steps_2d, []
    monkeypatch.setattr(
        numba_granularity,
        "spectrum_steps_2d",
        lambda *args: threads.append(threading.get_ident()) or steps(*args),
    )
    got = granularity(masks, pixels, max_workers=3, **params)
    assert len(threads) == 5 and threading.get_ident() not in threads
    for result, reference in zip(got, expected, strict=True):
        assert_results_equal(result, reference)


def test_featurize_accepts_the_default_readback(accelerator):
    # The numba call shared by several mask types rejected the keyword in 0.5.0.
    labels, pixels = _scene()
    image = pixels.astype(numpy.float32)[None, None]
    masks = numpy.stack([labels, numpy.flip(labels, 1)])[None]
    default, explicit = (
        featurize(
            image,
            masks,
            make_featurizer_config(
                ["DNA"],
                objects=["first", "second"],
                granularity_params=params,
                **{**ALL_OFF, "granularity": True},
            ),
        )[0]
        for params in (None, {"readback": "optimized"})
    )
    assert default.shape == (8, 16)
    numpy.testing.assert_array_equal(explicit, default)
