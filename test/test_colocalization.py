"""Pearson, Manders, RWC and overlap: CellProfiler fixtures, thresholds, and numba."""

import json
import math
from pathlib import Path
import warnings
from inspect import signature

import numpy as np
import pytest
from conftest import (
    JIT_DISABLED,
    assert_results_equal,
    featurizer_config,
    forbid,
    get_rng,
    requires_numba,
)

from cp_measure import bulk
from cp_measure._sanitize import sanitize, sanitize_masks
from cp_measure.core import measurecolocalization as ref
from cp_measure.featurizer import featurize

NAMES = ("pearson", "manders_fold", "rwc", "overlap")
REFERENCE = json.loads(
    (
        Path(__file__).parent / "data/colocalization_cellprofiler_reference.json"
    ).read_text()  # fmt: skip
)

CP_EXPECTED = REFERENCE["cases"][0]["expected"]


def cp_scene(case_index):
    """A CellProfiler 4.2.8 fixture scene: float32 images and int32 labels."""
    case = REFERENCE["cases"][case_index]
    return (
        np.asarray(case["first"], np.float32) / np.float32(65535),
        np.asarray(case["second"], np.float32) / np.float32(65535),
        np.asarray(case["labels"], np.int32),
    )


def numba_function(name):
    from cp_measure.core.numba import measurecolocalization as nb

    return getattr(nb, f"get_correlation_{name}")


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_pearson_slope_with_rounded_input_mean(dtype, accelerator):
    response = np.array([[0, 2, 2]], dtype=dtype)
    predictor = dtype(2**24) + response
    masks = np.ones(response.shape, np.int32)
    measure = numba_function("pearson") if accelerator else ref.get_correlation_pearson
    result = measure(predictor, response, masks)
    np.testing.assert_allclose(result["Correlation_Slope"], [1], rtol=1e-14)
    np.testing.assert_allclose(result["Correlation_Pearson"], [1], rtol=1e-14)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_pearson_degeneracy_both_directions(dtype, accelerator):
    if accelerator and JIT_DISABLED:
        # Uncompiled numba code warns on 0/0 in the other coefficients of the shared
        # kernel, compiled code does not. The values must hold either way.
        warnings.simplefilter("ignore", RuntimeWarning)
    neighbor = np.nextafter(dtype(0.1), dtype(0))
    tiny = np.finfo(dtype).tiny
    first = np.array([[neighbor, 0.1, 0.1, 0, 1, 2, 3, 0, tiny]], dtype=dtype)
    second = np.array([[0.1, 0.1, 0.1, 0, 8, 6, 4, 0, 0]], dtype=dtype)
    masks = np.array([[1, 1, 1, 2, 3, 3, 3, 4, 4]], dtype=np.int32)
    measure = numba_function("pearson") if accelerator else ref.get_correlation_pearson
    cfg = featurizer_config(["x", "y"], "correlation_pearson")
    matrix, columns, _ = featurize(
        np.stack([first, second])[None], masks[None, None], cfg
    )
    for predictor, response, pair, slopes in (
        (first, second, "x__y", [0, np.nan, -2, 0]),
        (second, first, "y__x", [np.nan, np.nan, -0.5, np.nan]),
    ):
        direct = measure(predictor, response, masks)
        for feature, expected in (
            ("Correlation_Pearson", [np.nan, np.nan, -1, np.nan]),
            ("Correlation_Slope", slopes),
        ):
            np.testing.assert_allclose(direct[feature], expected, atol=0)
            np.testing.assert_allclose(
                matrix[:, columns.index(f"{feature}__{pair}")], expected, atol=0
            )


def parity(name, first, second, masks, **kwargs):
    """Numba equals NumPy, without changing the inputs. Numba sums float32 pixels in
    float64 where NumPy sums in float32, so those compare at float32 resolution."""
    originals = [x.copy() for x in (first, second, masks)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        expected = getattr(ref, f"get_correlation_{name}")(
            first, second, masks, **kwargs
        )
        actual = numba_function(name)(first, second, masks, **kwargs)
    rtol = 1e-6 if np.float32 in (first.dtype, second.dtype) else 1e-12
    assert_results_equal(actual, expected, rtol=rtol, atol=1e-12)
    for key, value in expected.items():
        assert actual[key].dtype == value.dtype
    for original, value in zip(originals, (first, second, masks)):
        np.testing.assert_array_equal(original, value)


def integer_case(dtype, case, shape=(48, 62)):
    rng = np.random.default_rng(204)
    info = np.iinfo(dtype)
    lo, hi = max(info.min, -1000), info.max
    first = rng.integers(lo, hi, size=shape, endpoint=True).astype(dtype)
    second = rng.integers(lo, hi, size=shape, endpoint=True).astype(dtype)
    masks = np.zeros(shape, np.int32)
    masks[..., 2:10, 3:20] = 1
    masks[..., 12:22, 5:28] = 2
    masks[..., 0, 0] = 4  # a one-pixel object after a label gap
    masks[..., 24:46, 30:60] = 5  # 660 pixels in 2D: RWC's radix rank sort
    if case == "zero":
        first[masks == 2] = 0
    elif case == "ties":
        first, second = first % 4, second % 3
    elif case == "constant":
        first[masks == 1] = 7
        second[masks == 1] = 9
    elif case == "max":
        first[:], second[:] = info.max, info.max
    return first, second, masks


def double_reference(first, second, metric, thr=15):
    """Scalar double arithmetic on the stored pixel values."""
    a, b = ([float(x) for x in image.ravel()] for image in (first, second))
    ta, tb = thr / 100 * max(a), thr / 100 * max(b)
    selected = [(x, y) for x, y in zip(a, b) if x >= ta and y >= tb]
    if metric == "overlap":
        aa = math.fsum(x * x for x, _ in selected)
        bb = math.fsum(y * y for _, y in selected)
        ab = math.fsum(x * y for x, y in selected)
        return [ab / math.sqrt(aa * bb), ab / aa, ab / bb]
    weights = [1.0] * len(selected)
    if metric == "rwc":
        ra, rb = sorted(set(a)), sorted(set(b))
        ranks = max(len(ra), len(rb))
        weights = [
            (ranks - abs(ra.index(x) - rb.index(y))) / ranks for x, y in selected
        ]
    return [
        math.fsum(x * w for (x, _), w in zip(selected, weights))
        / math.fsum(x for x in a if x >= ta),
        math.fsum(y * w for (_, y), w in zip(selected, weights))
        / math.fsum(y for y in b if y >= tb),
    ]


# Thresholds and precision


@pytest.mark.parametrize(
    "metric, api",
    [
        pytest.param(metric, api, marks=requires_numba if api == "numba" else ())
        for metric in ("manders_fold", "overlap", "rwc")
        for api in ("labels", "mask", "numba")
        # Only overlap has a single-mask function.
        if api != "mask" or metric == "overlap"
    ],
)
@pytest.mark.parametrize("precision", [None, "input", "float64"])
def test_cellprofiler_float32_threshold_boundary(metric, api, precision):
    """CP 4.2.8 keeps float32 thresholds; precision="float64" departs from it on
    purpose and equals double arithmetic on the same stored pixels."""
    first, second, labels = cp_scene(0)
    expected = double_reference(first, second, metric)
    first.setflags(write=False)
    second.setflags(write=False)
    if api == "numba":
        function = numba_function(metric)
    else:
        function = getattr(
            ref, f"get_correlation_{metric}" + ("_ind" * (api == "mask"))
        )
    result = function(
        first,
        second,
        labels.astype(bool) if api == "mask" else labels,
        thr=np.float32(15),
        **({} if precision is None else {"precision": precision}),
    )
    for (key, values), value in zip(result.items(), expected, strict=True):
        if key.endswith(("_1", "_2")):
            stored = key[:-2] + ("_A_B" if key.endswith("_1") else "_B_A")
        else:
            stored = key + "_A_B"
        # Both backends sum in float64, which reproduces CP's stored double.
        historical = CP_EXPECTED[stored]
        np.testing.assert_allclose(
            np.asarray(values).reshape(-1),
            [value] if precision == "float64" else historical,
            rtol=1e-12,
            atol=1e-12,
        )
        # The two policies must actually differ on this fixture.
        assert not np.allclose(value, CP_EXPECTED[stored], rtol=1e-7, atol=1e-10)


@pytest.mark.parametrize("metric", ["manders_fold", "overlap", "rwc"])
@pytest.mark.parametrize("precision", [None, "input", "float64"])
@pytest.mark.parametrize("thr", [15, np.float32(15)], ids=["int", "float32"])
def test_threshold_scalar_type_decides_membership(coloc, metric, precision, thr):
    first = np.array([[3, 20, 10, 0]], dtype=np.float64)
    second = np.array([[20, 3, 10, 0]], dtype=np.float64)
    # Input precision keeps the scalar's own division (float32 under NumPy 2);
    # float64 precision always divides in float64.
    fraction = (float(thr) if precision == "float64" else thr) / 100.0
    expected = double_reference(first, second, metric)
    if np.float64(3) < fraction * np.float64(20):
        expected = [1.0] * 3 if metric == "overlap" else [1 / 3] * 2
    kwargs = {} if precision is None else {"precision": precision}
    result = getattr(coloc, f"get_correlation_{metric}")(
        first, second, np.ones(first.shape, np.int32), thr=thr, **kwargs
    )
    np.testing.assert_allclose(
        list(result.values()), np.asarray(expected)[:, None], rtol=1e-12, atol=1e-12
    )


@pytest.mark.parametrize("dtype", [np.float64, np.uint16])
def test_float64_and_integer_threshold_membership(dtype):
    first = np.array([[3, 20, 10, 0]], dtype=dtype)
    second = first[:, ::-1].copy()
    tf, ts = 0.15 * first.max(), 0.15 * second.max()
    joint = (first >= tf) & (second >= ts)
    expected = [
        [first[joint].sum() / first[first >= tf].sum()],
        [second[joint].sum() / second[second >= ts].sum()],
    ]
    result = ref.get_correlation_manders_fold(first, second, np.ones(first.shape, int))
    np.testing.assert_array_equal(list(result.values()), expected)


@pytest.mark.parametrize("scale", [1e20, 1e-30])
def test_float32_products_do_not_overflow_or_underflow(coloc, scale):
    pixels = np.array([[scale, 2 * scale]], dtype=np.float32)
    result = coloc.get_correlation_overlap(
        pixels, pixels, np.ones(pixels.shape, np.int32), precision="float64"
    )
    np.testing.assert_allclose(
        list(result.values()), [[1.0]] * 3, rtol=1e-12, atol=1e-12
    )


@pytest.mark.parametrize(
    "dtype", [np.float16, np.float32, np.float64, np.longdouble, np.uint16]
)
@pytest.mark.parametrize("precision", ["input", "float64"])
def test_precision_promotion_is_exact_and_copies_only_when_widening(dtype, precision):
    from cp_measure._precision import promote_float_pixels

    pixels = np.array([1, 2, 3], dtype=dtype)
    pixels.setflags(write=False)
    result = promote_float_pixels(pixels, precision)
    np.testing.assert_array_equal(result, pixels)
    assert not pixels.flags.writeable
    if precision == "float64" and pixels.dtype.kind == "f" and pixels.itemsize < 8:
        assert result.dtype == np.float64
        assert not np.shares_memory(result, pixels)
    else:
        assert result is pixels


@requires_numba
@pytest.mark.parametrize(
    "thr",
    [15, 73.5, np.float32(15), np.float64(15)],
    ids=["int", "float", "numpy-float32", "numpy-float64"],
)
def test_float32_threshold_membership_is_bit_exact(thr):
    """A float32 channel's threshold is NumPy's ``(thr / 100) * max`` on the
    float32 maximum. Pixels at and next to it decide membership; objects under 8
    pixels sum serially, so numba Manders equals this oracle exactly."""
    rng = np.random.default_rng(64)
    maxima = rng.uniform(0.2, 1.0, 40).astype(np.float32)
    first = np.empty((40, 5), np.float32)
    for row, top in zip(first, maxima):
        cut = ((thr / 100) * np.array([top]))[0]
        row[:] = [top, cut, np.nextafter(cut, 0), np.nextafter(cut, 1), top / 50]
    second = first[:, ::-1].copy()
    masks = np.repeat(np.arange(1, 41, dtype=np.int32), 5).reshape(40, 5)
    expected = []
    for fi, si in zip(first.astype(np.float64), second.astype(np.float64)):
        cuts = [((thr / 100) * np.array([v.max()], np.float32))[0] for v in (fi, si)]
        above1, above2 = fi >= cuts[0], si >= cuts[1]
        joint = above1 & above2
        expected.append(
            (sum(fi[joint]) / sum(fi[above1]), sum(si[joint]) / sum(si[above2]))
        )
    result = numba_function("manders_fold")(first, second, masks, thr=thr)
    np.testing.assert_array_equal(
        np.column_stack(list(result.values())), np.array(expected)
    )


# RWC rank scope


@pytest.mark.parametrize("case_index", [0, 1], ids=["threshold-boundary", "tied-ranks"])
def test_rwc_object_set_matches_cellprofiler(coloc, case_index):
    first, second, labels = cp_scene(case_index)
    if case_index == 1:
        labels = labels.astype(np.uint64)
    result = coloc.get_correlation_rwc(first, second, labels, rank_scope="object_set")
    expected = REFERENCE["cases"][case_index]["expected"]
    for suffix, channels in (("1", "A_B"), ("2", "B_A")):
        np.testing.assert_allclose(
            result["Correlation_RWC_" + suffix],
            expected["Correlation_RWC_" + channels],
            rtol=1e-7,
            atol=1e-10,
        )


def test_rwc_default_ranks_each_object_alone(coloc):
    first, second, labels = cp_scene(1)
    default = coloc.get_correlation_rwc(first, second, labels)
    assert_results_equal(
        default, coloc.get_correlation_rwc(first, second, labels, rank_scope="object")
    )
    for label in (1, 2):
        alone = coloc.get_correlation_rwc(first, second, (labels == label).astype(int))
        for key in default:
            assert default[key][label - 1] == alone[key][0]
    object_set = coloc.get_correlation_rwc(first, second, labels, rank_scope="object_set")  # fmt: skip
    assert not all(np.array_equal(default[k], object_set[k]) for k in default)


def test_rwc_object_set_ignores_background_but_depends_on_other_objects(coloc):
    first, second, labels = cp_scene(1)
    rwc = coloc.get_correlation_rwc
    local = rwc(first, second, labels)
    before = rwc(first, second, labels, rank_scope="object_set")
    first[labels == 0] = np.nan
    second[labels == 0] = np.inf
    assert_results_equal(rwc(first, second, labels, rank_scope="object_set"), before)
    first[labels == 2] = 0.85
    second[labels == 2] = 0.85
    local_after = rwc(first, second, labels)
    after = rwc(first, second, labels, rank_scope="object_set")
    for key in local:
        assert local[key][0] == local_after[key][0]
        assert before[key][0] != after[key][0]


def test_rwc_object_set_empty_absent_and_zero_signal(coloc):
    first, second, labels = cp_scene(1)
    rwc = coloc.get_correlation_rwc
    empty = rwc(first, second, np.zeros_like(labels), rank_scope="object_set")
    assert all(values.shape == (0,) for values in empty.values())
    labels[labels == 2] = 3
    for values in rwc(first, second, labels, rank_scope="object_set").values():
        assert len(values) == 3 and values[1] == 0
    zeros = np.zeros_like(first), np.zeros_like(second)
    for values in rwc(*zeros, labels, rank_scope="object_set").values():
        assert np.isnan(values[[0, 2]]).all() and values[1] == 0
    first = np.array([[0.0, 1.0]])  # no pixel above both thresholds
    result = rwc(first, 1 - first, np.ones_like(first, int), rank_scope="object_set")
    assert_results_equal(result, {k: np.zeros(1) for k in result})


def test_rwc_object_set_with_sanitized_label_ids():
    first, second, labels = cp_scene(1)
    dense = ref.get_correlation_rwc(first, second, labels, rank_scope="object_set")
    labels[labels == 1] = 42
    labels[labels == 2] = 99
    sparse = sanitize(ref.get_correlation_rwc)(
        first, second, labels, rank_scope="object_set"
    )
    assert_results_equal(sparse, dense)


@pytest.mark.parametrize("threshold", [15, np.float32(15)])
def test_rwc_object_set_float64_equals_widened_inputs(coloc, threshold):
    first, second, labels = cp_scene(0)
    expected = ref.get_correlation_rwc(
        first.astype(np.float64),
        second.astype(np.float64),
        labels,
        thr=float(threshold),
        rank_scope="object_set",
    )
    kwargs = {"thr": threshold, "rank_scope": "object_set"}
    actual = coloc.get_correlation_rwc(first, second, labels, precision="float64", **kwargs)  # fmt: skip
    assert_results_equal(actual, expected)
    unchanged = ref.get_correlation_rwc(first, second, labels, **kwargs)
    assert not all(np.array_equal(actual[k], unchanged[k]) for k in actual)


def test_rwc_validation(coloc):
    first, second, labels = cp_scene(1)
    rwc = coloc.get_correlation_rwc
    with pytest.raises(ValueError, match="rank_scope"):
        rwc(first, second, labels, rank_scope="image")
    for masks in (labels, np.zeros_like(labels)):
        with pytest.raises(ValueError, match="precision"):
            rwc(first, second, masks, rank_scope="object_set", precision="float32")
    first[labels == 1] = np.nan
    with pytest.raises(ValueError, match="finite foreground"):
        rwc(first, second, labels, rank_scope="object_set")


@pytest.mark.parametrize(
    ("name", "kwargs"),
    [(name, {}) for name in NAMES] + [("rwc", {"rank_scope": "object_set"})],
)
def test_single_image_shapes_must_match(coloc, name, kwargs):
    """Both backends reject labels and channels that differ in shape or rank (#227)."""
    first, second, labels = cp_scene(0)
    first, second = first.astype(np.float64), second.astype(np.float64)
    function = getattr(coloc, f"get_correlation_{name}")
    for args in [
        (first[:, :-1], second[:, :-1], labels),
        (first[None], second[None], labels),
        (first, second, labels[None]),
        (first, second[:, :-1], labels),
    ]:
        with pytest.raises(ValueError, match="labels and pixels must have matching"):
            function(*args, **kwargs)
    for args in [(first, second, labels), (first[None], second[None], labels[None])]:
        result = function(*args, **kwargs)
        assert all(values.shape == (labels.max(),) for values in result.values())


@requires_numba
@pytest.mark.parametrize("as_list", [False, True])
@pytest.mark.parametrize("precision", ["input", "float64"])
def test_rwc_object_set_batch_ranks_each_image(as_list, precision):
    a, b, labels = cp_scene(1)
    first = np.stack([a[None], (1 - a)[None]]).astype(np.float64)
    second = np.stack([b[None], (b * 0.3)[None]]).astype(np.float64)
    masks = np.stack([labels[None], labels[None]])
    if as_list:
        first, second, masks = list(first), list(second), list(masks)
    kwargs = {"rank_scope": "object_set", "precision": precision}
    batch = numba_function("rwc")(first, second, masks, **kwargs)
    assert len(batch) == 2
    for got, x, y, m in zip(batch, first, second, masks):
        assert_results_equal(got, ref.get_correlation_rwc(x, y, m, **kwargs))


# Public wrappers


@pytest.mark.parametrize(
    "name, kwargs",
    [
        ("pearson", {}),
        ("manders_fold", {"thr": 73.5}),
        ("rwc", {"thr": 61, "rank_scope": "object_set"}),
        ("costes", {"scale_max": 255, "fast_costes": "Fast"}),
    ],
)
def test_bulk_maps_labels_and_forwards_options(accelerator, name, kwargs):
    rng = np.random.default_rng(602)
    masks = np.zeros((12, 16), np.int64)
    masks[1:6, 2:12], masks[7:11, 3:15] = 42, 7
    first = np.rint(rng.random(masks.shape) * 255) / 255
    second = np.rint(rng.random(masks.shape) * 255) / 255
    clean, ids = sanitize_masks(masks)
    assert list(ids) == [7, 42]
    expected = getattr(ref, f"get_correlation_{name}")(first, second, clean, **kwargs)
    actual = bulk.get_correlation_measurements()[name](
        pixels_1=first, pixels_2=second, masks=masks, **kwargs
    )
    assert_results_equal(actual, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("name", NAMES + ("costes",))
@pytest.mark.parametrize("objects", [2, 0], ids=["objects", "empty"])
def test_values_are_float64_arrays(coloc, name, objects):
    """One float64 value per label, for one image and each image of a batch."""
    function = getattr(coloc, f"get_correlation_{name}")
    kwargs = {"scale_max": 255} if name == "costes" else {}
    first = np.arange(1, 13, dtype=float).reshape(3, 4) / 13
    second = first[::-1].copy()
    masks = np.zeros(first.shape, np.int32)
    if objects:
        masks[:2], masks[2] = 1, 2
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        single = function(first, second, masks, **kwargs)
        batch = function([first, first], [second, second], [masks, masks], **kwargs)
    assert isinstance(batch, list) and len(batch) == 2
    for result in (single, *batch):
        for values in result.values():
            assert isinstance(values, np.ndarray)
            assert values.dtype == np.float64 and values.shape == (objects,)


def _generate_spoiled_objects(value):
    """Two channels and two objects; ``value`` replaces one pixel of object 1."""
    first, second = get_rng(3).random((2, 8, 8))
    masks = np.repeat([1, 2], 4)[:, None].repeat(8, 1).astype(np.int32)
    spoiled = first.copy()
    spoiled[0, 0] = value
    return first, spoiled, second, masks


@pytest.mark.parametrize("value", [np.nan, np.inf])
@pytest.mark.parametrize("name", ["manders_fold", "rwc", "overlap"])
def test_non_finite_pixel_is_undefined_not_zero(coloc, name, value):
    """A NaN or +inf pixel leaves the object's thresholds undefined. Zero is the
    value of an object without jointly selected pixels, so it would read as "no
    colocalization". Other objects are unaffected."""
    first, spoiled, second, masks = _generate_spoiled_objects(value)
    function = getattr(coloc, f"get_correlation_{name}")
    clean = function(first, second, masks)
    got = function(spoiled, second, masks)
    for key in clean:
        assert np.isnan(got[key][0]), key
        assert got[key][1] == clean[key][1], key


@pytest.mark.parametrize("value", [np.nan, np.inf])
def test_non_finite_pixel_is_undefined_in_the_featurizer(accelerator, value):
    _, spoiled, second, masks = _generate_spoiled_objects(value)
    config = featurizer_config(
        ["a", "b"], "correlation_manders_fold", "correlation_rwc"
    )
    data, columns, _ = featurize(
        np.stack([spoiled, second])[None], masks[None, None], config
    )
    assert len(columns) == 4
    assert np.isnan(data[0]).all() and np.isfinite(data[1]).all()


def test_pearson_is_nan_when_a_variance_underflows(coloc):
    """A channel that varies below float64 resolution has zero variance: r is
    undefined, not the 1.0 of an infinity clipped into range."""
    first = get_rng(0).random((8, 8))
    masks = np.ones(first.shape, np.int32)
    got = coloc.get_correlation_pearson(first, first * 1e-170, masks)
    assert np.isnan(got["Correlation_Pearson"][0])
    assert got["Correlation_Slope"][0] == pytest.approx(1e-170)
    swapped = coloc.get_correlation_pearson(first * 1e-170, first, masks)
    assert np.isnan(swapped["Correlation_Slope"][0])


def test_single_object_overlap_requires_a_boolean_mask_of_the_image_shape():
    """An integer mask, or a boolean mask of lower rank, would index rows and
    measure other pixels."""
    first, second = get_rng(0).random((2, 8, 8))
    mask = np.zeros(first.shape, bool)
    mask[2:6, 2:6] = True
    got = ref.get_correlation_overlap_ind(first, second, mask)
    expected = ref.get_correlation_overlap(first, second, mask.astype(int))
    assert {key: [value] for key, value in got.items()} == {
        key: values.tolist() for key, values in expected.items()
    }
    for bad in (mask.astype(np.int64), np.ones(8, bool)):
        with pytest.raises(ValueError, match="mask must be boolean"):
            ref.get_correlation_overlap_ind(first, second, bad)


# Numba against NumPy


@requires_numba
@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize(
    "case",
    [
        "zero",
        "constant",
        "constant object",
        "one_pixel",
        "nan",
        "inf",
        "gaps",
        "empty",
        "negative",
        "no_combined",
    ],
)
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_undefined_and_missing_labels(name, case, dtype):
    first = np.array([[0.2, 0.8, 0.4], [0.6, 1.0, 0.3]], dtype=dtype)
    second = first[:, ::-1].copy()
    masks = np.ones(first.shape, dtype=np.int32)
    if case == "zero":
        first[:] = 0
    elif case == "constant":
        first[:] = 2
    elif case == "constant object":  # among a defined one
        masks[1] = 2
        first[1], second[1] = 0.3, 0.7
    elif case == "one_pixel":
        masks[:] = 0
        masks[0, 0] = 1
    elif case == "nan":
        first[0, 0] = np.nan
    elif case == "inf":
        first[0, 0] = np.inf
    elif case == "gaps":
        masks[1] = 3
    elif case == "empty":
        masks[:] = 0
    elif case == "negative":
        first *= -1
    elif case == "no_combined":
        first[:] = [[1, 0, 0], [0, 0, 0]]
        second[:] = [[0, 1, 0], [0, 0, 0]]
    parity(name, first, second, masks)


@requires_numba
@pytest.mark.parametrize("count", [8, 10, 16, 100, 128, 1024])
def test_pearson_constant_nonbinary_channel(count):
    first = np.full((1, count), 0.1)
    second = np.arange(count, dtype=float).reshape(1, count)
    parity("pearson", first, second, np.ones(first.shape, np.int32))


@requires_numba
def test_pearson_large_offset():
    rng = np.random.default_rng(6)
    first, second = [1e12 + rng.random((1, 1000)) for _ in range(2)]
    parity("pearson", first, second, np.ones(first.shape, np.int32))


INTEGER_DTYPES = (np.uint8, np.int8, np.uint16, np.int16)


@requires_numba
@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize(
    "dtype, case",
    [(d, c) for d in INTEGER_DTYPES for c in ("random", "max")]
    + [(d, c) for d in (np.uint8, np.int16) for c in ("zero", "ties", "constant")],
)
def test_small_integer_images(name, dtype, case):
    first, second, masks = integer_case(dtype, case)
    parity(name, first, second, masks)
    if name != "pearson":
        parity(name, first, second, masks, thr=0)
        parity(name, first, second, masks, thr=73.5, precision="float64")


@requires_numba
@pytest.mark.parametrize("name", NAMES)
def test_small_integer_volume(name):
    kwargs = {} if name == "pearson" else {"thr": 42}
    parity(name, *integer_case(np.uint16, "ties", shape=(2, 24, 31)), **kwargs)


@requires_numba
@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize(
    "dtypes",
    [
        (np.uint32, np.uint32),
        (np.int64, np.int64),
        (np.uint64, np.uint64),
        (np.bool_, np.bool_),
        (np.uint16, np.float32),
        (np.float64, np.int8),
        (np.uint8, np.int16),
        (np.float32, np.float64),
        (np.float64, np.float32),
    ],
    ids=lambda pair: "-".join(np.dtype(d).name for d in pair),
)
def test_other_and_mixed_pixel_dtypes(name, dtypes):
    first, second, masks = integer_case(np.uint8, "ties")
    if dtypes[0] is np.bool_:
        first, second = first > 1, second > 1
    elif np.dtype(dtypes[0]).itemsize >= 4 and dtypes[0] == dtypes[1]:
        first = first.astype(dtypes[0]) * 2**20 + 3
        second = second.astype(dtypes[1]) * 2**20
    else:
        first, second = first.astype(dtypes[0]), second.astype(dtypes[1])
    parity(name, first, second, masks)


@requires_numba
@pytest.mark.parametrize("name", NAMES)
def test_big_endian_and_strided_integer_images(name):
    first, second, masks = integer_case(np.int16, "ties", shape=(30, 62))
    parity(
        name, first.astype(">u2")[:, ::2], second.astype(">i2")[:, ::2], masks[:, ::2]
    )


@requires_numba
@pytest.mark.parametrize(
    "name, label_type",
    [("pearson", t) for t in ("i2", "u2", "i4", "u4", "i8", "u8")]
    + [(name, "i4") for name in NAMES[1:]],
)
@pytest.mark.parametrize("byteorder", ["=", "S"], ids=["native", "swapped"])
@pytest.mark.parametrize("strided", [False, True], ids=["contiguous", "strided"])
def test_label_dtypes_and_byte_order(name, label_type, byteorder, strided):
    dtype = np.dtype(label_type).newbyteorder(byteorder)
    masks = np.ones((3, 8 if strided else 4), dtype=dtype)
    if strided:
        masks = masks[:, ::2]
        masks[-1] = 3  # a missing label slot
    masks.setflags(write=False)
    original = masks.tobytes()
    first = np.arange(1, 13, dtype=float).reshape(3, 4)
    parity(name, first, first[::-1].copy(), masks)
    assert masks.dtype == dtype and masks.tobytes() == original


@requires_numba
@pytest.mark.parametrize("dtype", INTEGER_DTYPES)
def test_small_integer_pixels_reach_kernel_without_float64_copy(dtype):
    from cp_measure.core.numba import measurecolocalization as nb

    pixels = np.arange(12, dtype=dtype).reshape(1, 3, 4)
    same = nb._kernel_pixels(pixels)
    assert same.dtype == pixels.dtype and np.shares_memory(same, pixels)
    swapped = nb._kernel_pixels(pixels.astype(pixels.dtype.newbyteorder()))
    assert swapped.dtype == pixels.dtype and swapped.flags.c_contiguous
    strided = nb._kernel_pixels(np.arange(24, dtype=dtype).reshape(1, 3, 8)[..., ::2])
    assert strided.dtype == pixels.dtype and strided.flags.c_contiguous


@requires_numba
@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("rank_scope", ["object", "object_set"])
def test_batch_mixing_kernel_and_reference_items(name, rank_scope):
    """Each batch item picks the kernel or NumPy on its own; RWC's shared channel
    ranks are computed only for channels the kernel reads."""
    if name != "rwc" and rank_scope == "object_set":
        pytest.skip("rank_scope is an RWC option")
    base, other, masks = integer_case(np.uint8, "ties")
    # Per-object offsets make object-set ranks differ from per-object ranks.
    base = base + (5 * masks).astype(np.uint8)
    # Kernel channels: uint16, int8, float32. NumPy channels: uint32 (too wide),
    # float16 (input precision). Each channel appears in several pairs.
    channels = {
        "u16": base.astype(np.uint16) * 300,
        "i8": (other.astype(np.int16) - 1).astype(np.int8),
        "f32": base.astype(np.float32) / 7 + other,
        "u32": other.astype(np.uint32) * 2**20,
        "f16": (base / 3).astype(np.float16),
    }
    pairs = [
        ("u16", "f32"),
        ("f32", "u16"),
        ("u16", "u32"),
        ("u32", "u16"),
        ("i8", "f16"),
        ("f16", "i8"),
        ("u16", "i8"),
        ("u32", "f16"),
    ]
    kwargs = {"rank_scope": rank_scope} if name == "rwc" else {}
    function = numba_function(name)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        batch = function(
            [channels[a] for a, _ in pairs],
            [channels[b] for _, b in pairs],
            [masks] * len(pairs),
            **kwargs,
        )
        singles = [
            function(channels[a].copy(), channels[b].copy(), masks.copy(), **kwargs)
            for a, b in pairs
        ]
    assert len(batch) == len(pairs)
    for (a, b), result, single in zip(pairs, batch, singles):
        assert_results_equal(result, single)
        parity(name, channels[a], channels[b], masks, **kwargs)


@requires_numba
@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize(
    "dtype,precision",
    [
        (np.float64, "input"),
        (np.float32, "input"),
        (np.float32, "float64"),
        (np.uint16, "input"),
    ],
)
def test_channel_pairs_sharing_memory_match_per_pair_calls(name, dtype, precision):
    """The featurizer passes every ordered channel pair as views into one array,
    so channels and masks repeat across batch items; work shared between items
    must not leak across."""
    if name == "pearson" and precision == "float64":
        pytest.skip("Pearson has no precision option")
    rng = np.random.default_rng(42)
    masks = np.zeros((2, 32, 32), np.int32)
    masks[:, 4:14, 4:14], masks[:, 16:30, 10:28] = 1, 2
    image = np.stack([rng.random((3, 32, 32)), rng.integers(0, 8, (3, 32, 32))])
    image = (image * 1000 if dtype == np.uint16 else image).astype(dtype)
    pairs = [(i, j) for i in range(3) for j in range(3) if i != j]
    items = [(b, i, j) for b in range(2) for i, j in pairs]
    options = {} if name == "pearson" else {"precision": precision}
    function = numba_function(name)
    got = function(
        [image[b, i] for b, i, _ in items],
        [image[b, j] for b, _, j in items],
        [masks[b] for b, _, _ in items],
        **options,
    )
    for (b, i, j), result in zip(items, got):
        single = function(image[b, i].copy(), image[b, j].copy(), masks[b].copy(), **options)  # fmt: skip
        assert_results_equal(result, single)


# Numba measures these in the kernel, never calling the NumPy functions.


def stays_compiled_case(name, case):
    # Overlap replays undefined objects through NumPy, so it gets defined ones.
    signal = "random" if name == "overlap" else "zero"
    if case == "16-bit integers":
        return integer_case(np.uint16, signal), {}
    if case == "8-bit signed integers":
        return integer_case(np.int8, signal), {}
    if case == "signal-less object":
        rng = np.random.default_rng(42)
        masks = np.zeros((32, 32), np.int32)
        masks[2:10, 2:10], masks[12:20, 12:20], masks[22:30, 22:30] = 1, 2, 3
        first, second = rng.random((2, 32, 32))
        first[masks == 2] = 0.0
        return (first, second, masks), {}
    # Object-set ranks of more than 2**16 foreground pixels (radix sort), big-endian
    # too, with ties and -0.0 (ranked with 0.0).
    rng = np.random.default_rng(7)
    dtype = "<f4" if case == "object-set float32" else ">f8"
    labels = rng.integers(0, 40, (320, 320)).astype(np.int32)
    first = (rng.integers(0, 3000, labels.shape) / 4095).astype(dtype)
    second = rng.random(labels.shape).astype(dtype)
    first[::9, ::7] = -0.0
    return (first, second, labels), {"rank_scope": "object_set"}


@requires_numba
@pytest.mark.parametrize(
    "name, case",
    [
        (name, case)
        for name in NAMES
        for case in ("16-bit integers", "8-bit signed integers", "signal-less object")
        if (name, case) != ("overlap", "signal-less object")
    ]
    + [("rwc", "object-set float32"), ("rwc", "object-set big-endian float64")],
)
def test_numba_stays_in_the_kernel(monkeypatch, name, case):
    args, kwargs = stays_compiled_case(name, case)
    expected = getattr(ref, f"get_correlation_{name}")(*args, **kwargs)
    # Only overlap has a single-mask function to fall back to.
    single = ["get_correlation_overlap_ind"] if name == "overlap" else []
    forbid(monkeypatch, ref, f"get_correlation_{name}", "_rwc_object_set", *single)
    actual = numba_function(name)(*args, **kwargs)
    assert_results_equal(actual, expected, rtol=1e-12, atol=1e-12)


@requires_numba
@pytest.mark.parametrize("name", ["manders_fold", "rwc", "overlap"])
@pytest.mark.parametrize("thr", [np.float32(37.3), np.float16(37.3)])
@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
def test_narrow_float_threshold_on_integer_images(name, thr, dtype, monkeypatch):
    """Under NumPy 2 (NEP 50) a float16/float32 thr times an integer image's max
    stays float16/float32; NumPy 1 widens it. Numba matches NumPy either way and
    runs the kernel only for a float64 threshold."""
    from cp_measure.core.numba import measurecolocalization as nb

    first, second, masks = integer_case(dtype, "random")
    parity(name, first, second, masks, thr=thr)
    if ((thr / 100) * first.max(keepdims=True)).dtype == np.float64:
        forbid(monkeypatch, ref, f"get_correlation_{name}")
    else:
        forbid(monkeypatch, nb, "_run")
    numba_function(name)(first, second, masks, thr=thr)


@requires_numba
@pytest.mark.parametrize("name", [*NAMES, "costes"])
def test_numba_signature_matches_numpy(name):
    """Both backends take the same parameters, in the same order, kinds and defaults."""

    def params(fn):
        return [(p.name, p.kind, p.default) for p in signature(fn).parameters.values()]

    assert params(numba_function(name)) == params(
        getattr(ref, f"get_correlation_{name}")
    )


def test_float16_overlap_products_do_not_overflow():
    # float16 squares overflow above 256; Overlap/K form them in float64 instead.
    first = np.array([[300, 280, 260, 100, 50, 10]], np.float16)
    second = np.array([[200, 150, 120, 90, 40, 20]], np.float16)
    masks = np.ones(first.shape, np.int32)
    got = ref.get_correlation_overlap(first, second, masks, thr=0)
    expected = ref.get_correlation_overlap(
        first.astype(np.float32), second.astype(np.float32), masks, thr=0
    )
    for key in expected:
        np.testing.assert_allclose(got[key], expected[key], rtol=1e-6, err_msg=key)
