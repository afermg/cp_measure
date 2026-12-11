"""Current-main contracts for the non-Costes colocalization accelerator."""

import inspect
import warnings

import numpy as np
import pytest

import cp_measure
from cp_measure import bulk
from cp_measure._detect import HAS_NUMBA
from cp_measure._sanitize import sanitize_masks
from cp_measure.core import measurecolocalization as ref

pytestmark = pytest.mark.skipif(not HAS_NUMBA, reason="numba not installed")
NAMES = ("pearson", "manders_fold", "rwc", "overlap")


def functions(name):
    from cp_measure.core.numba import measurecolocalization as nb

    return tuple(getattr(mod, f"get_correlation_{name}") for mod in (ref, nb))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_pearson_undefined_predictor_has_no_runtime_warning(dtype):
    first = np.array([[0.1, 0.1, 0.1, 0.5, 1.0, 2.0]], dtype=dtype)
    second = np.array([[1, 2, 3, 4, 3, 3]], dtype=dtype)
    masks = np.array([[1, 1, 1, 2, 3, 3]], dtype=np.int32)
    for measure in functions("pearson"):
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            result = measure(first, second, masks)
        np.testing.assert_array_equal(result["Correlation_Pearson"], [np.nan] * 3)
        np.testing.assert_array_equal(result["Correlation_Slope"], [np.nan, np.nan, 0])


def assert_parity(name, first, second, masks, **kwargs):
    reference, accelerated = functions(name)
    originals = [x.copy() for x in (first, second, masks)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        expected = reference(first, second, masks, **kwargs)
        actual = accelerated(first, second, masks, **kwargs)
    assert list(actual) == list(expected)
    # Numba keeps the reference's float32 thresholds (which pixels count) but sums
    # float32 inputs in float64, where NumPy sums in float32 (pairwise, and NumPy-
    # version dependent above 8192 values): compare values at float32 resolution.
    rtol = 1e-6 if np.float32 in (first.dtype, second.dtype) else 1e-12
    for key in expected:
        assert isinstance(actual[key], type(expected[key]))
        np.testing.assert_allclose(actual[key], expected[key], rtol=rtol, atol=1e-12)
        assert np.asarray(actual[key]).dtype == np.asarray(expected[key]).dtype
    for original, value in zip(originals, (first, second, masks)):
        np.testing.assert_array_equal(original, value)


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize(
    "case",
    [
        "zero",
        "constant",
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
def test_current_main_undefined_and_missing_labels(name, case, dtype):
    first = np.array([[0.2, 0.8, 0.4], [0.6, 1.0, 0.3]], dtype=dtype)
    second = first[:, ::-1].copy()
    masks = np.ones(first.shape, dtype=np.int32)
    if case == "zero":
        first[:] = 0
    elif case == "constant":
        first[:] = 2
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
    assert_parity(name, first, second, masks)


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize(
    "dtype", [np.uint8, np.uint16, np.int16, np.float16, np.float32, np.float64]
)
@pytest.mark.parametrize("thr", [0, 15, 73.5])
def test_current_main_dtype_and_threshold(name, dtype, thr):
    rng = np.random.default_rng(60)
    first = rng.integers(1, 250, size=(7, 8)).astype(dtype)
    second = rng.integers(1, 250, size=(7, 8)).astype(dtype)
    masks = np.ones(first.shape, np.int32)
    masks[3:] = 2
    kwargs = {} if name == "pearson" else {"thr": thr}
    assert_parity(name, first, second, masks, **kwargs)


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("swap", [False, True])
def test_mixed_float32_float64_channels(name, swap):
    # Each channel keeps its own dtype's threshold rounding, as in the reference.
    rng = np.random.default_rng(61)
    first = rng.random((7, 8)).astype(np.float32)
    second = rng.random((7, 8))
    if swap:
        first, second = second, first
    masks = np.ones(first.shape, np.int32)
    masks[3:] = 2
    assert_parity(name, first, second, masks)


@pytest.mark.parametrize("name", NAMES)
def test_float32_threshold_boundary_keeps_current_numpy_semantics(name):
    # Both backends follow the same explicitly selected intermediate precision.
    first = np.array([[3, 20], [10, 0]], dtype=np.float32) / 65535
    second = np.array([[20, 3], [10, 0]], dtype=np.float32) / 65535
    assert_parity(name, first, second, np.ones(first.shape, np.int32))


@pytest.mark.parametrize("name", NAMES + ("costes",))
@pytest.mark.parametrize("backend", ["numpy", "numba"])
@pytest.mark.parametrize("objects", [2, 0], ids=["objects", "empty"])
def test_values_are_float64_arrays(name, backend, objects):
    """Every feature is a 1D float64 array with one value per label, for one image
    and for each image of a batch, in both backends."""
    function = functions(name)[backend == "numba"]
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


@pytest.mark.parametrize(
    "thr",
    [15, 73.5, np.float32(15), np.float64(15)],
    ids=["int", "float", "numpy-float32", "numpy-float64"],
)
def test_float32_threshold_membership_is_bit_exact(thr):
    """A float32 channel's threshold is NumPy's ``(thr / 100) * max`` on the float32
    maximum, for every scalar type. Pixels at and next to that threshold decide
    membership; objects of fewer than 8 pixels sum serially in both, so the
    accelerated Manders values equal this oracle exactly."""
    from cp_measure.core.numba.measurecolocalization import (
        get_correlation_manders_fold,
    )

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
    result = get_correlation_manders_fold(first, second, masks, thr=thr)
    np.testing.assert_array_equal(
        np.column_stack(list(result.values())), np.array(expected)
    )


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize(
    "shapes",
    [
        ((3, 4), (1, 3, 4), (3, 4)),
        ((3, 4), (3, 4), (2, 3, 4)),
        ((3, 4), (3, 5), (3, 4)),
        ((3, 4), (3, 4), (3, 5)),
    ],
)
def test_rejects_mismatched_spatial_shapes_before_kernel(name, shapes):
    first, second = [np.ones(s) for s in shapes[:2]]
    masks = np.ones(shapes[2], np.int32)
    with pytest.raises(ValueError, match="shape"):
        functions(name)[1](first, second, masks)


@pytest.mark.parametrize("name", NAMES)
def test_signature_and_noncontiguous_singleton_volume(name):
    reference, accelerated = functions(name)
    ref_params = inspect.signature(reference).parameters
    nb_params = inspect.signature(accelerated).parameters
    assert list(ref_params) == list(nb_params)
    for key in ref_params:
        assert ref_params[key].default == nb_params[key].default
        assert ref_params[key].kind == nb_params[key].kind
    rng = np.random.default_rng(601)
    first, second = [rng.random((1, 8, 12))[:, ::2, ::-2] for _ in range(2)]
    masks = np.ones(first.shape, np.int32)
    assert_parity(name, first, second, masks)


@pytest.mark.parametrize("name", ["pearson", "manders_fold", "rwc"])
def test_bulk_label_mapping_and_keyword_forwarding(name):
    rng = np.random.default_rng(602)
    masks = np.array([[0, 42, 42, 42], [0, 7, 7, 7]], dtype=np.int64)
    first, second = [rng.random(masks.shape) for _ in range(2)]
    clean, ids = sanitize_masks(masks)
    assert list(ids) == [7, 42]
    kwargs = {} if name == "pearson" else {"thr": 73.5}
    expected = functions(name)[0](first, second, clean, **kwargs)
    try:
        cp_measure.set_accelerator("numba")
        actual = bulk.get_correlation_measurements()[name](
            pixels_1=first, pixels_2=second, masks=masks, **kwargs
        )
    finally:
        cp_measure.set_accelerator(None)
    for key in expected:
        np.testing.assert_allclose(actual[key], expected[key], rtol=1e-12, atol=1e-12)


def test_rwc_default_is_object_local():
    first = np.array([[0.2, 0.4, 0.8], [0.3, 0.6, 0.9]])
    second = np.array([[0.8, 0.2, 0.4], [0.7, 0.5, 0.3]])
    masks = np.array([[1, 1, 1], [2, 2, 2]], np.int32)
    accelerated = functions("rwc")[1]
    together = accelerated(first, second, masks)
    alone = accelerated(first[:1], second[:1], masks[:1])
    for key in alone:
        assert together[key][0] == alone[key][0]
    assert_parity("rwc", first, second, masks)


@pytest.mark.parametrize("is_3d", [False, True])
def test_featurizer_colocalization_schema_rows_and_forwarding(is_3d):
    from conftest import ALL_OFF
    from cp_measure.featurizer import featurize, make_featurizer_config

    rng = np.random.default_rng(603)
    images = rng.random((2, 2, 6, 8))
    masks = np.zeros((2, 1, 6, 8), np.int32)
    masks[0, 0, :3] = 42
    masks[0, 0, 3:] = 7
    masks[1, 0, :3] = 10
    masks[1, 0, 3:] = 4
    if is_3d:
        images = images[:, :, None]
        masks = masks[:, :, None]
    config = make_featurizer_config(
        ["first", "second"],
        **{
            **ALL_OFF,
            "correlation_pearson": True,
            "correlation_manders_fold": True,
            "correlation_rwc": True,
        },
        correlation_manders_fold_params={"thr": 73.5},
        correlation_rwc_params={"thr": 61},
    )
    try:
        cp_measure.set_accelerator(None)
        expected, columns, rows = featurize(images, masks, config, is_3d=is_3d)
        cp_measure.set_accelerator("numba")
        actual, nb_columns, nb_rows = featurize(images, masks, config, is_3d=is_3d)
    finally:
        cp_measure.set_accelerator(None)
    assert nb_columns == columns
    assert nb_rows == rows
    assert [row[-1] for row in rows] == [7, 42, 4, 10]
    assert actual.dtype == expected.dtype
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("count", [8, 10, 16, 100, 128, 1024])
def test_pearson_constant_nonbinary_mean_keeps_nan_contract(count):
    first = np.full((1, count), 0.1)
    second = np.arange(count, dtype=float).reshape(1, count)
    assert_parity("pearson", first, second, np.ones(first.shape, np.int32))


def test_pearson_large_offset_reduction_parity():
    rng = np.random.default_rng(6)
    first, second = [1e12 + rng.random((1, 1000)) for _ in range(2)]
    assert_parity("pearson", first, second, np.ones(first.shape, np.int32))


@pytest.mark.parametrize("name", NAMES)
def test_uint64_label_slots(name):
    first = np.array([[0.1, 0.2, 0.5], [0.3, 0.4, 0.6]])
    second = first[:, ::-1].copy()
    masks = np.array([[1, 1, 1], [3, 3, 3]], dtype=np.uint64)
    assert_parity(name, first, second, masks)


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("label_type", ["i2", "u2", "i4", "u4", "i8", "u8"])
@pytest.mark.parametrize("byteorder", ["=", "S"], ids=["native", "swapped"])
@pytest.mark.parametrize("strided", [False, True], ids=["contiguous", "strided"])
def test_label_byteorder_parity_and_immutability(name, label_type, byteorder, strided):
    dtype = np.dtype(label_type).newbyteorder(byteorder)
    masks = np.ones((3, 8 if strided else 4), dtype=dtype)
    if strided:
        masks = masks[:, ::2]
        masks[-1] = 3  # Retain a missing raw label slot too.
    masks.setflags(write=False)
    original_bytes = masks.tobytes()
    first = np.arange(1, 13, dtype=float).reshape(3, 4)
    second = first[::-1].copy()

    assert_parity(name, first, second, masks)

    assert masks.dtype == dtype
    assert masks.tobytes() == original_bytes
    assert not masks.flags.writeable


INTEGER_DTYPES = (np.uint8, np.int8, np.uint16, np.int16)


def _integer_case(dtype, case, shape=(2, 24, 31)):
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


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("dtype", INTEGER_DTYPES)
@pytest.mark.parametrize("case", ["random", "zero", "ties", "constant", "max"])
@pytest.mark.parametrize("shape", [(2, 24, 31), (48, 62)], ids=["3d", "2d"])
def test_small_integer_images_match_reference(name, dtype, case, shape):
    first, second, masks = _integer_case(dtype, case, shape)
    assert_parity(name, first, second, masks)
    if name != "pearson":
        assert_parity(name, first, second, masks, thr=0)
        assert_parity(name, first, second, masks, thr=73.5, precision="float64")


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("dtype", INTEGER_DTYPES)
def test_small_integer_images_run_in_kernel(name, dtype, monkeypatch):
    first, second, masks = _integer_case(
        dtype, "zero" if name != "overlap" else "random"
    )
    reference, accelerated = functions(name)
    expected = reference(first, second, masks)

    def forbidden(*args, **kwargs):
        raise AssertionError("the reference must not run for 16-bit integer images")

    monkeypatch.setattr(ref, f"get_correlation_{name}", forbidden)
    actual = accelerated(first, second, masks)
    for key in expected:
        np.testing.assert_allclose(
            actual[key], expected[key], rtol=1e-12, atol=1e-12, equal_nan=True
        )


@pytest.mark.parametrize("name", ["manders_fold", "rwc", "overlap"])
@pytest.mark.parametrize("thr", [np.float32(37.3), np.float16(37.3)])
@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
def test_narrow_float_integer_threshold_uses_reference(name, thr, dtype, monkeypatch):
    # Under NumPy 2 (NEP 50) a float16/float32 thr times an integer image's max is
    # float16 or float32; NumPy 1's value-based casting keeps it float64. The
    # backend matches the reference either way, and runs the kernel only when the
    # threshold is float64.
    from cp_measure.core.numba import measurecolocalization as nb

    first, second, masks = _integer_case(dtype, "random")
    assert_parity(name, first, second, masks, thr=thr)
    threshold = (thr / 100) * first.max(keepdims=True)
    if threshold.dtype == np.float64:
        expected = functions(name)[0](first, second, masks, thr=thr)
        _forbid_reference(monkeypatch, [name])
        actual = functions(name)[1](first, second, masks, thr=thr)
        for key in expected:
            np.testing.assert_allclose(
                actual[key], expected[key], rtol=1e-12, atol=1e-12
            )
    else:
        monkeypatch.setattr(nb, "_run", _forbidden_kernel)
        assert_parity(name, first, second, masks, thr=thr)


def _forbidden_kernel(*args, **kwargs):
    raise AssertionError("a float16/float32 threshold must not reach the kernel")


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("dtype", [np.uint32, np.int64, np.uint64, np.bool_])
def test_other_integer_images_keep_reference_parity(name, dtype):
    first, second, masks = _integer_case(np.uint8, "random")
    if dtype is np.bool_:
        first, second = first > 100, second > 100
    else:
        first = first.astype(dtype) * 2**20 + 3
        second = second.astype(dtype) * 2**20
    assert_parity(name, first, second, masks)


@pytest.mark.parametrize("name", NAMES)
def test_big_endian_and_strided_integer_images(name):
    first, second, masks = _integer_case(np.int16, "ties", shape=(30, 62))
    assert_parity(
        name, first.astype(">u2")[:, ::2], second.astype(">i2")[:, ::2], masks[:, ::2]
    )


def test_integer_object_set_rwc_and_batch_match_reference():
    first, second, masks = _integer_case(np.uint16, "ties")
    reference, accelerated = functions("rwc")
    kwargs = {"rank_scope": "object_set"}
    expected = reference(first, second, masks, **kwargs)
    actual = accelerated(first, second, masks, **kwargs)
    for key in expected:
        np.testing.assert_allclose(actual[key], expected[key], rtol=1e-12, atol=1e-12)
    batch = accelerated([first, second], [second, first], [masks, masks], **kwargs)
    for result, (a, b) in zip(batch, [(first, second), (second, first)]):
        single = accelerated(a, b, masks, **kwargs)
        for key in single:
            np.testing.assert_array_equal(result[key], single[key])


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


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize(
    "dtypes",
    [(np.uint16, np.float32), (np.float64, np.int8), (np.uint8, np.int16)],
)
def test_mixed_integer_and_float_channels_match_reference(name, dtypes):
    first, second, masks = _integer_case(np.uint8, "ties")
    assert_parity(name, first.astype(dtypes[0]), second.astype(dtypes[1]), masks)


# End to end: the bulk and featurizer wrappers hand integer images to the kernel.


def _forbid_reference(monkeypatch, names):
    def forbidden(*args, **kwargs):
        raise AssertionError("the reference must not run for 16-bit integer images")

    for name in names:
        monkeypatch.setattr(ref, f"get_correlation_{name}", forbidden)


@pytest.mark.parametrize("name", ["pearson", "manders_fold", "rwc"])
@pytest.mark.parametrize("dtype", [np.uint16, np.int8])
def test_bulk_integer_images_run_in_kernel(name, dtype, monkeypatch):
    first, second, _ = _integer_case(dtype, "ties", shape=(48, 62))
    masks = np.zeros(first.shape, np.int64)
    masks[2:20, 3:40] = 42
    masks[24:46, 10:60] = 7
    clean, ids = sanitize_masks(masks)
    assert list(ids) == [7, 42]
    kwargs = {} if name == "pearson" else {"thr": 61}
    expected = functions(name)[0](first, second, clean, **kwargs)
    _forbid_reference(monkeypatch, [name])
    try:
        cp_measure.set_accelerator("numba")
        actual = bulk.get_correlation_measurements()[name](
            pixels_1=first, pixels_2=second, masks=masks, **kwargs
        )
    finally:
        cp_measure.set_accelerator(None)
    for key in expected:
        np.testing.assert_allclose(actual[key], expected[key], rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("is_3d", [False, True])
def test_featurizer_integer_images_run_in_kernel(is_3d, monkeypatch):
    from conftest import ALL_OFF
    from cp_measure.featurizer import featurize, make_featurizer_config

    rng = np.random.default_rng(604)
    images = rng.integers(0, 4096, (2, 2, 24, 30)).astype(np.uint16)
    images[1, 1] %= 5  # many RWC rank ties
    masks = np.zeros((2, 1, 24, 30), np.int32)
    masks[0, 0, :12] = 42
    masks[0, 0, 12:] = 7
    masks[1, 0, 2:20, 3:17] = 10
    masks[1, 0, 2:20, 17:28] = 4
    if is_3d:
        images = np.stack([images, images[..., ::-1]], axis=2)
        masks = np.stack([masks, masks], axis=2)
    config = make_featurizer_config(
        ["first", "second"],
        **{
            **ALL_OFF,
            "correlation_pearson": True,
            "correlation_manders_fold": True,
            "correlation_rwc": True,
        },
        correlation_manders_fold_params={"thr": 73.5},
        correlation_rwc_params={"thr": 61},
    )
    try:
        cp_measure.set_accelerator(None)
        expected, columns, rows = featurize(images, masks, config, is_3d=is_3d)
        _forbid_reference(monkeypatch, ["pearson", "manders_fold", "rwc"])
        cp_measure.set_accelerator("numba")
        actual, nb_columns, nb_rows = featurize(images, masks, config, is_3d=is_3d)
    finally:
        cp_measure.set_accelerator(None)
    assert nb_columns == columns
    assert nb_rows == rows
    assert actual.dtype == expected.dtype
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


# A batch can mix items the kernel measures with items the reference measures; the
# choice is per item, and RWC's shared channel ranks are computed only for channels
# the kernel reads.


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("rank_scope", ["object", "object_set"])
def test_batch_mixing_kernel_and_reference_items(name, rank_scope):
    if name != "rwc" and rank_scope == "object_set":
        pytest.skip("rank_scope is an RWC option")
    _, accelerated = functions(name)
    base, other, masks = _integer_case(np.uint8, "ties", shape=(48, 62))
    # Per-object offsets give objects different value sets, so object-set ranks
    # differ from per-object ranks (with shared values they would coincide).
    base = base + (5 * masks).astype(np.uint8)
    # Kernel channels: uint16, int8, float32. Reference channels: uint32 (too wide),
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
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        batch = accelerated(
            [channels[a] for a, _ in pairs],
            [channels[b] for _, b in pairs],
            [masks] * len(pairs),
            **kwargs,
        )
    assert len(batch) == len(pairs)
    for (a, b), result in zip(pairs, batch):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            single = accelerated(
                channels[a].copy(), channels[b].copy(), masks.copy(), **kwargs
            )
        assert list(result) == list(single)
        for key in single:
            np.testing.assert_array_equal(result[key], single[key], err_msg=f"{a},{b}")
        assert_parity(name, channels[a], channels[b], masks, **kwargs)
