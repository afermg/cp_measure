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
