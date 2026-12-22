"""Haralick texture: degenerate objects, dimensionality and input validation."""

import numpy as np
import pytest
from conftest import (
    SIZE_2D,
    _stamp_objects_2d,
    assert_results_equal,
    featurizer_config,
    get_rng,
    requires_numba,
)

import cp_measure
from cp_measure.bulk import get_core_measurements
from cp_measure.featurizer import featurize


@pytest.fixture
def texture(accelerator):
    return get_core_measurements()["texture"]


def _scene():
    masks = np.zeros((SIZE_2D, SIZE_2D), np.int32)
    _stamp_objects_2d(masks, n_objects=3)
    return masks, get_rng().random((SIZE_2D, SIZE_2D))


def _feature(result, name):
    """One feature over all directions, ``(n_directions, n_objects)``."""
    return np.array([v for k, v in result.items() if k.split("_")[0] == name])


@pytest.mark.parametrize(
    "size, scale", [(12, 3), (8, 1), (10, 2)], ids=["T=216", "T=98", "T=162"]
)
def test_uniform_object_is_perfectly_correlated(texture, size, scale):
    """A uniform object has zero variance: Correlation is 1 and InfoMeas1 is 0.

    The pair count T decides whether ``1 / T`` round-trips exactly. At T=98 a
    reciprocal leaves a residual variance, the zero-variance guard misses and
    Correlation comes back ~1e15.
    """
    masks = np.ones((size, size), np.int32)
    got = texture(masks, np.full(masks.shape, 5 / 255), scale=scale)
    np.testing.assert_array_equal(_feature(got, "Correlation"), 1.0)
    np.testing.assert_array_equal(_feature(got, "InfoMeas1"), 0.0)


def test_object_without_pairs_is_nan(texture):
    """Zero grey levels are not paired, so an object of zeros has no GLCM."""
    masks = np.zeros((20, 20), np.int32)
    masks[2:12, 2:12] = 1
    masks[14:19, 14:19] = 2
    pixels = np.where(masks == 2, 0.5, 0.0)
    got = texture(masks, pixels)
    assert all(np.isnan(values[0]) for values in got.values())
    assert all(np.isfinite(values[1]) for values in got.values())
    reported = texture(masks, pixels, empty_pair_policy="zero")
    for key, values in reported.items():
        np.testing.assert_array_equal(values, [0.0, got[key][1]])


def test_single_slice_volume_measures_13_directions(texture):
    masks, pixels = _scene()
    directions_2d = {key.split("_")[2] for key in texture(masks, pixels)}
    volume = texture(masks[np.newaxis], pixels[np.newaxis])
    assert directions_2d == {f"{d:02d}" for d in range(4)}
    assert {key.split("_")[2] for key in volume} == {f"{d:02d}" for d in range(13)}


def test_empty_pair_reporting_through_featurize(accelerator):
    masks = np.zeros((2, 1, 14, 14), dtype=np.int32)
    masks[0, 0, 1, 1:9] = 2
    masks[0, 0, 5:13, 5:13] = 7
    pixels = np.full(masks.shape, 0.5)
    config = featurizer_config(["DNA"], "texture", objects=["Cells"])
    with pytest.warns(UserWarning, match="no labelled objects"):
        default, columns, rows = featurize(pixels, masks, config)
    config["texture_params"] = {"empty_pair_policy": "zero"}
    with pytest.warns(UserWarning, match="no labelled objects"):
        reported, new_columns, new_rows = featurize(pixels, masks, config)
    assert rows == new_rows == [(0, "Cells", 2), (0, "Cells", 7)]
    assert columns == new_columns and len(columns) == 52
    assert np.isnan(default[0]).all()
    np.testing.assert_array_equal(reported[0], 0.0)
    assert not np.signbit(reported[0]).any()
    assert np.isfinite(default[1]).all()
    np.testing.assert_array_equal(reported[1], default[1])


def test_invalid_empty_pair_policy(texture):
    masks, pixels = _scene()
    with pytest.raises(ValueError, match="empty_pair_policy"):
        texture(masks, pixels, empty_pair_policy="fill")


def test_empty_pair_policy_does_not_clean_computed_values(monkeypatch):
    from cp_measure.core import measuretexture

    features = np.resize([np.nan, np.inf, -np.inf, -0.0], (4, 13))
    monkeypatch.setattr(measuretexture, "haralick", lambda *args, **kwargs: features)
    masks = np.ones((8, 8), dtype=np.int32)
    result = measuretexture.get_texture(
        masks, masks.astype(float), empty_pair_policy="zero"
    )
    values = np.array(list(result.values())).reshape(features.shape)
    np.testing.assert_array_equal(values, features)
    np.testing.assert_array_equal(np.signbit(values), np.signbit(features))


@requires_numba
@pytest.mark.parametrize("case", ["scale2_gray128", "independent_pairs"])
def test_numba_matches_numpy(case):
    if case == "scale2_gray128":
        masks, pixels = _scene()
        kwargs = dict(scale=2, gray_levels=128)
    else:
        # The horizontal GLCM is proportional to [[4, 2], [2, 1]], the outer
        # product of its marginals, so InfoMeas2 is zero up to round-off.
        row = np.array([1, 1, 1, 1, 1, 2, 1, 2, 2, 1], dtype=np.uint8)
        pixels = np.tile(row, (4, 1))
        masks = np.ones(pixels.shape, dtype=np.int32)
        kwargs = dict(scale=1)
    expected = get_core_measurements()["texture"](masks, pixels, **kwargs)
    cp_measure.set_accelerator("numba")
    got = get_core_measurements()["texture"](masks, pixels, **kwargs)
    # InfoMeas2 amplifies round-off near zero.
    atol = {k: 1e-7 if k.startswith("InfoMeas2") else 1e-12 for k in expected}
    assert_results_equal(got, expected, rtol=1e-9, atol=atol)


@requires_numba
@pytest.mark.parametrize("odd_pixels", [1, 10, 100])
def test_numba_low_contrast_object_matches_numpy(odd_pixels):
    """Correlation and SumVariance of an object that is one grey level off in a
    few pixels: raw moments minus the squared mean lose up to 5e-4 of Correlation."""
    masks = np.zeros((90, 90), np.int32)
    masks[5:85, 5:85] = 1
    pixels = np.full(masks.shape, 250, np.uint8)
    pixels.ravel()[get_rng().choice(pixels.size, odd_pixels, replace=False)] = 249
    expected = get_core_measurements()["texture"](masks, pixels)
    cp_measure.set_accelerator("numba")
    got = get_core_measurements()["texture"](masks, pixels)
    for name in ("Correlation", "Variance", "SumVariance"):
        np.testing.assert_allclose(
            _feature(got, name), _feature(expected, name), rtol=1e-12, err_msg=name
        )


def test_batch_images_are_quantized_at_their_own_dtype(texture):
    """A uint8 and a float image in one list measure as they do alone."""
    masks, pixels = _scene()
    as_uint8 = (pixels * 255).astype(np.uint8)
    as_float = pixels.astype(np.float32)
    got = texture([masks, masks], [as_uint8, as_float])
    assert_results_equal(got[0], texture(masks, as_uint8))
    assert_results_equal(got[1], texture(masks, as_float))


@pytest.mark.parametrize("gray_levels", [1, 257])
def test_gray_levels_outside_uint8_raise(texture, gray_levels):
    """More than 256 levels would wrap around in the uint8 level image."""
    masks, pixels = _scene()
    with pytest.raises(ValueError, match="gray_levels must be between 2 and 256"):
        texture(masks, pixels, gray_levels=gray_levels)


@pytest.mark.parametrize("peak", [200, 4000], ids=["fits in uint8", "12-bit"])
def test_integer_images_are_scaled_by_their_dtype_range(texture, peak):
    """As the featurizer scales them. scikit-image alone skips the scaling when the
    values fit in uint8, so one brighter pixel anywhere changed every grey level."""
    masks, pixels = _scene()
    image = (pixels * peak).astype(np.uint16)
    assert_results_equal(
        texture(masks, image), texture(masks, image / np.float32(65535))
    )


def test_mask_and_pixels_shape_mismatch_raises(texture):
    """A 2D mask over a 3D stack must not measure z=0 and drop the rest."""
    masks, _ = _scene()
    with pytest.raises(ValueError, match="same shape"):
        texture(masks, get_rng().random((4, SIZE_2D, SIZE_2D)))


def test_float_gray_levels_raise_after_an_integer_call(texture):
    """A cached ``gray_levels=8`` must not let ``8.0`` through."""
    masks, pixels = _scene()
    texture(masks, pixels, gray_levels=8)
    with pytest.raises(ValueError, match="Unknown format code 'd'"):
        texture(masks, pixels, gray_levels=8.0)


@pytest.mark.parametrize("scale", [0, -3])
def test_non_positive_scale_raises(texture, scale):
    """A negative scale would walk the other way under a ``_-3_`` key, and
    scale 0 pairs every pixel with itself."""
    masks, pixels = _scene()
    with pytest.raises(ValueError, match="scale"):
        texture(masks, pixels, scale=scale)


@pytest.mark.parametrize("shape", [(19, 23), (7, 9, 11)])
@pytest.mark.parametrize("distance", [1, 3])
@pytest.mark.parametrize("levels", [2, 16, 256])
def test_numpy_texture_matches_mahotas(shape, distance, levels):
    from mahotas.features import haralick as reference
    from cp_measure.core._haralick import haralick

    crop = np.random.default_rng(42).integers(0, levels, shape, dtype=np.uint8)
    got = haralick(crop, distance)
    expected = reference(crop, distance=distance, ignore_zeros=True)
    np.testing.assert_allclose(got, expected, rtol=1e-9, atol=1e-7)


def test_sparse_high_levels_match_mahotas():
    from mahotas.features import haralick as reference
    from cp_measure.core._haralick import haralick

    crop = np.full((33, 35), 254, np.uint8)
    crop[0, 0] = 255
    expected = reference(crop, distance=1, ignore_zeros=True)
    np.testing.assert_allclose(haralick(crop, 1), expected, rtol=1e-5, atol=1e-7)


@requires_numba
def test_grey_level_255_without_jit():
    """Grey level 255 must not wrap ``fm1`` when the kernel runs as plain Python
    (``NUMBA_DISABLE_JIT``), where NumPy 2 keeps ``uint8 + 1`` as uint8."""
    import mahotas.features

    from cp_measure.core.numba._texture import DELTAS_2D, haralick_object

    crop = np.random.default_rng(0).integers(0, 256, (12, 12)).astype(np.uint8)
    crop[0, 0] = 255
    # With NUMBA_DISABLE_JIT the kernel is already a plain function.
    kernel = getattr(haralick_object, "py_func", haralick_object)
    got = kernel(np.ascontiguousarray(crop[np.newaxis]), DELTAS_2D)
    exp = mahotas.features.haralick(crop, distance=1, ignore_zeros=True)
    # Variance and Correlation (columns 2 and 3) use the centred form, see above.
    for i in range(13):
        np.testing.assert_allclose(
            got[:, i], exp[:, i], rtol=1e-5 if i in (2, 3) else 1e-6, atol=1e-7
        )
