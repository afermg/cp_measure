"""Haralick texture: degenerate objects, dimensionality and input validation."""

import hashlib

import numpy as np
import pytest
from conftest import (
    SIZE_2D,
    _stamp_objects_2d,
    assert_results_equal,
    featurizer_config,
    get_rng,
    record_warnings,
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


def _touching_objects():
    """Labels and grey levels: objects that share borders and bounding boxes and
    touch the image edges, a one-pixel line, a single pixel, a uniform object,
    one of zeros and label ids with gaps."""
    masks = np.zeros((24, 30), np.int32)
    masks[:12, :15] = 2
    masks[:12, 15:] = 3  # uniform
    masks[4:8, 11:19] = 5  # inside the bounding boxes of 2 and 3
    masks[4, 11:15], masks[4, 15:17] = 2, 3  # so the first row of 5 is not its widest
    masks[12:] = 9  # around the ones below
    masks[14:19, 8:14] = 0
    masks[16, 10] = 12
    masks[14:16, 20:24] = 20  # all zeros
    masks[21, 3:27] = 14
    rng = get_rng()
    levels = rng.integers(1, 256, masks.shape).astype(np.uint8)
    levels[rng.random(masks.shape) < 0.2] = 255  # the level left with 2 grey levels
    levels[rng.random(masks.shape) < 0.1] = 0
    levels[masks == 3] = 200
    levels[masks == 20] = 0
    return masks, levels


def _volume_objects():
    """Labels and grey levels of a volume: objects that share faces and bounding
    boxes and touch the volume's faces, one of a single slice (no pair along z) and
    a label id gap. Six grey levels besides zero, so the co-occurrence counts differ."""
    masks = np.zeros((6, 10, 12), np.int32)
    masks[:, :5, :6] = 1
    masks[:4, 5:] = 2
    masks[1:5, 2:7, 3:9] = 4  # inside the bounding boxes of 1 and 2
    masks[5, 5:, 2:] = 7
    return masks, (40 * get_rng().integers(0, 7, masks.shape)).astype(np.uint8)


def _thin_objects():
    """Objects 1 and 3 are three pixels thick along one axis only, so a scale of 3
    leaves them pairs in one direction and none in the others; 2 and 4 (in two
    parts, around 3) have pairs in all four."""
    masks = np.zeros((24, 24), np.int32)
    masks[1:4, 1:15] = 1
    masks[6:16, 1:11] = 2
    masks[6:22, 13:16] = 3
    masks[17:23, 1:11] = masks[19:23, 18:23] = 4
    return masks, (36 * get_rng().integers(0, 8, masks.shape)).astype(np.uint8)


# (dz, dy, dx) of each direction of an image and of a volume, in feature order.
_DIRECTIONS = {
    2: [(0, 0, 1), (0, 1, 1), (0, 1, 0), (0, 1, -1)],
    3: [
        (1, 0, 0), (1, 1, 0), (0, 1, 0), (1, -1, 0), (0, 0, 1), (1, 0, 1), (0, 1, 1),
        (1, 1, 1), (1, -1, 1), (1, 0, -1), (0, 1, -1), (1, 1, -1), (1, -1, -1),
    ],
}  # fmt: skip


def _reference_haralick(glcm):
    """The 13 features of a symmetric co-occurrence matrix, as
    ``cp_measure.core._haralick`` defines them."""
    p = glcm / glcm.sum()
    i, j = np.indices(p.shape)
    values = np.arange(len(p))
    marginal = p.sum(axis=0)
    sums = np.bincount((i + j).ravel(), p.ravel())
    sum_values = np.arange(sums.size)
    differences = np.bincount(abs(i - j).ravel(), p.ravel(), minlength=len(p))

    def entropy(weights):
        return -sum(w * np.log2(w) for w in weights.ravel() if w > 0)

    mean = values @ marginal
    variance = (values - mean) ** 2 @ marginal
    mean_sum = sum_values @ sums
    mutual_info = max(0.0, 2 * entropy(marginal) - entropy(p))
    return [
        (p**2).sum(),
        values**2 @ differences,
        ((i - mean) * (j - mean) * p).sum() / variance if variance else 1.0,
        variance,
        (p / (1 + (i - j) ** 2)).sum(),
        mean_sum,
        (sum_values - mean_sum) ** 2 @ sums,
        entropy(sums),
        entropy(p),
        differences.var(),
        entropy(differences),
        -mutual_info / entropy(marginal) if entropy(marginal) else 0.0,
        np.sqrt(-np.expm1(-2 * mutual_info)),
    ]


def _reference_texture(masks, levels, scale):
    """``(n_directions * 13, n_objects)``: per object and direction (4 in an image,
    13 in a volume), the features of the co-occurrence matrix of the object's own
    non-zero levels ``scale`` apart. An object that lacks such a pair in any
    direction is NaN throughout."""
    steps = scale * np.array(_DIRECTIONS[masks.ndim])
    objects = []
    for label in np.unique(masks[masks > 0]):
        own = np.where(masks == label, levels, 0).astype(int)
        own = own.reshape(-1, *own.shape[-2:])  # an image is a volume of one slice
        features = []
        for step in steps:
            glcm = np.zeros((own.max() + 1, own.max() + 1))
            for pixel in np.argwhere(own):
                other = pixel + step
                inside = (other >= 0).all() and (other < own.shape).all()
                if inside and own[tuple(other)]:
                    glcm[own[tuple(pixel)], own[tuple(other)]] += 1
            glcm += glcm.T
            features += _reference_haralick(glcm) if glcm.any() else [np.nan] * 13
        empty = np.isnan(features).any()
        objects.append(np.full(len(features), np.nan) if empty else features)
    return np.array(objects).T


@pytest.mark.parametrize("gray_levels", [2, 16, 256])
@pytest.mark.parametrize("scale", [1, 3, 6])
def test_matches_direct_cooccurrence_matrices(accelerator, scale, gray_levels):
    """One call with two channels (a float32 and a uint16 one) on one mask and
    two masks on one channel. A pair that leaves its object must not count."""
    texture = get_core_measurements(sanitize=False)["texture"]  # keep the id gaps
    masks, levels = _touching_objects()
    mirrored, flipped = levels[:, ::-1], masks[::-1].copy()
    scenes = [(masks, levels), (masks, mirrored), (flipped, levels)]
    as_float = (levels / 255).astype(np.float32)
    got = texture(
        [masks, masks, flipped],
        [as_float, mirrored.astype(np.uint16) * 257, as_float],
        scale=scale,
        gray_levels=gray_levels,
    )
    for result, (labels, expected_levels) in zip(got, scenes, strict=True):
        if gray_levels != 256:  # the fixed rescaling of the uint8 levels, cast down
            expected_levels = (expected_levels / 255 * (gray_levels - 1)).astype(
                np.uint8
            )
        expected = _reference_texture(labels, expected_levels, scale)
        assert np.isfinite(expected).any() and np.isnan(expected).any()
        # InfoMeas2 amplifies round-off near zero.
        atol = {k: 1e-7 if k.startswith("InfoMeas2") else 1e-12 for k in result}
        assert_results_equal(result, dict(zip(result, expected)), rtol=1e-9, atol=atol)


# The numba backend's features that are sums, products and quotients only, recorded
# from v0.5.0 (2491844): a digest of their bytes per case, and Correlation in the first
# direction as hex floats, so that a failure names a value. The entropies and the two
# information measures go through libm's log2 and exp, whose last digits belong to the
# platform; they sum the same cells in the same order as these.
_ARITHMETIC = (
    "AngularSecondMoment", "Contrast", "Correlation", "Variance",
    "InverseDifferenceMoment", "SumAverage", "SumVariance", "DifferenceVariance",
)  # fmt: skip
_V050 = {
    "image": (
        "a68913e710c8fabbb62dad55ae223742fce8d1c72d87c33529d674d19ca56409",
        ["-0x1.104d7bad002ffp-8", "0x1.0000000000000p+0", "-0x1.96e5411d5c6fep-7",
         "-0x1.87adc517e958ap-7", "nan", "nan", "nan"],
    ),
    "volume": (
        "7e1a8a08e4333860bd8bea8ff08239b0371576d218676c493cd7b382a78118f5",
        ["-0x1.0d6c2e4843adap-4", "-0x1.aee6c30a0d04cp-4", "0x1.0ea57fc1d8ed0p-6", "nan"],
    ),
    "thin": (
        "4d128ce7f71eb3656e5f3ca5fadf1bbd09bbeceae3066346ab941f3ded15b641",
        ["nan", "-0x1.8802f3beaa2cfp-3", "nan", "0x1.11a56fc548fccp-5"],
    ),
    "thin-zero": (
        "95b55df9f68706b6e72d95215cc2dc242041f91b9c4ad136658e1e4285ba53ee",
        ["0x0.0p+0", "-0x1.8802f3beaa2cfp-3", "0x0.0p+0", "0x1.11a56fc548fccp-5"],
    ),
}  # fmt: skip


@requires_numba
@pytest.mark.parametrize("case", _V050)
def test_numba_keeps_v050_bits(case):
    """The reference tests above allow 1e-9. This holds the last digits: the float
    sums must keep receiving the co-occurrence cells in the order of v0.5.0."""
    if case == "image":  # 16 grey levels, so the co-occurrence counts differ
        masks, levels = _touching_objects()
        kwargs = dict(scale=1, gray_levels=16)
    elif case == "volume":
        masks, levels = _volume_objects()
        kwargs = dict(scale=2)
    else:
        masks, levels = _thin_objects()
        policy = "zero" if case == "thin-zero" else "nan"
        kwargs = dict(scale=3, empty_pair_policy=policy)
    cp_measure.set_accelerator("numba")
    got = get_core_measurements(sanitize=False)["texture"](masks, levels, **kwargs)
    digest, correlation = _V050[case]
    first = next(got[key] for key in got if key.startswith("Correlation"))
    assert [value.hex() for value in first] == correlation
    held = [got[key] for key in sorted(got) if key.startswith(_ARITHMETIC)]
    assert hashlib.sha256(np.array(held).tobytes()).hexdigest() == digest


@pytest.mark.parametrize("scale", [1, 2])
def test_volume_matches_direct_cooccurrence_matrices(accelerator, scale):
    """The 13 directions of a volume. A pair that leaves its object must not count."""
    texture = get_core_measurements(sanitize=False)["texture"]  # keep the id gap
    masks, levels = _volume_objects()
    got = texture(masks, levels, scale=scale)
    expected = _reference_texture(masks, levels, scale)
    assert len(got) == 13 * 13
    assert np.isfinite(expected).any() and np.isnan(expected).any()
    # InfoMeas2 amplifies round-off near zero.
    atol = {k: 1e-7 if k.startswith("InfoMeas2") else 1e-12 for k in got}
    assert_results_equal(got, dict(zip(got, expected)), rtol=1e-9, atol=atol)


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


@pytest.mark.parametrize("policy,empty", [("nan", np.nan), ("zero", 0.0)])
def test_object_narrower_than_the_scale_is_empty(texture, policy, empty):
    """An object without a pair in some direction is skipped whole. The objects
    after it measure as they do without it in the image."""
    masks, levels = _thin_objects()
    got = texture(masks, levels, scale=3, empty_pair_policy=policy)
    thick = texture(np.where(np.isin(masks, [2, 4]), masks, 0), levels, scale=3)
    for key, values in got.items():
        np.testing.assert_array_equal(values[[0, 2]], empty, err_msg=key)
        np.testing.assert_array_equal(values[[1, 3]], thick[key], err_msg=key)
        assert np.isfinite(thick[key]).all(), key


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


UNUSUAL = {
    "nan": lambda masks, pixels: (masks, np.where(pixels > 0.9, np.nan, pixels)),
    # A NaN hides values outside [-1, 1] from scikit-image's range check.
    "nan_and_out_of_range": lambda masks, pixels: (
        masks,
        np.where(pixels > 0.9, np.nan, 4 * pixels - 2),
    ),
    "out_of_range": lambda masks, pixels: (masks, 1.5 * pixels),
    "inf": lambda masks, pixels: (masks, np.where(pixels > 0.9, -np.inf, pixels)),
    "negative": lambda masks, pixels: (masks, pixels - 0.5),
    "float16": lambda masks, pixels: (masks, pixels.astype(np.float16)),
    "longdouble": lambda masks, pixels: (masks, pixels.astype(np.longdouble)),
    "int16": lambda masks, pixels: (masks, (60000 * pixels - 30000).astype(np.int16)),
    "bool": lambda masks, pixels: (masks, pixels > 0.5),
    "no_objects": lambda masks, pixels: (np.zeros_like(masks), pixels),
    "empty_image": lambda masks, pixels: (masks[:0], pixels[:0]),
}


def _outcome(masks, pixels):
    """The selected backend's result and warnings, or its error message."""
    try:
        return record_warnings(get_core_measurements()["texture"], masks, pixels)
    except ValueError as error:
        return str(error)


@requires_numba
@pytest.mark.parametrize("case", UNUSUAL)
def test_numba_treats_unusual_pixels_as_numpy(case):
    """The same error, or the same warnings and features."""
    masks, pixels = UNUSUAL[case](*_scene())
    expected = _outcome(masks, pixels)
    cp_measure.set_accelerator("numba")
    got = _outcome(masks, pixels)
    if isinstance(expected, str):
        assert got == expected
    else:
        assert got[1] == expected[1]
        atol = {k: 1e-7 if k.startswith("InfoMeas2") else 1e-12 for k in expected[0]}
        assert_results_equal(got[0], expected[0], rtol=1e-9, atol=atol)


@requires_numba
def test_numba_quantise_matches_img_as_ubyte():
    """On every uint16 value and next to every rounding boundary of a float."""
    import skimage.util

    from cp_measure.core.measuretexture import _prep_levels, _prep_pixels
    from cp_measure.core.numba._texture import quantise

    every = np.arange(2**16, dtype=np.uint16)
    labels = np.ones(every.shape, np.int32)
    got = np.empty(every.shape, np.uint8)
    assert quantise(_prep_pixels(labels, every, 3, 256)[0], got)
    np.testing.assert_array_equal(got, _prep_levels(labels, every, 3, 256)[0])
    for dtype in (np.float32, np.float64):
        # k / 510 is a level for an even k and the boundary of two for an odd one
        edges = (np.arange(-510, 511) / 510).astype(dtype)
        sweep = np.concatenate(
            [edges, np.nextafter(edges, dtype(-2)), np.nextafter(edges, dtype(2))]
        )
        sweep = sweep[abs(sweep) <= 1]
        got = np.empty(sweep.shape, np.uint8)
        assert quantise(sweep, got)
        np.testing.assert_array_equal(got, skimage.util.img_as_ubyte(sweep))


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

    from cp_measure.core.numba._texture import DELTAS_2D, haralick_all, object_runs

    crop = np.random.default_rng(0).integers(0, 256, (12, 12)).astype(np.uint8)
    crop[0, 0] = 255
    # With NUMBA_DISABLE_JIT the kernel is already a plain function.
    kernel = getattr(haralick_all, "py_func", haralick_all)
    runs = object_runs(np.ones((1, 12, 12), np.int32))
    got = kernel(np.ascontiguousarray(crop[np.newaxis]), *runs, DELTAS_2D)[:, :, 0]
    exp = mahotas.features.haralick(crop, distance=1, ignore_zeros=True)
    # Variance and Correlation (columns 2 and 3) use the centred form, see above.
    for i in range(13):
        np.testing.assert_allclose(
            got[:, i], exp[:, i], rtol=1e-5 if i in (2, 3) else 1e-6, atol=1e-7
        )
