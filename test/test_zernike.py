"""Shape and radial Zernikes: centrosome references, boundary policy and Numba edge cases."""

import os
import subprocess
import sys

import numpy as np
import pytest
import scipy.ndimage
from centrosome import cpmorphology, zernike
from skimage.measure import label

from conftest import ALL_OFF, assert_results_equal, onto_unit_disk, requires_numba
from cp_measure import set_accelerator
from cp_measure.bulk import get_core_measurements
from cp_measure.core.measureobjectintensitydistribution import (
    M_CATEGORY,
    get_radial_zernikes as numpy_radial,
)
from cp_measure.core.measureobjectsizeshape import get_zernike as numpy_shape
from cp_measure.featurizer import featurize, make_featurizer_config
from cp_measure.utils import (
    construct_zernike_lookuptable,
    get_zernike_indexes,
    masks_to_ijv,
)

FEATURES = ["zernike", "radial_zernikes"]
# (rtol, atol) against centrosome or NumPy; Numba sums in another order.
TOLERANCE = {None: (1e-9, 1e-10), "numba": (1e-6, 1e-8)}


def measure(feature, masks, pixels, *args, **kwargs):
    """``feature`` of the selected backend."""
    fn = get_core_measurements(sanitize=False)[feature]
    return fn(masks, pixels, *args, **kwargs)


def shape_reference(masks, degree=9, *, legacy_boundary=False):
    """centrosome's ``zernike.zernike`` with the real label values as indices, step
    by step, keeping pixels on the enclosing circle (see ``onto_unit_disk``)."""
    uniq = np.unique(masks)
    uniq = uniq[uniq > 0]
    zidx = zernike.get_zernike_indexes(degree + 1)
    if legacy_boundary:
        score = zernike.zernike(zidx, masks, uniq)
        return {f"Zernike_{n}_{m}": score[:, i] for i, (n, m) in enumerate(zidx)}
    centers, radii = zernike.minimum_enclosing_circle(masks, uniq)
    reverse = np.full(masks.max() + 1, -1)
    reverse[uniq] = np.arange(len(uniq))
    mask = reverse[masks] != -1
    y, x = np.mgrid[0 : masks.shape[0], 0 : masks.shape[1]].astype(float)
    rows = reverse[masks[mask]]
    xm, ym = onto_unit_disk(
        (x[mask] - centers[rows, 1]) / radii[rows],
        (y[mask] - centers[rows, 0]) / radii[rows],
    )
    x, y = np.zeros_like(x), np.zeros_like(y)
    x[mask], y[mask] = xm, ym
    zf = zernike.construct_zernike_polynomials(x, y, zidx, mask)
    score = zernike.score_zernike(zf, radii, masks, uniq)
    return {f"Zernike_{n}_{m}": score[:, i] for i, (n, m) in enumerate(zidx)}


def radial_reference(labels, pixels, degree=9, *, legacy_boundary=False):
    """The intensity-weighted moments from centrosome's circle and basis."""
    zidx = zernike.get_zernike_indexes(degree + 1)
    ul = np.unique(labels)
    ul = ul[ul > 0]
    out = {}
    if len(ul) == 0:
        for n, m in zidx:
            out[f"{M_CATEGORY}_ZernikeMagnitude_{n}_{m}"] = np.zeros(0)
            out[f"{M_CATEGORY}_ZernikePhase_{n}_{m}"] = np.zeros(0)
        return out
    ij, r = cpmorphology.minimum_enclosing_circle(labels, ul)
    ijv = masks_to_ijv(labels)
    pos = ijv[:, 2] - 1
    yx = (ijv[:, :2] - ij[pos]) / r[pos, np.newaxis]
    xm, ym = yx[:, 1], yx[:, 0]
    if not legacy_boundary:
        xm, ym = onto_unit_disk(xm, ym)
    z = zernike.construct_zernike_polynomials(xm, ym, zidx)
    w = pixels[ijv[:, 0], ijv[:, 1]]
    areas = np.bincount(pos, minlength=len(ul)).astype(float)
    for i, (n, m) in enumerate(zidx):
        vr = np.bincount(pos, weights=w * z[:, i].real, minlength=len(ul))
        vi = np.bincount(pos, weights=w * z[:, i].imag, minlength=len(ul))
        out[f"{M_CATEGORY}_ZernikeMagnitude_{n}_{m}"] = (
            np.sqrt(vr * vr + vi * vi) / areas
        )
        out[f"{M_CATEGORY}_ZernikePhase_{n}_{m}"] = np.arctan2(vr, vi)
    return out


def reference(feature, masks, pixels, degree=9, *, legacy_boundary=False):
    if feature == "zernike":
        return shape_reference(masks, degree, legacy_boundary=legacy_boundary)
    return radial_reference(masks, pixels, degree, legacy_boundary=legacy_boundary)


def assert_zernike_equal(got, expected, *, rtol=0.0, atol=0.0):
    """Same keys, shapes and dtypes; values close, phases modulo 2 pi.

    A phase is atan2 of round-off when its moment is zero by symmetry, so phases
    are compared only above each object's noise floor.
    """
    assert list(got) == list(expected)
    magnitudes = [
        np.where(np.isfinite(v), v, 0)
        for k, v in expected.items()
        if "Magnitude" in k and v.size
    ]
    scale = np.maximum.reduce(magnitudes) if magnitudes else 0
    for key, want in expected.items():
        assert got[key].shape == want.shape and got[key].dtype == want.dtype, key
        if "Phase" not in key:
            np.testing.assert_allclose(
                got[key], want, rtol=rtol, atol=atol, equal_nan=True, err_msg=key
            )
            continue
        np.testing.assert_array_equal(np.isnan(got[key]), np.isnan(want), err_msg=key)
        magnitude = expected[key.replace("Phase", "Magnitude")]
        defined = np.isfinite(magnitude) & (magnitude > 1e-9 * scale)
        wrapped = np.angle(np.exp(1j * (got[key] - want)[defined]))
        np.testing.assert_allclose(wrapped, 0, atol=max(atol, 1e-7), err_msg=key)


def mask_scene(kind):
    m = np.zeros((32, 40), np.int32)
    if kind == "empty":
        return m
    if kind == "single_pixel":
        m[3, 4] = 1
        m[12:22, 20:30] = 2
    elif kind == "two_pixels":
        m[3, 4:6] = 1
    elif kind == "line":
        m[3, 4:24] = 1
    elif kind == "edge":
        m[0:12, 0:12] = 1
        m[18:32, 26:40] = 2
    elif kind == "edge_hole":
        m[:20, :15] = 1
        m[5:12, 3:8] = 0
        m[20:, 29:] = 2
    elif kind == "disconnected":
        m[2:5, 3:8] = 1
        m[25:30, 30:35] = 1
    elif kind == "irregular":
        rng = np.random.default_rng(0)
        yy, xx = np.mgrid[:32, :40]
        for lab, (cy, cx) in enumerate(rng.integers(6, 30, size=(4, 2)), 1):
            m[(yy - cy) ** 2 + (xx - cx) ** 2 < rng.integers(10, 40)] = lab
    else:
        raise ValueError(kind)
    return m


def signed_pixels(shape, seed=12):
    return np.random.default_rng(seed).random(shape) - 0.5


@pytest.fixture
def scene():
    masks = np.zeros((24, 32), dtype=np.int32)
    masks[3:7, 5:9] = 1
    masks[12:19, 20:27] = 2
    return masks, np.random.default_rng(137).random(masks.shape)


@pytest.mark.parametrize("feature", FEATURES)
@pytest.mark.parametrize(
    "kind",
    [
        "irregular",
        "edge",
        "edge_hole",
        "single_pixel",
        "two_pixels",
        "line",
        "disconnected",
        "empty",
    ],
)
def test_matches_centrosome(accelerator, feature, kind):
    masks = mask_scene(kind)
    pixels = signed_pixels(masks.shape)
    with np.errstate(all="ignore"):
        expected = reference(feature, masks, pixels)
        got = measure(feature, masks, pixels)
    rtol, atol = TOLERANCE[accelerator]
    assert_zernike_equal(got, expected, rtol=rtol, atol=atol)


@pytest.mark.parametrize("feature", FEATURES)
@pytest.mark.parametrize("degree", [0, 5, 14])
def test_degree_truncates_the_basis(accelerator, feature, degree):
    masks = mask_scene("irregular")
    pixels = signed_pixels(masks.shape)
    rtol, atol = TOLERANCE[accelerator]
    assert_zernike_equal(
        measure(feature, masks, pixels, degree),
        reference(feature, masks, pixels, degree),
        rtol=rtol,
        atol=atol,
    )


@pytest.mark.parametrize("feature", FEATURES)
@pytest.mark.parametrize("degree", [0, 5, 9])
def test_legacy_matches_unmodified_centrosome(accelerator, feature, scene, degree):
    expected = reference(feature, *scene, degree, legacy_boundary=True)
    actual = measure(feature, *scene, degree, legacy_boundary=True)
    assert_zernike_equal(actual, expected, rtol=1e-9, atol=1e-10)


@pytest.mark.parametrize("feature", FEATURES)
def test_legacy_keeps_pixels_on_the_circle(accelerator, feature):
    # The corners of a 7 x 5 rectangle have r^2 of exactly 1.0, which the strict
    # legacy cutoff keeps; a fused multiply-add in r^2 rounds them just outside.
    masks = np.zeros((9, 7), dtype=np.int32)
    masks[1:8, 1:6] = 1
    pixels = np.random.default_rng(0).random(masks.shape)
    expected = reference(feature, masks, pixels, legacy_boundary=True)
    actual = measure(feature, masks, pixels, legacy_boundary=True)
    assert_zernike_equal(actual, expected, rtol=1e-9, atol=1e-10)


@pytest.mark.parametrize("feature", FEATURES)
def test_default_boundary_keeps_more_pixels_than_legacy(accelerator, feature, scene):
    corrected = measure(feature, *scene, legacy_boundary=False)
    assert_zernike_equal(measure(feature, *scene), corrected)
    legacy = measure(feature, *scene, legacy_boundary=True)
    name = (
        "Zernike_0_0" if feature == "zernike" else f"{M_CATEGORY}_ZernikeMagnitude_0_0"
    )
    assert np.all(corrected[name] > legacy[name])


@pytest.mark.parametrize("feature", FEATURES)
@pytest.mark.parametrize("legacy_boundary", [False, True])
def test_batch_items_are_independent_of_mode_and_each_other(
    accelerator, feature, scene, legacy_boundary
):
    masks, pixels = scene
    other_pixels = pixels * 0.5
    for array in (masks, pixels, other_pixels):
        array.flags.writeable = False
    batch = [masks, masks], [pixels, other_pixels]
    options = dict(legacy_boundary=legacy_boundary)
    if accelerator == "numba":
        options["max_workers"] = 2
    actual = measure(feature, *batch, **options)
    measure(feature, *batch, legacy_boundary=not legacy_boundary)
    repeated = measure(feature, *batch, **options)
    for index, image in enumerate((pixels, other_pixels)):
        expected = measure(feature, masks, image, legacy_boundary=legacy_boundary)
        # Same backend, so exact: a wrapped phase would accept another value.
        assert_results_equal(actual[index], expected)
        assert_results_equal(repeated[index], expected)
    for name in actual[0]:
        assert not np.shares_memory(actual[0][name], actual[1][name])


@pytest.mark.parametrize("feature", FEATURES)
@pytest.mark.parametrize(
    "masks",
    [np.zeros((0, 0), np.int32), np.zeros((8, 8), np.int32), np.zeros((8, 8), bool)],
    ids=["zero-size", "no-objects", "bool"],
)
def test_empty_masks_give_empty_features(accelerator, feature, masks):
    result = measure(feature, masks, np.zeros(masks.shape))
    edge = mask_scene("edge")
    assert list(result) == list(reference(feature, edge, signed_pixels(edge.shape)))
    assert all(values.shape == (0,) for values in result.values())


@pytest.mark.parametrize("feature", FEATURES)
def test_featurizer_forwards_boundary_policy(accelerator, feature, scene):
    masks, pixels = scene
    expected = measure(feature, masks, pixels, legacy_boundary=True)
    config = make_featurizer_config(
        ["DNA"],
        **{**ALL_OFF, feature: True, feature + "_params": {"legacy_boundary": True}},
    )
    values, columns, rows = featurize(pixels[None, None], masks[None, None], config)
    assert len(rows) == 2 and len(columns) == len(expected)
    np.testing.assert_allclose(
        values, np.column_stack(list(expected.values())), equal_nan=True
    )


def test_values_do_not_depend_on_object_position(accelerator):
    """The enclosing circle passes exactly through 2-3 boundary pixels (r^2 == 1);
    whether they count must not depend on how rounding falls at the object's
    absolute coordinates."""
    rng = np.random.default_rng(7)
    side, n_blobs = 40, 24
    blobs = scipy.ndimage.gaussian_filter(rng.random((n_blobs * side, side)), 2) > 0.5
    objects = label(blobs).astype(np.int32)
    pixels = rng.random(objects.shape)

    def placed(row, col):
        labels = np.zeros((row + objects.shape[0] + 1, col + side + 1), np.int32)
        image = np.zeros(labels.shape)
        labels[row : row + objects.shape[0], col : col + side] = objects
        image[row : row + objects.shape[0], col : col + side] = pixels
        return labels, image

    near, far = placed(3, 5), placed(2003, 3001)
    for feature in FEATURES:
        result_near, result_far = measure(feature, *near), measure(feature, *far)
        assert list(result_near) == list(result_far)
        for key in result_near:
            np.testing.assert_allclose(
                result_near[key], result_far[key], rtol=1e-9, atol=1e-12, err_msg=key
            )


@pytest.mark.parametrize("feature", FEATURES)
@pytest.mark.parametrize("legacy_boundary", [False, True])
def test_objects_do_not_depend_on_other_objects(accelerator, feature, legacy_boundary):
    """Removing another object, or changing its size, leaves an object's values
    bit for bit unchanged."""
    labels = np.zeros((80, 160), np.int32)
    labels[10:13, 5 : 5 + 37] = 1  # a strip ahead of the others in label order
    yy, xx = np.mgrid[:80, :160]
    labels[(yy - 40) ** 2 / 300 + (xx - 60) ** 2 / 500 < 1] = 2
    labels[(yy - 50) ** 2 / 200 + (xx - 125) ** 2 / 150 < 1] = 3
    pixels = np.random.default_rng(7).random(labels.shape)
    shorter = labels.copy()
    shorter[10:13, 30:42] = 0
    fewer = labels.copy()
    fewer[labels == 3] = 0
    options = dict(legacy_boundary=legacy_boundary)
    full = measure(feature, labels, pixels, **options)
    for other, kept in ((shorter, [1, 2]), (fewer, [0, 1])):
        part = measure(feature, other, pixels, **options)
        for key in full:
            np.testing.assert_array_equal(part[key][kept], full[key][kept], err_msg=key)


def _numba(feature, *args, **kwargs):
    set_accelerator("numba")
    return measure(feature, *args, **kwargs)


@requires_numba
@pytest.mark.parametrize("value", [np.nan, np.inf])
@pytest.mark.parametrize("location", ["inside", "outside"])
def test_numba_nonfinite_weights(value, location):
    mask = mask_scene("edge_hole")
    pixels = np.ones(mask.shape)
    pixels[(10, 11) if location == "inside" else (31, 0)] = value
    with np.errstate(all="ignore"):
        expected = numpy_radial(mask, pixels)
        got = _numba("radial_zernikes", mask, pixels)
    assert_zernike_equal(got, expected, rtol=1e-6, atol=1e-8)


@requires_numba
@pytest.mark.parametrize("scale", [0, 1e-12, 2**24])
def test_numba_phase_across_intensity_scales(scale):
    mask = mask_scene("irregular")
    pixels = np.random.default_rng(41).random(mask.shape) * scale
    with np.errstate(all="ignore"):
        expected = numpy_radial(mask, pixels)
    got = _numba("radial_zernikes", mask, pixels)
    assert_zernike_equal(got, expected, rtol=1e-6, atol=1e-8)


@requires_numba
@pytest.mark.parametrize("other_scale", [1e12, np.inf])
@pytest.mark.parametrize("dim_object", [0, 1])
def test_numba_bright_object_keeps_dim_object_phase(other_scale, dim_object):
    mask = mask_scene("edge_hole")
    pixels = np.random.default_rng(41).random(mask.shape)
    pixels[mask == 2 - dim_object] *= other_scale
    with np.errstate(all="ignore"):
        expected = numpy_radial(mask, pixels)
        got = _numba("radial_zernikes", mask, pixels)
    assert_zernike_equal(got, expected, rtol=1e-6, atol=1e-8)


@requires_numba
@pytest.mark.parametrize(
    "feature,dtype", [("zernike", np.float64), ("radial_zernikes", np.float32)]
)
def test_numba_noncontiguous_inputs(feature, dtype):
    mask = mask_scene("edge_hole")[::-1, ::-1]
    pixels = (np.random.default_rng(4).random(mask.shape) * 100).astype(dtype)[:, ::-1]
    expected = measure(feature, mask, pixels)
    assert_zernike_equal(_numba(feature, mask, pixels), expected, rtol=1e-6, atol=1e-8)


@requires_numba
@pytest.mark.parametrize("legacy_boundary", [False, True])
def test_numba_float16_pixels(scene, legacy_boundary):
    masks, pixels = scene
    pixels = pixels.astype(np.float16)
    options = dict(zernike_degree=5, legacy_boundary=legacy_boundary)
    expected = numpy_radial(masks, pixels, **options)
    got = _numba("radial_zernikes", masks, pixels, **options)
    assert_zernike_equal(got, expected, rtol=1e-9, atol=1e-10)


@requires_numba
def test_numba_shape_zernike_ignores_pixels():
    mask = mask_scene("edge_hole")
    expected = numpy_shape(mask, None)
    got = _numba("zernike", mask, np.ones((2, *mask.shape)))
    assert_zernike_equal(got, expected, rtol=1e-6, atol=1e-8)


def run_scene():
    """Objects for the row-run sums: smooth blobs, some on the border; a disc inside a
    ring (two runs per row); lines one pixel thin; a single pixel and a pair; a bar
    3000 pixels long on the border; label 2 is absent."""
    from skimage.draw import line

    rng = np.random.default_rng(5)
    masks = np.zeros((120, 3300), np.int32)
    blobs = scipy.ndimage.gaussian_filter(rng.random((120, 160)), 3) > 0.51
    masks[:, :160] = label(blobs)
    n = masks.max()
    yy, xx = np.mgrid[:120, :120]
    r = np.hypot(yy - 60, xx - 60)
    masks[:, 170:290][r < 40] = n + 1
    masks[:, 170:290][(r > 45) & (r < 58)] = n + 2
    masks[10, 300:400] = n + 3
    masks[20:110, 310] = n + 4
    masks[line(20, 320, 110, 390)] = n + 5
    masks[60, 400] = n + 6
    masks[60, 410:412] = n + 7
    masks[117:, 300:] = n + 8
    masks[masks > 1] += 1
    return masks


def per_pixel_shape(masks, degree):
    """Numba shape Zernikes summed pixel by pixel: the kernel on every pixel's
    coordinates with a weight of one, as the radial Zernikes run it."""
    from cp_measure.core.measureobjectsizeshape import _zernike_features
    from cp_measure.core.numba import _zernike

    indexes = get_zernike_indexes(degree + 1)
    labels = np.ascontiguousarray(masks, dtype=np.intp)
    seg, _, _, ym, xm, radii, _ = _zernike._object_coords(labels)
    ones = np.ones(seg.size)
    coeffs = _zernike.zernike_coeffs(indexes)
    vr, vi = _zernike.zernike_moments(ones, xm, ym, seg, *coeffs, radii.size)
    return _zernike_features(vr, vi, radii, indexes)


def rounding_bound(masks, degree, zernike_0_0):
    """Most that rounding can separate two ways of summing an object's shape Zernike
    features over the same enclosing circle, per object and to first order.

    A feature is ``|sum of V| / (pi r^2)`` over the object's ``N`` pixels, with
    ``|V| <= 1``: ``Zernike_0_0 = N / (pi r^2)`` times a mean of ``V``. Counting one
    ulp for an operation of both evaluations (half an ulp each), the mean is off by
    at most

    - ``N`` ulp from the summation (Higham, Accuracy and Stability of Numerical
      Algorithms, section 4.2);
    - ``2 terms + 3 degree + 2`` ulp of the largest absolute coefficient sum from
      the basis: Horner over ``terms`` coefficients (section 5.1), up to ``degree``
      complex products for ``z^m``, their product and the weight;
    - ``8 degree^2`` ulp from the points: a pixel's offset from the centre takes two
      operations and a Gauss point is good to eight ulp (three operations, and
      the rule's node and weight), while a polynomial of degree ``d`` bounded by
      one on the disk has slope at most ``d^2`` (Markov).
    """
    lut = construct_zernike_lookuptable(get_zernike_indexes(degree + 1))
    basis = (2 * lut.shape[1] + 3 * degree + 2) * np.abs(lut).sum(axis=1).max()
    pixels = np.bincount(masks.ravel(), minlength=zernike_0_0.size + 1)[1:]
    return np.finfo(float).eps * zernike_0_0 * (pixels + basis + 8 * degree**2)


# Zernike degree d needs d // 2 + 1 points per run: 9 is the last degree that five
# points sum exactly, and the scene has runs on both sides of every point count.
@requires_numba
@pytest.mark.parametrize("degree", [0, 1, 9, 10, 14])
def test_numba_run_sums_equal_pixel_sums(degree):
    """Alone, numba's shape sums come from a few points per row run. They equal the
    sums over every pixel to rounding, and the NumPy backend's as closely as the
    two backends' enclosing circles agree."""
    masks = run_scene()
    with np.errstate(all="ignore"):
        expected = numpy_shape(masks, None, degree)
    got = _numba("zernike", masks, None, degree)
    rtol, atol = TOLERANCE["numba"]
    assert_zernike_equal(got, expected, rtol=rtol, atol=atol)
    pixel = per_pixel_shape(masks, degree)
    bound = rounding_bound(masks, degree, pixel["Zernike_0_0"])
    assert list(got) == list(pixel)
    for key in got:
        defined = ~np.isnan(pixel[key])
        np.testing.assert_array_equal(np.isnan(got[key]), ~defined, err_msg=key)
        difference = np.abs(got[key] - pixel[key])[defined]
        assert np.all(difference <= bound[defined]), key


@requires_numba
def test_numba_run_sums_do_not_depend_on_the_column():
    """This ellipse's enclosing circle passes through its two tips and is centred on
    a pixel, so its coordinates are exact wherever it lies and its features must be
    too: the run points are placed from the centre, not from the column."""
    yy, xx = np.mgrid[:41, :101]
    ellipse = ((yy - 20) / 20) ** 2 + ((xx - 50) / 50) ** 2 <= 1

    def placed(col):
        masks = np.zeros((43, col + 102), np.int32)
        masks[1:42, col : col + 101] = ellipse
        return _numba("zernike", masks, None)

    assert_results_equal(placed(0), placed(5000))


@requires_numba
@pytest.mark.parametrize("degree", [0, 1, 9, 14])
def test_run_rules_sum_monomials_as_the_pixels_do(degree):
    """A run's rule sums every monomial ``x^m`` up to the Zernike degree as the run's
    pixels do: the table's floats against the pixels in exact rational arithmetic.

    The nodes and weights are rounded. A node off by a fraction ``e`` of the run's
    half length ``h`` moves ``x^m`` by at most ``m e h^m``, and a weight off by a
    fraction ``e`` moves its term by that fraction. With every node and weight
    good to four ulp, the sum over a run of ``L`` pixels is therefore good to
    ``4 (m + 1)`` ulp of ``L h^m``. The table stays within 1.3 ulp for every run
    length up to 400, samples up to 131,072 and up to eight points.
    """
    from fractions import Fraction

    from cp_measure.core.numba._zernike import _run_rules

    points = degree // 2 + 1
    offsets, weights = _run_rules(16384, points)
    ulp = Fraction(np.finfo(float).eps)
    for length in sorted({1, 2, points, points + 1, 37, 1000, 16384}):
        used = min(length, points)
        assert np.all(weights[length, :used] > 0), length
        assert not weights[length, used:].any(), length
        x = [Fraction(v) for v in offsets[length, :used].tolist()]
        w = [Fraction(v) for v in weights[length, :used].tolist()]
        half = Fraction(length - 1, 2)
        # A rule of q points is exact up to degree 2 q - 1, which is the Zernike
        # degree or one more.
        for m in range(2 * points):
            twice = sum((2 * i - (length - 1)) ** m for i in range(length))
            got = sum(wj * xj**m for xj, wj in zip(x, w))
            bound = 4 * (m + 1) * ulp * length * half**m
            assert abs(got - Fraction(twice, 2**m)) <= bound, (length, m)


# _run_rules(1024, 5), the table of the default degree 9: run length, offsets, weights.
RUN_RULE_BITS = [
    (
        6,
        "-0x1.3ee3e076db0f9p+1 -0x1.5c1681521cbe3p+0 0x0.0p+0 "
        "0x1.5c1681521cbe3p+0 0x1.3ee3e076db0f9p+1",
        "0x1.091ae2796b1e2p+0 0x1.419719acbcad0p+0 0x1.6a9c07b3b069ep+0 "
        "0x1.419719acbcad0p+0 0x1.091ae2796b1e2p+0",
    ),
    (
        37,
        "-0x1.0b9d7ff8f1ebbp+4 -0x1.3db6947decc28p+3 0x0.0p+0 "
        "0x1.3db6947decc28p+3 0x1.0b9d7ff8f1ebbp+4",
        "0x1.1b6692ad6a2c7p+2 0x1.1a7c5767cde3ep+3 0x1.4fa0be82fa0c0p+3 "
        "0x1.1a7c5767cde3ep+3 0x1.1b6692ad6a2c7p+2",
    ),
    (
        1000,
        "-0x1.c516a811a3941p+8 -0x1.0d3bc269d391ap+8 0x0.0p+0 "
        "0x1.0d3bc269d391ap+8 0x1.c516a811a3941p+8",
        "0x1.d9dc42d6770bep+6 0x1.dea06e76b07b5p+7 0x1.1c71701e13feep+8 "
        "0x1.dea06e76b07b5p+7 0x1.d9dc42d6770bep+6",
    ),
]


@requires_numba
def test_run_rules_have_the_same_bits_on_every_platform():
    """Every shape Zernike value is a sum over this table, so a table that differed
    in its last bits between platforms, as an eigensolver's does between LAPACK
    builds, would make the features differ between machines. The table is built
    from arithmetic that IEEE 754 fixes, so these rows are pinned bit for bit: a
    platform, NumPy or change of the code that moves a bit must fail here."""
    from cp_measure.core.numba._zernike import _run_rules

    offsets, weights = _run_rules(1024, 5)
    for length, want_offsets, want_weights in RUN_RULE_BITS:
        assert [v.hex() for v in offsets[length].tolist()] == want_offsets.split()
        assert [v.hex() for v in weights[length].tolist()] == want_weights.split()


@requires_numba
@pytest.mark.parametrize(
    "batch,empty,pixel_shape",
    [
        ("single", False, (2, 32, 40)),
        ("single", False, (1, 32, 40)),
        ("list", True, (31, 40)),
        ("single", False, (31, 40)),
        ("stacked", False, (32, 39)),
    ],
    ids=["planes", "singleton-axis", "empty-list-mismatch", "height", "width"],
)
def test_numba_radial_rejects_mismatched_pixels(batch, empty, pixel_shape):
    mask = mask_scene("empty" if empty else "edge")
    pixels = np.ones(pixel_shape)
    if batch == "list":
        mask, pixels = [mask], [pixels]
    elif batch == "stacked":
        mask, pixels = mask[None, None], pixels[None, None]
    with pytest.raises(ValueError, match="labels and pixels must have matching shapes"):
        _numba("radial_zernikes", mask, pixels)


def _circle_scenes():
    """Ragged and holed objects, thin lines, single pixels and pairs; the last
    label of each scene is absent (NaN centre, radius 0)."""
    from skimage.draw import line

    rng = np.random.default_rng(0)
    for _ in range(40):
        side = int(rng.integers(4, 60))
        kind = rng.integers(3)
        if kind == 0:
            labels = label(rng.random((side, side)) < rng.uniform(0.2, 0.6))
        elif kind == 1:
            labels = np.zeros((side, side), int)
            for k in range(int(rng.integers(1, 5))):
                rr, cc = line(*rng.integers(0, side, 4))
                labels[rr, cc] = k + 1
        else:
            labels = np.zeros((side, side), int)
            pts = rng.choice(side * side - 1, int(rng.integers(1, 6)), replace=False)
            labels.flat[pts] = np.arange(1, pts.size + 1)
            labels.flat[pts[::2] + 1] = np.arange(1, pts.size + 1)[::2]
        n = int(labels.max()) + 1
        yield labels, n, zernike.minimum_enclosing_circle(labels, np.arange(1, n + 1))


def test_numpy_enclosing_circles_match_centrosome():
    """The NumPy backend runs centrosome's algorithm, so it matches bit for bit."""
    from cp_measure._hull import minimum_enclosing_circle

    for labels, n, (want_c, want_r) in _circle_scenes():
        got_c, got_r = minimum_enclosing_circle(labels, np.arange(1, n + 1))
        np.testing.assert_array_equal(got_c, want_c)
        np.testing.assert_array_equal(got_r, want_r)


@requires_numba
def test_numba_enclosing_circles_match_centrosome():
    """The minimum enclosing circle is unique: same centre, radius to rounding."""
    from cp_measure.core.numba._zernike import enclosing_circles

    for labels, n, (want_c, want_r) in _circle_scenes():
        got_c, got_r = enclosing_circles(labels, n)
        np.testing.assert_array_equal(np.isnan(got_c), np.isnan(want_c))
        np.testing.assert_allclose(got_c, want_c, rtol=0, atol=1e-12)
        np.testing.assert_allclose(got_r, want_r, rtol=1e-12, atol=1e-12)


@requires_numba
def test_compiled_and_cached_kernels_agree(tmp_path):
    """Intent: results must not depend on whether numba compiled the kernel in this
    process or loaded it from its disk cache (fastmath ``contract`` made them
    differ). The first run compiles into an empty cache, the second loads it."""
    code = """
import sys
import centrosome.zernike
import numpy
from cp_measure.core.numba import _zernike
yy, xx = numpy.mgrid[:96, :96]
labels = numpy.zeros((96, 96), numpy.intp)
for k, (cy, cx, r) in enumerate([(20, 20, 15), (60, 30, 18), (40, 70, 22), (80, 80, 9)]):
    labels[(yy - cy) ** 2 + (xx - cx) ** 2 <= r * r] = k + 1
coeffs = _zernike.zernike_coeffs(centrosome.zernike.get_zernike_indexes(10))
rules = _zernike._run_rules(96, 5)
vr, vi, _, _ = _zernike._shape_sums(labels, *coeffs, *rules)
numpy.save(sys.argv[1], numpy.concatenate([vr, vi]))
"""
    # x86-64's generic CPU (as CI sets) has no FMA, so compile for the host CPU; and
    # compile at all, even when the parent run disables the JIT.
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith("NUMBA_CPU_") and k != "NUMBA_DISABLE_JIT"
    }
    env["NUMBA_CACHE_DIR"] = str(tmp_path / "cache")
    for run in ("compiled", "cached"):
        subprocess.run(
            [sys.executable, "-c", code, str(tmp_path / run)], env=env, check=True
        )
    np.testing.assert_array_equal(
        np.load(tmp_path / "compiled.npy"), np.load(tmp_path / "cached.npy")
    )
