"""Costes on both backends: CellProfiler fixtures, scale, scope and precision."""

import json
from pathlib import Path
import warnings

import numpy as np
import pytest
from conftest import assert_results_equal, forbid, record_warnings, requires_numba

from cp_measure.core import _costes_compat as compat
from cp_measure.core import measurecolocalization as cp

DATA = Path(__file__).parent / "data"
FIXTURES = json.loads((DATA / "costes_cellprofiler_reference.json").read_text())[
    "cases"
]
BOUNDARIES = json.loads((DATA / "costes_cellprofiler_boundaries.json").read_text())[
    "cases"
]
MODES = (cp.M_FASTER, cp.M_FAST, cp.M_ACCURATE)


def arrays(case):
    """The integer acquisition images of a fixture case."""
    dtype = np.uint8 if case["scale_max"] == 255 else np.uint16
    a = np.array(case["raw_first"], dtype=dtype).reshape(8, 16)
    b = np.array(case["raw_second"], dtype=dtype).reshape(8, 16)
    return a, b


def costes_images():
    """Two float32 objects on an 8-bit grid, with a background row."""
    random = np.random.default_rng(902)
    first = random.integers(1, 256, (8, 12)).astype(np.float32) / np.float32(255)
    second = random.integers(1, 256, first.shape).astype(np.float32) / np.float32(255)
    labels = np.ones(first.shape, np.int32)
    labels[:, 6:] = 2
    labels[0] = 0
    return first, second, labels


def mixed_status_objects():
    """One object per row: defined, constant, tied, all zero, near-constant and
    constant again, with label 4 missing, so the order of warnings shows."""
    rng = np.random.default_rng(13)
    rows = [
        (np.linspace(0.1, 0.9, 10), np.linspace(0.2, 0.8, 10) ** 2),
        (np.full(10, 0.1), np.linspace(0.1, 0.9, 10)),
        (np.array([2, 2, 4, 4, 0, 7, 5, 6, 0, 5]) / 255,
         np.array([4, 2, 6, 3, 1, 6, 8, 8, 8, 0]) / 255),
        (np.zeros(10), np.zeros(10)),
        tuple(0.1 + rng.random((2, 10)) * 1e-14),
        (np.full(10, 0.1), np.linspace(0.1, 0.9, 10)),
    ]  # fmt: skip
    a = np.array([r[0] for r in rows])
    b = np.array([r[1] for r in rows])
    masks = np.repeat(np.array([1, 2, 3, 5, 6, 7]), 10).reshape(a.shape)
    return a, b, masks


def fixture_id(case):
    return f"seed{case['seed']}-{case['scale_max']}-{case['mode']}"


def values(result):
    return np.array(list(result.values())).ravel()


# CellProfiler reference fixtures


@pytest.mark.parametrize("case", FIXTURES, ids=fixture_id)
def test_cellprofiler_thresholds(case, monkeypatch):
    if case["mode"] == cp.M_ACCURATE:  # visits every candidate
        forbid(monkeypatch, cp, "_costes_step_multiplier")
    a, b = arrays(case)
    scale, mode = case["scale_max"], case["mode"]
    x, y = a.astype(float) / scale, b.astype(float) / scale
    helper = cp.bisection_costes if mode == cp.M_FASTER else cp.linear_costes
    thresholds = helper(None, None, x.ravel(), y.ravel(), scale, mode)
    np.testing.assert_allclose(thresholds, case["thresholds"], rtol=1e-10, atol=1e-12)
    got = cp.get_correlation_costes_ind(
        x, y, np.ones(a.shape, bool), fast_costes=mode, scale_max=scale
    )
    np.testing.assert_allclose(values(got), case["fractions"], rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("case", FIXTURES, ids=fixture_id)
def test_cellprofiler_fractions(coloc, case):
    a, b = arrays(case)
    before = a.copy(), b.copy()
    masks = np.ones(a.shape, np.int32)
    kwargs = {"fast_costes": case["mode"]}
    integer = coloc.get_correlation_costes(a, b, masks, **kwargs)
    np.testing.assert_allclose(
        values(integer), case["fractions"], rtol=1e-10, atol=1e-12
    )
    scale = case["scale_max"]
    floating = coloc.get_correlation_costes(
        a / scale, b / scale, masks, scale_max=scale, **kwargs
    )
    assert_results_equal(floating, integer, rtol=1e-12)
    np.testing.assert_array_equal(a, before[0])
    np.testing.assert_array_equal(b, before[1])


@pytest.mark.parametrize("case", BOUNDARIES, ids=lambda c: f"{c['name']}-{c['scale_max']}-{c['mode']}")  # fmt: skip
def test_cellprofiler_boundary_thresholds(case):
    first, second = np.array(case["first"]), np.array(case["second"])
    helper = cp.bisection_costes if case["mode"] == cp.M_FASTER else cp.linear_costes
    thresholds, caught = record_warnings(
        helper, None, None, first, second, case["scale_max"], case["mode"]
    )
    assert not caught
    np.testing.assert_allclose(thresholds, case["thresholds"], rtol=1e-10, atol=1e-12)
    selected = (first < thresholds[0]) | (second < thresholds[1])
    assert selected.sum() == case["background_count"]


@pytest.mark.parametrize("case", BOUNDARIES, ids=lambda c: f"{c['name']}-{c['scale_max']}-{c['mode']}")  # fmt: skip
@pytest.mark.parametrize("api", ["mask", "labels", pytest.param("numba", marks=requires_numba)])  # fmt: skip
def test_cellprofiler_boundary_coefficients_are_not_vetoed(case, api):
    single = api == "mask"
    if api == "numba":
        from cp_measure.core.numba.measurecolocalization import get_correlation_costes

        function = get_correlation_costes
    else:
        function = (
            cp.get_correlation_costes_ind if single else cp.get_correlation_costes
        )
    first = np.array(case["first"]).reshape(1, -1)
    second = np.array(case["second"]).reshape(1, -1)
    masks = np.ones(first.shape, dtype=bool if single else np.int32)
    for array in (first, second, masks):
        array.setflags(write=False)
    result, caught = record_warnings(
        function,
        first,
        second,
        masks,
        scale_max=case["scale_max"],
        fast_costes=case["mode"],
    )
    expected = np.array([np.nan if x is None else x for x in case["fractions"]])
    np.testing.assert_allclose(values(result), expected, rtol=1e-12, atol=1e-12)
    if np.isnan(expected).any():
        # Label APIs count the objects per reason; the single-object API does not.
        count = "" if single else " for 1 object"
        reason = "zero above-threshold intensity denominator"
        message = f"Undefined Costes result{count}: {reason}"
        assert caught == [(RuntimeWarning, message)]
    else:
        assert not caught


def test_boundary_fixtures_cover_the_removed_vetoes():
    faster = [c for c in BOUNDARIES if c["mode"] == cp.M_FASTER]
    finite = [c for c in faster if None not in c["fractions"]]
    assert {0, 1, 2} <= {c["background_count"] for c in finite}
    assert any(c["background_constant"] and c["background_count"] >= 3 for c in finite)
    assert any(
        c["name"] == "no_nonnegative_candidate" and c["thresholds"][0] == 0
        for c in finite
    )


def test_no_nonnegative_candidate_keeps_cp_boundary_fallback(monkeypatch):
    case = next(
        c
        for c in BOUNDARIES
        if c["name"] == "no_nonnegative_candidate" and c["mode"] == cp.M_FASTER
    )
    original = cp._costes_background_correlation
    correlations = []

    def recording(*args):
        value, cacheable = original(*args)
        correlations.append(value)
        return value, cacheable

    monkeypatch.setattr(cp, "_costes_background_correlation", recording)
    first, second = np.array(case["first"]), np.array(case["second"])
    thresholds = cp.bisection_costes(None, None, first, second, case["scale_max"])
    assert correlations and all(r < 0 for r in correlations)
    assert thresholds[0] == 0
    np.testing.assert_allclose(thresholds, case["thresholds"])


@pytest.mark.parametrize("mode", MODES)
def test_small_background_keeps_finite_coefficients(coloc, mode):
    # Checked against CP 4.2.8: the final background has two pixels (Faster) or
    # one (Fast/Accurate), but the coefficients stay defined.
    first = np.array([[2, 3, 10, 12, 20, 30, 31, 34]]) / 255
    second = np.array([[4, 7, 9, 16, 17, 33, 28, 39]]) / 255
    result, caught = record_warnings(
        coloc.get_correlation_costes,
        first,
        second,
        np.ones(first.shape, int),
        scale_max=255,
        fast_costes=mode,
    )
    expected = [1.0, 1.0 if mode == cp.M_FASTER else 149 / 153]
    np.testing.assert_allclose(values(result), expected)
    assert not caught


@pytest.mark.parametrize("mode", MODES)
def test_no_candidate_fallback_still_checks_denominators(coloc, mode):
    first = np.array([[25, 19, 15, 8, 9, 2, 3, 1]]) / 255
    second = np.array([[6, 24, 19, 27, 15, 18, 29, 22]]) / 255
    result, caught = record_warnings(
        coloc.get_correlation_costes,
        first,
        second,
        np.ones(first.shape, int),
        scale_max=255,
        fast_costes=mode,
    )
    if mode == cp.M_FASTER:
        np.testing.assert_allclose(values(result), [3 / 82, 1.0])
        assert not caught
    else:
        assert np.isnan(values(result)).all()
        assert len(caught) == 1
        assert "zero above-threshold intensity denominator" in caught[0][1]


@pytest.mark.parametrize(
    "cutoff, at_or_below, above", [(0.25, 1, 2), (0.35, 2, 5), (0.45, 5, 10)]
)
@pytest.mark.parametrize("side", [-1, 0, 1], ids=["below", "exact", "above"])
def test_fast_linear_step_boundaries(cutoff, at_or_below, above, side):
    correlation = cutoff if side == 0 else np.nextafter(cutoff, side * np.inf)
    expected = above if side > 0 else at_or_below
    assert cp._costes_step_multiplier(correlation) == expected


# Scale normalization (#113)


def pad(image, value):
    return np.pad(image, 1, constant_values=value)


@pytest.mark.parametrize("mode", MODES)
def test_equivalent_normalizations_give_identical_results(coloc, mode):
    # Reduced from #113: round-off alone changed finite coefficients from (0, 0)
    # to about (0.503, 0.123).
    a = np.array([43, 85, 88, 36, 90, 36, 61, 81, 89, 88, 79, 79, 48, 54], np.uint8)
    b = np.array([8, 8, 8, 8, 9, 9, 8, 8, 9, 9, 9, 9, 9, 10], np.uint8)
    a, b = a.reshape(2, 7), b.reshape(2, 7)
    masks = np.ones(a.shape, int)
    expected = coloc.get_correlation_costes(a, b, masks, fast_costes=mode)
    assert np.isfinite(values(expected)).all()
    for first, second in ((a / 255, b / 255), (a * (1.0 / 255), b * (1.0 / 255))):
        first.setflags(write=False)
        second.setflags(write=False)
        kwargs = {"scale_max": 255, "fast_costes": mode}
        got = coloc.get_correlation_costes(first, second, masks, **kwargs)
        assert_results_equal(got, expected)
        # Off-grid, nonfinite and out-of-range pixels outside the objects neither
        # disable the normalization nor count.
        padded = coloc.get_correlation_costes(
            pad(first, 0.123456), pad(second, np.nan), pad(masks, 0), **kwargs
        )
        assert_results_equal(padded, expected)
        padded = coloc.get_correlation_costes(
            pad(first, 999), pad(second, 0.5), pad(masks, 0), **kwargs
        )
        assert_results_equal(padded, expected)
    single = cp.get_correlation_costes_ind(
        pad(a / 255, np.nan), pad(b / 255, 999), pad(masks, 0) > 0, **kwargs
    )
    np.testing.assert_array_equal(list(single.values()), values(expected))


@pytest.mark.parametrize("scale", [255, 4095, 65535, 2**32 - 1])
def test_float_grid_normalization_matches_integer_division(scale):
    levels = np.array([0, 1, 33, 61, scale // 3, scale // 2, scale - 1, scale])
    divided = levels / scale
    multiplied = levels * (1.0 / scale)
    multiplied.setflags(write=False)
    np.testing.assert_array_equal(cp._canonical_costes_pixels(divided, scale), divided)
    np.testing.assert_array_equal(
        cp._canonical_costes_pixels(multiplied, scale), divided
    )


def test_float_grid_normalization_does_not_round_other_values():
    # Even the next float beyond both encodings is not an exact encoding match.
    nearby = np.nextafter(max(43 / 255, 43 * (1.0 / 255)), np.inf)
    pixels = np.array(
        [0.123456, nearby, 1e-320, -0.1, 1.1, np.finfo(float).max, np.nan, np.inf, -np.inf]
    )  # fmt: skip
    before = pixels.copy()
    pixels.setflags(write=False)
    with np.errstate(all="raise"):
        got = cp._canonical_costes_pixels(pixels, 255)
    np.testing.assert_array_equal(got, before)


@pytest.mark.parametrize("scale", [2, 4095, 2**32 - 1])
def test_lower_bit_depth_grids(coloc, scale):
    a, b = arrays(FIXTURES[0])
    if scale == 2:
        a, b = a % 3, b % 3
    elif scale == 4095:  # 8-bit values in a 16-bit container
        a, b = a.astype(np.uint16) * 16, b.astype(np.uint16) * 16
    integer = coloc.get_correlation_costes(a, b, np.ones(a.shape, int), scale_max=scale)
    floating = coloc.get_correlation_costes(
        a / scale, b / scale, np.ones(a.shape, int), scale_max=scale
    )
    assert_results_equal(floating, integer, rtol=1e-12)


# Validation


def _validation_case(case):
    first, second, labels = costes_images()
    kwargs = {"scale_max": 255}
    if case == "shape":
        second = second[:, :-1]
    elif case == "float labels":
        labels = labels.astype(float)
    elif case == "bool labels":
        labels = labels.astype(bool)
    elif case == "negative label":
        labels[1, 0] = -1
    elif case == "no scale":
        del kwargs["scale_max"]
    elif case == "above 1":
        first[1, 0] = 1.1
    elif case == "below 0":
        first[1, 0] = -0.1
    elif case == "inf":
        first[1, 0] = np.inf
    elif case == "float16":
        first = first.astype(np.float16)
    elif case == "mode":
        kwargs["fast_costes"] = "typo"
    elif case == "batch of one shape":
        first, second = [first, first], [second, second]
    elif case == "empty batch":
        first, second, labels, kwargs = [], [], [], {}
    elif case == "float batch without scale":
        first, second, labels = [first] * 3, [second] * 3, [labels] * 3
        del kwargs["scale_max"]
    return (first, second, labels), kwargs


# Non-finite pixels, negative labels and float16 raise only in input precision.
INVALID = [
    ("shape", "same shape", ("float64", "input")),
    ("float labels", None, ("float64", "input")),
    ("bool labels", "integer", ("float64", "input")),
    ("negative label", None, ("input",)),
    ("no scale", "explicit scale_max", ("float64", "input")),
    ("above 1", "normalized pixels", ("float64", "input")),
    ("below 0", "normalized pixels", ("float64", "input")),
    ("inf", None, ("input",)),
    ("float16", None, ("input",)),
    ("mode", "mode", ("float64", "input")),
    ("batch of one shape", "matching", ("float64", "input")),
    ("empty batch", "at least one image", ("float64", "input")),
    ("float batch without scale", "scale_max", ("float64", "input")),
]


@pytest.mark.parametrize(
    "case, match, precision",
    [(case, match, p) for case, match, precisions in INVALID for p in precisions],
)
def test_invalid_inputs_are_rejected(coloc, case, match, precision):
    args, kwargs = _validation_case(case)
    with pytest.raises(ValueError, match=match):
        coloc.get_correlation_costes(*args, precision=precision, **kwargs)


@pytest.mark.parametrize("scale", [None, 0, 1, -1, True, 255.0, np.nan, np.inf, 2**32])
def test_invalid_scale_max_is_rejected(coloc, scale):
    a = np.arange(8).reshape(2, 4) / 8
    with pytest.raises(ValueError, match="scale_max"):
        coloc.get_correlation_costes(a, a, np.ones(a.shape, int), scale_max=scale)


@pytest.mark.parametrize(
    "option, bad",
    [("precision", v) for v in ("float32", "invalid", True, 1, None)]
    + [("scope", v) for v in ("invalid", "", None)],
)
def test_invalid_options_are_rejected(coloc, option, bad):
    with pytest.raises(ValueError, match=option):
        coloc.get_correlation_costes(*costes_images(), scale_max=255, **{option: bad})


def test_single_mask_api_validation():
    a = np.array([0.1, 0.2, 0.4, 0.7])
    with pytest.raises(ValueError, match="same shape"):
        cp.get_correlation_costes_ind(a, a[:3], np.ones(4, bool), scale_max=255)
    with pytest.raises(ValueError, match="boolean"):
        cp.get_correlation_costes_ind(a, a, np.ones(4, int), scale_max=255)
    with pytest.raises(ValueError, match="explicit scale_max"):
        cp.get_correlation_costes_ind(a, a, np.ones(4, bool))
    with pytest.raises(ValueError, match="mode"):
        cp.get_correlation_costes_ind(
            a, a, np.ones(4, bool), scale_max=255, fast_costes="typo"
        )


# Undefined results


@pytest.mark.parametrize(
    "a, b",
    [
        (np.zeros(8), np.zeros(8)),
        (np.ones(8) / 2, np.arange(8) / 8),
        (np.arange(2) / 2, np.arange(2) / 2),
        (np.array([0.0, 0.1, np.nan, 0.8]), np.arange(4) / 4),
        (np.array([0.0, 0.1, np.inf, 0.8]), np.arange(4) / 4),
        (np.array([0.1, 0.1, 0.9, 0.9]), np.array([0.1, 0.9, 0.1, 0.9])),
    ],
    ids=["zero", "constant", "two pixels", "nan", "inf", "no covariance"],
)
@pytest.mark.parametrize("mode", MODES)
def test_undefined_signal_warns_and_returns_nan(a, b, mode):
    with pytest.warns(RuntimeWarning, match="^Undefined Costes result:") as recorded:
        result = cp.get_correlation_costes_ind(
            a, b, np.ones(a.shape, bool), scale_max=255, fast_costes=mode
        )
    assert all(w.category is RuntimeWarning for w in recorded)
    assert np.isnan(values(result)).all()


def test_constant_background_warns_only_undefined_costes(coloc):
    # A constant search background must not reach SciPy's constant-input warning.
    a = np.r_[np.zeros(12), np.arange(1, 7)].reshape(3, 6) / 10
    b = np.r_[np.zeros(12), [1, 3, 2, 5, 4, 6]].reshape(3, 6) / 10
    _, caught = record_warnings(
        coloc.get_correlation_costes, a, b, np.ones(a.shape, int), scale_max=255
    )
    assert all(
        category is RuntimeWarning and message.startswith("Undefined Costes result")
        for category, message in caught
    )


@pytest.mark.parametrize("scope", ["object", "image"])
def test_undefined_warnings_are_summarized_per_image(coloc, scope):
    """One RuntimeWarning per reason and image, with the number of objects, in the
    order the reasons first occur."""
    a, b, masks = mixed_status_objects()
    # labels 1, 2, 5 and 7 remain: defined, constant, all zero, constant
    masks = np.where(np.isin(masks, [3, 6]), 0, masks)
    result, caught = record_warnings(
        coloc.get_correlation_costes, [a, a], [b, b], [masks, masks], scale_max=255
    )
    image = [
        "Undefined Costes result for 2 objects: constant channel in the regression subset",
        "Undefined Costes result for 3 objects: missing or empty object label",
        "Undefined Costes result for 1 object: fewer than three nonzero paired pixels",
    ]
    assert caught == [(RuntimeWarning, message) for message in image * 2]
    for item in result:
        assert np.isfinite(item["Correlation_Costes_1"][0])
        assert np.isnan(item["Correlation_Costes_1"][1:]).all()


@pytest.mark.parametrize("mode", MODES)
def test_input_precision_missing_and_single_pixel_labels(coloc, mode):
    first, second, labels = costes_images()
    labels[labels == 2] = 3
    labels[0, 0] = 4
    with pytest.warns(RuntimeWarning) as recorded:
        result = coloc.get_correlation_costes(
            first, second, labels, scale_max=255, precision="input", fast_costes=mode
        )
    assert any("missing or empty" in str(w.message) for w in recorded)
    assert any("fewer than two" in str(w.message) for w in recorded)
    for array in result.values():
        assert array.shape == (4,)
        assert np.isnan(array[[1, 3]]).all()


@pytest.mark.parametrize("case", ["empty", "zero", "nan", "gap"])
def test_image_scope_input_precision_boundaries(coloc, case, monkeypatch):
    first, second, labels = costes_images()
    if case == "empty":
        labels[:] = 0
    elif case == "zero":
        first[:] = second[:] = 0
    elif case == "nan":
        first[:] = np.nan
    else:
        if coloc is not cp:
            pytest.skip("numba measures this setting compiled")
        labels[labels == 2] = 3
        monkeypatch.setattr(compat, "_thresholds", lambda *args: (0.0, 0.0))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        result = coloc.get_correlation_costes(
            first, second, labels, scale_max=255, precision="input", scope="image"
        )
    expected = {"empty": [], "zero": [0, 0], "nan": [np.nan] * 2, "gap": [1, np.nan, 1]}
    for array in result.values():
        assert array.dtype == np.float64
        np.testing.assert_array_equal(array, expected[case])


@pytest.mark.parametrize("case", ["empty", "constant", "nan", "gap"])
def test_image_scope_default_precision_boundaries(coloc, case):
    first, second, labels = costes_images()
    if case == "empty":
        labels[:] = 0
    elif case == "constant":
        first[:] = 0.5
    elif case == "nan":
        first[0, 0] = np.nan
    else:
        labels[labels == 2] = 3
    result, caught = record_warnings(
        coloc.get_correlation_costes,
        first,
        second,
        labels,
        scale_max=255,
        scope="image",
    )
    for array in result.values():
        if case == "empty":
            assert array.shape == (0,) and not caught
        elif case == "gap":
            assert array.shape == (3,) and np.isnan(array[1])
        else:
            assert np.isnan(array).all() and len(caught) == 1


# Scope and precision


@pytest.mark.parametrize(
    "precision, scope, dtype",
    [
        ("float64", "object", np.float32),
        ("float64", "image", np.float32),
        ("input", "object", np.float32),
        ("input", "image", np.float32),
        ("input", "image", np.float64),
        ("input", "image", np.uint16),
    ],
)
def test_threshold_search_input_and_coefficient_formula(
    monkeypatch, precision, scope, dtype
):
    """Thresholds come from each object's pixels or the whole image (background
    included) at the selected precision; coefficients apply them per object."""
    first, second, labels = costes_images()
    if dtype == np.uint16:
        first, second = (np.rint(x * 255).astype(dtype) for x in (first, second))
        pixels = tuple(x.astype(np.float32) / np.float32(255) for x in (first, second))
    else:
        first, second = first.astype(dtype), second.astype(dtype)
        pixels = first, second
    if precision == "float64":
        # float32 k/255 pixels are snapped to the exact grid level k/255.
        pixels = tuple(np.rint(x.astype(np.float64) * 255) / 255 for x in pixels)
    originals = [x.copy() for x in (first, second, labels)]
    searched = []

    def thresholds(actual_first, actual_second, scale, mode):
        assert (scale, mode) == (255, cp.M_FASTER)
        for actual, wanted in zip((actual_first, actual_second), pixels):
            assert actual.dtype == wanted.dtype
        if scope == "image":
            np.testing.assert_array_equal(actual_first, pixels[0].ravel())
            np.testing.assert_array_equal(actual_second, pixels[1].ravel())
        searched.append(actual_first.size)
        return (0.5, 0.5) if precision == "input" else (0.5, 0.5, None)

    monkeypatch.setattr(compat, "_thresholds", thresholds)
    monkeypatch.setattr(cp, "_bisection_search", thresholds)
    result = cp.get_correlation_costes(
        first, second, labels, scale_max=255, precision=precision, scope=scope
    )
    sizes = [np.count_nonzero(labels == label) for label in (1, 2)]
    assert searched == ([first.size] if scope == "image" else sizes)
    combined = (pixels[0] >= 0.5) & (pixels[1] >= 0.5)
    for direction, channel in enumerate(pixels, 1):
        expected = [
            channel[combined & (labels == label)].sum(dtype=np.float64)
            / channel[(channel >= 0.5) & (labels == label)].sum(dtype=np.float64)
            for label in (1, 2)
        ]
        np.testing.assert_array_equal(
            result[f"Correlation_Costes_{direction}"], expected
        )
    for actual, original in zip((first, second, labels), originals):
        np.testing.assert_array_equal(actual, original)


def tied_identical_channels():
    """Two 80-pixel objects (enough for numba's grid search) whose channels are
    identical, each holding every level of a 1/16 grid five times.

    Every fitted threshold falls on a pixel: the grid steps are exact in binary,
    so even the linear search's accumulated thresholds stay on the grid.
    """
    levels = np.repeat(np.arange(1, 17, dtype=np.float32), 5) / np.float32(16)
    first = np.stack([levels, np.random.default_rng(0).permutation(levels)])
    labels = np.repeat(np.array([[1], [2]], np.int32), levels.size, axis=1)
    return first, first.copy(), labels


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("precision", ["float64", "input"])
@pytest.mark.parametrize("scope", ["object", "image"])
def test_joint_numerator_includes_pixels_on_the_thresholds(
    coloc, scope, precision, mode
):
    # CellProfiler f4f7a371 selects the joint numerator with `>=` in both channels,
    # like the denominators. With identical channels the thresholds are equal, so
    # numerator and denominator select the same pixels: every coefficient is 1.
    # A strict `>` drops the pixels on the threshold and gives less than 1.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # SciPy warns on a constant background
        result = coloc.get_correlation_costes(
            *tied_identical_channels(),
            scale_max=16,
            scope=scope,
            precision=precision,
            fast_costes=mode,
        )
    for values in result.values():
        np.testing.assert_array_equal(values, [1.0, 1.0])


def test_threshold_scalar_keeps_float32_rounding():
    pixels = np.array([0.5], dtype=np.float32)
    threshold = np.float64(0.5) - 1e-9
    assert compat._threshold_scalar(pixels, threshold) == np.float32(0.5)
    assert not (pixels > compat._threshold_scalar(pixels, threshold)).any()


def test_default_options_are_object_scope_float64(coloc):
    images = costes_images()
    expected = coloc.get_correlation_costes(*images, scale_max=255)
    actual = coloc.get_correlation_costes(
        *images, scale_max=255, precision="float64", scope="object", scipy_ties=False
    )
    assert_results_equal(actual, expected)


@pytest.mark.parametrize("scope", ["object", "image"])
def test_input_precision_ignores_tie_flag(coloc, scope):
    images = costes_images()
    kwargs = {"scale_max": 255, "precision": "input", "scope": scope}
    expected = cp.get_correlation_costes(*images, **kwargs)
    for ties in (False, True):
        actual = coloc.get_correlation_costes(*images, scipy_ties=ties, **kwargs)
        assert_results_equal(actual, expected)


@pytest.mark.parametrize("precision", ["float64", "input"])
def test_background_changes_only_image_scope(coloc, precision):
    first, second, labels = costes_images()
    changed = first.copy()
    changed[labels == 0] = 0
    for scope in ("object", "image"):
        kwargs = {"scale_max": 255, "precision": precision, "scope": scope}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            before = coloc.get_correlation_costes(first, second, labels, **kwargs)
            after = coloc.get_correlation_costes(changed, second, labels, **kwargs)
        equal = [
            np.array_equal(before[key], after[key], equal_nan=True) for key in before
        ]
        assert not all(equal) if scope == "image" else all(equal)


@pytest.mark.parametrize("scope", ["object", "image"])
@pytest.mark.parametrize("precision", ["float64", "input"])
def test_batch_equals_single_calls(coloc, scope, precision):
    first, second, labels = costes_images()
    kwargs = {"scale_max": 255, "precision": precision, "scope": scope}
    single = coloc.get_correlation_costes(first, second, labels, **kwargs)
    batch = coloc.get_correlation_costes(
        [first, first], [second, second], [labels, labels], **kwargs
    )
    for result in batch:
        assert_results_equal(result, single)
