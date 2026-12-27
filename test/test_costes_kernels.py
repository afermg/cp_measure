"""Costes search internals that no public input reaches reliably."""

import warnings

import numpy as np
import pytest
import scipy.stats
from conftest import assert_results_equal, record_warnings, requires_jit, requires_numba

from cp_measure.core import _costes_compat as compat
from cp_measure.core import measurecolocalization as ref


def _obj(seed, n=200):
    """A correlated float object in [0, 1]."""
    rng = np.random.default_rng(seed)
    fi = rng.random(n)
    si = np.clip(0.7 * fi + 0.3 * rng.random(n), 0.0, 1.0)
    return fi, si


def _grid_obj(seed, n, scale):
    """Quantized grid object with ties, zeros and a positive or negative slope."""
    rng = np.random.default_rng(seed)
    base = rng.gamma(2.0, 0.1 * scale, n)
    rho = rng.choice([-0.5, 0.3, 0.7, 1.0])
    x = base + rng.normal(0, 0.05 * scale, n)
    y = rho * base + 0.05 * scale + rng.normal(0, 0.05 * scale, n)
    x[rng.random(n) < 0.2] = 0
    fi = np.clip(np.rint(x), 0, scale) / scale
    si = np.clip(np.rint(y), 0, scale) / scale
    return fi, si


def _borderline_obj(kind, seed):
    rng = np.random.default_rng(seed)
    n = 400
    if kind == "near_constant":
        # Background varies at ~1e-14, around SciPy's near-constant diagnostic.
        fi = 0.5 + rng.normal(0, 1e-14, n)
        si = 0.4 + rng.normal(0, 1e-14, n)
        hot = rng.random(n) < 0.3
        fi[hot] = rng.uniform(0.6, 1.0, hot.sum())
        si[hot] = fi[hot] - 0.1
    else:
        # Exactly uncorrelated lattice: r == 0 for the full background.
        g = np.linspace(0.05, 0.45, 20)
        fi, si = (v.ravel() for v in np.meshgrid(g, g))
        hot = np.linspace(0.6, 1.0, 40)
        fi = np.concatenate([fi, hot])
        si = np.concatenate([si, hot - 0.05])
    return np.clip(fi, 0, 1), np.clip(si, 0, 1)


def _regression(fi, si):
    from cp_measure.core.numba._costes import SEARCHED, _object_regression
    from cp_measure.primitives._segment_numba import numpy_sum_chunk

    buf = np.empty((2, fi.size))
    status, a, b = _object_regression(fi, si, 0, fi.size, numpy_sum_chunk(), buf)
    assert status == SEARCHED
    return a, b


def _same_decisions(actual, expected, cutoffs):
    if not np.isfinite(expected):
        assert actual == expected or (np.isnan(actual) and np.isnan(expected))
    else:
        assert np.isfinite(actual)
        for cutoff in cutoffs:
            assert (actual < cutoff) == (expected < cutoff)
            assert (actual <= cutoff) == (expected <= cutoff)


# NumPy background statistic: SciPy's Pearson r, decisions and warnings


@pytest.mark.parametrize("size", [2, 7, 4096])
@pytest.mark.parametrize(
    "kind", ["random", "correlated", "near_constant", "tiny", "tied"]
)
def test_background_statistic_matches_scipy(size, kind):
    rng = np.random.default_rng(9123 + size)
    x, y = rng.random((2, size))
    if kind == "correlated":
        y = 0.8 * x + 0.2 * y
    elif kind == "near_constant":
        x, y = 0.5 + x * 1e-15, 0.2 + y * 1e-15
    elif kind == "tiny":
        x, y = x * 1e-300, y * 1e-300
    elif kind == "tied":
        x, y = np.round(x * 5), np.round(y * 5)
    expected, expected_warnings = record_warnings(
        lambda: scipy.stats.pearsonr(x, y).statistic if np.ptp(x) and np.ptp(y) else np.nan
    )  # fmt: skip
    (actual, cacheable), caught = record_warnings(
        ref._costes_background_correlation, x, y, np.ones(size, bool)
    )
    if size == 2 or kind in ("near_constant", "tiny"):
        assert not cacheable
    elif kind == "random":
        assert cacheable
    np.testing.assert_allclose(actual, expected, rtol=1e-13, atol=1e-15, equal_nan=True)
    assert caught == expected_warnings


@pytest.mark.parametrize("boundary", [0.0, 0.25, 0.35, 0.45])
@pytest.mark.parametrize("offset", [-1e-14, 0, 1e-14])
def test_background_statistic_decisions_are_exact(boundary, offset):
    x = np.array([-1.0, -1.0, 1.0, 1.0])
    orthogonal = np.array([-1.0, 1.0, -1.0, 1.0])
    r = boundary + offset
    y = r * x + np.sqrt(1 - r * r) * orthogonal
    x, y = x * 0.1 + 0.5, y * 0.1 + 0.5
    actual, cacheable = ref._costes_background_correlation(x, y, np.ones(4, bool))
    assert actual == scipy.stats.pearsonr(x, y).statistic
    assert not cacheable


def test_background_statistic_subsets():
    x = np.array([0.0, 0.0, 0.5, 1.0])
    y = np.array([0.0, 1.0, 0.2, 0.0])
    for selected in ([0, 0, 0, 0], [1, 0, 0, 0], [1, 1, 0, 0]):
        actual, cacheable = ref._costes_background_correlation(
            x, y, np.array(selected, bool)
        )
        assert np.isnan(actual) and not cacheable
    selected = np.array([0, 1, 1, 1], bool)
    actual, _ = ref._costes_background_correlation(x, y, selected)
    assert actual == pytest.approx(scipy.stats.pearsonr(x[selected], y[selected])[0])
    # Two pairs are exactly (anti)correlated, and never cached.
    for second, expected in (([0.1, 0.4], 1.0), ([0.4, 0.1], -1.0)):
        two = np.array([0.2, 0.3]), np.array(second), np.ones(2, bool)
        assert ref._costes_background_correlation(*two) == (expected, False)


@pytest.mark.parametrize(
    "scene", ["random", "positive", "negative", "negative_low", "tied"]
)
def test_search_cache_preserves_uncached_thresholds(monkeypatch, scene):
    rng = np.random.default_rng(419)
    first, second = rng.random((2, 64))
    if scene == "positive":
        second = 0.7 * first + 0.3 * second
    elif scene in ("negative", "negative_low"):
        second = 0.8 - 0.6 * first + 0.05 * second
        if scene == "negative_low":
            first *= 0.4  # Initial probes use the slice(None) full-input sentinel.
    elif scene == "tied":
        first, second = np.round(first * 5) / 5, np.round(second * 5) / 5

    original = ref._costes_background_correlation
    calls = {"cached": 0, "uncached": 0}

    def cached(*args):
        calls["cached"] += 1
        return original(*args)

    def uncached(*args):
        calls["uncached"] += 1
        return original(*args)[0], False

    monkeypatch.setattr(ref, "_costes_background_correlation", cached)
    actual = record_warnings(ref._bisection_search, first, second, 255, "Faster")
    monkeypatch.setattr(ref, "_costes_background_correlation", uncached)
    expected = record_warnings(ref._bisection_search, first, second, 255, "Faster")
    np.testing.assert_array_equal(actual[0][:2], expected[0][:2])
    assert actual[0][2] == expected[0][2]
    assert actual[1] == expected[1]
    assert calls["cached"] <= calls["uncached"]
    if scene == "negative_low":
        assert calls["cached"] < calls["uncached"]


# Numba regression line and exact searches


@requires_numba
@pytest.mark.parametrize("n", [200, 9000])
def test_regression_line_equals_numpy_bitwise(n):
    """#118: the line decides which pixels count, past NumPy's 8192 chunking."""
    from cp_measure.core.numba._costes import SEARCHED, _object_regression
    from cp_measure.primitives._segment_numba import numpy_sum_chunk

    fi, si = _obj(0, n=n)
    fi[::7] = 0.0  # some pixels drop out of the nonzero subset
    si[::7] = 0.0
    buf = np.empty((2, fi.size))
    status, a, b = _object_regression(fi, si, 0, fi.size, numpy_sum_chunk(), buf)
    assert status == SEARCHED
    nz = (fi > 0) | (si > 0)
    fz, sz = fi[nz], si[nz]
    xvar = np.var(fz, axis=0, ddof=1)
    yvar = np.var(sz, axis=0, ddof=1)
    zvar = np.var(fz + sz, axis=0, ddof=1)
    covar = 0.5 * (zvar - (xvar + yvar))
    num = (yvar - xvar) + np.sqrt((yvar - xvar) * (yvar - xvar) + 4 * (covar * covar))
    a_ref = num / (2 * covar)
    b_ref = np.mean(sz, axis=0) - a_ref * np.mean(fz, axis=0)
    assert (a, b) == (a_ref, b_ref)


@requires_numba
def test_background_pearson_matches_scipy():
    from cp_measure.core.numba._costes import _FAST_CUTOFFS, _pearson_combt

    fi, si = _obj(0)
    got = _pearson_combt(fi, si, 0, fi.size, 0.4, 0.35, _FAST_CUTOFFS, True)
    combt = (fi < 0.4) | (si < 0.35)
    np.testing.assert_allclose(
        got, scipy.stats.pearsonr(fi[combt], si[combt])[0], rtol=1e-9, atol=1e-12
    )
    got = _pearson_combt(fi, si, 0, fi.size, np.inf, np.inf, _FAST_CUTOFFS, True)
    np.testing.assert_allclose(got, scipy.stats.pearsonr(fi, si)[0], rtol=1e-9)
    # Two pairs are exactly (anti)correlated.
    for second, expected in (([0.1, 0.4], 1.0), ([0.4, 0.1], -1.0)):
        first, second = np.array([0.2, 0.3]), np.array(second)
        assert _pearson_combt(first, second, 0, 2, np.inf, np.inf, np.zeros(0), True) == expected  # fmt: skip


@requires_numba
@pytest.mark.parametrize("mode", ["Fast", "Accurate"])
def test_linear_long_walk_equals_numpy(mode):
    """A 12-bit search far longer than _SWEEP_AFTER steps finishes on the
    prefix-sum path with NumPy's thresholds."""
    from cp_measure.core.numba._costes import _SWEEP_AFTER, _linear

    scale = 4095
    fi, si = _obj(0, n=1500)
    fi, si = np.round(fi * scale) / scale, np.round(si * scale) / scale
    a, b = _regression(fi, si)
    got = _linear(fi, si, 0, fi.size, a, b, float(scale), mode == "Accurate", True)
    want = ref.linear_costes(fi, si, fi, si, scale, fast_costes=mode)
    assert (max(fi.max(), si.max()) - got[0]) * scale > 2 * _SWEEP_AFTER
    np.testing.assert_array_equal(got[:2], want)


@requires_numba
@pytest.mark.parametrize("n", [50, 800, 5000])
def test_bisection_equals_numpy_on_16bit_objects(n):
    """Steps answered from one-pass moments fall back to the exact kernel near a
    decision, so the thresholds and coefficients equal NumPy's exactly. A threshold
    can move without moving a pixel, so the thresholds are checked themselves."""
    from cp_measure.core.numba import _costes
    from cp_measure.core.numba.measurecolocalization import get_correlation_costes

    scale = 65535
    fi, si = _obj(n, n=n)
    fi, si = np.round(fi * scale) / scale, np.round(si * scale) / scale
    state = _costes._bisection_state(*_regression(fi, si), float(scale))
    totals = _costes._moment_totals(fi, si, 0, fi.size)
    code = _costes._bisection_steps(
        fi, si, 0, fi.size, float(scale), state, totals, True
    )
    assert code == _costes.STEPS_DONE
    np.testing.assert_array_equal(
        _costes._bisection_end(float(scale), state),
        ref.bisection_costes(fi, si, fi, si, scale),
    )
    args = fi[None], si[None], np.ones((1, n), int)
    expected = ref.get_correlation_costes(*args, scale_max=scale)
    actual = get_correlation_costes(*args, scale_max=scale)
    for key in expected:
        np.testing.assert_array_equal(actual[key], expected[key])


@requires_numba
def test_bisection_ignores_linear_step_cutoffs():
    """r is exactly 0.25 here, a Fast-mode step point that bisection never branches
    on, so Faster mode measures the object instead of replaying NumPy."""
    from cp_measure.core.numba._costes import REPLAY, costes_faster
    from cp_measure.primitives._segment_numba import numpy_sum_chunk

    fi = np.array([3, 5, 4, 5, 3, 6, 6, 6, 6, 4]) / 255
    si = np.array([5, 5, 3, 5, 4, 5, 4, 3, 6, 2]) / 255
    c1, c2, status, _ = costes_faster(
        fi.copy(), si.copy(), np.array([0, 10]), 255.0, True, numpy_sum_chunk()
    )
    assert status[0] != REPLAY
    expected = ref.get_correlation_costes(
        fi[None], si[None], np.ones((1, 10), int), scale_max=255
    )
    assert [c1[0], c2[0]] == [v[0] for v in expected.values()]


# Fast paths (sorted sweep, sorted bins, one-pass moments) against the exact scan


def _plain_line(fi, si):
    """The regression line over the pixels nonzero in either channel."""
    nonzero = (fi > 0) | (si > 0)
    fz, sz = fi[nonzero], si[nonzero]
    xvar, yvar = np.var(fz, ddof=1), np.var(sz, ddof=1)
    covar = 0.5 * (np.var(fz + sz, ddof=1) - (xvar + yvar))
    num = (yvar - xvar) + np.sqrt((yvar - xvar) * (yvar - xvar) + 4 * (covar * covar))
    a = num / (2 * covar)
    return a, np.mean(sz) - a * np.mean(fz)


def _plain_bisection(fi, si, a, b, scale, round1=False, round2=False):
    """``bisection_costes`` as the NumPy backend defines it, with one Pearson pass
    per candidate: the thresholds one step below the last candidate whose
    background has r >= 0. A float32 channel compares against the float32-rounded
    threshold (``round1``/``round2``), as in CellProfiler."""

    def thresholds(step):
        thr_fi = step / scale
        thr_si = a * thr_fi + b
        return (
            float(np.float32(thr_fi)) if round1 else thr_fi,
            float(np.float32(thr_si)) if round2 else thr_si,
        )

    left, right, valid, last = 1.0, float(scale), 1.0, 0.0
    mid = (right - left) // (6 / 5) + left
    while last != mid:
        thr_fi, thr_si = thresholds(mid)
        background = (fi < thr_fi) | (si < thr_si)
        x, y = fi[background], si[background]
        if x.size <= 2:
            left = mid - 1
        elif np.ptp(x) and np.ptp(y):  # a constant background keeps the bounds
            if scipy.stats.pearsonr(x, y).statistic < 0:
                left = mid - 1
            else:
                right, valid = mid + 1, mid
        last = mid
        mid = (right - left) // (6 / 5 if right - left > 6 else 2) + left
    return thresholds(valid - 1)


def _plain_coefficients(fi, si, thr_fi, thr_si):
    """The coefficients at given thresholds; undefined with no intensity above one."""
    tot_fi, tot_si = fi[fi >= thr_fi].sum(), si[si >= thr_si].sum()
    if tot_fi <= 0 or tot_si <= 0:
        return np.nan, np.nan
    both = (fi >= thr_fi) & (si >= thr_si)
    return fi[both].sum() / tot_fi, si[both].sum() / tot_si


def _signal_on_noise(rng, n):
    """Uncorrelated dim pixels and correlated bright ones: the background's r
    changes sign at an inner threshold, where single pixels decide a step."""
    x, y = 0.4 * rng.random(n), 0.4 * rng.random(n)
    hot = rng.random(n) < 0.3
    x[hot] = rng.uniform(0.5, 1.0, hot.sum())
    y[hot] = x[hot] - 0.1 * rng.random(hot.sum())
    return x, y


def _search_objects(scale):
    """Valid objects on both sides of the 64 pixel cut and, at the 16-bit scale, of
    the bin cap: on-grid levels with a positive slope, with zeros in both channels,
    a negative slope and saturation, off-grid floats, and two whose search SciPy
    must decide."""
    rng = np.random.default_rng(scale)
    objects = [_borderline_obj("zero_r", 0), _borderline_obj("near_constant", 0)]
    for kind in range(5):
        capped = kind == 0 and scale == 65535
        for n in (20, 63, 64, 65, 300, 5000) + (140000,) * capped:
            x, y = _signal_on_noise(rng, n)
            if kind == 1:
                x[::5] = y[::5] = 0
            elif kind == 2:
                y = 1 - y
            elif kind == 3:
                x, y = np.minimum(1.6 * x, 1), np.minimum(1.4 * y, 1)
            if kind < 4:
                x, y = np.rint(x * scale) / scale, np.rint(y * scale) / scale
            objects.append((x, y))
    return objects


# The bins serve every scale: 2**21 and 2**32 - 1 (uint32) are above 2**20, where
# v0.5.0 stopped using its grid.
SCALES = [255, 4095, 65535, 2**21, 2**32 - 1]


@requires_numba
@pytest.mark.parametrize("scale", SCALES)
def test_object_search_equals_plain_bisection(scale):
    """Line, thresholds and coefficients of every object equal the definition's bit
    for bit, with SciPy deciding the ambiguous steps (the resume path); the kernel's
    own decisions give the same coefficients wherever no step was ambiguous."""
    from cp_measure.core.numba import _costes as K
    from cp_measure.core.numba import measurecolocalization as M
    from cp_measure.primitives._segment_numba import numpy_sum_chunk

    objects = _search_objects(scale)
    g1, g2 = (np.concatenate(channel) for channel in zip(*objects))
    offsets = np.r_[0, np.cumsum([x.size for x, _ in objects])]
    chunk = numpy_sum_chunk()
    stats = [K.costes_channel_stats(g, offsets, chunk) for g in (g1, g2)]
    buf = np.empty((4, np.diff(offsets).max()))
    expected = np.empty((2, len(objects)))
    resumed = []
    for k, (fi, si) in enumerate(objects):
        lo, hi = offsets[k], offsets[k + 1]
        line = K._stats_regression(g1, g2, lo, hi, chunk, buf, stats[0][k], stats[1][k])
        assert line == (K.SEARCHED, *_plain_line(fi, si))
        state = K._bisection_state(*line[1:], float(scale))
        totals = K._moment_totals(g1, g2, lo, hi)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # SciPy's near-constant warnings
            code = K._bisection_steps(g1, g2, lo, hi, float(scale), state, totals, True)
            if code == K.STEPS_AMBIGUOUS:
                resumed.append(k)
                M._resume_bisection(g1, g2, lo, hi, scale, state, chunk)
            thr_fi, thr_si = _plain_bisection(fi, si, *line[1:], scale)
        assert K._bisection_end(float(scale), state) == (thr_fi, thr_si)
        expected[:, k] = _plain_coefficients(fi, si, thr_fi, thr_si)
    # Both borderline objects pause, in the binned search (64 pixels or more, a > 0).
    assert {0, 1} <= set(resumed)

    labels = np.repeat(np.arange(1, len(objects) + 1), np.diff(offsets))[None]
    kwargs = {"scale_max": scale, "scipy_ties": True}
    actual, _ = record_warnings(
        M.get_correlation_costes, g1[None], g2[None], labels, **kwargs
    )
    np.testing.assert_array_equal(list(actual.values()), expected)
    # The kernel's own decisions, with the statistics shared (as the featurizer
    # does) or computed per call.
    decided = np.setdiff1d(np.arange(len(objects)), resumed)
    for shared in ((), stats):
        c1, c2, status, _ = K.costes_faster(
            g1.copy(), g2.copy(), offsets, float(scale), False, chunk, *shared
        )
        np.testing.assert_array_equal([c1[decided], c2[decided]], expected[:, decided])
        assert not status[np.isfinite(expected[0])].any()


# (shape, seed): below and above the 64 pixel cut and the bin cap. In the middle
# three, rounding the first threshold to float32 changes the result.
IMAGES = [((6, 10), 0), ((9, 9), 6), ((20, 20), 4), ((60, 60), 9), ((350, 400), 0)]


@requires_numba
@pytest.mark.parametrize("scale", [65535, 2**32 - 1])  # see SCALES
@pytest.mark.parametrize(
    "dtypes", [("float32", "float32"), ("float32", "float64"), ("float64", "float64")]
)
def test_image_search_equals_plain_bisection(dtypes, scale):
    """The image-wide search with CellProfiler's float32-rounded thresholds: the
    definition's thresholds, and the NumPy backend's coefficients bit for bit."""
    from cp_measure.core.numba import measurecolocalization as M

    round1, round2 = (dtype == "float32" for dtype in dtypes)
    kwargs = {"scale_max": scale, "scope": "image", "precision": "input"}
    rounding_decides = False
    for shape, seed in IMAGES:
        x, y = _signal_on_noise(np.random.default_rng(seed), shape[0] * shape[1])
        first = (np.rint(x * scale) / scale).astype(dtypes[0])
        second = (np.rint(y * scale) / scale).astype(dtypes[1])
        line = [float(v) for v in compat._regression(first, second)]
        pixels = first.astype(float), second.astype(float)
        expected = _plain_bisection(*pixels, *line, scale, round1, round2)
        assert tuple(M._compat_search(first, second, scale)) == (*expected, False)
        unrounded = _plain_bisection(*pixels, *line, scale)
        rounding_decides |= np.float32(unrounded[0]) != np.float32(expected[0])

        labels = np.zeros(shape, np.int32)
        labels[1:-1, 1 : shape[1] // 2] = 1
        labels[1:-1, shape[1] // 2 : -1] = 2
        images = first.reshape(shape), second.reshape(shape), labels
        assert_results_equal(
            M.get_correlation_costes(*images, **kwargs),
            ref.get_correlation_costes(*images, **kwargs),
        )
    # Steps of the finer scale are below float32's resolution (see IMAGES).
    assert rounding_decides == (round1 and scale == 65535)


@requires_numba
@pytest.mark.parametrize("defer", [False, True])
@pytest.mark.parametrize("kind", ["near_constant", "zero_r"])
def test_sorted_and_binned_keep_the_scan_decisions(kind, defer):
    from cp_measure.core.numba import _costes as kernel

    first, second = _borderline_obj(kind, 0)
    size = first.size
    slope, intercept = _regression(first, second)
    assert slope > 0
    table = kernel._sweep_prep(first, second, slope, intercept)
    totals = kernel._moment_totals(first, second, 0, size)
    bins = kernel._sort_bins(first, second, 0, size, slope, intercept, totals)
    walk = kernel._walk_ends(totals, size)
    for step in range(-3, 260):  # every step, and past both ends
        threshold = step / 255
        other = slope * threshold + intercept
        scan = (first, second, 0, size, threshold, other)
        count, expected = kernel._count_pearson_combt(*scan, kernel._SIGN_CUTOFF, defer)
        binned_count, actual = kernel._binned_count_pearson(
            first, second, 0, size, threshold, other, totals, bins, walk, defer
        )
        assert binned_count == count
        if count <= 2:
            assert np.isnan(actual)
        else:
            _same_decisions(actual, expected, kernel._SIGN_CUTOFF)
        count, expected = kernel._count_pearson_combt(
            *scan, kernel._FAST_CUTOFFS, defer
        )
        sweep = kernel._sweep_count_pearson(
            first, second, 0, size, slope, intercept, table, threshold, other,
            kernel._FAST_CUTOFFS, defer,
        )  # fmt: skip
        assert sweep[0] == count
        _same_decisions(sweep[1], expected, kernel._FAST_CUTOFFS)


@requires_numba
@pytest.mark.parametrize("kind", ["narrow", "crowded"])
def test_bins_decide_no_membership(kind):
    """Thresholds at pixel values and their float neighbours count like the scan
    where the float32 key cannot separate the pixels (a narrow range far from
    zero) and where a few bright pixels crowd the others into the lowest bins."""
    from cp_measure.core.numba import _costes as kernel

    rng = np.random.default_rng(0)
    first, second = 0.9 + 1e-7 * rng.random((2, 200))
    if kind == "crowded":
        first, second = 0.01 * rng.random((2, 200))
        first[:3] = second[:3] = 1.0
    size = first.size
    totals = kernel._moment_totals(first, second, 0, size)
    bins = kernel._sort_bins(first, second, 0, size, 1.0, 0.0, totals)
    assert np.count_nonzero(np.diff(bins[1])) > 1  # not the one-bin fallback
    walk = kernel._walk_ends(totals, size)
    for threshold in np.r_[first[:25], np.nextafter(first[:25], 2), -1.0, 2.0]:
        for other in np.r_[second[:25], np.nextafter(second[:25], 2)]:
            count, _ = kernel._binned_count_pearson(
                first, second, 0, size, threshold, other, totals, bins, walk, False
            )
            scan = kernel._count_combt(first, second, 0, size, threshold, other)
            assert count == scan


def _kernel_bisection(first, second, slope, intercept, scale):
    """The kernel's thresholds for a given line, SciPy deciding the ambiguous steps
    (the resume path)."""
    from cp_measure.core.numba import _costes as kernel
    from cp_measure.core.numba import measurecolocalization as numba_backend
    from cp_measure.primitives._segment_numba import numpy_sum_chunk

    size = first.size
    state = kernel._bisection_state(slope, intercept, float(scale))
    totals = kernel._moment_totals(first, second, 0, size)
    search = (first, second, 0, size, float(scale), state, totals, True)
    if kernel._bisection_steps(*search) == kernel.STEPS_AMBIGUOUS:
        chunk = numpy_sum_chunk()
        numba_backend._resume_bisection(first, second, 0, size, scale, state, chunk)
    return kernel._bisection_end(float(scale), state)


# (slope, intercept, one bin). Lines the fitted one seldom gives: gentle and steep
# slopes (a steep one has a large intercept), slopes so small that one channel
# alone orders the pairs, and thresholds past [0, 1]. Without a usable float32
# key the sort leaves one bin: the key's scale underflows for the tiniest slope,
# and a huge intercept gives every pair the same entry step.
LINES = [
    (0.01, 0.3, False),
    (0.5, 0.1, False),
    (3.0, -0.9, False),
    (250.0, -120.0, False),
    (1e-12, 0.3, False),
    (1e-40, 0.3, False),
    (0.5, 40.0, False),
    (1e-50, 0.3, True),
    (1.0, 1e17, True),
]


@requires_numba
@pytest.mark.parametrize("slope, intercept, one_bin", LINES)
def test_binned_search_equals_plain_bisection_on_any_line(slope, intercept, one_bin):
    """On any positive line the bins count like the scan at thresholds on the pixel
    values of either channel and their float neighbours, each step decides like the
    scan, and the search ends at the definition's thresholds, bit for bit."""
    from cp_measure.core.numba import _costes as kernel

    scale = 65535
    x, y = _signal_on_noise(np.random.default_rng(1), 300)
    first, second = np.rint(x * scale) / scale, np.rint(y * scale) / scale
    size = first.size
    totals = kernel._moment_totals(first, second, 0, size)
    edges = np.r_[first[:20], (second[:20] - intercept) / slope]
    # Run as Python (NUMBA_DISABLE_JIT), the keys' float32 overflows warn.
    with np.errstate(all="ignore"):
        bins = kernel._sort_bins(first, second, 0, size, slope, intercept, totals)
        assert (bins[1].size == 2) == one_bin
        walk = kernel._walk_ends(totals, size)
        for t in np.r_[edges, np.nextafter(edges, -np.inf), np.nextafter(edges, 2)]:
            other = slope * t + intercept
            count, expected = kernel._count_pearson_combt(
                first, second, 0, size, t, other, kernel._SIGN_CUTOFF, False
            )
            binned_count, actual = kernel._binned_count_pearson(
                first, second, 0, size, t, other, totals, bins, walk, False
            )
            assert binned_count == count
            if count > 2:
                _same_decisions(actual, expected, kernel._SIGN_CUTOFF)
        expected = _plain_bisection(first, second, slope, intercept, scale)
        assert _kernel_bisection(first, second, slope, intercept, scale) == expected


@requires_numba
def test_search_paused_repeatedly_resumes_to_the_plain_thresholds(monkeypatch):
    """Several candidates of this search have the whole uncorrelated lattice as
    background (r is 0 up to rounding). SciPy decides each one, the kernel resumes
    after each, and the search ends at the definition's thresholds."""
    first, second = _borderline_obj("zero_r", 0)
    slope, intercept = _regression(first, second)
    original = ref._costes_background_correlation
    decided = []

    def counted(fi, si, selected):
        decided.append(np.count_nonzero(selected))
        return original(fi, si, selected)

    monkeypatch.setattr(ref, "_costes_background_correlation", counted)
    actual = _kernel_bisection(first, second, slope, intercept, 255)
    # How many candidates fall on the lattice depends on the sign SciPy gives r.
    assert len(decided) >= 2 and set(decided) == {400}
    assert actual == _plain_bisection(first, second, slope, intercept, 255)


@requires_numba
def test_shared_channel_statistics_with_zeros():
    """A channel's statistics serve every pair it is in, in either order. With zeros
    in one channel, in both at the same pixels (which the line leaves out) and in
    both at different pixels, the coefficients are the definition's bit for bit."""
    from cp_measure.core.numba import _costes as kernel
    from cp_measure.primitives._segment_numba import numpy_sum_chunk

    scale, size = 255, 300
    rng = np.random.default_rng(2)
    objects = []
    for zeros in ("first", "same", "different", "none"):
        x, y = _signal_on_noise(rng, size)
        a, b, c = (
            np.maximum(np.rint(v * scale), 1) / scale for v in (x, y, 0.5 * (x + y))
        )
        if zeros != "none":
            a[::4] = 0
        if zeros == "same":
            b[::4] = 0
        elif zeros == "different":
            b[1::4] = 0
        objects.append((a, b, c))
    channels = [np.concatenate(channel) for channel in zip(*objects)]
    offsets = np.arange(0, size * len(objects) + 1, size)
    chunk = numpy_sum_chunk()
    stats = [kernel.costes_channel_stats(g, offsets, chunk) for g in channels]
    assert [int(s[:, kernel._ZEROS].sum()) for s in stats] == [225, 150, 0]
    for i, j in ((0, 1), (1, 0), (0, 2), (2, 1)):
        expected = np.empty((2, len(objects)))
        for k, pixels in enumerate(objects):
            fi, si = pixels[i], pixels[j]
            line = _plain_line(fi, si)
            assert line[0] > 0  # the binned search
            thresholds = _plain_bisection(fi, si, *line, scale)
            expected[:, k] = _plain_coefficients(fi, si, *thresholds)
        for shared in ((), (stats[i], stats[j])):
            c1, c2, status, _ = kernel.costes_faster(
                channels[i].copy(), channels[j].copy(), offsets, float(scale), False,
                chunk, *shared,
            )  # fmt: skip
            assert not status.any()
            np.testing.assert_array_equal([c1, c2], expected)


@requires_numba
@pytest.mark.parametrize(
    "slope,intercept", [(0.1, 0.5), (1.0, 0.0), (1e-12, 0.5), (-0.7, 0.9)]
)
def test_sweep_membership_at_float_neighbors(slope, intercept):
    from cp_measure.core.numba import _costes as kernel

    first = np.linspace(0, 1, 40)
    second = slope * first + intercept
    table = kernel._sweep_prep(first, second, slope, intercept)
    cutoffs = kernel._FAST_CUTOFFS
    for threshold in first:
        for t in (np.nextafter(threshold, -np.inf), threshold, np.nextafter(threshold, np.inf)):  # fmt: skip
            other = slope * t + intercept
            count, expected = kernel._count_pearson_combt(
                first, second, 0, first.size, t, other, cutoffs, True
            )
            sweep = kernel._sweep_count_pearson(
                first, second, 0, first.size, slope, intercept, table, t, other,
                cutoffs, True,
            )  # fmt: skip
            assert sweep[0] == count
            _same_decisions(sweep[1], expected, cutoffs)


# One seed per fast path: each reaches a branch the others miss (checked with
# coverage on core/numba/_costes.py).
BISECTION_CASES = [
    (4095, 2000, 0),
    (255, 40, 3),
    (3, 2000, 0),
    (255, 3, 2),
    (255, 3, 0),
]


@requires_jit
@requires_numba
@pytest.mark.parametrize("scale, size, seed", BISECTION_CASES)
@pytest.mark.parametrize("defer", [False, True])
def test_bisection_paths_keep_the_scan_state(monkeypatch, scale, size, seed, defer):
    from cp_measure.core.numba import _costes as kernel

    first, second = _grid_obj(seed, size, scale)
    assert ref._invalid_costes_reason(first, second) is None
    slope, intercept = _regression(first, second)
    assert np.isfinite(slope) and slope > 0
    totals = kernel._moment_totals(first, second, 0, size)
    compiled_state = kernel._bisection_state(slope, intercept, scale)
    compiled_code = kernel._bisection_steps(
        first, second, 0, size, scale, compiled_state, totals, defer
    )

    def exact_scan(first, second, lo, hi, totals, threshold, other, cutoffs, defer):
        return kernel._count_pearson_combt(
            first, second, lo, hi, threshold, other, cutoffs, defer
        )

    states, codes = [], []
    for path in ("scan", "bins"):
        with monkeypatch.context() as patch:
            patch.setattr(kernel, "_use_bins", lambda *args: path == "bins")
            if path == "scan":
                patch.setattr(kernel, "_direct_count_pearson", exact_scan)
            state = kernel._bisection_state(slope, intercept, scale)
            codes.append(
                kernel._bisection_steps.py_func(
                    first, second, 0, size, scale, state, totals, defer
                )
            )
            states.append(state)
    assert compiled_code == codes[0] == codes[1]
    np.testing.assert_array_equal(compiled_state, states[0])
    np.testing.assert_array_equal(states[0], states[1])


LINEAR_CASES = [(255, 40, 2), (255, 3, 2), (255, 3, 0), (65535, 40, 2)]


@requires_jit
@requires_numba
@pytest.mark.parametrize("scale, size, seed", LINEAR_CASES)
@pytest.mark.parametrize("accurate", [False, True])
@pytest.mark.parametrize("defer", [False, True])
def test_linear_sweep_keeps_the_scan_thresholds(
    monkeypatch, scale, size, seed, accurate, defer
):
    from cp_measure.core.numba import _costes as kernel

    first, second = _grid_obj(seed, size, scale)
    assert ref._invalid_costes_reason(first, second) is None
    slope, intercept = _regression(first, second)
    assert np.isfinite(slope) and slope != 0
    args = (first, second, 0, size, slope, intercept, scale, accurate, defer)
    actual = kernel._linear(*args)
    monkeypatch.setattr(kernel, "_SWEEP_AFTER", np.inf)
    np.testing.assert_array_equal(actual, kernel._linear.py_func(*args))


@requires_numba
def test_second_entry_is_exact_boundary():
    """Entry thresholds are the smallest float satisfying ``a*t + b > y``."""
    from cp_measure.core.numba._costes import _second_entry

    rng = np.random.default_rng(0)
    scratch = np.empty(1)
    cases = [(0.0, 1e-300, 0.0), (0.5, 1e300, -1e300), (1.0, 3.0, 0.999999999)]
    for _ in range(400):
        y = rng.random()
        a = 10 ** rng.uniform(-8, 8)
        # b ≈ y cancels in (y - b) / a and forces the exact bisection path.
        b = y * (1 + rng.normal(0, 1e-12)) if rng.random() < 0.5 else rng.normal()
        cases.append((y, a, b))
    for y, a, b in cases:
        t = _second_entry(y, a, b, scratch)
        assert a * t + b > y
        assert not (a * np.nextafter(t, -np.inf) + b > y)
