"""Costes search internals that no public input reaches reliably."""

import numpy as np
import pytest
import scipy.stats
from conftest import record_warnings, requires_jit, requires_numba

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


# Fast paths (sorted sweep, grid, one-pass moments) against the exact scan


@requires_numba
@pytest.mark.parametrize("scale", [255, 2**20])
def test_shared_grid_entries_equal_per_pixel_entries(scale):
    """Each channel's grid entries, shared across the pairs it is first in, and the
    second channel's walk find the scan's entry step exactly, also from wrong
    guesses of ``1 / a``, so the coefficients match."""
    from cp_measure.core.numba._costes import (
        _entry_second,
        channel_entries,
        costes_faster,
        grid_steps,
    )
    from cp_measure.primitives._segment_numba import numpy_sum_chunk

    rng = np.random.default_rng(scale)
    steps = grid_steps(float(scale))
    x = np.concatenate([rng.random(500), steps[:3], steps[-3:], [0.0, 1.0]])
    np.testing.assert_array_equal(
        channel_entries(x, steps, float(scale)),
        np.minimum(np.searchsorted(steps, x, side="right"), steps.size - 1),
    )
    for a, b in ((0.7, 0.1), (1.3, -0.2), (1e-9, 0.4), (40.0, -20.0)):
        for y in rng.random(8):
            holds = np.flatnonzero(y < a * steps + b)
            want = holds[0] if holds.size else steps.size - 1
            for inv_a in (1 / a, 1 / a * (1 + 1e-6), 0.0, 1e6, np.nan):
                assert _entry_second(y, a, b, inv_a, float(scale), steps) == want
    # Objects of 64 to 40000 pixels take the grid search.
    fi, si = _obj(scale, n=46000)
    fi, si = np.round(fi * 255) / 255, np.round(si * 255) / 255
    offsets = np.array([0, 64, 300, 6000, 46000])
    chunk = numpy_sum_chunk()
    entries = channel_entries(fi, steps, float(scale))
    for defer in (False, True):
        want = costes_faster(fi.copy(), si.copy(), offsets, float(scale), defer, chunk)
        got = costes_faster(
            fi.copy(), si.copy(), offsets, float(scale), defer, chunk, steps, entries
        )
        for value, expected in zip(got[:3], want[:3]):
            np.testing.assert_array_equal(value, expected)


@requires_numba
@pytest.mark.parametrize("defer", [False, True])
@pytest.mark.parametrize("kind", ["near_constant", "zero_r"])
def test_sorted_and_grid_keep_the_scan_decisions(kind, defer):
    from cp_measure.core.numba import _costes as kernel

    first, second = _borderline_obj(kind, 0)
    size = first.size
    slope, intercept = _regression(first, second)
    assert slope > 0
    table = kernel._sweep_prep(first, second, slope, intercept)
    grid = kernel._grid_background(first, second, 0, size, slope, intercept, 255)
    # The entry steps and just past them, plus steps outside the padded range,
    # which the exact kernel answers.
    pad = kernel._GRID_PAD
    steps = np.r_[grid[2] - 3 : grid[3] + 4, -pad - 2 : -pad + 1, 255 + pad : 258 + pad]
    for step in steps:
        threshold = step / 255
        other = slope * threshold + intercept
        scan = (first, second, 0, size, threshold, other)
        count, expected = kernel._count_pearson_combt(*scan, kernel._SIGN_CUTOFF, defer)
        grid_count, actual = kernel._grid_count_pearson(
            first, second, 0, size, slope, intercept, 255, step, grid, defer
        )
        assert grid_count == count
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
    for path in ("scan", "grid"):
        with monkeypatch.context() as patch:
            patch.setattr(kernel, "_use_grid", lambda *args: path == "grid")
            patch.setattr(kernel, "_use_local_grid", lambda *args: False)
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


@requires_numba
@pytest.mark.parametrize("rounded", [False, True])
def test_grid_entry_is_first_background_step(rounded):
    """The first integer step where the scan's test holds, also with the
    CellProfiler-compatible float32 threshold rounding."""
    from cp_measure.core.numba import _costes as K

    rng = np.random.default_rng(0)
    k_lo, k_hi = -5.0, 300.0
    for _ in range(600):
        scale = int(rng.choice([3, 255, 256]))
        x, y = rng.random(2)
        if rng.random() < 0.2:
            x = np.nan
        a = 10 ** rng.uniform(-6, 6)
        # b ≈ y cancels in (y - b) / a and forces the exact bisection path.
        b = y * (1 + rng.normal(0, 1e-12)) if rng.random() < 0.5 else rng.normal()
        if rounded:
            t1, t2 = K._grid_thresholds(a, b, scale, k_lo, k_hi, True, True)
            k = K._rounded_grid_entry(x, y, a, b, scale, k_lo, t1, t2)
        else:
            k = K._grid_entry(x, y, a, b, scale, k_lo, k_hi)

        def background(m):
            first, second = K._thresholds_at(m, a, b, scale, rounded, rounded)
            return x < first or y < second

        assert k_lo <= k <= k_hi + 1
        if k <= k_hi:
            assert background(k)
        if k > k_lo:
            assert not background(k - 1)
    # Pixels beyond the padded range land in the "never" row, not past it.
    assert K._grid_entry(1000.0, 1000.0, 1.0, 0.0, 3, k_lo, k_hi) == k_hi + 1
    t1, t2 = K._grid_thresholds(1.0, 0.0, 3, k_lo, k_hi, True, True)
    assert K._rounded_grid_entry(1000.0, 1000.0, 1.0, 0.0, 3, k_lo, t1, t2) == k_hi + 1
