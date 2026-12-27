"""Costes for all objects in one compiled pass (cached; the entry kernels
release the GIL).

The regression line and coefficient sums use NumPy's pairwise summation
(``numpy_sum``/``numpy_var``): tiny changes in the fitted line can change
threshold inclusion (#118). Undefined results return a status per object; the
wrapper emits the reference's warning, or replays the reference where its
diagnostics need SciPy. Bisection steps and long linear searches compute each
candidate's r from floating-point moments or sorted prefix sums. Their decisions
are the exact kernel's because of an error bound, not because those sums are
exact: when r is within the bound of a decision point, the exact kernel's pass
decides the step (:func:`_r_or_exact`). No fastmath or grid rounding is used.
Bisections of positive slopes sort the
object's pixels once into coarse bins and test only the bins at a candidate's
thresholds (:func:`_sort_bins`); the same rounding guard and SciPy-resume
protocol serve every path. Long linear searches keep their delayed sort,
including the guarded negative-slope sweep.
"""

import numpy as np
from numba import njit

from cp_measure.primitives._segment_numba import (
    flatten_pairs_grouped,
    group_offsets,
    numpy_mean_var,
    numpy_sum,
    numpy_var,
)

# The values of r each check branches on. A check must defer to the reference when
# r is within rounding of one of ITS decision points, and only those: bisection
# branches on r < 0; the Fast linear search also steps by r > 0.25/0.35/0.45; the
# final check and the linear search's initial check only need r to be defined.
_FAST_CUTOFFS = np.array([0.0, 0.25, 0.35, 0.45])
_SIGN_CUTOFF = np.array([0.0])
_NO_CUTOFFS = np.zeros(0)

# Search status, returned with the thresholds. SEARCHED: use the thresholds, or replay the
# reference when they are NaN (its warnings need SciPy's exact diagnostics). As in
# CellProfiler, small or constant search backgrounds end or steer the search; they never
# make the result undefined.
SEARCHED = 0
# Per-object statuses of costes_faster / costes_linear, beyond the search's: undefined results the
# wrapper reports with the reference's warning, an out-of-range pixel it raises for, and
# REPLAY for cases whose diagnostics need the reference itself.
EMPTY_OBJECT = 4
FEW_OR_NONFINITE = 5
FEW_NONZERO = 6
CONSTANT_CHANNEL = 7
ZERO_DENOMINATOR = 8
OUT_OF_RANGE = 9
REPLAY = 10
RESUME = 11  # a bisection step was ambiguous; the wrapper asks the reference for it

# _bisection_steps outcomes, and its state layout (one float64 row per object).
STEPS_DONE, STEPS_AMBIGUOUS, STEPS_NOT_CONVERGED = 0, 1, 2
_LEFT, _RIGHT, _MID, _LASTMID, _VALID, _ITERATIONS, _A, _B, _CONSTANT = range(9)


@njit(cache=True, error_model="numpy")
def _nonzero_regression(fz, sz, chunk):
    """The reference's regression line over the nonzero pixels ``fz``/``sz``.

    Same expressions and NumPy's pairwise sums (``numpy_sum``/``numpy_var`` with
    ``chunk`` from ``numpy_sum_chunk()``), so ``a`` and ``b`` are bit-identical and
    the same pixels count against the line (#118). NaN when ill-conditioned.
    """
    return _regression_line(*_nonzero_moments(fz, sz, chunk))


@njit(cache=True, error_model="numpy")
def _regression_line(xmean, ymean, xvar, yvar, zvar):
    """The reference's line ``(a, b)`` from the channels' means and variances and
    the variance ``zvar`` of their sum. NaN when ill-conditioned."""
    covar = 0.5 * (zvar - (xvar + yvar))
    if abs(covar) <= 8 * np.finfo(np.float64).eps * max(xvar, yvar):
        return np.nan, np.nan
    num = (yvar - xvar) + np.sqrt((yvar - xvar) * (yvar - xvar) + 4 * (covar * covar))
    a = num / (2 * covar)
    return a, ymean - a * xmean


@njit(cache=True, nogil=True, error_model="numpy")
def _nonzero_moments(fz, sz, chunk):
    """The reference regression's means and ddof=1 variances of ``fz`` and ``sz``
    and the variance of their sum, in their dtypes and NumPy's summation order."""
    xmean, xvar = numpy_mean_var(fz, chunk)
    ymean, yvar = numpy_mean_var(sz, chunk)
    return xmean, ymean, xvar, yvar, numpy_var(fz + sz, chunk)


@njit(cache=True, error_model="numpy")
def _count_combt(g1, g2, lo, hi, thr_fi, thr_si):
    """``count_nonzero((fi < thr_fi) | (si < thr_si))`` over the object's block."""
    cnt = 0
    for i in range(lo, hi):
        if g1[i] < thr_fi or g2[i] < thr_si:
            cnt += 1
    return cnt


@njit(cache=True, error_model="numpy")
def _pearson_combt(g1, g2, lo, hi, thr_fi, thr_si, cutoffs, defer):
    """Background Pearson r; fewer than two or constant pairs are undefined."""
    return _count_pearson_combt(g1, g2, lo, hi, thr_fi, thr_si, cutoffs, defer)[1]


@njit(cache=True, error_model="numpy")
def _count_pearson_combt(g1, g2, lo, hi, thr_fi, thr_si, cutoffs, defer):
    """Fuse subset count and Pearson passes; mirror SciPy's scaled norms."""
    cnt = 0
    s1 = 0.0
    s2 = 0.0
    min1 = min2 = np.inf
    max1 = max2 = -np.inf
    for i in range(lo, hi):
        if g1[i] < thr_fi or g2[i] < thr_si:
            cnt += 1
            s1 += g1[i]
            s2 += g2[i]
            min1 = min(min1, g1[i])
            max1 = max(max1, g1[i])
            min2 = min(min2, g2[i])
            max2 = max(max2, g2[i])
    if cnt < 2 or min1 == max1 or min2 == max2:
        return cnt, np.nan
    m1 = s1 / cnt
    m2 = s2 / cnt
    xmax = ymax = 0.0
    for i in range(lo, hi):
        if g1[i] < thr_fi or g2[i] < thr_si:
            xmax = max(xmax, abs(g1[i] - m1))
            ymax = max(ymax, abs(g2[i] - m2))
    nx = ny = 0.0
    for i in range(lo, hi):
        if g1[i] < thr_fi or g2[i] < thr_si:
            nx += ((g1[i] - m1) / xmax) ** 2
            ny += ((g2[i] - m2) / ymax) ** 2
    normx = xmax * np.sqrt(nx)
    normy = ymax * np.sqrt(ny)
    # SciPy warns on near-constant subsets. Replay those searches on the host
    # rather than silently dropping the warning or branching on unstable r.
    if defer and (
        normx < np.finfo(np.float64).eps ** 0.75 * abs(m1)
        or normy < np.finfo(np.float64).eps ** 0.75 * abs(m2)
    ):
        return cnt, np.inf
    if cnt == 2:
        # SciPy's exact +/-1 for two pairs (linear search permits them), after its
        # near-constant check above so scipy_ties keeps SciPy's warning.
        previous = -1
        for i in range(lo, hi):
            if g1[i] < thr_fi or g2[i] < thr_si:
                if previous >= 0:
                    return cnt, np.sign(g1[i] - g1[previous]) * np.sign(
                        g2[i] - g2[previous]
                    )
                previous = i
    r = 0.0
    for i in range(lo, hi):
        if g1[i] < thr_fi or g2[i] < thr_si:
            r += ((g1[i] - m1) / normx) * ((g2[i] - m2) / normy)
    # Search decisions are discontinuous at zero and the fast-step cutoffs.
    # Serial reductions need not share NumPy/BLAS's last bits. Use a conservative
    # forward-error bound (gamma_k = k*eps/(1-k*eps), at most 32*n scalar
    # operations per evaluation, allowing for BOTH reduction orders and
    # centering's condition number) only to request
    # reference replay. This does NOT round r, move a cutoff, or relax parity.
    operations_eps = 64 * cnt * np.finfo(np.float64).eps
    gamma = operations_eps / (1 - operations_eps)
    conditioning = 1 + np.sqrt(cnt) * (abs(m1) / normx + abs(m2) / normy)
    error_bound = gamma * conditioning
    for cutoff in cutoffs:
        if defer and abs(r - cutoff) <= error_bound:
            return cnt, np.inf
    return cnt, min(1.0, max(-1.0, r))


@njit(cache=True)
def _bisection_state(a, b, scale):
    """The reference's initial bisection window. ``valid`` starts at 1: CellProfiler's
    fallback to thresholds ``(0, b)`` when no candidate is nonnegative."""
    state = np.zeros(9)
    state[_LEFT] = 1.0
    state[_RIGHT] = float(scale)
    state[_MID] = ((state[_RIGHT] - state[_LEFT]) // (6 / 5)) + state[_LEFT]
    state[_LASTMID] = 0.0
    state[_VALID] = 1.0
    state[_ITERATIONS] = 0
    state[_A] = a
    state[_B] = b
    return state


@njit(cache=True, error_model="numpy")
def _bisection_steps(
    g1,
    g2,
    lo,
    hi,
    scale,
    state,
    totals,
    defer,
    round1=False,
    round2=False,
):
    """Run ``bisection_costes``' loop from ``state`` (updated in place).

    Returns ``STEPS_DONE``, ``STEPS_NOT_CONVERGED``, or ``STEPS_AMBIGUOUS`` when a
    step's r is too close to 0 (or the subset too near-constant) to decide like
    SciPy; ``state[_MID]`` is then that step's candidate, already counted, for the
    caller to decide with the reference and resume. ``round1``/``round2`` round the
    thresholds to float32 (:func:`_thresholds_at`). A step with a constant
    background keeps the bounds, as in the reference, and sets ``state[_CONSTANT]``.
    ``totals`` is the object's :func:`_moment_totals`.
    """
    left, right, mid = state[_LEFT], state[_RIGHT], state[_MID]
    lastmid, valid, iterations = state[_LASTMID], state[_VALID], state[_ITERATIONS]
    a, b = state[_A], state[_B]
    if lastmid == mid:  # a resumed search with no step left: skip the sort
        return STEPS_DONE
    binned = _use_bins(a, hi - lo)
    if binned:
        bins = _sort_bins(g1, g2, lo, hi, a, b, totals)
        walk = _walk_ends(totals, hi - lo)
    # Above a channel's maximum every pixel is background: the same subset, so the
    # same (count, r), at each such step (most early steps of the direct search).
    top1, top2 = totals[10], totals[12]
    whole = (-1, np.nan)
    code = STEPS_DONE
    while lastmid != mid:
        iterations += 1
        if iterations > 256:
            code = STEPS_NOT_CONVERGED
            break
        thr_fi, thr_si = _thresholds_at(mid, a, b, scale, round1, round2)
        if binned:
            cnt, r = _binned_count_pearson(
                g1, g2, lo, hi, thr_fi, thr_si, totals, bins, walk, defer
            )
        elif thr_fi > top1 or thr_si > top2:
            if whole[0] < 0:  # its moments are the object's totals
                whole = _r_or_exact(
                    g1,
                    g2,
                    lo,
                    hi,
                    thr_fi,
                    thr_si,
                    totals,
                    hi - lo,
                    totals[0],
                    totals[1],
                    totals[2],
                    totals[3],
                    totals[4],
                    _SIGN_CUTOFF,
                    defer,
                )
            cnt, r = whole
        else:
            cnt, r = _direct_count_pearson(
                g1, g2, lo, hi, totals, thr_fi, thr_si, _SIGN_CUTOFF, defer
            )
        moved = -1  # the bound this step moves: 0 left, 1 right
        if cnt <= 2:  # skipped without a correlation, as in the reference
            left = mid - 1
            moved = 0
        elif np.isinf(r):
            code = STEPS_AMBIGUOUS
            break
        elif r < 0:
            left = mid - 1
            moved = 0
        elif r >= 0:
            right = mid + 1
            valid = mid
            moved = 1
        else:  # a constant subset (NaN) leaves the bounds unchanged
            state[_CONSTANT] = 1.0
        if binned and moved >= 0:  # later steps lie between the bounds: walk from them
            walk[moved] = walk[2]
        lastmid = mid
        if right - left > 6:
            mid = ((right - left) // (6 / 5)) + left
        else:
            mid = ((right - left) // 2) + left
    state[_LEFT], state[_RIGHT], state[_MID] = left, right, mid
    state[_LASTMID], state[_VALID], state[_ITERATIONS] = lastmid, valid, iterations
    return code


@njit(cache=True)
def _bisection_end(scale, state):
    """The thresholds of a finished bisection: ``(thr_fi, thr_si)``."""
    thr_fi_c = (state[_VALID] - 1) / scale
    return thr_fi_c, state[_A] * thr_fi_c + state[_B]


# The linear search tests one grid step at a time: up to ``scale`` candidates (65535 for
# 16-bit data), each an O(n) pass. After this many exact candidates the search switches to
# sorted prefix sums, which answer each further candidate in O(log n). Short searches (most
# objects stop within a few steps) never pay for the sort.
_SWEEP_AFTER = 32


@njit(cache=True)
def _sorted_prefix(keys, g1, g2, c1, c2, use):
    """Sorted ``keys`` of the pixels with ``use``, and prefix sums of the centred
    ``(u, v, u*u, v*v, u*v)``, ``u = g1 - c1`` and ``v = g2 - c2``, in key order."""
    order = np.argsort(keys)
    m = 0
    for i in order:
        if use[i]:
            m += 1
    ks = np.empty(m)
    P = np.zeros((5, m + 1))
    j = 0
    for i in order:
        if not use[i]:
            continue
        u = g1[i] - c1
        v = g2[i] - c2
        ks[j] = keys[i]
        P[0, j + 1] = P[0, j] + u
        P[1, j + 1] = P[1, j] + v
        P[2, j + 1] = P[2, j] + u * u
        P[3, j + 1] = P[3, j] + v * v
        P[4, j + 1] = P[4, j] + u * v
        j += 1
    return ks, P


@njit(cache=True)
def _moment_totals(g1, g2, lo, hi):
    """Sums of ``u, v, uu, vv, uv, |u|, |v|`` over the object, then the centres
    ``c1, c2``, with ``u = g1 - c1`` and ``v = g2 - c2`` centred on the object means,
    then each channel's minimum and maximum."""
    sx = sy = 0.0
    min1 = min2 = np.inf
    max1 = max2 = -np.inf
    for i in range(lo, hi):
        sx += g1[i]
        sy += g2[i]
        min1, max1 = min(min1, g1[i]), max(max1, g1[i])
        min2, max2 = min(min2, g2[i]), max(max2, g2[i])
    totals = _centred_totals(g1, g2, lo, hi, sx / (hi - lo), sy / (hi - lo))
    totals[9], totals[10], totals[11], totals[12] = min1, max1, min2, max2
    return totals


@njit(cache=True)
def _centred_totals(g1, g2, lo, hi, c1, c2):
    """:func:`_moment_totals` around given centres, its extremes left to the caller."""
    su = sv = suu = svv = suv = au = av = 0.0
    for i in range(lo, hi):
        u = g1[i] - c1
        v = g2[i] - c2
        su += u
        sv += v
        suu += u * u
        svv += v * v
        suv += u * v
        au += abs(u)
        av += abs(v)
    return np.array([su, sv, suu, svv, suv, au, av, c1, c2, 0.0, 0.0, 0.0, 0.0])


@njit(cache=True, error_model="numpy")
def _sweep_prep(g1, g2, a, b):
    """Exact positive-slope entry keys; guarded excluded intervals for negative slopes."""
    n = g1.size
    totals = _centred_totals(g1, g2, 0, n, g1.mean(), g2.mean())
    c1, c2 = totals[7], totals[8]
    if a > 0:
        scratch = np.empty(1)
        entries = np.empty(n)
        for index in range(n):
            entries[index] = min(
                np.nextafter(g1[index], np.inf),
                _second_entry(g2[index], a, b, scratch),
            )
        k1, P1 = _sorted_prefix(entries, g1, g2, c1, c2, np.ones(n, np.bool_))
        q = np.empty(0)
        k2, P2 = k1[:0], P1[:, :1]
    else:
        q = (g2 - b) / a
        nonempty = q <= g1
        k1, P1 = _sorted_prefix(q, g1, g2, c1, c2, nonempty)
        k2, P2 = _sorted_prefix(g1, g1, g2, c1, c2, nonempty)
    return totals, k1, P1, k2, P2, np.sort(q)


@njit(cache=True, error_model="numpy")
def _sweep_count_pearson(g1, g2, lo, hi, a, b, tab, thr_fi, thr_si, cutoffs, defer):
    """Same ``(count, r)`` as :func:`_count_pearson_combt`, from the prefix tables.

    Positive slopes use exact entry thresholds. For negative slopes, ``q`` vs ``t`` can
    disagree with ``g2 < a*t + b`` by rounding when they are within ``tol``; any such pixel
    sends the candidate to the exact pass. Likewise an ``r`` within its forward-error bound
    of a decision cutoff, or a near-constant subset, uses the exact pass, so every search
    decision equals the exact kernel's.
    """
    totals, k1, P1, k2, P2, qs = tab

    n = hi - lo
    if a > 0:
        count = np.searchsorted(k1, thr_fi, side="right")
        sums = P1[:, count]
    else:
        eps = np.finfo(np.float64).eps
        tol = 64 * eps * (1.0 + abs(thr_fi) + (1.0 + abs(b)) / abs(a))
        index = np.searchsorted(qs, thr_fi - tol)
        if index < qs.size and qs[index] <= thr_fi + tol:
            return _count_pearson_combt(g1, g2, lo, hi, thr_fi, thr_si, cutoffs, defer)
        upper = np.searchsorted(k1, thr_fi, side="right")
        lower = np.searchsorted(k2, thr_fi)
        count = n - upper + lower
        sums = totals[:5] - (P1[:, upper] - P2[:, lower])
    return _r_or_exact(
        g1,
        g2,
        lo,
        hi,
        thr_fi,
        thr_si,
        totals,
        count,
        sums[0],
        sums[1],
        sums[2],
        sums[3],
        sums[4],
        cutoffs,
        defer,
    )


@njit(cache=True, error_model="numpy")
def _r_or_exact(
    g1,
    g2,
    lo,
    hi,
    thr_fi,
    thr_si,
    totals,
    m,
    su,
    sv,
    suu,
    svv,
    suv,
    cutoffs,
    defer,
    nops=0,
):
    """``(count, r)`` of the background subset from its centred moments, or from the
    exact kernel when the moments cannot decide the search exactly.

    ``m`` and the sums ``su .. suv`` are over the subset; ``totals`` (in
    :func:`_moment_totals`' layout) bound their rounding error.

    ``nops`` is the number of floating-point additions behind each sum, where a
    caller adds and subtracts ranges of pixels and so makes more than one per
    pixel (:func:`_binned_count_pearson`). The bound needs no more than that count:
    an addition errs by at most half an ulp of its result, and every intermediate
    result is a sum over some of the object's pixels, so no larger than the
    matching absolute total (``totals[2]`` for ``suu``, ``totals[5]`` for ``su``).
    A sum is therefore within ``nops * eps / 2`` times that total, in whatever
    order the additions ran. ``e`` allows 16 times as much, as it does for the one
    addition per pixel of a single pass.
    """
    n = hi - lo
    eps = np.finfo(np.float64).eps
    if m < 2:
        return m, np.nan
    if m == 2:  # SciPy's exact two-pair result: the exact pass computes it
        return _count_pearson_combt(g1, g2, lo, hi, thr_fi, thr_si, cutoffs, defer)
    varu = suu - su * su / m
    varv = svv - sv * sv / m
    cov = suv - su * sv / m
    # Forward-error bound of the moments (see ``nops`` above), propagated to r.
    e = 8 * max(n, nops) * eps
    err_u = e * (totals[2] + 2 * abs(su) * totals[5] / m)
    err_v = e * (totals[3] + 2 * abs(sv) * totals[6] / m)
    # Near-constant subsets (ill-conditioned here, or flagged by the exact kernel's
    # norm < eps**0.75 * |mean| test, checked with a 4x margin): the exact pass decides.
    flag = 4 * eps**1.5
    mean1 = totals[7] + su / m
    mean2 = totals[8] + sv / m
    if (
        varu <= 1e3 * err_u
        or varv <= 1e3 * err_v
        or varu <= flag * mean1 * mean1
        or varv <= flag * mean2 * mean2
    ):
        return _count_pearson_combt(g1, g2, lo, hi, thr_fi, thr_si, cutoffs, defer)
    err_c = e * (
        np.sqrt(totals[2] * totals[3]) + (abs(su) * totals[6] + abs(sv) * totals[5]) / m
    )
    r = cov / np.sqrt(varu * varv)
    bound = 2 * (err_c / np.sqrt(varu * varv) + abs(r) * (err_u / varu + err_v / varv))
    # The exact kernel replays the reference when ITS r is within its own error
    # bound of a cutoff (gamma * conditioning, see _count_pearson_combt). Its
    # conditioning grows with |mean| / norm, so near-constant objects need that
    # margin too, or this path would decide a step the exact kernel replays.
    ops = 64 * m * eps
    conditioning = 1 + np.sqrt(m) * (
        abs(mean1) / np.sqrt(varu) + abs(mean2) / np.sqrt(varv)
    )
    bound += 2 * ops / (1 - ops) * conditioning
    for cutoff in cutoffs:
        if abs(r - cutoff) <= bound:
            return _count_pearson_combt(g1, g2, lo, hi, thr_fi, thr_si, cutoffs, defer)
    return m, min(1.0, max(-1.0, r))


@njit(cache=True, error_model="numpy")
def _direct_count_pearson(g1, g2, lo, hi, totals, thr_fi, thr_si, cutoffs, defer):
    """Same ``(count, r)`` decisions as :func:`_count_pearson_combt` in one pass over
    the object (the exact kernel takes four), via :func:`_r_or_exact`."""
    c1, c2 = totals[7], totals[8]
    m = 0
    su = sv = suu = svv = suv = 0.0
    for i in range(lo, hi):
        if g1[i] < thr_fi or g2[i] < thr_si:
            u = g1[i] - c1
            v = g2[i] - c2
            m += 1
            su += u
            sv += v
            suu += u * u
            svv += v * v
            suv += u * v
    return _r_or_exact(
        g1,
        g2,
        lo,
        hi,
        thr_fi,
        thr_si,
        totals,
        m,
        su,
        sv,
        suu,
        svv,
        suv,
        cutoffs,
        defer,
        nops=0,
    )


@njit(cache=True)
def _next_candidate(cur, r, accurate, i_step):
    """The reference's step rule: one grid step, or 2/5/10 steps in Fast mode while r is
    well above zero (never below ten grid steps)."""
    if accurate or cur < i_step * 10:
        return cur - i_step
    if r > 0.45:
        return cur - i_step * 10
    if r > 0.35:
        return cur - i_step * 5
    if r > 0.25:
        return cur - i_step * 2
    return cur - i_step


@njit(cache=True, error_model="numpy")
def _linear(g1, g2, lo, hi, a, b, scale, accurate, defer):
    """``linear_costes`` (M_FAST / M_ACCURATE): step the threshold down to R≈0.

    Returns ``(thr_fi, thr_si, status)``; see the status codes at the top of the module.
    """
    i_step = 1.0 / scale
    cutoffs = _SIGN_CUTOFF if accurate else _FAST_CUTOFFS
    fi_max = -np.inf
    si_max = -np.inf
    for i in range(lo, hi):
        if g1[i] > fi_max:
            fi_max = g1[i]
        if g2[i] > si_max:
            si_max = g2[i]
    img_max = fi_max if fi_max > si_max else si_max
    cur = i_step * ((img_max // i_step) + 1)
    # The reference calls SciPy on the full object before its first candidate;
    # preserve possible near-constant diagnostics even if later subsets differ.
    if np.isinf(_pearson_combt(g1, g2, lo, hi, np.inf, np.inf, _NO_CUTOFFS, defer)):
        return np.nan, np.nan, SEARCHED
    thr_fi_c = cur
    thr_si_c = a * cur + b
    while cur > fi_max and (a * cur + b) > si_max:
        cur -= i_step
    r = 0.0
    num_true = -1  # sentinel (reference's None: forces recompute on first pass)
    evaluated = 0
    found = False
    use_sweep = _use_sorted(a, hi - lo) or (
        a < 0 and _SORTED_MIN_PIXELS <= hi - lo <= _SORTED_MAX_PIXELS
    )
    while cur > i_step and (evaluated < _SWEEP_AFTER or not use_sweep):
        thr_fi_c = cur
        thr_si_c = a * cur + b
        cnt = _count_combt(g1, g2, lo, hi, thr_fi_c, thr_si_c)
        evaluated += 1
        if cnt < 2:  # too few pairs: the current thresholds stand
            found = True
            break
        if cnt != num_true:
            r = _pearson_combt(g1, g2, lo, hi, thr_fi_c, thr_si_c, cutoffs, defer)
            num_true = cnt
        if np.isinf(r):
            return np.nan, np.nan, SEARCHED
        # A constant subset (NaN) takes the ordinary one-step descent.
        if r <= 0:
            found = True
            break
        cur = _next_candidate(cur, r, accurate, i_step)
    if not found and cur > i_step:
        # Long walk: continue the identical search on sorted prefix sums.
        tab = _sweep_prep(g1[lo:hi], g2[lo:hi], a, b)
        while cur > i_step:
            thr_fi_c = cur
            thr_si_c = a * cur + b
            cnt, r_new = _sweep_count_pearson(
                g1, g2, lo, hi, a, b, tab, cur, thr_si_c, cutoffs, defer
            )
            if cnt < 2:
                break
            # the reference recomputes r only when the count changes
            if cnt != num_true:
                r = r_new
                num_true = cnt
            if np.isinf(r):
                return np.nan, np.nan, SEARCHED
            if r <= 0:
                break
            cur = _next_candidate(cur, r, accurate, i_step)
    return thr_fi_c, thr_si_c, SEARCHED


@njit(cache=True, nogil=True)
def _canonicalize(g, scale):
    """The reference's ``_canonical_costes_pixels``, in place on private buffers: snap
    a value encoded as ``level * (1 / scale)`` or as float32 ``level / scale`` to
    ``level / scale``; leave every other value alone. Idempotent, so replayed
    objects see the same values."""
    float32_levels = scale < 2**24
    for i in range(g.size):
        v = g[i]
        if v >= 1.0 / scale and v <= 1:
            level = np.rint(v * scale)
            exact = level / scale
            if v == level * (1.0 / scale) or (
                float32_levels and v == np.float32(exact)
            ):
                g[i] = exact


@njit(cache=True)
def _validity(g1, g2, lo, hi, fz, sz):
    """The reference's ``_invalid_costes_reason`` checks, in its order, as a status,
    in one pass: a non-finite pixel anywhere wins over an out-of-range one. The
    same pass gathers the nonzero pixels into ``fz``/``sz`` (at least ``hi - lo``
    long) for the regression line; returns ``(status, count)``."""
    if hi - lo < 3:
        return FEW_OR_NONFINITE, 0
    out_of_range = False
    m = 0
    min1 = min2 = np.inf
    max1 = max2 = -np.inf
    for i in range(lo, hi):
        x = g1[i]
        y = g2[i]
        if not (np.isfinite(x) and np.isfinite(y)):
            return FEW_OR_NONFINITE, 0
        if x < 0 or y < 0 or x > 1 or y > 1:
            out_of_range = True
        if x > 0 or y > 0:
            fz[m] = x
            sz[m] = y
            m += 1
            min1, max1 = min(min1, x), max(max1, x)
            min2, max2 = min(min2, y), max(max2, y)
    if out_of_range:
        return OUT_OF_RANGE, m
    if m < 3:
        return FEW_NONZERO, m
    if min1 == max1 or min2 == max2:
        return CONSTANT_CHANNEL, m
    return SEARCHED, m


@njit(cache=True)
def _coefficients(g1, g2, lo, hi, thr1, thr2, buf, chunk):
    """The reference's coefficients for the chosen thresholds: ``(status, c1, c2)``.

    The masked subsets are gathered in one pass into the rows of ``buf`` (at least
    ``4 x (hi - lo)``) in pixel order, so NumPy's pairwise sums of them match: the
    above-threshold pixels of each channel, and the jointly-above ones.
    """
    n1 = n2 = n12 = 0
    for i in range(lo, hi):
        x = g1[i]
        y = g2[i]
        # Written unconditionally: a selection only advances its count.
        buf[0, n1] = x
        n1 += x >= thr1
        buf[1, n2] = y
        n2 += y >= thr2
        buf[2, n12] = x
        buf[3, n12] = y
        n12 += x >= thr1 and y >= thr2
    tot1 = numpy_sum(buf[0, :n1], chunk)
    tot2 = numpy_sum(buf[1, :n2], chunk)
    if tot1 <= 0 or tot2 <= 0:
        return ZERO_DENOMINATOR, np.nan, np.nan
    c1 = numpy_sum(buf[2, :n12], chunk) / tot1
    return SEARCHED, c1, numpy_sum(buf[3, :n12], chunk) / tot2


@njit(cache=True)
def _prepare(g1, g2, offsets, scale, canonical=False):
    """Canonicalize in place (unless ``canonical``); allocate the per-object outputs
    and scratch buffers."""
    if not canonical:
        _canonicalize(g1, scale)
        _canonicalize(g2, scale)
    n = offsets.size - 1
    longest = 0
    for k in range(n):
        longest = max(longest, offsets[k + 1] - offsets[k])
    status = np.zeros(n, np.int64)
    return (
        np.full(n, np.nan),
        np.full(n, np.nan),
        status,
        np.empty((4, longest)),
    )


# Two entry kernels share the per-object helpers, so a call compiles only its own
# search family (one runtime-dispatched kernel compiled both, ~8x the first call).


@njit(cache=True, nogil=True, error_model="numpy")
def _object_regression(g1, g2, lo, hi, chunk, buf):
    """The per-object prelude both search modes run before their own search: object
    validity, then the regression line. Returns ``(st, a, b)``; ``st`` is
    ``SEARCHED`` only when the object is valid and ``a``/``b`` are finite (otherwise
    ``EMPTY_OBJECT`` or ``REPLAY``, matching ``reference._costes_pair``), in which
    case the caller runs its search from ``a``/``b``. ``buf`` is scratch of at least
    ``2 x (hi - lo)``."""
    st = EMPTY_OBJECT
    m = 0
    if hi > lo:
        st, m = _validity(g1, g2, lo, hi, buf[0], buf[1])
    a = np.nan
    b = np.nan
    if st == SEARCHED:
        a, b = _nonzero_regression(buf[0, :m], buf[1, :m], chunk)
        if not (np.isfinite(a) and np.isfinite(b)):
            st = REPLAY  # rare; the reference's NumPy diagnostics decide
    return st, a, b


# Columns of costes_channel_stats.
_MEAN, _VAR, _MIN, _MAX, _ZEROS, _UNIT = range(6)


@njit(cache=True, nogil=True, error_model="numpy")
def costes_channel_stats(g, offsets, chunk):
    """Per object of one grouped, canonical channel: NumPy's mean and ``ddof=1``
    variance, bit for bit, then the minimum, the maximum, the number of zeros, and
    1.0 if every pixel is in [0, 1]. A channel's rows serve every pair it is in.
    The row of an object with fewer than three pixels or with a non-finite one
    stays NaN, which leaves the object to :func:`_object_regression`."""
    stats = np.full((offsets.size - 1, 6), np.nan)
    squares = np.empty(g.size)
    for k in range(offsets.size - 1):
        x = g[offsets[k] : offsets[k + 1]]
        if x.size < 3:
            continue
        total = numpy_sum(x, chunk)
        if not np.isfinite(total):
            continue
        mean = total / x.size
        low, high, zeros = np.inf, -np.inf, 0
        for i in range(x.size):
            v = x[i]
            squares[i] = (v - mean) * (v - mean)
            low = min(low, v)
            high = max(high, v)
            zeros += v == 0
        stats[k, _MEAN] = mean
        stats[k, _VAR] = numpy_sum(squares[: x.size], chunk) / (x.size - 1)
        stats[k, _MIN] = low
        stats[k, _MAX] = high
        stats[k, _ZEROS] = zeros
        stats[k, _UNIT] = low >= 0 and high <= 1
    return stats


@njit(cache=True, nogil=True, error_model="numpy")
def _stats_regression(g1, g2, lo, hi, chunk, buf, s1, s2):
    """:func:`_object_regression` from the channels' statistics ``s1``/``s2`` where
    they settle it. With valid pixels and a channel without zeros, the regression
    covers the whole object, so each channel's mean and variance are the cached
    ones and only the variance of the sum is computed."""
    whole = hi - lo >= 3 and s1[_UNIT] == 1 and s2[_UNIT] == 1
    if (
        not (whole and (s1[_ZEROS] == 0 or s2[_ZEROS] == 0))
        or s1[_MIN] == s1[_MAX]
        or s2[_MIN] == s2[_MAX]
    ):
        return _object_regression(g1, g2, lo, hi, chunk, buf)
    zvar = numpy_var(g1[lo:hi] + g2[lo:hi], chunk)
    a, b = _regression_line(s1[_MEAN], s2[_MEAN], s1[_VAR], s2[_VAR], zvar)
    if not (np.isfinite(a) and np.isfinite(b)):
        return REPLAY, a, b
    return SEARCHED, a, b


@njit(cache=True, nogil=True, error_model="numpy")
def costes_faster(g1, g2, offsets, scale, defer, chunk, stats1=None, stats2=None):
    """Costes coefficients of every object, Faster mode (bisection).

    ``g1``/``g2`` are private grouped pixels (object ``k`` owns
    ``offsets[k]:offsets[k + 1]``), already divided by the acquisition scale; they
    are canonicalized in place. ``chunk`` is ``numpy_sum_chunk()``. Validity, the
    regression line, the search and the coefficients follow
    ``reference._costes_pair``. Returns ``(c1, c2, status, states)``; a non-zero
    status leaves NaN for the wrapper to report (see the status codes above), and
    a ``RESUME`` object's row of ``states`` holds its paused bisection. The pass
    stops at the first ``OUT_OF_RANGE`` object, where the reference raises.
    ``stats1``/``stats2`` (:func:`costes_channel_stats` of ``g1``/``g2``) let a
    caller measuring many pairs compute each channel's statistics once; with them,
    ``g1``/``g2`` must already be canonical.
    """
    c1, c2, status, buf = _prepare(g1, g2, offsets, scale, stats1 is not None)
    if stats1 is None:
        s1 = costes_channel_stats(g1, offsets, chunk)
        s2 = costes_channel_stats(g2, offsets, chunk)
    else:
        s1, s2 = stats1, stats2
    states = np.empty((offsets.size - 1, _CONSTANT + 1))
    for k in range(offsets.size - 1):
        lo, hi = offsets[k], offsets[k + 1]
        st, a, b = _stats_regression(g1, g2, lo, hi, chunk, buf, s1[k], s2[k])
        if st == SEARCHED:
            state = _bisection_state(a, b, scale)
            totals = _centred_totals(g1, g2, lo, hi, s1[k, _MEAN], s2[k, _MEAN])
            totals[9], totals[10] = s1[k, _MIN], s1[k, _MAX]
            totals[11], totals[12] = s2[k, _MIN], s2[k, _MAX]
            code = _bisection_steps(g1, g2, lo, hi, scale, state, totals, defer)
            if code == STEPS_AMBIGUOUS:
                st = RESUME
                states[k] = state
            elif code == STEPS_NOT_CONVERGED:
                st = REPLAY
            else:
                thr1, thr2 = _bisection_end(scale, state)
                st, c1[k], c2[k] = _coefficients(g1, g2, lo, hi, thr1, thr2, buf, chunk)
        status[k] = st
        if st == OUT_OF_RANGE:
            break
    return c1, c2, status, states


@njit(cache=True, nogil=True, error_model="numpy")
def costes_linear(g1, g2, offsets, scale, accurate, defer, chunk):
    """:func:`costes_faster` for the Fast and Accurate modes (linear search)."""
    c1, c2, status, buf = _prepare(g1, g2, offsets, scale)
    for k in range(offsets.size - 1):
        lo, hi = offsets[k], offsets[k + 1]
        st, a, b = _object_regression(g1, g2, lo, hi, chunk, buf)
        if st == SEARCHED:
            thr1, thr2, st = _linear(g1, g2, lo, hi, a, b, scale, accurate, defer)
            if st == SEARCHED and not (np.isfinite(thr1) and np.isfinite(thr2)):
                st = REPLAY
            elif st == SEARCHED:
                st, c1[k], c2[k] = _coefficients(g1, g2, lo, hi, thr1, thr2, buf, chunk)
        status[k] = st
        if st == OUT_OF_RANGE:
            break
    return c1, c2, status


# One call per image: grouping and the search in the same GIL-free call, so the
# grouped pixels never reach Python unless the reference must decide an object.


@njit(cache=True)
def _for_replay(g1, g2, status):
    """The grouped pixels if an object needs the reference, else empty arrays."""
    for st in status:
        if st == REPLAY or st == RESUME:
            return g1, g2
    return np.empty(0), np.empty(0)


@njit(cache=True)
def _grouped(masks, pix1, pix2, offsets):
    """Both channels grouped by object; ``offsets`` empty computes the mask's."""
    if offsets.size == 0:
        offsets = group_offsets(masks)
    g1, g2 = flatten_pairs_grouped(masks, pix1, pix2, offsets)
    return g1, g2, offsets


@njit(cache=True, nogil=True, error_model="numpy")
def costes_faster_image(masks, pix1, pix2, offsets, scale, defer, chunk):
    """:func:`costes_faster` of one ``(Z, Y, X)`` image triple, grouped by
    ``flatten_pairs_grouped`` with the mask's ``offsets`` (:func:`group_offsets`;
    empty to compute them here). Returns ``(c1, c2, status, states, g1, g2,
    offsets)``, with ``g1``/``g2`` empty unless an object needs the reference (see
    :func:`_for_replay`)."""
    g1, g2, offsets = _grouped(masks, pix1, pix2, offsets)
    return costes_faster_grouped(g1, g2, offsets, scale, defer, chunk) + (offsets,)


@njit(cache=True, nogil=True, error_model="numpy")
def costes_faster_grouped(
    g1, g2, offsets, scale, defer, chunk, stats1=None, stats2=None
):
    """:func:`costes_faster` of already grouped pixels, without the GIL. Returns
    ``(c1, c2, status, states, g1, g2)``, with ``g1``/``g2`` empty unless an object
    needs the reference (see :func:`_for_replay`)."""
    c1, c2, status, states = costes_faster(
        g1, g2, offsets, scale, defer, chunk, stats1, stats2
    )
    g1, g2 = _for_replay(g1, g2, status)
    return c1, c2, status, states, g1, g2


@njit(cache=True, nogil=True, error_model="numpy")
def costes_linear_image(masks, pix1, pix2, offsets, scale, accurate, defer, chunk):
    """:func:`costes_faster_image` for the Fast and Accurate modes; returns
    ``(c1, c2, status, g1, g2, offsets)``."""
    g1, g2, offsets = _grouped(masks, pix1, pix2, offsets)
    c1, c2, status = costes_linear(g1, g2, offsets, scale, accurate, defer, chunk)
    g1, g2 = _for_replay(g1, g2, status)
    return c1, c2, status, g1, g2, offsets


_SORTED_MAX_PIXELS = 1 << 22
_SORTED_MIN_PIXELS = 32
_MAGNITUDE = np.int64(0x7FFFFFFFFFFFFFFF)
_SIGN = np.int64(-0x8000000000000000)


@njit(cache=True)
def _float_key(t, scratch):
    """Map a non-NaN float to an int64 with the same ordering."""
    scratch[0] = t
    bits = scratch.view(np.int64)[0]
    return bits if bits >= 0 else -(bits & _MAGNITUDE)


@njit(cache=True)
def _key_float(key, scratch):
    ints = scratch.view(np.int64)
    ints[0] = key if key >= 0 else (-key) | _SIGN
    return scratch[0]


@njit(cache=True, error_model="numpy")
def _second_entry(y, a, b, scratch):
    """Smallest float t with ``a*t + b > y`` (a > 0, all finite)."""
    t = (y - b) / a
    if np.isfinite(t):
        # The quotient is normally within an ulp or two of the boundary.
        if a * t + b > y:
            for _ in range(8):
                below = np.nextafter(t, -np.inf)
                if not (a * below + b > y):
                    return t
                t = below
        else:
            for _ in range(8):
                t = np.nextafter(t, np.inf)
                if a * t + b > y:
                    return t
    # Exact bisection over the float ordering: false at -inf, true at +inf.
    lo = _float_key(-np.inf, scratch)
    hi = _float_key(np.inf, scratch)
    while True:
        mid = (lo >> 1) + (hi >> 1) + (lo & hi & 1)
        if mid == lo or mid == hi:
            break
        if a * _key_float(mid, scratch) + b > y:
            hi = mid
        else:
            lo = mid
    return _key_float(hi, scratch)


_FLOAT32_MAX = float(np.finfo(np.float32).max)


@njit(cache=True)
def _compat_threshold(value, round32):
    """``_costes_compat._threshold_scalar``: a float32 channel compares against the
    float32-rounded threshold unless it exceeds float32's range."""
    if round32 and not (np.isfinite(value) and abs(value) > _FLOAT32_MAX):
        return np.float64(np.float32(value))
    return value


@njit(cache=True)
def _thresholds_at(k, a, b, scale, round1, round2):
    """Both channels' thresholds at search step ``k``, rounded as configured."""
    t = k / scale
    return _compat_threshold(t, round1), _compat_threshold(a * t + b, round2)


@njit(cache=True)
def _use_sorted(a, n):
    """Sorted searches need a > 0, enough pixels to amortize the sort, and
    bounded scratch memory."""
    return a > 0 and _SORTED_MIN_PIXELS <= n <= _SORTED_MAX_PIXELS


_BINS_MIN_PIXELS = 64  # below this, a pass over the object per step is as fast
_BINS_MAX = 1 << 16  # a cache-sized table; float32 keys count bins exactly to 2**24
_BINS_MAX_PIXELS = 1 << 31  # the sorted order is an int32 index


@njit(cache=True)
def _use_bins(a, n):
    """Sorted bins need a > 0 (both thresholds rise with the step), enough pixels
    to repay the sort, and an object an int32 index can address. The acquisition
    scale does not matter: the scratch is per pixel (:func:`_sort_bins`)."""
    return a > 0 and _BINS_MIN_PIXELS <= n < _BINS_MAX_PIXELS


@njit(cache=True, error_model="numpy")
def _bin(v, w, o, top):
    """The bin ``0..top`` of ``v`` on one channel's float32 key ``v * w - o``
    (``w > 0``): nondecreasing in ``v``, whatever the rounding."""
    key = np.float32(v) * w - o
    key = key if key > 0 else np.float32(0)
    return np.int32(key if key < top else top)


@njit(cache=True, error_model="numpy")
def _sort_bins(g1, g2, lo, hi, a, b, totals):
    """The object's pixel pairs counting-sorted into about one bin per two pixels.

    Returns ``(order, starts, keys)``: bin ``q`` holds the pixels
    ``lo + order[starts[q]:starts[q + 1]]``, and ``keys`` is ``(w, o)`` of each
    channel's :func:`_bin`. A pair's bin is the lower of its channels' bins, which
    follows ``min(x, (y - b) / a)``, the step at which the pair enters the
    background ``x < t or y < a * t + b``. The keys only order the pairs coarsely;
    they decide no membership (:func:`_binned_count_pearson`). The pixels stay
    where they are: the sort costs 8 bytes of scratch per pixel, 4 of them kept.
    """
    x, y = g1[lo:hi], g2[lo:hi]
    n = hi - lo
    low = min(totals[9], (totals[11] - b) / a)
    high = min(totals[10], (totals[12] - b) / a)
    nb = min(max(n // 2, 1), _BINS_MAX)
    w = nb / (high - low)
    # float32 in an array: the bins of the pixels and of the thresholds must come
    # from the same arithmetic, also when the keys pass through Python (tests).
    keys = np.array([w, low * w, w / a, (b / a + low) * w]).astype(np.float32)
    w1, o1, w2, o2 = keys[0], keys[1], keys[2], keys[3]
    if not (0 < w1 < np.inf and 0 < w2 < np.inf and np.isfinite(o1 + o2)):
        nb = 1  # no usable key (e.g. a constant channel): every pair is tested
    top = np.float32(nb - 1)
    rows = np.empty(n, np.int32)
    starts = np.zeros(nb + 1, np.int64)
    for i in range(n):
        rows[i] = min(_bin(x[i], w1, o1, top), _bin(y[i], w2, o2, top))
    for i in range(n):
        starts[rows[i] + 1] += 1
    for q in range(nb):
        starts[q + 1] += starts[q]
    fill = starts[:-1].copy()
    order = np.empty(n, np.int32)
    for i in range(n):
        order[fill[rows[i]]] = i
        fill[rows[i]] += 1
    return order, starts, keys


@njit(cache=True)
def _sorted_sums(g1, g2, lo, order, first, end, c1, c2, thr_fi, thr_si):
    """Count and sums of ``u, v, uu, vv, uv`` (``u = g1 - c1``, ``v = g2 - c2``) of
    the sorted pixels ``lo + order[first:end]`` that are in the background
    ``g1 < thr_fi or g2 < thr_si``; all of them with infinite thresholds."""
    m = 0
    su = sv = suu = svv = suv = 0.0
    for j in range(first, end):
        x = g1[lo + order[j]]
        y = g2[lo + order[j]]
        if x < thr_fi or y < thr_si:
            u = x - c1
            v = y - c2
            m += 1
            su += u
            sv += v
            suu += u * u
            svv += v * v
            suv += u * v
    return m, su, sv, suu, svv, suv


@njit(cache=True)
def _walk_ends(totals, n):
    """The sums a binned search keeps, as three rows: at the start of the sorted
    pixels, at their end, and at the current step. A row holds a position in the
    sorted order, the number of additions behind its sums, and the sums of
    ``u, v, uu, vv, uv`` over the pixels before that position. The first two rows
    follow the search's bounds inwards (:func:`_bisection_steps`), so a step only
    adds or subtracts the pixels between its position and the nearer row."""
    walk = np.zeros((3, 7))
    walk[1, 0] = walk[1, 1] = n
    walk[1, 2:] = totals[:5]
    return walk


@njit(cache=True, error_model="numpy")
def _binned_count_pearson(g1, g2, lo, hi, thr_fi, thr_si, totals, bins, walk, defer):
    """Same ``(count, r)`` decisions as :func:`_count_pearson_combt`, from the bins.

    A pair in a bin below both thresholds' bins has a channel below its threshold
    and one in a bin above both has neither, as :func:`_bin` is nondecreasing; the
    pairs of the bins in between take the scan's own test. The sums over the bins
    below are walked from the nearer row of ``walk`` (:func:`_walk_ends`) and left
    in ``walk[2]``, with the additions they took for :func:`_r_or_exact`'s bound.

    So the count is exact, and r is not: its sums are floating-point additions in
    the bins' order. :func:`_r_or_exact` decides the step with that r only when it
    is farther from zero than its error bound; otherwise the scan's pass decides.
    """
    order, starts, keys = bins
    c1, c2 = totals[7], totals[8]
    top = np.float32(starts.size - 2)
    b1, b2 = _bin(thr_fi, keys[0], keys[1], top), _bin(thr_si, keys[2], keys[3], top)
    first, end = starts[min(b1, b2)], starts[max(b1, b2) + 1]
    near = walk[0] if abs(first - walk[0, 0]) <= abs(first - walk[1, 0]) else walk[1]
    start = np.int64(near[0])
    sign = 1.0 if first >= start else -1.0
    m, su, sv, suu, svv, suv = _sorted_sums(
        g1, g2, lo, order, min(start, first), max(start, first), c1, c2, np.inf, np.inf
    )
    here = walk[2]
    here[0] = first
    here[1] = near[1] + m + 1
    here[2] = near[2] + sign * su
    here[3] = near[3] + sign * sv
    here[4] = near[4] + sign * suu
    here[5] = near[5] + sign * svv
    here[6] = near[6] + sign * suv
    m, su, sv, suu, svv, suv = _sorted_sums(
        g1, g2, lo, order, first, end, c1, c2, thr_fi, thr_si
    )
    m += first
    if m <= 2:
        return m, np.nan
    return _r_or_exact(
        g1,
        g2,
        lo,
        hi,
        thr_fi,
        thr_si,
        totals,
        m,
        here[2] + su,
        here[3] + sv,
        here[4] + suu,
        here[5] + svv,
        here[6] + suv,
        _SIGN_CUTOFF,
        defer,
        np.int64(here[1]) + end - first + 1,
    )


@njit(cache=True, nogil=True, error_model="numpy")
def compat_search(f, s, a, b, scale, round1, round2):
    """CellProfiler 4.2.8's image-wide Faster threshold search
    (``_costes_compat.image_costes``) for the reference's line ``a``/``b``:
    :func:`_bisection_steps` over the valid pixel pairs ``f``/``s`` (float64).

    Returns ``(decided, thr1, thr2, constant)``. ``decided`` is False when a step is
    too close to zero (or the search did not converge); the wrapper then measures
    the image with the reference. ``constant`` reports a constant search background.
    The thresholds depend on the image pair alone, so every mask type shares them.
    """
    state = _bisection_state(a, b, scale)
    totals = _moment_totals(f, s, 0, f.size)
    if _bisection_steps(f, s, 0, f.size, scale, state, totals, True, round1, round2):
        return False, np.nan, np.nan, False
    thr1, thr2 = _thresholds_at(state[_VALID] - 1, a, b, scale, round1, round2)
    return True, thr1, thr2, state[_CONSTANT] == 1.0


@njit(cache=True, nogil=True)
def compat_label_sums(first, second, labels, count, thr1, thr2):
    """Per-label sums over the flattened image for :func:`compat_search`'s
    thresholds: ``(num1, den1, num2, den2, joint)``. ``den``/``num`` sum the
    above-threshold and jointly-above pixels in raster order, as
    ``scipy.ndimage.sum`` does."""
    num1 = np.zeros(count)
    den1 = np.zeros(count)
    num2 = np.zeros(count)
    den2 = np.zeros(count)
    joint = False
    for i in range(labels.size):
        if labels[i] == 0:
            continue
        k = labels[i] - 1
        x = first[i]
        y = second[i]
        if x >= thr1:
            den1[k] += x
        if y >= thr2:
            den2[k] += y
        if x >= thr1 and y >= thr2:
            num1[k] += x
            num2[k] += y
            joint = True
    return num1, den1, num2, den2, joint


@njit(cache=True, nogil=True)
def compat_label_count(labels):
    """``labels.max(initial=0)``, or -1 when a label is negative."""
    if not labels.size:
        return 0
    count = labels[0]
    for label in labels:
        if label < 0:
            return -1
        count = max(count, label)
    if np.uint64(count) > np.uint64(np.iinfo(np.int64).max):
        raise ValueError("labels must fit in int64")
    return np.int64(count)


@njit(cache=True, nogil=True)
def compat_unit_float32(pixels, scale):
    """The reference's ``pixels.astype(float32) / float32(scale)`` of integer pixels,
    and whether a value falls outside ``[0, 1]``."""
    out = np.empty(pixels.size, np.float32)
    outside = False
    for i in range(pixels.size):
        out[i] = np.float32(pixels[i]) / scale
        outside |= out[i] < 0 or out[i] > 1
    return out, outside


@njit(cache=True, nogil=True)
def compat_outside_unit(pixels):
    """Whether a float pixel is infinite or outside ``[0, 1]`` (NaN is neither)."""
    for v in pixels:
        if np.isinf(v) or v < 0 or v > 1:
            return True
    return False


@njit(cache=True, nogil=True, error_model="numpy")
def compat_regression(first, second, chunk):
    """The inputs of ``_costes_compat._regression_moments`` in one kernel.

    Returns the valid (non-NaN) pixel pairs ``f``/``s`` in float64 for the search,
    the count of pairs nonzero in either channel, and over those pairs the means,
    variances (``ddof=1``) and the variance of the sum, each in its input dtype and
    NumPy's summation order, so the line fitted from them is bit-identical.
    """
    n = first.size
    f, s = np.empty(n), np.empty(n)
    fz, sz = np.empty(n, first.dtype), np.empty(n, second.dtype)
    j = k = 0
    for i in range(n):
        x, y = first[i], second[i]
        if x == x and y == y:
            f[j], s[j] = x, y
            j += 1
            if x > 0 or y > 0:
                fz[k], sz[k] = x, y
                k += 1
    f, s, fz, sz = f[:j], s[:j], fz[:k], sz[:k]
    if k < 2:
        return f, s, k, 0.0, 0.0, 0.0, 0.0, 0.0
    return (f, s, k) + _nonzero_moments(fz, sz, chunk)
