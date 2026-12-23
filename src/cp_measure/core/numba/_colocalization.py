"""Fused per-object colocalization kernel (single-threaded, cached).

One pass-set over the per-object value blocks produced by
:func:`cp_measure.primitives._segment_numba.flatten_pairs_grouped` yields these
colocalization features for all objects: Pearson correlation + slope, Manders
M1/M2, Overlap + K1/K2, and (optionally) the rank-weighted RWC1/RWC2.

The math is the per-object reduction of
:mod:`cp_measure.core.measurecolocalization`, where each reference ``_ind`` call
processes a single object via ``scipy.ndimage`` over an all-ones label
(``lrange=[1]``, hence the ``[0]`` indexing throughout). Here that becomes a
plain loop over each object's contiguous block.

Serial within each image: objects are iterated in a single ``for``, without
``prange``. The kernels release the GIL with ``nogil=True`` so the batch layer
can measure independent images on threads.
"""

import numpy as np
from numba import njit

from cp_measure.primitives._segment_numba import group_pairs, numpy_sum


_RADIX_MIN = 256
# Radix digit width: 2**11 counters fit in L1, and won on per-object blocks of real
# 16-bit Cell Painting data (HPC Xeon). Whole-foreground blocks (object_set ranks,
# millions of values) take 16-bit digits: fewer passes beat the larger table there.
_RADIX_BITS = 11
_RADIX_BITS_LARGE = 16
_RADIX_LARGE = 1 << 20


@njit(cache=True, nogil=True)
def _has_nan(vals):
    for v in vals:
        if np.isnan(v):
            return True
    return False


@njit(cache=True, nogil=True)
def _dense_rank(vals):
    """Per-element 0-based dense rank (ties share a rank), plus the max rank.

    Bit-reproduces the reference's ``argsort`` + unique-diff + ``cumsum``: the
    rank of an element is the number of DISTINCT smaller values, so it is
    independent of the tie-break order ``argsort`` happens to pick.
    """
    m = vals.shape[0]
    # Radix sorts beat the comparison sort from a few hundred values on Apple and
    # x86 cores alike. NaN needs the comparison sort's ordering.
    if m >= _RADIX_MIN and not _has_nan(vals):
        return _dense_rank_radix(vals)
    ranks = np.empty(m, np.int64)
    order = np.argsort(vals)
    r = 0
    ranks[order[0]] = 0
    for j in range(1, m):
        if vals[order[j]] != vals[order[j - 1]]:
            r += 1
        ranks[order[j]] = r
    return ranks, r


@njit(cache=True, nogil=True)
def dense_ranks_grouped(g, offsets, ranks):
    """:func:`_dense_rank` of every object block of one grouped channel, written to
    ``ranks`` (aligned with ``g``; int32 holds the ranks of blocks below 2**31
    values). Returns ``(ranks, rmax)``, with the max rank per object."""
    n = offsets.size - 1
    rmax = np.zeros(n, np.int64)
    for k in range(n):
        lo, hi = offsets[k], offsets[k + 1]
        if hi > lo:
            r, m = _dense_rank(g[lo:hi])
            ranks[lo:hi] = r
            rmax[k] = m
    return ranks, rmax


@njit(cache=True, inline="always", error_model="numpy")
def _pearson_from_moments(c11, c22, c12, varies1, varies2):
    if not varies1:
        return np.nan, np.nan
    if not varies2:
        return np.nan, 0.0 if np.isfinite(c12) else np.nan
    if c11 == 0:
        return np.nan, np.nan
    slope = c12 / c11
    if c22 == 0:
        return np.nan, slope
    value = (c12 / np.sqrt(c11)) / np.sqrt(c22)
    return min(1.0, max(-1.0, value)) if np.isfinite(value) else value, slope


@njit(cache=True, nogil=True, error_model="numpy")
def coloc_per_object(
    g1,
    g2,
    offsets,
    n,
    thr_frac,
    compute_rwc,
    numpy_means=False,
    chunk=0,
    frac32=0.0,
    round32=(False, False),
    ranks1=None,
    ranks2=None,
    product32=(False, False),
):
    """Per-object colocalization features over grouped value blocks.

    ``g1``/``g2`` hold both channels' intensities with object ``k`` in
    ``[offsets[k] : offsets[k + 1]]``. ``thr_frac`` is the threshold as a
    fraction of each object's per-channel max (reference ``thr/100``). The rank
    sort for RWC is gated by ``compute_rwc`` so the three rank-free features skip
    it. Returns nine length-``n`` arrays:
    ``(corr, slope, m1, m2, overlap, k1, k2, rwc1, rwc2)``.

    With ``numpy_means`` (the public Pearson wrapper) the object means use NumPy's
    pairwise summation (``chunk`` is ``numpy_sum_chunk()``), so they equal
    ``numpy.mean`` exactly; a serial sum can turn an undefined correlation of a
    constant or high-offset signal finite.

    ``round32`` marks the channels whose threshold NumPy rounds to float32 (float32
    channels in ``precision="input"`` mode): theirs is ``frac32 * max`` in float32,
    with ``frac32`` the float32 fraction. The ``>=`` membership then equals the
    reference's while sums stay float64.

    ``ranks1``/``ranks2``, when given, are ``(ranks, rmax)`` of ``g1``/``g2``: from
    :func:`dense_ranks_grouped` (the wrapper ranks a channel once when several
    channel pairs share it), or from :func:`object_set_ranks` (object-set ranks,
    every object's ``rmax`` the set's) for CellProfiler's RWC.

    The featurizer's fused path computes the same values from :func:`channel_stats`
    (once per channel) and :func:`pair_moments`; this two-pass form is faster for a
    single pair.

    Threshold-derived features default to ``0.0`` for an object with no pixel
    above the combined threshold (matching the reference's initialised values);
    Pearson is threshold-free and is always computed (``NaN`` when undefined).
    """
    corr = np.zeros(n)
    slope = np.zeros(n)
    m1 = np.zeros(n)
    m2 = np.zeros(n)
    overlap = np.zeros(n)
    k1 = np.zeros(n)
    k2 = np.zeros(n)
    rwc1 = np.zeros(n)
    rwc2 = np.zeros(n)

    for k in range(n):
        lo = offsets[k]
        hi = offsets[k + 1]
        cnt = hi - lo
        if cnt == 0:
            # Current main retains missing label slots as zero for every feature.
            continue

        # Pass 1: means + per-channel maxima.
        s1 = 0.0
        s2 = 0.0
        mx1 = -np.inf
        mx2 = -np.inf
        varies1 = False
        varies2 = False
        for i in range(lo, hi):
            v1 = g1[i]
            v2 = g2[i]
            s1 += v1
            s2 += v2
            varies1 = varies1 or v1 != g1[lo]
            varies2 = varies2 or v2 != g2[lo]
            if np.isnan(v1) or v1 > mx1:
                mx1 = v1
            if np.isnan(v2) or v2 > mx2:
                mx2 = v2
        if numpy_means:
            mean1 = numpy_sum(g1[lo:hi], chunk) / cnt
            mean2 = numpy_sum(g2[lo:hi], chunk) / cnt
        else:
            mean1 = s1 / cnt
            mean2 = s2 / cnt

        # The maxima of float32 values are exact in float32.
        if round32[0]:
            tff = np.float64(np.float32(frac32) * np.float32(mx1))
        else:
            tff = thr_frac * mx1
        if round32[1]:
            tss = np.float64(np.float32(frac32) * np.float32(mx2))
        else:
            tss = thr_frac * mx2

        # Per-pixel RWC weights need the object's dense ranks up front.
        if compute_rwc:
            if ranks1 is None:
                r1, r1max = _dense_rank(g1[lo:hi])
                r2, r2max = _dense_rank(g2[lo:hi])
            else:
                r1, r1max = ranks1[0][lo:hi], ranks1[1][k]
                r2, r2max = ranks2[0][lo:hi], ranks2[1][k]
            rmax = r1max if r1max > r2max else r2max
            R = rmax + 1

        # Pass 2: the centred second moments (Pearson r + slope) and the
        # threshold-gated accumulations are INDEPENDENT given pass 1's means and
        # maxima, so they share one sweep over the block (each accumulator's
        # add-order is unchanged -> bit-identical to two separate passes).
        c11 = 0.0
        c22 = 0.0
        c12 = 0.0
        tot_fi = 0.0
        tot_si = 0.0
        sum_fi_c = 0.0
        sum_si_c = 0.0
        sum_fi2_c = 0.0
        sum_si2_c = 0.0
        sum_fisi_c = 0.0
        sum_fiw_c = 0.0
        sum_siw_c = 0.0
        n_comb = 0
        for i in range(lo, hi):
            v1 = g1[i]
            v2 = g2[i]
            d1 = v1 - mean1
            d2 = v2 - mean2
            c11 += d1 * d1
            c22 += d2 * d2
            c12 += d1 * d2
            above1 = v1 >= tff
            above2 = v2 >= tss
            if above1:
                tot_fi += v1
            if above2:
                tot_si += v2
            if above1 and above2:
                n_comb += 1
                sum_fi_c += v1
                sum_si_c += v2
                sum_fi2_c += np.float32(v1 * v1) if product32[0] else v1 * v1
                sum_si2_c += np.float32(v2 * v2) if product32[1] else v2 * v2
                sum_fisi_c += (
                    np.float32(v1 * v2) if product32[0] and product32[1] else v1 * v2
                )
                if compute_rwc:
                    j = i - lo
                    diff = r1[j] - r2[j]
                    if diff < 0:
                        diff = -diff
                    w = (R - diff) / R
                    sum_fiw_c += v1 * w
                    sum_siw_c += v2 * w
        corr[k], slope[k] = _pearson_from_moments(c11, c22, c12, varies1, varies2)

        if not (np.isfinite(tff) and np.isfinite(tss)):
            # A NaN or +inf pixel: undefined, not the zero of an empty selection.
            m1[k] = m2[k] = overlap[k] = k1[k] = k2[k] = np.nan
            if compute_rwc:
                rwc1[k] = rwc2[k] = np.nan
        elif n_comb > 0:
            m1[k] = sum_fi_c / tot_fi
            m2[k] = sum_si_c / tot_si
            # Match the reference without multiplying the squared sums: that
            # product can over/underflow despite a representable overlap.
            overlap[k] = (sum_fisi_c / np.sqrt(sum_fi2_c)) / np.sqrt(sum_si2_c)
            k1[k] = sum_fisi_c / sum_fi2_c
            k2[k] = sum_fisi_c / sum_si2_c
            if compute_rwc:
                rwc1[k] = sum_fiw_c / tot_fi
                rwc2[k] = sum_siw_c / tot_si

    return corr, slope, m1, m2, overlap, k1, k2, rwc1, rwc2


@njit(cache=True, nogil=True, error_model="numpy")
def channel_stats(g, offsets, thr_frac, numpy_means, chunk, frac32, round32):
    """The featurizer's fused path: the per-object terms of :func:`coloc_per_object`
    that need one channel only, computed once per channel:
    ``(mean, threshold, centred sum of squares, sum above threshold, varies)``, each
    length ``n``, with :func:`coloc_per_object`'s arithmetic and add order."""
    n = offsets.size - 1
    mean = np.zeros(n)
    thr = np.zeros(n)
    css = np.zeros(n)
    above = np.zeros(n)
    variation = np.zeros(n, np.bool_)
    for k in range(n):
        lo = offsets[k]
        hi = offsets[k + 1]
        cnt = hi - lo
        if cnt == 0:
            continue
        s = 0.0
        mx = -np.inf
        varies = False
        for i in range(lo, hi):
            v = g[i]
            varies = varies or v != g[lo]
            s += v
            if np.isnan(v) or v > mx:
                mx = v
        mu = numpy_sum(g[lo:hi], chunk) / cnt if numpy_means else s / cnt
        # The maxima of float32 values are exact in float32.
        if round32:
            t = np.float64(np.float32(frac32) * np.float32(mx))
        else:
            t = thr_frac * mx
        c = 0.0
        a = 0.0
        for i in range(lo, hi):
            v = g[i]
            d = v - mu
            c += d * d
            if v >= t:
                a += v
        mean[k] = mu
        thr[k] = t
        css[k] = c
        above[k] = a
        variation[k] = varies
    return mean, thr, css, above, variation


@njit(cache=True, nogil=True, error_model="numpy")
def pair_moments(
    g1,
    g2,
    offsets,
    stats1,
    stats2,
    compute_rwc,
    ranks1,
    ranks2,
    compute_overlap,
    product32,
):
    """The featurizer's per-pair features from both channels' :func:`channel_stats`
    and one pass over the pair, with :func:`coloc_per_object`'s arithmetic:
    ``(corr, slope, m1, m2, rwc1, rwc2, corr_rev, slope_rev, overlap, k1, k2)``,
    ``corr_rev`` and ``slope_rev`` being Pearson's r and slope with the channels
    swapped. ``product32`` marks the float32 channels, whose products are formed in
    float32 as in :func:`coloc_per_object`."""
    n = offsets.size - 1
    mean1, thr1, css1, above1, varies1 = stats1
    mean2, thr2, css2, above2, varies2 = stats2
    r1, rmax1 = ranks1
    r2, rmax2 = ranks2
    corr = np.zeros(n)
    slope = np.zeros(n)
    m1 = np.zeros(n)
    m2 = np.zeros(n)
    rwc1 = np.zeros(n)
    rwc2 = np.zeros(n)
    corr_rev = np.zeros(n)
    slope_rev = np.zeros(n)
    overlap = np.zeros(n)
    k1 = np.zeros(n)
    k2 = np.zeros(n)
    for k in range(n):
        lo = offsets[k]
        hi = offsets[k + 1]
        if hi == lo:
            # Current main retains missing label slots as zero for every feature.
            continue
        mu1 = mean1[k]
        mu2 = mean2[k]
        tff = thr1[k]
        tss = thr2[k]
        R = 0
        if compute_rwc:
            R = max(rmax1[k], rmax2[k]) + 1
        c12 = 0.0
        sum_fi_c = 0.0
        sum_si_c = 0.0
        sum_fiw_c = 0.0
        sum_siw_c = 0.0
        sum_fi2_c = 0.0
        sum_si2_c = 0.0
        sum_fisi_c = 0.0
        n_comb = 0
        for i in range(lo, hi):
            v1 = g1[i]
            v2 = g2[i]
            c12 += (v1 - mu1) * (v2 - mu2)
            if v1 >= tff and v2 >= tss:
                n_comb += 1
                sum_fi_c += v1
                sum_si_c += v2
                if compute_overlap:
                    sum_fi2_c += np.float32(v1 * v1) if product32[0] else v1 * v1
                    sum_si2_c += np.float32(v2 * v2) if product32[1] else v2 * v2
                    sum_fisi_c += (
                        np.float32(v1 * v2)
                        if product32[0] and product32[1]
                        else v1 * v2
                    )
                if compute_rwc:
                    diff = abs(np.int64(r1[i]) - np.int64(r2[i]))
                    w = (R - diff) / R
                    sum_fiw_c += v1 * w
                    sum_siw_c += v2 * w
        c11 = css1[k]
        c22 = css2[k]
        corr[k], slope[k] = _pearson_from_moments(c11, c22, c12, varies1[k], varies2[k])
        corr_rev[k], slope_rev[k] = _pearson_from_moments(
            c22, c11, c12, varies2[k], varies1[k]
        )
        if not (np.isfinite(tff) and np.isfinite(tss)):
            m1[k] = m2[k] = np.nan  # as in coloc_per_object
            if compute_overlap:
                overlap[k] = k1[k] = k2[k] = np.nan
            if compute_rwc:
                rwc1[k] = rwc2[k] = np.nan
        elif n_comb > 0:
            m1[k] = sum_fi_c / above1[k]
            m2[k] = sum_si_c / above2[k]
            if compute_overlap:
                overlap[k] = (sum_fisi_c / np.sqrt(sum_fi2_c)) / np.sqrt(sum_si2_c)
                k1[k] = sum_fisi_c / sum_fi2_c
                k2[k] = sum_fisi_c / sum_si2_c
            if compute_rwc:
                rwc1[k] = sum_fiw_c / above1[k]
                rwc2[k] = sum_siw_c / above2[k]
    return corr, slope, m1, m2, rwc1, rwc2, corr_rev, slope_rev, overlap, k1, k2


@njit(cache=True, nogil=True, error_model="numpy")
def coloc_image(
    masks,
    pix1,
    pix2,
    thr_frac,
    compute_rwc,
    numpy_means,
    chunk,
    frac32,
    round1,
    round2,
    ranks1=None,
    ranks2=None,
):
    """:func:`coloc_per_object` of one ``(Z, Y, X)`` image triple, grouped by
    :func:`group_pairs`, in one GIL-free call: the grouped pixels are allocated
    and freed here and never reach Python."""
    g1, g2, offsets = group_pairs(masks, pix1, pix2)
    n = offsets.size - 1
    rounding = (round1, round2)
    return coloc_per_object(
        g1,
        g2,
        offsets,
        n,
        thr_frac,
        compute_rwc,
        numpy_means,
        chunk,
        frac32,
        rounding,
        ranks1,
        ranks2,
        (pix1.dtype == np.dtype(np.float32), pix2.dtype == np.dtype(np.float32)),
    )


@njit(cache=True, nogil=True)
def channel_ranks(masks, pixels):
    """:func:`dense_ranks_grouped` of one channel, grouped as :func:`coloc_image`
    groups it, in one GIL-free call."""
    g, _, offsets = group_pairs(masks, pixels, pixels)
    return dense_ranks_grouped(g, offsets, np.zeros(g.size, np.int64))


@njit(cache=True, nogil=True)
def object_set_ranks(masks, pixels):
    """One channel's dense ranks over the whole foreground (the reference's
    ``numpy.unique`` inverse), grouped as :func:`coloc_image` groups pixels, with the
    object set's max rank for every object. ``finite`` is False if a foreground
    pixel is not. Returns ``(ranks, rmax, finite)``."""
    g, _, offsets = group_pairs(masks, pixels, pixels)
    return object_set_ranks_grouped(g, offsets.size - 1)


@njit(cache=True, nogil=True)
def object_set_ranks_grouped(g, n):
    """:func:`object_set_ranks` of one channel already grouped over ``n`` objects."""
    for v in g:
        if not np.isfinite(v):
            return np.zeros(0, np.int64), np.zeros(n, np.int64), False
    if g.size == 0:
        return np.zeros(0, np.int64), np.zeros(n, np.int64), True
    ranks, r = _dense_rank(g)
    return ranks, np.full(n, r, np.int64), True


@njit(cache=True, nogil=True)
def _dense_rank_radix(vals):
    """:func:`_dense_rank` of non-NaN values by an LSD radix sort of order-preserving
    integer keys (``-0.0`` folded into ``0.0``). It sorts only the window of key bits
    that vary within ``vals`` (widened float32 has 29 constant low bits, and one
    object's values often share their top bits), in passes of at most
    ``_RADIX_BITS`` bits (``_RADIX_BITS_LARGE`` for blocks of ``_RADIX_LARGE`` values
    or more)."""
    m = vals.size
    keys = (vals + 0.0).view(np.uint64)  # a copy; + 0.0 folds -0.0 into 0.0
    sign = np.uint64(1) << np.uint64(63)
    k_or = np.uint64(0)
    k_and = ~np.uint64(0)
    for i in range(m):
        k = ~keys[i] if keys[i] & sign else keys[i] | sign
        keys[i] = k
        k_or |= k
        k_and &= k
    varying = k_or ^ k_and
    if varying == 0:
        return np.zeros(m, np.int64), 0
    low = 0
    while not (varying >> np.uint64(low)) & np.uint64(1):
        low += 1
    high = 63
    while not (varying >> np.uint64(high)) & np.uint64(1):
        high -= 1
    digit_bits = _RADIX_BITS_LARGE if m >= _RADIX_LARGE else _RADIX_BITS
    passes = (high - low + digit_bits) // digit_bits
    bits = (high - low + passes) // passes  # ceil(width / passes)
    digit = np.uint64((1 << bits) - 1)
    counts = np.empty(1 << bits, np.int64)
    order = np.arange(m)
    next_keys = np.empty(m, np.uint64)
    next_order = np.empty(m, np.int64)
    for p in range(passes):
        shift = np.uint64(low + p * bits)
        counts[:] = 0
        for i in range(m):
            counts[(keys[i] >> shift) & digit] += 1
        total = 0
        for d in range(1 << bits):
            counts[d], total = total, total + counts[d]
        for i in range(m):  # keys move with their indices: sequential reads
            d = (keys[i] >> shift) & digit
            next_keys[counts[d]] = keys[i]
            next_order[counts[d]] = order[i]
            counts[d] += 1
        keys, next_keys = next_keys, keys
        order, next_order = next_order, order
    ranks = np.empty(m, np.int64)
    r = 0
    ranks[order[0]] = 0
    for j in range(1, m):
        r += keys[j] != keys[j - 1]
        ranks[order[j]] = r
    return ranks, r
