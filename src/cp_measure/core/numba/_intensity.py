"""Numba kernel for one 2D image's intensity features.

A mask's layout (:func:`intensity_layout_2d`) is built once and shared by every channel
measured with it: each object's row runs in raster order and, per pixel, whether it lies
on the object's inner boundary. :func:`fill_intensity_2d` then measures one channel,
object by object. One pass over an object's runs accumulates its sums, extrema and edge
statistics in raster order, so every sum adds in the same order as
:func:`cp_measure.core.numba.measureobjectintensity._intensity_volume` and the results
are bit-identical. An object whose negative and positive pixels cancel sums them as
NumPy does instead (:func:`input_dtype_sum`), so a mass that cancels to exactly zero,
and with it the centroids, agrees with the NumPy backend. The quartiles, median and
MAD come from a histogram of the object's values: only the bins that hold the ranks
read are sorted.

Column order matches ``_intensity_volume``'s ``measurement_names`` (16 base, then 5
edge). 3D volumes stay on the serial path.
"""

import math

import numpy as np
from numba import njit

from cp_measure.primitives._segment_numba import _interp_pos, _pairwise_sum, numpy_sum

N_BASE = 16
N_EDGE = 5

# ``input_dtype_sum``'s ``kind``: the pixels' dtype before widening to float64.
SUM_KINDS = {"d": 0, "f": 1, "e": 2}  # float64, float32, float16; other dtypes: -1
# Unit roundoff of float64, float32 and float16, by ``SUM_KINDS`` value.
_UNIT_ROUNDOFF = (2.0**-53, 2.0**-24, 2.0**-11)


@njit(cache=True, nogil=True, inline="always")
def _gamma(n, u):
    """Higham's ``gamma_n = n u / (1 - n u)``, or ``inf`` once ``n u >= 1``."""
    nu = n * u
    return nu / (1.0 - nu) if nu < 1.0 else np.inf


@njit(cache=True, nogil=True, inline="always")
def _cancels(total, abs_total, count, low, high, kind):
    """Whether NumPy's sum of an object's ``count`` finite pixels in their dtype
    ``kind`` could be exactly zero, given their float64 sum ``total`` and sum of
    magnitudes ``abs_total``.

    Any summation order of n values is within ``gamma_n * sum|v|`` of the exact sum
    (Higham, Accuracy and Stability of Numerical Algorithms, 2nd ed., eq. 4.4), so
    NumPy's sum can only be zero if ``|total|`` is within the float64 and the
    input-dtype bounds together. Only objects with both signs can cancel.
    """
    if kind < 0 or not (low < 0 < high):
        return False
    gamma = _gamma(count, _UNIT_ROUNDOFF[0]) + _gamma(count, _UNIT_ROUNDOFF[kind])
    # Factor 2: covers the rounding of abs_total itself and float16's extra
    # float32 step per addition. It only selects objects to re-sum: whether the
    # mass is zero is decided by that NumPy-order sum (input_dtype_sum) alone.
    return abs(total) <= 2.0 * gamma * abs_total


@njit(cache=True, nogil=True)
def _round_half(x):
    """``x`` rounded to the nearest float16 (ties to even), as a float64."""
    a = abs(x)
    if a >= 65520.0:  # rounds past float16's largest finite value
        return math.copysign(math.inf, x)
    exponent = math.frexp(a)[1]
    quantum = 2.0 ** max(exponent - 11, -24)
    return np.rint(x / quantum) * quantum


@njit(cache=True, nogil=True)
def input_dtype_sum(values, kind, chunk, scratch):
    """``values.sum()`` of an object's finite pixels as NumPy computes it in their
    dtype ``kind`` (:data:`SUM_KINDS`), from the float64 ``values``: a pairwise sum
    in float64 or float32, and for float16 in float32 rounded to float16 after each
    ``chunk`` (``numpy_sum_chunk()``). ``scratch`` holds at least ``values.size``
    float32 values when ``kind`` is 1 or 2.
    """
    if kind == 0:
        return numpy_sum(values, chunk)
    n = values.size
    for i in range(n):
        scratch[i] = np.float32(values[i])
    narrow = scratch[:n]
    if kind == 1:
        return np.float64(numpy_sum(narrow, chunk))
    step = chunk if chunk > 0 else max(n, 1)
    total = 0.0
    for lo in range(0, n, step):
        part = np.float32(total) + _pairwise_sum(narrow, lo, min(step, n - lo))
        total = _round_half(np.float64(part))
    return total


@njit(cache=True, nogil=True)
def cancelling_sums(values, seg0, xc, yc, zc, count, total, low, high, kind, chunk):
    """For each object whose pixels may cancel (:func:`_cancels`, from its
    ``count``, float64 ``total``, ``low`` and ``high``), its mass (:func:`input_dtype_sum`) and
    its ``x * v``, ``y * v`` and ``z * v`` sums as NumPy reduces them (pairwise, in
    float64), and which objects those are. The other inputs are as from
    ``flatten_numba``.
    """
    n = low.size
    sums = np.empty((4, n))
    cancels = np.zeros(n, np.bool_)
    if kind < 0:
        return sums, cancels
    mixed = (low < 0) & (high > 0)
    if not mixed.any():
        return sums, cancels
    abs_total = np.zeros(n)
    for i in range(values.size):
        if mixed[seg0[i]]:
            abs_total[seg0[i]] += abs(values[i])
    for k in range(n):
        cancels[k] = _cancels(total[k], abs_total[k], count[k], low[k], high[k], kind)
    if not cancels.any():
        return sums, cancels
    offsets = np.zeros(n + 1, np.int64)
    for i in range(values.size):
        if cancels[seg0[i]]:
            offsets[seg0[i] + 1] += 1
    largest = 0
    for k in range(n):
        largest = max(largest, offsets[k + 1])
        offsets[k + 1] += offsets[k]
    grouped = np.empty((4, offsets[n]), np.float64)
    fill = offsets[:-1].copy()
    for i in range(values.size):
        k = seg0[i]
        if cancels[k]:
            v = values[i]
            j = fill[k]
            grouped[0, j] = v
            grouped[1, j] = xc[i] * v
            grouped[2, j] = yc[i] * v
            grouped[3, j] = zc[i] * v
            fill[k] += 1
    scratch = np.empty(largest if kind > 0 else 0, np.float32)
    for k in range(n):
        if cancels[k]:
            lo, hi = offsets[k], offsets[k + 1]
            sums[0, k] = input_dtype_sum(grouped[0, lo:hi], kind, chunk, scratch)
            for axis in range(1, 4):
                sums[axis, k] = numpy_sum(grouped[axis, lo:hi], chunk)
    return sums, cancels


@njit(cache=True, nogil=True)
def intensity_layout_2d(mask, edge):
    """Per-mask layout for :func:`fill_intensity_2d`, for labels ``1..mask.max()`` of a
    signed integer ``mask`` (``_layout_2d`` converts other label dtypes).

    Returns ``(offsets, run_offsets, run_row, run_col, run_len, on_edge)``: object
    ``k``'s pixels are ``offsets[k]:offsets[k + 1]`` in raster order, made of the row
    runs ``run_offsets[k]:run_offsets[k + 1]``. ``on_edge[p]`` marks pixel ``p`` of that
    order when one of its in-image 4-neighbours has another label (empty without
    ``edge``), as ``skimage.segmentation.find_boundaries(mode="inner")``.
    """
    H, W = mask.shape
    n = np.int64(0)
    for r in range(H):
        for c in range(W):
            n = max(n, mask[r, c])
    offsets = np.zeros(n + 1, np.int64)
    run_offsets = np.zeros(n + 1, np.int64)
    for r in range(H):
        prev = 0
        for c in range(W):
            label = mask[r, c]
            if label > 0:
                offsets[label] += 1
                if label != prev:
                    run_offsets[label] += 1
            prev = label
    for k in range(n):
        offsets[k + 1] += offsets[k]
        run_offsets[k + 1] += run_offsets[k]
    run_row = np.empty(run_offsets[n], np.int32)
    run_col = np.empty(run_offsets[n], np.int32)
    run_len = np.empty(run_offsets[n], np.int32)
    on_edge = np.zeros(offsets[n] if edge else 0, np.uint8)
    next_run = run_offsets[:n].copy()
    next_pixel = offsets[:n].copy()
    for r in range(H):
        c = 0
        while c < W:
            label = mask[r, c]
            if label <= 0:
                c += 1
                continue
            start = c
            while c < W and mask[r, c] == label:
                c += 1
            k = label - 1
            q = next_run[k]
            next_run[k] = q + 1
            run_row[q] = r
            run_col[q] = start
            run_len[q] = c - start
            p = next_pixel[k]
            next_pixel[k] = p + c - start
            if edge:
                # Within a run the left and right neighbours share the label; at its
                # ends they differ unless the run touches the image border.
                for cc in range(start, c):
                    if (
                        (r > 0 and mask[r - 1, cc] != label)
                        or (r < H - 1 and mask[r + 1, cc] != label)
                        or (cc == start and cc > 0)
                        or (cc == c - 1 and cc < W - 1)
                    ):
                        on_edge[p + cc - start] = 1
    return offsets, run_offsets, run_row, run_col, run_len, on_edge


@njit(cache=True, nogil=True, inline="always")
def _bin(v, lo, scale, last):
    """Histogram bin of ``v`` in ``0..last``: never decreases as ``v`` grows, so lower
    bins hold smaller values. Clamped before the integer conversion, so a NaN or
    infinite product (a span that overflows or underflows ``scale``) stays in range."""
    x = (v - lo) * scale
    if not x > 0.0:
        return 0
    return int(x) if x < last else last


@njit(cache=True, nogil=True)
def _small_sort(a):
    for i in range(1, a.shape[0]):
        x = a[i]
        j = i - 1
        while j >= 0 and a[j] > x:
            a[j + 1] = a[j]
            j -= 1
        a[j + 1] = x


@njit(cache=True, nogil=True, inline="always")
def _group_by_bin(x, bins, starts, nbins, out):
    """Write ``x`` into ``out`` grouped by bin, in order within each bin. On entry
    ``starts[b + 2]`` counts bin ``b``'s values and ``bins`` holds each value's bin; on
    exit bin ``b`` is ``out[starts[b] : starts[b + 1]]``."""
    starts[0] = 0
    starts[1] = 0
    for b in range(nbins):
        starts[b + 2] += starts[b + 1]
    for i in range(x.shape[0]):
        b = bins[i]
        out[starts[b + 1]] = x[i]
        starts[b + 1] += 1


@njit(cache=True, nogil=True)
def _sort_bin(a):
    """Sort ``a`` in place: by insertion when short, else bucket by bucket over its own
    range, so one bin holding most of an object (one far outlier stretches the
    object's histogram) still sorts in linear time on spread values."""
    n = a.shape[0]
    if n <= 64:
        _small_sort(a)
        return
    low = a.min()
    high = a.max()
    if not high > low:
        return
    nbins = n // 4 + 1
    last = nbins - 1
    scale = nbins / (high - low)
    # Allocated here: few bins hold more than 64 values, and passing work arrays
    # through every call costs reference counting per object.
    starts = np.zeros(nbins + 2, np.int64)
    bins = np.empty(n, np.int32)
    tmp = np.empty(n, a.dtype)
    for i in range(n):
        b = _bin(a[i], low, scale, last)
        bins[i] = b
        starts[b + 2] += 1
    _group_by_bin(a, bins, starts, nbins, tmp)
    for b in range(nbins):
        bucket = tmp[starts[b] : starts[b + 1]]
        if bucket.shape[0] <= 64:
            _small_sort(bucket)
        else:
            bucket.sort()
    a[:] = tmp


@njit(cache=True, nogil=True, inline="always")
def _sorted_at(binned, starts, nbins, done, pos):
    """The value at position ``pos`` of the sorted values. ``binned`` holds them grouped
    by bin (bin ``b`` at ``starts[b]:starts[b + 1]``); a bin is sorted when first read."""
    lo, hi = 0, nbins
    while lo < hi:  # the last bin starting at or before pos
        mid = (lo + hi) >> 1
        if starts[mid + 1] <= pos:
            lo = mid + 1
        else:
            hi = mid
    if not done[lo]:
        members = binned[starts[lo] : starts[lo + 1]]
        if members.shape[0] <= 64:  # most bins: skip the call into _sort_bin
            _small_sort(members)
        else:
            _sort_bin(members)
        done[lo] = 1
    return binned[pos]


@njit(cache=True, nogil=True)
def _kth_deviation(binned, starts, nbins, done, median, split, n, k):
    """The ``k``-th smallest (0-based) ``|v - median|`` of the ``n`` sorted values,
    without forming the deviations: it is the ``k``-th of the union of the ascending
    sequences ``median - s[split - 1 - i]`` and ``s[split + j] - median`` (``split`` is
    the first position with ``s >= median``), found by binary search on how many come
    from the first."""
    n_low = split
    n_high = n - split
    lo = max(0, k + 1 - n_high)
    hi = min(k + 1, n_low)
    while lo < hi:
        i = (lo + hi) >> 1
        j = k + 1 - i
        if i < n_low and j > 0:
            below = median - _sorted_at(binned, starts, nbins, done, split - 1 - i)
            above = _sorted_at(binned, starts, nbins, done, split + j - 1) - median
            if below < above:
                lo = i + 1
                continue
        hi = i
    j = k + 1 - lo
    below = (
        median - _sorted_at(binned, starts, nbins, done, split - lo) if lo > 0 else -1.0
    )
    above = (
        _sorted_at(binned, starts, nbins, done, split + j - 1) - median
        if j > 0
        else -1.0
    )
    return max(below, above)


@njit(cache=True, nogil=True, error_model="numpy")
def _order_stats(values, low, high, mean, legacy, starts, bins, binned, done):
    """Population std, lower quartile, median, upper quartile and MAD of ``values``
    (finite, with minimum ``low`` and maximum ``high``), with the NumPy reference's
    arithmetic: the quantiles interpolate between the same sorted values, and the std
    sums squared residuals in the given order. The work arrays are reused across
    objects; ``starts`` holds at least ``len(values) // 4 + 3`` entries."""
    n = values.shape[0]
    q1_lo, q1_hi, q1_f = _interp_pos(n, 0.25, legacy)
    q2_lo, q2_hi, q2_f = _interp_pos(n, 0.5, legacy)
    q3_lo, q3_hi, q3_f = _interp_pos(n, 0.75, legacy)
    # A constant object (high == low) makes scale infinite; _bin then puts every value
    # in bin 0, which needs no sorting.
    nbins = n // 4 + 1
    last = nbins - 1
    scale = nbins / (high - low)
    starts = starts[: nbins + 2]
    starts[:] = 0
    ss = 0.0
    for i in range(n):  # the std's residuals and the histogram in one pass
        v = values[i]
        d = v - mean
        ss += d * d
        b = _bin(v, low, scale, last)
        bins[i] = b
        starts[b + 2] += 1
    _group_by_bin(values, bins, starts, nbins, binned)
    sorted_bins = done[:nbins]
    sorted_bins[:] = 0

    def at(pos):
        return _sorted_at(binned, starts, nbins, sorted_bins, pos)

    lower = at(q1_lo) * (1.0 - q1_f) + at(q1_hi) * q1_f
    median = at(q2_lo) * (1.0 - q2_f) + at(q2_hi) * q2_f
    upper = at(q3_lo) * (1.0 - q3_f) + at(q3_hi) * q3_f
    # first sorted position holding a value >= median: inside the median's bin
    b = _bin(median, low, scale, last)
    split = starts[b]
    if split < starts[b + 1]:
        at(split)  # sorts the bin
        while split < starts[b + 1] and binned[split] < median:
            split += 1
    # In 2D the MAD reads the deviations at the median's ranks.
    d_lo = _kth_deviation(binned, starts, nbins, sorted_bins, median, split, n, q2_lo)
    d_hi = d_lo
    if q2_hi != q2_lo:
        d_hi = _kth_deviation(
            binned, starts, nbins, sorted_bins, median, split, n, q2_hi
        )
    return np.sqrt(ss / n), lower, median, upper, d_lo * (1.0 - q2_f) + d_hi * q2_f


@njit(cache=True, nogil=True, error_model="numpy")
def fill_intensity_2d(
    offsets,
    run_offsets,
    run_row,
    run_col,
    run_len,
    on_edge,
    pixels,
    legacy,
    edge,
    kind,
    chunk,
    out,
):
    """Fill ``out[:, :n]`` with the intensity features of one 2D image ``pixels``
    measured with the mask of the layout (:func:`intensity_layout_2d`), whose dtype
    before widening is ``kind`` (see :func:`input_dtype_sum`); ``out`` has
    ``N_BASE`` rows, plus ``N_EDGE`` with ``edge``, and must be zero-filled: objects
    without a finite pixel (or edge pixel) keep those zeros, as the reference reports.
    """
    n = offsets.shape[0] - 1
    largest = 0
    for k in range(n):
        largest = max(largest, offsets[k + 1] - offsets[k])
    values = np.empty(largest, np.float64)
    edge_values = np.empty(largest if edge else 0, np.float64)
    starts = np.empty(largest // 4 + 3, np.int64)
    done = np.empty(largest // 4 + 2, np.uint8)
    bins = np.empty(largest, np.int32)
    binned = np.empty(largest, np.float64)
    scratch = np.empty(largest if kind > 0 else 0, np.float32)
    moments = np.empty((2, largest if kind >= 0 else 0), np.float64)
    one = np.uint64(1)
    for k in range(n):
        total = 0.0
        abs_total = 0.0
        low = np.inf
        high = -np.inf
        high_x = 0.0
        high_y = 0.0
        sum_x = 0.0
        sum_y = 0.0
        sum_xi = 0.0
        sum_yi = 0.0
        edge_total = 0.0
        edge_low = np.inf
        edge_high = -np.inf
        # Unsigned positions: numba skips its negative-index handling for them.
        pos = np.uint64(offsets[k])
        count = np.uint64(0)
        edge_count = np.uint64(0)
        for q in range(run_offsets[k], run_offsets[k + 1]):
            y = float(run_row[q])
            x = float(run_col[q]) - 1.0
            row = pixels[run_row[q], run_col[q] : run_col[q] + run_len[q]]
            for j in range(run_len[q]):
                x += 1.0
                v = np.float64(row[j])
                if not np.isfinite(v):
                    pos += one
                    continue
                total += v
                abs_total += abs(v)
                if v < low:
                    low = v
                if v >= high:  # the last maximum in raster order, as the reference
                    high = v
                    high_x = x
                    high_y = y
                sum_x += x
                sum_y += y
                sum_xi += x * v
                sum_yi += y * v
                values[count] = v
                count += one
                if edge and on_edge[pos]:
                    edge_values[edge_count] = v
                    edge_count += one
                    edge_total += v
                    if v < edge_low:
                        edge_low = v
                    if v > edge_high:
                        edge_high = v
                pos += one
        if edge and edge_count > 0:
            ne = np.int64(edge_count)
            edge_mean = edge_total / ne
            ss = 0.0
            for i in range(ne):
                d = edge_values[i] - edge_mean
                ss += d * d
            out[16, k] = edge_total
            out[17, k] = edge_mean
            out[18, k] = np.sqrt(ss / ne)
            out[19, k] = edge_low
            out[20, k] = edge_high
        if count == 0:
            continue
        nv = np.int64(count)
        if _cancels(total, abs_total, nv, low, high, kind):
            # NumPy's reduction order, so a mass that cancels to zero matches.
            total = input_dtype_sum(values[:nv], kind, chunk, scratch)
            i = 0
            for q in range(run_offsets[k], run_offsets[k + 1]):
                y = float(run_row[q])
                x = float(run_col[q]) - 1.0
                row = pixels[run_row[q], run_col[q] : run_col[q] + run_len[q]]
                for j in range(run_len[q]):
                    x += 1.0
                    v = np.float64(row[j])
                    if np.isfinite(v):
                        moments[0, i] = x * v
                        moments[1, i] = y * v
                        i += 1
            sum_xi = numpy_sum(moments[0, :nv], chunk)
            sum_yi = numpy_sum(moments[1, :nv], chunk)
        mean = total / nv
        std, lower, median, upper, mad = _order_stats(
            values[:nv],
            low,
            high,
            mean,
            legacy,
            starts,
            bins,
            binned,
            done,
        )
        cm_x = sum_x / nv
        cm_y = sum_y / nv
        mass = total if total != 0 else np.nan
        cmi_x = sum_xi / mass
        cmi_y = sum_yi / mass
        cmi_z = 0.0 / mass
        out[0, k] = total
        out[1, k] = mean
        out[2, k] = std
        out[3, k] = low
        out[4, k] = high
        out[5, k] = np.sqrt(
            (cm_x - cmi_x) ** 2 + (cm_y - cmi_y) ** 2 + (0.0 - cmi_z) ** 2
        )
        out[6, k] = lower
        out[7, k] = median
        out[8, k] = mad
        out[9, k] = upper
        out[10, k] = cmi_x
        out[11, k] = cmi_y
        out[12, k] = cmi_z
        out[13, k] = high_x
        out[14, k] = high_y  # out[15] (the z of the maximum) stays 0
