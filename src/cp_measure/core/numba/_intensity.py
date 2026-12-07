"""Numba kernel for one 2D image's intensity features.

A mask's layout (:func:`intensity_layout_2d`) is built once and shared by every channel
measured with it: each object's row runs in raster order and, per pixel, whether it lies
on the object's inner boundary. :func:`fill_intensity_2d` then measures one channel,
object by object. One pass over an object's runs accumulates its sums, extrema and edge
statistics in raster order, so every sum adds in the same order as
:func:`cp_measure.core.numba.measureobjectintensity._intensity_volume` and the results
are bit-identical. The quartiles, median and MAD come from a histogram of the object's
values: only the bins that hold the ranks read are sorted.

Column order matches ``_intensity_volume``'s ``measurement_names`` (16 base, then 5
edge). 3D volumes stay on the serial path.
"""

import numpy as np
from numba import njit

from cp_measure.primitives._segment_numba import _interp_pos

N_BASE = 16
N_EDGE = 5


@njit(cache=True, nogil=True)
def intensity_layout_2d(mask, edge):
    """Per-mask layout for :func:`fill_intensity_2d`, for labels ``1..mask.max()``.

    Returns ``(offsets, run_offsets, run_row, run_col, run_len, on_edge)``: object
    ``k``'s pixels are ``offsets[k]:offsets[k + 1]`` in raster order, made of the row
    runs ``run_offsets[k]:run_offsets[k + 1]``. ``on_edge[p]`` marks pixel ``p`` of that
    order when one of its in-image 4-neighbours has another label (empty without
    ``edge``), as ``skimage.segmentation.find_boundaries(mode="inner")``.
    """
    H, W = mask.shape
    # Labels read as int64: any integer dtype (uint64 included) indexes the same way.
    n = np.int64(0)
    for r in range(H):
        for c in range(W):
            n = max(n, np.int64(mask[r, c]))
    offsets = np.zeros(n + 1, np.int64)
    run_offsets = np.zeros(n + 1, np.int64)
    for r in range(H):
        prev = np.int64(0)
        for c in range(W):
            label = np.int64(mask[r, c])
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
            label = np.int64(mask[r, c])
            if label <= 0:
                c += 1
                continue
            start = c
            while c < W and np.int64(mask[r, c]) == label:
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
                for cc in range(start, c):
                    if (
                        (r > 0 and np.int64(mask[r - 1, cc]) != label)
                        or (r < H - 1 and np.int64(mask[r + 1, cc]) != label)
                        or (cc > 0 and np.int64(mask[r, cc - 1]) != label)
                        or (cc < W - 1 and np.int64(mask[r, cc + 1]) != label)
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


@njit(cache=True, nogil=True)
def _sort_bin(a, counts, bins, tmp):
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
    starts = counts[: nbins + 1]
    starts[:] = 0
    for i in range(n):
        b = _bin(a[i], low, scale, last)
        bins[i] = b
        starts[b + 1] += 1
    for b in range(nbins):
        starts[b + 1] += starts[b]
    for i in range(n):
        b = bins[i]
        tmp[starts[b]] = a[i]
        starts[b] += 1
    lo = 0
    for b in range(nbins):  # starts[b] is now the end of bucket b
        bucket = tmp[lo : starts[b]]
        if bucket.shape[0] <= 64:
            _small_sort(bucket)
        else:
            bucket.sort()
        lo = starts[b]
    a[:] = tmp[:n]


@njit(cache=True, nogil=True, inline="always")
def _sorted_at(binned, starts, nbins, done, pos, work):
    """The value at position ``pos`` of the sorted values. ``binned`` holds them grouped
    by bin (bin ``b`` at ``starts[b]:starts[b + 1]``); a bin is sorted when first read,
    with the ``work`` arrays of :func:`_sort_bin`."""
    lo, hi = 0, nbins
    while lo < hi:  # the last bin starting at or before pos
        mid = (lo + hi) >> 1
        if starts[mid + 1] <= pos:
            lo = mid + 1
        else:
            hi = mid
    if not done[lo]:
        _sort_bin(binned[starts[lo] : starts[lo + 1]], work[0], work[1], work[2])
        done[lo] = 1
    return binned[pos]


@njit(cache=True, nogil=True)
def _kth_deviation(binned, starts, nbins, done, median, split, n, k, work):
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
            below = median - _sorted_at(
                binned, starts, nbins, done, split - 1 - i, work
            )
            above = (
                _sorted_at(binned, starts, nbins, done, split + j - 1, work) - median
            )
            if below < above:
                lo = i + 1
                continue
        hi = i
    j = k + 1 - lo
    below = (
        median - _sorted_at(binned, starts, nbins, done, split - lo, work)
        if lo > 0
        else -1.0
    )
    above = (
        _sorted_at(binned, starts, nbins, done, split + j - 1, work) - median
        if j > 0
        else -1.0
    )
    return below if below > above else above


@njit(cache=True, nogil=True, error_model="numpy")
def _order_stats(
    values, low, high, mean, legacy, counts, scratch, bins, binned, done, work
):
    """Population std, lower quartile, median, upper quartile and MAD of ``values``
    (finite, with minimum ``low`` and maximum ``high``), with the NumPy reference's
    arithmetic: the quantiles interpolate between the same sorted values, and the std
    sums squared residuals in the given order. The work arrays are reused across
    objects."""
    n = values.shape[0]
    q1_lo, q1_hi, q1_f = _interp_pos(n, 0.25, legacy)
    q2_lo, q2_hi, q2_f = _interp_pos(n, 0.5, legacy)
    q3_lo, q3_hi, q3_f = _interp_pos(n, 0.75, legacy)
    m_lo, m_hi, m_f = _interp_pos(n, 0.5, legacy)
    ss = 0.0
    if high == low:  # all values equal
        for i in range(n):
            d = values[i] - mean
            ss += d * d
        median = low * (1.0 - q2_f) + low * q2_f
        dev = abs(low - median)
        return (
            np.sqrt(ss / n),
            low * (1.0 - q1_f) + low * q1_f,
            median,
            low * (1.0 - q3_f) + low * q3_f,
            dev * (1.0 - m_f) + dev * m_f,
        )
    nbins = n // 4 + 1
    last = nbins - 1
    scale = nbins / (high - low)
    starts = counts[: nbins + 1]
    starts[:] = 0
    for i in range(n):  # the std's residuals and the histogram in one pass
        v = values[i]
        d = v - mean
        ss += d * d
        b = _bin(v, low, scale, last)
        bins[i] = b
        starts[b + 1] += 1
    for b in range(nbins):
        starts[b + 1] += starts[b]
    fill = scratch[:nbins]
    fill[:] = starts[:nbins]
    for i in range(n):  # group the values by bin
        b = bins[i]
        binned[fill[b]] = values[i]
        fill[b] += 1
    sorted_bins = done[:nbins]
    sorted_bins[:] = 0

    def at(pos):
        return _sorted_at(binned, starts, nbins, sorted_bins, pos, work)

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
    d_lo = _kth_deviation(
        binned, starts, nbins, sorted_bins, median, split, n, m_lo, work
    )
    d_hi = d_lo
    if m_hi != m_lo:
        d_hi = _kth_deviation(
            binned, starts, nbins, sorted_bins, median, split, n, m_hi, work
        )
    return np.sqrt(ss / n), lower, median, upper, d_lo * (1.0 - m_f) + d_hi * m_f


@njit(cache=True, nogil=True, error_model="numpy")
def fill_intensity_2d(
    offsets, run_offsets, run_row, run_col, run_len, on_edge, pixels, legacy, edge, out
):
    """Fill ``out[:, :n]`` with the intensity features of one 2D image ``pixels``
    measured with the mask of the layout (:func:`intensity_layout_2d`); ``out`` has
    ``N_BASE`` rows, plus ``N_EDGE`` with ``edge``. Objects without a finite pixel get
    zeros; edge features stay as ``out`` holds them for objects without a finite edge
    pixel.
    """
    n = offsets.shape[0] - 1
    largest = 0
    for k in range(n):
        largest = max(largest, offsets[k + 1] - offsets[k])
    values = np.empty(largest, np.float64)
    edge_values = np.empty(largest if edge else 0, np.float64)
    counts = np.empty(largest // 4 + 2, np.int64)
    scratch = np.empty(largest // 4 + 2, np.int64)
    done = np.empty(largest // 4 + 2, np.uint8)
    bins = np.empty(largest, np.int32)
    binned = np.empty(largest, np.float64)
    # work arrays for sorting one oversized bin (_sort_bin)
    work = (
        np.empty(largest // 4 + 2, np.int64),
        np.empty(largest, np.int32),
        np.empty(largest, np.float64),
    )
    one = np.uint64(1)
    for k in range(n):
        total = 0.0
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
            out[:N_BASE, k] = 0.0
            continue
        nv = np.int64(count)
        mean = total / nv
        std, lower, median, upper, mad = _order_stats(
            values[:nv],
            low,
            high,
            mean,
            legacy,
            counts,
            scratch,
            bins,
            binned,
            done,
            work,
        )
        cm_x = sum_x / nv
        cm_y = sum_y / nv
        cm_z = 0.0 / nv
        cmi_x = sum_xi / total
        cmi_y = sum_yi / total
        cmi_z = 0.0 / total
        out[0, k] = total
        out[1, k] = mean
        out[2, k] = std
        out[3, k] = low
        out[4, k] = high
        out[5, k] = np.sqrt(
            (cm_x - cmi_x) ** 2 + (cm_y - cmi_y) ** 2 + (cm_z - cmi_z) ** 2
        )
        out[6, k] = lower
        out[7, k] = median
        out[8, k] = mad
        out[9, k] = upper
        out[10, k] = cmi_x
        out[11, k] = cmi_y
        out[12, k] = cmi_z
        out[13, k] = high_x
        out[14, k] = high_y
        out[15, k] = 0.0
