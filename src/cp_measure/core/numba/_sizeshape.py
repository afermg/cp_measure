"""Numba 2D size/shape geometry.

Reads the label image into row runs grouped by object, then takes every 2D measurement per
object from its runs (bbox, centroid, filled area, Euclidean distance radii, convex hull
area, perimeter, topology and moments), replacing regionprops and scipy's distance
transform with bit-identical results.
Spatial moments are summed in the NumPy backend's separable order (per row, then over
rows) without the GIL; they match it to round-off, as BLAS may reorder the NumPy sums.
Volumes use the NumPy backend, except for the convex volume (and so solidity), which
:func:`convex_volume_3d` counts with skimage's rule in a numba kernel.
"""

from typing import cast

import numba
import numpy
from numpy.typing import NDArray
from scipy.spatial import ConvexHull, QhullError
from skimage.util import unique_rows

from cp_measure.core import measureobjectsizeshape as _ss
from cp_measure.primitives.parallel import map_images
from cp_measure.primitives.shapes import is_batch, per_image
from cp_measure.primitives._segment_numba import numpy_sum, numpy_sum_chunk
from cp_measure.primitives._moments import (
    axes_eccentricity_orientation,
    inertia_2d,
    moment_feature_dict,
    normalized_and_hu,
)


def _as_int64(labels: NDArray[numpy.integer]) -> NDArray[numpy.int64]:
    """Native-endian, C-contiguous int64 labels: the one signature the kernels compile for.
    No copy when ``labels`` already is."""
    return numpy.ascontiguousarray(labels, dtype=numpy.int64)


# --- Row runs --------------------------------------------------------------------------------
# The label image is only read here, into row runs grouped by object. Every 2D measurement
# below is taken from one object's runs, in its bounding-box frame, and from a small mask
# painted from them.


@numba.njit(cache=True, nogil=True)
def _row_runs(labels):
    """Row runs of the positive labels, grouped by object in ascending label order and, within
    an object, in raster order.

    Returns ``(run_row, run_start, run_end, offsets)``: object ``o`` owns the runs
    ``offsets[o]:offsets[o + 1]``, each covering columns ``run_start..run_end - 1`` of row
    ``run_row``. One pass counts each label's runs and the next stores them at their place,
    so the arrays hold exactly the image's runs. Rejects negative labels with
    ``numpy.bincount``'s error, as before.
    """
    height, width = labels.shape
    low = top = 0
    for r in range(height):
        for c in range(width):
            if labels[r, c] < low:
                low = labels[r, c]
            if labels[r, c] > top:
                top = labels[r, c]
    if low < 0:
        raise ValueError("'list' argument must have no negative elements")
    cursor = numpy.zeros(top + 1, numpy.int64)  # per label: run count, then next slot
    for pass_ in range(2):
        if pass_ == 1:
            present = numpy.flatnonzero(cursor)
            offsets = numpy.zeros(present.size + 1, numpy.int64)
            for o in range(present.size):
                offsets[o + 1] = offsets[o] + cursor[present[o]]
                cursor[present[o]] = offsets[o]
            run_row = numpy.empty(offsets[-1], numpy.int64)
            run_start = numpy.empty(offsets[-1], numpy.int64)
            run_end = numpy.empty(offsets[-1], numpy.int64)
        for r in range(height):
            c = 0
            while c < width:
                lab = labels[r, c]
                start = c
                c += 1
                while c < width and labels[r, c] == lab:
                    c += 1
                if lab > 0:
                    if pass_ == 1:
                        k = cursor[lab]
                        run_row[k], run_start[k], run_end[k] = r, start, c
                    cursor[lab] += 1
    return run_row, run_start, run_end, offsets


# --- Convex hull (area_convex / solidity) --------------------------------------------------
# skimage's `area_convex` is the pixel count inside the convex hull of each object's pixels,
# where each pixel contributes its 4 edge-midpoints (±0.5 "diamond" offsets) and the count comes
# from `grid_points_in_poly`. We replace the per-region hull construction (scipy QHull) with a
# numba monotone-chain over the midpoints of each row's first and last pixel (no other pixel's
# can be hull vertices), and the raster with an exact integer scanline count that keeps
# skimage's pixel-inclusion convention (inside, vertex or edge). Coordinates are bbox-local and
# scaled x2, so offsets are integers and the hull is exact.


@numba.njit(cache=True, nogil=True)
def _convex_area(rows, starts, ends, height, width):
    """``area_convex`` of one object from its runs in its ``height`` x ``width`` bbox frame.

    The hull points are collected line by line (a pixel row, or the half-row between two),
    two per line, so they are already sorted for Andrew's monotone chain.
    """
    # first and last column of each bbox row; -1 marks a row without pixels
    first = numpy.full(height, -1, numpy.int64)
    last = numpy.empty(height, numpy.int64)
    for k in range(rows.size):
        if first[rows[k]] < 0:
            first[rows[k]] = starts[k]
        last[rows[k]] = ends[k] - 1
    ux = numpy.empty(6 * height, numpy.int64)
    uy = numpy.empty(6 * height, numpy.int64)
    u = 0
    for i in range(height):
        if first[i] < 0:
            continue
        lo, hi = first[i], last[i]
        if i == 0 or first[i - 1] < 0:  # up midpoints, unless added with the row above
            ux[u], uy[u] = 2 * i - 1, 2 * lo
            u += 1
            if hi != lo:
                ux[u], uy[u] = 2 * i - 1, 2 * hi
                u += 1
        ux[u], uy[u] = 2 * i, 2 * lo - 1
        ux[u + 1], uy[u + 1] = 2 * i, 2 * hi + 1
        u += 2
        # down midpoints, on one line with the up midpoints of the row below
        if i + 1 < height and first[i + 1] >= 0:
            lo = min(lo, first[i + 1])
            hi = max(hi, last[i + 1])
        ux[u], uy[u] = 2 * i + 1, 2 * lo
        u += 1
        if hi != lo:
            ux[u], uy[u] = 2 * i + 1, 2 * hi
            u += 1
    hx = numpy.empty(2 * u, numpy.int64)
    hy = numpy.empty(2 * u, numpy.int64)
    k = 0
    for i in range(u):  # lower hull
        while (
            k >= 2
            and (hx[k - 1] - hx[k - 2]) * (uy[i] - hy[k - 2])
            - (hy[k - 1] - hy[k - 2]) * (ux[i] - hx[k - 2])
            <= 0
        ):
            k -= 1
        hx[k] = ux[i]
        hy[k] = uy[i]
        k += 1
    lower_end = k + 1
    for i in range(u - 2, -1, -1):  # upper hull
        while (
            k >= lower_end
            and (hx[k - 1] - hx[k - 2]) * (uy[i] - hy[k - 2])
            - (hy[k - 1] - hy[k - 2]) * (ux[i] - hx[k - 2])
            <= 0
        ):
            k -= 1
        hx[k] = ux[i]
        hy[k] = uy[i]
        k += 1
    # drop the repeated closing vertex
    return _hull_area(hx[: k - 1], hy[: k - 1], height, width)


@numba.njit(cache=True, nogil=True)
def _hull_area(hx, hy, height, width):
    """Grid-point count of the closed hull polygon with x2-scaled vertices ``(hx, hy)`` in a
    ``height`` x ``width`` bbox, i.e. skimage's ``grid_points_in_poly(..., binarize=False) >= 1``
    (inside, vertex or edge).

    Each scanline's crossings are exact rationals: per row, the closed polygon spans
    ``[min ceil(crossing), max floor(crossing)]`` over the edges that reach the row.
    """
    nv = hx.size
    total = 0
    for r in range(height):
        y = 2 * r
        lo = width
        hi = -1
        for e in range(nv):
            f = (e + 1) % nv
            r1, c1, r2, c2 = hx[e], hy[e], hx[f], hy[f]
            if (y < r1 and y < r2) or (y > r1 and y > r2):
                continue
            if r1 == r2:  # horizontal edge on this row: both endpoints
                a, b = min(c1, c2), max(c1, c2)
                col_lo, col_hi = -((-a) // 2), b // 2
            else:  # doubled crossing column num / den, den > 0
                den = r2 - r1
                num = c1 * den + (y - r1) * (c2 - c1)
                if den < 0:
                    den, num = -den, -num
                col_lo, col_hi = -((-num) // (2 * den)), num // (2 * den)
            lo = min(lo, col_lo)
            hi = max(hi, col_hi)
        lo = max(lo, 0)
        hi = min(hi, width - 1)
        if hi >= lo:
            total += hi - lo + 1
    return total


# --- Perimeter, perimeter_crofton, euler_number ---------------------------------------------
# All three are deterministic neighbour-pattern reductions skimage runs per-region with C
# convolutions. The kernels below count the same patterns on the object's mask, its bbox
# padded by one background pixel as skimage pads each region.

# perimeter (4-connectivity): skimage convolves the border image with [[10,2,10],[2,1,2],[10,2,10]]
# and weights the histogram. Only border-centre pixels (odd values) carry nonzero weight; a border
# pixel's value is 1 + 2*(same-object 4-conn border) + 10*(same-object diagonal border).
_PERIMETER_WEIGHTS = numpy.zeros(50)
_PERIMETER_WEIGHTS[[5, 7, 15, 17, 25, 27]] = 1.0
_PERIMETER_WEIGHTS[[21, 33]] = numpy.sqrt(2)
_PERIMETER_WEIGHTS[[13, 23]] = (1 + numpy.sqrt(2)) / 2

# crofton (4 directions) and euler (8-connectivity) share the 2x2 binary-config histogram
# (skimage's XF kernel [[0,0,0],[0,1,4],[0,2,8]], 16 bins); only the coefficients differ.
_CROFTON_COEFS_4 = numpy.array(
    [
        0.0,
        numpy.pi / 4 * (1 + 1 / numpy.sqrt(2)),
        numpy.pi / (4 * numpy.sqrt(2)),
        numpy.pi / (2 * numpy.sqrt(2)),
        0.0,
        numpy.pi / 4 * (1 + 1 / numpy.sqrt(2)),
        0.0,
        numpy.pi / (4 * numpy.sqrt(2)),
        numpy.pi / 4,
        numpy.pi / 2,
        numpy.pi / (4 * numpy.sqrt(2)),
        numpy.pi / (4 * numpy.sqrt(2)),
        numpy.pi / 4,
        numpy.pi / 2,
        0.0,
        0.0,
    ]
)
_EULER_COEFS_8 = numpy.array(
    [0, 0, 0, 0, 0, 0, -1, 0, 1, 0, 0, 0, 0, 0, -1, 0], dtype=numpy.int64
)


@numba.njit(cache=True, nogil=True)
def _perimeter(mask, border, rows, starts, ends, weights):
    """4-connectivity perimeter (skimage's border-pattern weighting) of the object in the
    padded ``mask``, its border pixels marked in ``border`` and weighted in raster order."""
    h, w = mask.shape
    border[:, :] = 0
    for i in range(1, h - 1):
        for j in range(1, w - 1):
            inner = mask[i - 1, j] & mask[i + 1, j] & mask[i, j - 1] & mask[i, j + 1]
            border[i, j] = mask[i, j] & (inner ^ 1)
    total = 0.0
    for k in range(rows.size):
        i = rows[k] + 1
        for j in range(starts[k] + 1, ends[k] + 1):
            if border[i, j]:
                edges = (
                    border[i - 1, j]
                    + border[i + 1, j]
                    + border[i, j - 1]
                    + border[i, j + 1]
                )
                corners = (
                    border[i - 1, j - 1]
                    + border[i - 1, j + 1]
                    + border[i + 1, j - 1]
                    + border[i + 1, j + 1]
                )
                total += weights[1 + 2 * edges + 10 * corners]
    return total


@numba.njit(cache=True, nogil=True)
def _xf_hist(mask, hist):
    """2x2 binary-config histogram (16 bins, skimage's ``XF`` convolution) of the object in
    the padded ``mask``, added to ``hist``. Bin 0, the windows without the object, has no
    weight in either reduction."""
    h, w = mask.shape
    for i in range(1, h):
        config = 0
        for j in range(1, w):
            # the window's last column (bits 1, 2) becomes its first (bits 4, 8)
            config = ((config & 3) << 2) | mask[i, j] | (mask[i - 1, j] << 1)
            hist[config] += 1


# --- EDT radii and filled area ----------------------------------------------------------------
# Replace the per-object scipy EDT radius loop and regionprops' area_filled. Both are
# bit-identical: EDT distances are sqrt of exact integer squared distances (as scipy's), and
# holes are filled with skimage's full 3x3 structure.


@numba.njit(cache=True, nogil=True)
def _squared_edt_run(g, lo, hi, v, t, out_row):
    """Meijster's second phase on columns ``lo + 1..hi - 1`` of one row, a run of object
    pixels between the background pixels ``lo`` and ``hi``: squared distance to the nearest
    background pixel, given ``g`` (per-column vertical distances), written to ``out_row``.
    ``g`` is 0 at ``lo`` and ``hi``, so no column beyond them can be nearer."""
    q = 0
    v[0] = lo
    t[0] = lo
    for u in range(lo + 1, hi + 1):
        gu = g[u] * g[u]
        while q >= 0:
            s = v[q]
            if (t[q] - s) * (t[q] - s) + g[s] * g[s] <= (t[q] - u) * (t[q] - u) + gu:
                break
            q -= 1
        if q < 0:
            q = 0
            v[0] = u
        else:
            s = v[q]
            sep = (u * u - s * s + gu - g[s] * g[s]) // (2 * (u - s)) + 1
            if sep <= hi:
                q += 1
                v[q] = u
                t[q] = sep
    for u in range(hi, lo, -1):
        s = v[q]
        out_row[u] = (u - s) * (u - s) + g[s] * g[s]
        if u == t[q]:
            q -= 1


@numba.njit(cache=True, nogil=True)
def _value_at_rank(counts, rank):
    """The value at 0-based ``rank`` among the sorted values that ``counts`` counts."""
    value = 0
    seen = counts[0]
    while seen <= rank:
        value += 1
        seen += counts[value]
    return value


@numba.njit(cache=True, nogil=True)
def _root(parent, k):
    """Root of ``k`` in a union-find forest, halving the path on the way."""
    while parent[k] != k:
        parent[k] = parent[parent[k]]
        k = parent[k]
    return k


@numba.njit(cache=True, nogil=True)
def _hole_pixels(rows, starts, ends, height, width):
    """Background pixels of an object's ``height`` x ``width`` bbox that are not 8-connected
    to its border, from its runs: skimage's ``image_filled`` minus the object.

    A hole pixel has the object on both sides of it in its row, so an object with one run
    per row has none. Otherwise the background runs are joined across rows by union-find,
    with the bbox border as one more node (the last, which stays a root).
    """
    split = False
    for k in range(1, rows.size):
        if rows[k] == rows[k - 1]:
            split = True
            break
    if not split:
        return 0
    most = rows.size + height  # a row has at most one background run more than runs
    bg_start = numpy.empty(most, numpy.int64)
    bg_end = numpy.empty(most, numpy.int64)
    parent = numpy.arange(most + 1)
    border = most
    count = 0
    above = 0  # the first background run of the row above
    k = 0
    for i in range(height):
        first = count
        col = 0
        while k < rows.size and rows[k] == i:
            if starts[k] > col:
                bg_start[count], bg_end[count] = col, starts[k]
                count += 1
            col = ends[k]
            k += 1
        if col < width:
            bg_start[count], bg_end[count] = col, width
            count += 1
        for x in range(first, count):
            if i == 0 or i == height - 1 or bg_start[x] == 0 or bg_end[x] == width:
                parent[x] = border
        p, q = above, first
        while p < first and q < count:
            # 8-connected: the column ranges overlap or touch diagonally
            if bg_start[q] <= bg_end[p] and bg_start[p] <= bg_end[q]:
                a, b = _root(parent, p), _root(parent, q)
                parent[min(a, b)] = max(a, b)
            if bg_end[p] < bg_end[q]:
                p += 1
            else:
                q += 1
        above = first
    holes = 0
    for x in range(count):
        if _root(parent, x) != border:
            holes += bg_end[x] - bg_start[x]
    return holes


# --- Spatial moments ---------------------------------------------------------------------------
# The NumPy backend's `spatial_moments_2d` stacks every object's bbox mask in Python and sums
# with BLAS; this kernel takes the same sums from the object's runs without the GIL. Each sum
# runs as the NumPy matmuls do: x powers summed along a row, then weighted by that row's y
# powers and summed over rows.

# Unshifted, a row's sums of x**q are sums of integers. Added pixel by pixel as floats they
# are exact, and so equal to their closed forms, while none exceeds 2**53. The largest is the
# sum of x**3 over a full row, (width * (width - 1) / 2)**2: at most 2**53 up to this bbox
# width. A wider object is summed pixel by pixel, as its sums round.
_EXACT_ROW_WIDTH = 13_777


@numba.njit(cache=True, nogil=True)
def _moment_sums(rows, starts, ends, shift_r, shift_c, closed_form, sums):
    """Add ``sum y**p * x**q`` for ``p, q < 4`` to ``sums``, over the pixels of an object's
    runs, with ``y = row - shift_r`` and ``x = column - shift_c``. ``closed_form`` takes
    each run's sums of ``x**q`` from their closed forms instead of adding its pixels; it
    needs zero shifts and a bbox no wider than ``_EXACT_ROW_WIDTH``."""
    k = 0
    while k < rows.size:
        row = rows[k]
        s0 = s1 = s2 = s3 = 0.0
        while k < rows.size and rows[k] == row:
            if closed_form:
                below = starts[k] - 1  # the run is columns below + 1 .. last
                last = ends[k] - 1
                tri_below = below * (below + 1) // 2
                tri_last = last * (last + 1) // 2
                s0 += last - below
                s1 += tri_last - tri_below
                s2 += (
                    last * (last + 1) * (2 * last + 1)
                    - below * (below + 1) * (2 * below + 1)
                ) // 6
                s3 += tri_last * tri_last - tri_below * tri_below
            else:
                for c in range(starts[k], ends[k]):
                    x = c - shift_c
                    x2 = x * x
                    s0 += 1.0
                    s1 += x
                    s2 += x2
                    s3 += x2 * x
            k += 1
        y = row - shift_r
        y2 = y * y
        y_pow = (1.0, y, y2, y2 * y)
        row_sums = (s0, s1, s2, s3)
        for p in range(4):
            for q in range(4):
                sums[p, q] += y_pow[p] * row_sums[q]


# --- Per-object pass ---------------------------------------------------------------------------
# Replaces regionprops_table and the per-object scipy EDT radius loop with one pass over each
# object's runs. Besides the kernels above it takes the centroid as the serial coordinate sum
# numpy uses for an axis-0 mean, and the mean radius as NumPy's pairwise sum (``numpy_sum``)
# over the count; the median and maximum radius are counted over the integer squared distances
# (sqrt is monotone), so no distance is sorted.


@numba.njit(cache=True, nogil=True)
def _object_geometry(run_row, run_start, run_end, offsets, chunk, weights):
    """Per object (ascending label), from its runs: bbox, pixel count, centroid, filled area,
    the max, mean and median EDT radius, convex area, perimeter, 2x2-config histogram and
    the raw and central moments in the bbox frame.

    The runs are moved to their object's bbox frame in place. The EDT runs on the object's
    bbox padded by one background pixel, as the numpy backend's
    ``distance_transform_edt(numpy.pad(image, 1))``.
    """
    n = offsets.size - 1
    r0 = numpy.empty(n, numpy.int64)
    c0 = numpy.empty(n, numpy.int64)
    r1 = numpy.empty(n, numpy.int64)
    c1 = numpy.empty(n, numpy.int64)
    count = numpy.zeros(n, numpy.int64)
    max_h = max_w = max_count = 1
    for o in range(n):
        a, b = offsets[o], offsets[o + 1]
        r0[o] = run_row[a]
        c0[o] = run_start[a:b].min()
        r1[o] = run_row[b - 1] + 1
        c1[o] = run_end[a:b].max()
        for k in range(a, b):
            count[o] += run_end[k] - run_start[k]
            run_row[k] -= r0[o]
            run_start[k] -= c0[o]
            run_end[k] -= c0[o]
        max_h = max(max_h, r1[o] - r0[o] + 2)
        max_w = max(max_w, c1[o] - c0[o] + 2)
        max_count = max(max_count, count[o])
    center_y = numpy.zeros(n)
    center_x = numpy.zeros(n)
    filled = numpy.zeros(n, numpy.int64)
    max_radius = numpy.zeros(n)
    mean_radius = numpy.zeros(n)
    median_radius = numpy.zeros(n)
    convex = numpy.zeros(n)
    perimeter = numpy.zeros(n)
    xf_hist = numpy.zeros((n, 16), numpy.int64)
    raw = numpy.zeros((n, 4, 4))
    central = numpy.zeros((n, 4, 4))
    dist = numpy.empty(max_count)
    # A pixel at squared distance d has every lattice point nearer than sqrt(d) inside its
    # object. Those include the diamond |dy| + |dx| <= k for the largest k with k * k < d,
    # which has k**2 + (k + 1)**2 >= d points: no squared distance exceeds the pixel count.
    d2_count = numpy.zeros(max_count + 1, numpy.int64)
    mask_buf = numpy.zeros((max_h, max_w), numpy.int8)
    border_buf = numpy.zeros((max_h, max_w), numpy.int8)
    g_buf = numpy.empty((max_h, max_w), numpy.int64)
    d2_row = numpy.empty(max_w, numpy.int64)
    v = numpy.empty(max_w, numpy.int64)
    t = numpy.empty(max_w, numpy.int64)
    for o in range(n):
        rows = run_row[offsets[o] : offsets[o + 1]]
        starts = run_start[offsets[o] : offsets[o + 1]]
        ends = run_end[offsets[o] : offsets[o + 1]]
        height = r1[o] - r0[o]
        width = c1[o] - c0[o]
        h = height + 2  # padded by one pixel on each side
        w = width + 2
        mask = mask_buf[:h, :w]
        mask[:, :] = 0
        for k in range(rows.size):
            mask[rows[k] + 1, starts[k] + 1 : ends[k] + 1] = 1
        # Meijster phase 1: vertical distance to background per column (padding bounds it)
        g = g_buf[:h, :w]
        g[0, :] = 0
        for i in range(1, h):
            for j in range(w):
                g[i, j] = g[i - 1, j] + 1 if mask[i, j] else 0
        for i in range(h - 2, -1, -1):
            for j in range(w):
                if g[i + 1, j] < g[i, j]:
                    g[i, j] = g[i + 1, j] + 1
        m = 0
        d2_max = 0
        sum_y = 0.0
        sum_x = 0.0
        for k in range(rows.size):
            _squared_edt_run(g[rows[k] + 1], starts[k], ends[k] + 1, v, t, d2_row)
            for j in range(starts[k] + 1, ends[k] + 1):
                d2 = d2_row[j]
                dist[m] = numpy.sqrt(numpy.float64(d2))
                d2_count[d2] += 1
                d2_max = max(d2_max, d2)
                sum_y += r0[o] + rows[k]
                sum_x += c0[o] + j - 1
                m += 1
        center_y[o] = sum_y / count[o]
        center_x[o] = sum_x / count[o]
        max_radius[o] = numpy.sqrt(numpy.float64(d2_max))
        # the numpy backend's ``inside.mean()``: NumPy's pairwise sum over the count
        mean_radius[o] = numpy_sum(dist[: count[o]], chunk) / count[o]
        mid = count[o] // 2
        median_radius[o] = numpy.sqrt(numpy.float64(_value_at_rank(d2_count, mid)))
        if count[o] % 2 == 0:
            below = numpy.sqrt(numpy.float64(_value_at_rank(d2_count, mid - 1)))
            median_radius[o] = (below + median_radius[o]) / 2.0
        d2_count[: d2_max + 1] = 0
        filled[o] = count[o] + _hole_pixels(rows, starts, ends, height, width)
        convex[o] = _convex_area(rows, starts, ends, height, width)
        perimeter[o] = _perimeter(mask, border_buf[:h, :w], rows, starts, ends, weights)
        _xf_hist(mask, xf_hist[o])
        _moment_sums(rows, starts, ends, 0.0, 0.0, width <= _EXACT_ROW_WIDTH, raw[o])
        # Central moments sum the centred coordinates directly: deriving them from the raw
        # moments loses precision to cancellation.
        centre_r = raw[o, 1, 0] / raw[o, 0, 0]
        centre_c = raw[o, 0, 1] / raw[o, 0, 0]
        _moment_sums(rows, starts, ends, centre_r, centre_c, False, central[o])
    bbox = (r0, c0, r1, c1)
    return (
        bbox,
        count,
        center_y,
        center_x,
        filled,
        max_radius,
        mean_radius,
        median_radius,
        convex,
        perimeter,
        xf_hist,
        raw,
        central,
    )


# --- Convex volume (3D area_convex / solidity) ---------------------------------------------
# skimage's 3D `convex_hull_image` (regionprops' `image_convex`, on each object's bbox image)
# builds the hull in two steps: a ConvexHull of the voxel coordinates, then a ConvexHull of
# its vertices moved half a voxel along each axis (`_offsets_diamond`, made unique with
# `unique_rows`). A bbox voxel is in the hull when `dot(normal, voxel) + offset < 1e-10` for
# every facet. That test of every bbox voxel against every facet in NumPy was nearly all of
# the 3D size/shape time, holding the GIL; here it is a numba kernel. The first hull takes
# only each (z, y) row's first and last voxel: the hull of those is the object's hull, so
# its vertices, and everything after them, are the same.
#
# Hull vertices lie on the half-voxel grid, so a voxel off a facet plane is at least
# ~1 / (8 |normal|**2) > 1e-6 away from it (the normal from integer cross products, |normal|
# at most the squared bbox diagonal), while voxels on the plane evaluate to round-off. Both
# are far from the 1e-10 tolerance, so the order of the dot product's sum does not change
# any decision.
_HULL_TOLERANCE = 1e-10  # skimage's convex_hull_image default
_DIAMOND_3D = numpy.array(
    [[-0.5, 0, 0], [0.5, 0, 0], [0, -0.5, 0], [0, 0.5, 0], [0, 0, -0.5], [0, 0, 0.5]]
)  # skimage's _offsets_diamond(3)


@numba.njit(cache=True, nogil=True)
def _row_extremes_3d(labels, n):
    """Each object's bbox ``(lo, hi)`` and, grouped by object as CSR, the first and last
    voxel of each (z, y) row it occupies, in bbox-local coordinates."""
    depth, height, width = labels.shape
    lo = numpy.full((n, 3), 1 << 30, numpy.int64)
    hi = numpy.full((n, 3), -1, numpy.int64)
    counts = numpy.zeros(n + 1, numpy.int64)
    last_row = numpy.full(n, -1, numpy.int64)
    first = numpy.zeros(n, numpy.int64)
    last = numpy.zeros(n, numpy.int64)
    for pass_ in range(2):
        if pass_ == 1:
            for o in range(n):
                counts[o + 1] += counts[o]
            points = numpy.empty((counts[n], 3))
            cursor = counts[:-1].copy()
            last_row[:] = -1
        for z in range(depth):
            for y in range(height):
                row = z * height + y
                touched_lo = n
                touched_hi = -1
                for x in range(width):
                    lab = labels[z, y, x]
                    if lab <= 0:
                        continue
                    o = lab - 1
                    if last_row[o] != row:
                        last_row[o] = row
                        first[o] = x
                    last[o] = x
                    touched_lo = min(touched_lo, o)
                    touched_hi = max(touched_hi, o)
                for o in range(touched_lo, touched_hi + 1):
                    if last_row[o] != row:
                        continue
                    if pass_ == 0:
                        lo[o, 0] = min(lo[o, 0], z)
                        lo[o, 1] = min(lo[o, 1], y)
                        lo[o, 2] = min(lo[o, 2], first[o])
                        hi[o, 0] = max(hi[o, 0], z + 1)
                        hi[o, 1] = max(hi[o, 1], y + 1)
                        hi[o, 2] = max(hi[o, 2], last[o] + 1)
                        counts[o + 1] += 1 if first[o] == last[o] else 2
                    else:
                        for x in (first[o], last[o]):
                            k = cursor[o]
                            points[k, 0] = z - lo[o, 0]
                            points[k, 1] = y - lo[o, 1]
                            points[k, 2] = x - lo[o, 2]
                            cursor[o] += 1
                            if first[o] == last[o]:
                                break
    return lo, hi, points, counts


@numba.njit(cache=True, nogil=True)
def _in_hull(e, z, y, x, tolerance):
    """skimage's test of one voxel: ``dot(normal, voxel) + offset < tolerance`` for every
    facet row ``[normal, offset]`` of ``e``."""
    for f in range(e.shape[0]):
        if (e[f, 0] * z + e[f, 1] * y + e[f, 2] * x) + e[f, 3] >= tolerance:
            return False
    return True


@numba.njit(cache=True, nogil=True)
def _count_in_hulls(lo, hi, equations, offsets, tolerance):
    """Per object, the bbox voxels inside its hull (bbox-local coordinates), as skimage's
    ``_check_coords_in_hull``; an object without facets counts 0. The hull is convex, so
    each row's inside voxels are one run: only its ends are searched for."""
    n = lo.shape[0]
    out = numpy.zeros(n)
    for o in range(n):
        if offsets[o] == offsets[o + 1]:
            continue
        e = equations[offsets[o] : offsets[o + 1]]
        width = hi[o, 2] - lo[o, 2]
        total = 0
        for z in range(hi[o, 0] - lo[o, 0]):
            for y in range(hi[o, 1] - lo[o, 1]):
                start = 0
                while start < width and not _in_hull(e, z, y, start, tolerance):
                    start += 1
                stop = width
                while stop > start and not _in_hull(e, z, y, stop - 1, tolerance):
                    stop -= 1
                total += stop - start
        out[o] = total
    return out


def convex_volume_3d(labels: NDArray[numpy.integer]) -> NDArray[numpy.floating]:
    """Per-object ``area_convex`` of a 3D label volume (labels ``1..n``), the voxel count
    of skimage's ``convex_hull_image`` on each object's bbox image, as regionprops.
    An object without a 3D hull (flat, a line, a voxel) counts 0, without a warning."""
    labels = _as_int64(labels)
    n = int(labels.max()) if labels.size else 0
    lo, hi, points, counts = _row_extremes_3d(labels, n)
    equations = []
    offsets = numpy.zeros(n + 1, numpy.int64)
    present = numpy.diff(counts) > 0  # regionprops has a row per present label only
    for o in range(n):
        offsets[o + 1] = offsets[o]
        if not present[o]:
            continue
        # QHull runs without the GIL; only these few calls per object hold it.
        try:
            first = ConvexHull(points[counts[o] : counts[o + 1]])
            coords = first.points[first.vertices]
            coords = unique_rows(
                (coords[:, numpy.newaxis, :] + _DIAMOND_3D).reshape(-1, 3)
            )
            hull = ConvexHull(coords)
        except QhullError:
            continue
        equations.append(hull.equations)
        offsets[o + 1] += len(hull.equations)
    stacked = numpy.concatenate(equations) if equations else numpy.zeros((0, 4))
    return _count_in_hulls(lo, hi, stacked, offsets, _HULL_TOLERANCE)[present]


# --- Full get_sizeshape wrapper -------------------------------------------------------------
# Assembles the complete sizeshape feature dict from the numba kernels above. With option B
# (axes/eccentricity/orientation derived from the central moments), no moments go through
# regionprops.


def _sizeshape_2d(
    labels: NDArray[numpy.integer],
    pixels: NDArray[numpy.floating] | None,
    calculate_advanced: bool,
    new_features: bool,
) -> dict[str, NDArray]:
    labels = _as_int64(labels)
    runs = _row_runs(labels)
    # The pixels are unused, but the NumPy backend's regionprops validates them (only when
    # an object exists); keep that contract and message.
    if (
        runs[3].size > 1
        and pixels is not None
        and not (
            numpy.shape(pixels)[: labels.ndim] == labels.shape
            and numpy.ndim(pixels) in (labels.ndim, labels.ndim + 1)
        )
    ):
        raise ValueError(
            "Label and intensity image shapes must match, except for channel (last) axis."
        )
    (
        (min_y, min_x, max_y, max_x),
        count,
        center_y,
        center_x,
        filled,
        max_radius,
        mean_radius,
        median_radius,
        area_convex,
        perimeter,
        xf_hist,
        raw,
        central,
    ) = _object_geometry(*runs, numpy_sum_chunk(), _PERIMETER_WEIGHTS)
    crofton, euler = xf_hist @ _CROFTON_COEFS_4, xf_hist @ _EULER_COEFS_8
    # Of the size of the moments when every pixel is an object: freed before the
    # arrays derived from those are built.
    del runs, xf_hist
    # Same scalar expressions as skimage's regionprops (pixel area 1.0).
    area = count * 1.0
    area_bbox = ((max_y - min_y) * (max_x - min_x)) * 1.0
    equivalent_diameter = numpy.array([(2 * 2 * a / numpy.pi) ** (1 / 2) for a in area])

    normalized, hu = normalized_and_hu(central)
    inertia = inertia_2d(central)
    axis_major, axis_minor, eccentricity, orientation = axes_eccentricity_orientation(
        inertia
    )

    formfactor = 4.0 * numpy.pi * area / perimeter**2
    denom = numpy.maximum(4.0 * numpy.pi * area, 1.0)
    compactness = perimeter**2 / denom
    solidity = area / area_convex

    results = {
        _ss.F_AREA: area,
        _ss.F_BBOX_AREA: area_bbox,
        _ss.F_CONVEX_AREA: area_convex,
        _ss.F_EQUIVALENT_DIAMETER: equivalent_diameter,
        _ss.F_PERIMETER: perimeter,
        _ss.F_MAJOR_AXIS_LENGTH: axis_major,
        _ss.F_MINOR_AXIS_LENGTH: axis_minor,
        _ss.F_ECCENTRICITY: eccentricity,
        _ss.F_ORIENTATION: orientation * (180 / numpy.pi),
        _ss.F_CENTER_X: center_x,
        _ss.F_CENTER_Y: center_y,
        _ss.F_MIN_X: min_x,
        _ss.F_MAX_X: max_x,
        _ss.F_MIN_Y: min_y,
        _ss.F_MAX_Y: max_y,
        _ss.F_FORM_FACTOR: formfactor,
        _ss.F_EXTENT: area / area_bbox,
        _ss.F_SOLIDITY: solidity,
        _ss.F_COMPACTNESS: compactness,
        _ss.F_EULER_NUMBER: euler,
        _ss.F_MAXIMUM_RADIUS: max_radius,
        _ss.F_MEAN_RADIUS: mean_radius,
        _ss.F_MEDIAN_RADIUS: median_radius,
    }
    if new_features:
        results |= {_ss.F_FILLED_AREA: filled * 1.0}

    if calculate_advanced:
        results |= moment_feature_dict(raw, central, normalized, hu, inertia)

    if new_features:
        results |= {_ss.F_PERIMETER_CROFTON: crofton}

    return results


def get_sizeshape(
    masks: NDArray[numpy.integer],
    pixels: NDArray[numpy.floating] | None,
    calculate_advanced: bool = False,
    new_features: bool = True,
    spacing: tuple[float, ...] | None = None,
    *,
    border_surface_policy: str = "closed",
    max_workers: int | None = None,
) -> dict[str, NDArray[numpy.floating]] | list[dict[str, NDArray[numpy.floating]]]:
    """Size/shape backend for contiguous labels, with the NumPy public signature.

    2D and singleton-Z masks use the accelerated 2D measurements. Other inputs
    go unchanged to NumPy. Pixel shapes are validated even though no
    intensity-weighted measurements are requested. A batch (list/tuple or 4D
    array) returns one dict per image, measured on threads; ``max_workers`` caps
    the pool (default: the CPUs this process may use). ``border_surface_policy``
    is as in the NumPy function.
    """
    if border_surface_policy not in ("closed", "open"):  # 2D never reaches NumPy
        raise ValueError("border_surface_policy must be 'closed' or 'open'")
    options = (calculate_advanced, new_features, spacing, border_surface_policy)
    if is_batch(masks):
        return map_images(
            lambda item: _sizeshape_one(item[0], item[1], *options),
            per_image(masks, pixels),
            max_workers=max_workers,
            pixels=sum(numpy.size(m) for m in masks),
        )
    return _sizeshape_one(masks, pixels, *options)


def _sizeshape_one(
    masks: NDArray[numpy.integer],
    pixels: NDArray[numpy.floating] | None,
    calculate_advanced: bool,
    new_features: bool,
    spacing: tuple[float, ...] | None,
    border_surface_policy: str,
) -> dict[str, NDArray[numpy.floating]]:
    masks, pixels = _ss._single_slice_inputs(masks, pixels)
    if masks.ndim != 2:  # a single volume: NumPy, with the numba convex volume
        return cast(
            dict[str, NDArray[numpy.floating]],
            _ss._get_sizeshape(
                masks,
                pixels,
                calculate_advanced,
                new_features,
                spacing,
                border_surface_policy,
                convex_volume=convex_volume_3d,
            ),
        )
    return _sizeshape_2d(masks, pixels, calculate_advanced, new_features)
