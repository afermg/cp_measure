"""Numba Zernike-moment kernel (fused basis-eval + weighted-complex segment-sum).

Both Zernike features — shape (`get_zernike`, weight=1) and intensity-weighted
(`get_radial_zernikes`, weight=pixel) — reduce to the same per-object
weighted-complex sum of the Zernike polynomial basis ``V_nm`` over the object's
pixels. One ``@njit`` kernel evaluates the basis for blocks of pixels and adds it
into each object (no ``(M, K)`` intermediate).
The sums equal the NumPy backend's to rounding, not bit for bit. Meaningful phases
agree modulo 2π; phases of near-zero moments are numerically unstable (see
``docs/measurement-notes.md``).

The polynomial *coefficients* come from
:func:`cp_measure.utils.construct_zernike_lookuptable` (degree-only, cheap) via
:func:`zernike_coeffs`; the per-pixel evaluation follows
``centrosome.zernike.construct_zernike_polynomials``:

- radial part ``R_nm(r)/r^m`` via Horner over ``r² = xm²+ym²`` using the LUT row,
  with ``(n-m)//2 + 1`` terms (forward order, LUT[k,0] = highest power; padded with
  leading zeros so every polynomial runs the same loop),
- azimuthal factor ``z^m`` with ``z = ym + 1j*xm`` (ym = normalised row offset,
  xm = normalised column offset),
- unit-disk cutoff: zero where ``r² > 1 + 1e-9``, so pixels on the enclosing circle
  count regardless of rounding (see ``cp_measure.utils._UNIT_DISK_EDGE``).

Pixel coordinates come from :func:`_object_coords`, a numba port of the NumPy
backend's :func:`cp_measure.utils._zernike_coords` with the same arithmetic; the
minimum enclosing circle is the numba :func:`enclosing_circles`.

The shape case has weights of one, and with the default boundary it does not visit
every pixel. ``V_nm`` is a polynomial of degree ``n`` in the coordinates, so its sum
over a row run of an object's pixels equals a Gauss rule's weighted sum over a few
points (:func:`_run_rules`); the kernel sums those points with their weights
(:func:`_shape_sums`). This is the same sum to rounding. The legacy boundary's
strict cutoff drops single pixels, so legacy mode, like the weighted case, sums
every pixel.
"""

import functools

import numba
import numpy as np
from numba import njit
from numpy.typing import NDArray

from cp_measure.primitives.parallel import map_images
from cp_measure.primitives.shapes import each_volume, memory_key, native
from cp_measure.utils import (
    _UNIT_DISK_EDGE,
    _zernike_coords,
    construct_zernike_lookuptable,
    get_zernike_indexes,
)


def zernike_coeffs(
    zernike_indexes: NDArray[np.integer],
) -> tuple[NDArray[np.float64], NDArray[np.int64], NDArray[np.int64]]:
    """Repack the radial LUT for the Horner kernel.

    Returns ``(lut, nterms, m_arr)`` where ``lut[k, :]`` are the radial-polynomial
    coefficients of index ``k`` (highest power first), ``nterms[k] = (n-m)//2 + 1``
    is exactly how many of them to consume in the Horner loop (trailing LUT entries
    are zero and must NOT be iterated — they would spuriously multiply by r²), and
    ``m_arr[k]`` is the azimuthal order ``m``.
    """
    lut = construct_zernike_lookuptable(zernike_indexes).astype(np.float64)
    n = zernike_indexes[:, 0].astype(np.int64)
    m_arr = zernike_indexes[:, 1].astype(np.int64)
    nterms = ((n - m_arr) // 2 + 1).astype(np.int64)
    return lut, nterms, m_arr


# Pixels per block. The basis is computed for a block with pixels innermost, so each
# lane is one pixel's own scalar arithmetic; numba fully unrolls constant-trip loops
# of 32 or fewer into scalar code, while 64 vectorizes.
_BLOCK = 64


@njit(cache=True, nogil=True)
def _padded_lut(lut, nterms):
    """The Horner table with leading zeros, so every polynomial runs the same number
    of terms (a zero leading term leaves the sum at 0, or NaN for a NaN radius, as the
    unpadded loop does)."""
    K = lut.shape[0]
    T = 0
    for k in range(K):
        T = max(T, nterms[k])
    padded = np.zeros((K, T))
    for k in range(K):
        padded[k, T - nterms[k] :] = lut[k, : nterms[k]]
    return padded


# fastmath=False, set explicitly so the caller's fastmath is not inherited: the
# unit-disk test compares ``r2`` with the edge, exactly 1.0 in legacy mode, so ``r2``
# must round as the NumPy backend's ``xm*xm + ym*ym``. A guard in case the kernel
# ever enables ``contract``: a fused multiply-add moves boundary pixels, such as the
# corners of a 7x5 rectangle, out of the disk.
@njit(cache=True, nogil=True, fastmath=False)
def _load_chunk(xm, ym, order, start, size, x, y, r2):
    """Gather pixels ``order[start:start + size]`` into the chunk and compute their
    ``r²`` exactly as the NumPy backend does, whatever fastmath the kernel uses."""
    for p in range(size):
        i = order[start + p]
        x[p] = xm[i]
        y[p] = ym[i]
        r2[p] = x[p] * x[p] + y[p] * y[p]


# Thread-safety: every call allocates its own sums and chunk scratch and only reads
# its inputs, so batches can run on threads.
@njit(cache=True, nogil=True, fastmath={"reassoc"})
def _block_moments(weights, xm, ym, seg, table, m_arr, n, unit_disk_edge):
    """The kernel of :func:`zernike_moments_channels`; ``table`` from
    :func:`_padded_lut`.

    The pixels are visited object by object (stable: raster order within an object;
    :func:`_object_coords` already gives object order, other input is reordered by
    runs of equal ``seg``) in chunks of up to :data:`_BLOCK` pixels: whole
    objects of at most that size share a chunk, larger objects are cut from their
    first pixel. Each chunk's basis is evaluated with
    pixels innermost, so the loops vectorize, and each image adds
    ``sum(weight * basis)`` per polynomial over each object's pixels in the chunk.
    The basis is per-pixel arithmetic and each sum covers the same pixels in the same
    order wherever the object lies, so an object's result does not depend on the
    other objects. ``reassoc`` lets those sums vectorize; it changes their rounding,
    and can overflow a partial sum of weights near the float64 maximum.

    No other fastmath flag: numba links its own optimized copy of this kernel into
    each njit caller, and a process runs whichever copy it loaded first. With
    ``contract`` (and also with ``nsz``) the copies round differently, so results
    depended on the numba cache.
    """
    rows, terms = table.shape
    C = weights.shape[0]
    max_m = 0
    for k in range(rows):
        max_m = max(max_m, m_arr[k])
    # Object order (stable: raster order within an object), built from runs of
    # equal ``seg``: sorting the runs and copying each run in sequence avoids a
    # random write per pixel.
    M = seg.size
    starts = np.zeros(n + 1, np.int64)
    run_starts = np.zeros(n + 1, np.int64)
    prev = -1
    for o in seg:
        if o >= 0:
            starts[o + 1] += 1
            if o != prev:
                run_starts[o + 1] += 1
        prev = o
    for o in range(n):
        starts[o + 1] += starts[o]
        run_starts[o + 1] += run_starts[o]
    fill = run_starts[:-1].copy()
    runs = np.empty(run_starts[n], np.int64)
    prev = -1
    for i in range(M):
        o = seg[i]
        if o >= 0 and o != prev:
            runs[fill[o]] = i
            fill[o] += 1
        prev = o
    order = np.empty(starts[n], np.int64)
    q = 0
    for r in range(runs.size):
        i = runs[r]
        o = seg[i]
        while i < M and seg[i] == o:
            order[q] = i
            q += 1
            i += 1
    # Real parts in the first ``rows`` columns, imaginary in the rest.
    sums = np.zeros((C, n, 2 * rows))
    x = np.zeros(_BLOCK)
    y = np.zeros(_BLOCK)
    r2 = np.zeros(_BLOCK)
    w = np.empty(_BLOCK)
    zr = np.empty((max_m + 1, _BLOCK))
    zi = np.empty((max_m + 1, _BLOCK))
    radial = np.empty(_BLOCK)
    basis = np.empty((2 * rows, _BLOCK))
    o = 0
    start = 0  # first pixel (in object order) of the next chunk
    while o < n:
        if starts[o + 1] - starts[o] > _BLOCK:
            # A large object: its next piece, cut at multiples of _BLOCK from its
            # first pixel.
            end = min(start + _BLOCK, starts[o + 1])
            last = o + 1
        else:
            # Whole small objects while they fit in one chunk.
            last = o + 1
            while last < n and starts[last + 1] - start <= _BLOCK:
                last += 1
            end = starts[last]
        size = end - start
        _load_chunk(xm, ym, order, start, size, x, y, r2)
        for p in range(size):
            zr[0, p] = 1.0
            zi[0, p] = 0.0
        for m in range(1, max_m + 1):  # z^m = z^(m-1) * (y + i x)
            for p in range(size):
                zr[m, p] = zr[m - 1, p] * y[p] - zi[m - 1, p] * x[p]
                zi[m, p] = zr[m - 1, p] * x[p] + zi[m - 1, p] * y[p]
        for k in range(rows):
            for p in range(size):
                radial[p] = 0.0
            for t in range(terms):  # Horner: R_nm(r)/r^m
                c = table[k, t]
                for p in range(size):
                    radial[p] = radial[p] * r2[p] + c
            m = m_arr[k]
            real = basis[k]
            imag = basis[rows + k]
            if m == 0:  # z^0 = 1; the imaginary sum is zeroed at the end
                for p in range(size):
                    real[p] = 0.0 if r2[p] > unit_disk_edge else radial[p]
            else:
                for p in range(size):
                    v = 0.0 if r2[p] > unit_disk_edge else radial[p]
                    real[p] = v * zr[m, p]
                    imag[p] = v * zi[m, p]
        for c in range(C):
            for p in range(size):
                w[p] = weights[c, order[start + p]]
            for obj in range(o, last):
                lo = max(starts[obj], start) - start
                hi = min(starts[obj + 1], end) - start
                wo = w[lo:hi]  # views from 0: int64 loop bounds would not vectorize
                row = sums[c, obj]
                for j in range(2 * rows):
                    if j >= rows and m_arr[j - rows] == 0:
                        continue
                    b = basis[j, lo:hi]
                    total = 0.0
                    for p in range(hi - lo):
                        total += wo[p] * b[p]
                    row[j] += total
        start = end
        if end == starts[last]:
            o = last
    vr = sums[:, :, :rows].copy()
    vi = sums[:, :, rows:].copy()
    for k in range(rows):
        if m_arr[k] == 0:
            # The NumPy reference keeps the m=0 imaginary sum identically zero, even
            # for nonfinite weights or zero-radius objects.
            vi[:, :, k] = 0.0
    return vr, vi


@njit(cache=True, nogil=True)
def zernike_moments_channels(
    weights,
    xm,
    ym,
    seg,
    lut,
    nterms,
    m_arr,
    n,
    unit_disk_edge=_UNIT_DISK_EDGE,
):
    """Per-object weighted-complex Zernike sums for several images measured with one
    mask: ``(vr, vi)`` of shape ``(C, n, K)`` for ``weights`` ``(C, M)``.

    ``seg[i]`` is the 0-based object of pixel ``i`` (``< 0``: skipped). Each
    polynomial's ``V_nm`` is the radial part by Horner over ``r²`` from ``lut``,
    zeroed outside the unit disk (``r² > unit_disk_edge``), times ``z^m`` with
    ``z = ym + 1j*xm``; each object sums ``weight * V_nm`` over its pixels. The basis
    is computed once per pixel for all images. The sums equal centrosome's basis
    times the weights to rounding; the ``m = 0`` imaginary sums are exactly zero.
    ``unit_disk_edge=1.0`` restores the historical strict boundary cutoff.
    """
    return _block_moments(
        weights,
        xm,
        ym,
        seg,
        _padded_lut(lut, nterms),
        m_arr,
        n,
        unit_disk_edge,
    )


@njit(cache=True, nogil=True)
def zernike_moments(
    weights,
    xm,
    ym,
    seg,
    lut,
    nterms,
    m_arr,
    n,
    unit_disk_edge=_UNIT_DISK_EDGE,
):
    """:func:`zernike_moments_channels` of one image: ``(vr, vi)`` of shape ``(n, K)``."""
    vr, vi = zernike_moments_channels(
        np.ascontiguousarray(weights).reshape((1, weights.size)),
        xm,
        ym,
        seg,
        lut,
        nterms,
        m_arr,
        n,
        unit_disk_edge,
    )
    return vr[0], vi[0]


# error_model="numpy": a single-pixel object has radius 0, and 0/0 must give NaN
# coordinates (and NaN features), as in the NumPy backend, not raise.
@njit(cache=True, nogil=True, error_model="numpy")
def _object_coords(labels):
    """:func:`cp_measure.utils._zernike_coords` without the GIL: for each foreground pixel,
    object by object (raster order within an object), its 0-based object index ``seg``,
    its row and column, and its row/column offsets ``ym``/``xm`` from the object's
    enclosing-circle centre divided by the radius; plus the ``(n,)`` radii and pixel
    counts. Labels are ``1..n``. Object order spares the kernel its gather in object
    order; the pixels are written run by run (row segments of one label), so the
    writes stay sequential."""
    H, W = labels.shape
    n = 0
    for r in range(H):
        for c in range(W):
            n = max(n, labels[r, c])
    counts = np.zeros(n)
    run_starts = np.zeros(n + 1, np.int64)
    for r in range(H):
        prev = 0
        for c in range(W):
            lab = labels[r, c]
            if lab > 0:
                counts[lab - 1] += 1.0
                if lab != prev:
                    run_starts[lab] += 1
            prev = lab
    for o in range(n):
        run_starts[o + 1] += run_starts[o]
    fill = run_starts[:-1].copy()
    runs = np.empty(run_starts[n], np.int64)  # first pixel r * W + c of each run
    for r in range(H):
        prev = 0
        for c in range(W):
            lab = labels[r, c]
            if lab > 0 and lab != prev:
                runs[fill[lab - 1]] = r * W + c
                fill[lab - 1] += 1
            prev = lab
    centers, radii = enclosing_circles(labels, n)
    size = 0
    for o in range(n):
        size += np.int64(counts[o])
    seg = np.empty(size, np.int64)
    rows = np.empty(size, np.int64)
    cols = np.empty(size, np.int64)
    ym = np.empty(size)
    xm = np.empty(size)
    i = 0
    for k in range(runs.size):
        r = runs[k] // W
        c = runs[k] - r * W
        lab = labels[r, c]
        o = lab - 1
        while c < W and labels[r, c] == lab:
            seg[i] = o
            rows[i] = r
            cols[i] = c
            ym[i] = (r - centers[o, 0]) / radii[o]
            xm[i] = (c - centers[o, 1]) / radii[o]
            i += 1
            c += 1
    return seg, rows, cols, ym, xm, radii, counts


@functools.cache
def _run_rules(max_len, points):
    """Gauss rules for the sum over a run of pixels, for every run length up to
    ``max_len``: ``(offsets, weights)`` of shape ``(max_len + 1, points)``.

    Row ``L`` holds ``min(L, points)`` points, as column offsets from the run's
    midpoint. Their weighted sum equals the sum over the run's ``L`` pixels for every
    polynomial of degree up to ``2 * points - 1``, so Zernike degree ``d`` needs
    ``d // 2 + 1`` points. Runs of at most ``points`` pixels keep their own pixels with
    weight one. Longer runs get the Gauss rule of the uniform measure on ``L``
    equispaced points. Its nodes are the roots of ``p_points``, where the ``p_k`` are
    that measure's orthogonal polynomials (:func:`_gram_polynomials`). The roots of
    ``p_{k-1}`` separate those of ``p_k``, so the roots are found degree by degree,
    each by bisection between two roots of the degree below. The weights are in
    proportion to ``1 / sum_k p_k(node)² / (b_1 ... b_k)`` over ``k < points`` (the
    Christoffel numbers), a sum of positive terms.

    The table has the same bits on every platform: it is built from float64 ``+``,
    ``-``, ``*`` and ``/`` alone, each a separate NumPy operation (so none is fused
    with another) whose result IEEE 754 fixes, in a fixed order. An eigensolver's
    nodes and weights (Golub-Welsch) would differ in the last bits between LAPACK
    builds, and the features with them.
    """
    offsets = np.zeros((max_len + 1, points))
    weights = np.zeros((max_len + 1, points))
    for length in range(1, min(points, max_len) + 1):
        offsets[length, :length] = np.arange(length) - (length - 1) / 2
        weights[length, :length] = 1.0
    if max_len <= points:
        return offsets, weights
    L = np.arange(points + 1.0, max_len + 1)
    # Offsets are found as fractions of ``scale``, a power of two with
    # L / 2 < scale <= L: scaling by it is exact, and the polynomials of a fraction
    # cannot overflow, as those of an offset in pixels would at high degrees.
    scale = np.ldexp(1.0, np.frexp(L)[1] - 1)
    b = [
        k * k * (L * L - k * k) / ((4 * k * k - 1) * (4 * scale * scale))
        for k in range(1, points)
    ]
    zero = np.zeros((1, L.size))
    roots = zero[:0]  # the positive roots of p_degree, ascending: p_1 has none
    for degree in range(2, points + 1):
        # One positive root of p_degree lies between each two neighbours in this
        # list: zero if the degree below is odd (zero is then its root), the positive
        # roots of the degree below, and one, which is beyond the run's end.
        lo = roots if degree % 2 else np.concatenate([zero, roots])
        hi = np.concatenate([lo[1:], zero + 1.0])
        rising = _gram_polynomials(lo, b, degree)[degree] < 0  # through the root
        # 64 halvings of an interval no longer than one leave two neighbouring
        # floats, for roots down to 2 ** -11.
        for _ in range(64):
            mid = 0.5 * (lo + hi)
            left = (_gram_polynomials(mid, b, degree)[degree] < 0) == rising
            lo = np.where(left, mid, lo)
            hi = np.where(left, hi, mid)
        # Of the two, the one where the polynomial is closer to zero.
        at_lo = np.abs(_gram_polynomials(lo, b, degree)[degree])
        at_hi = np.abs(_gram_polynomials(hi, b, degree)[degree])
        roots = np.where(at_lo <= at_hi, lo, hi)
    # Ascending, and symmetric about the midpoint exactly: negation is exact, and the
    # weights depend on squares.
    nodes = np.concatenate([-roots[::-1], zero[: points % 2], roots])
    p = _gram_polynomials(nodes, b, points - 1)
    inverse = np.ones_like(nodes)
    norm = 1.0
    for k in range(1, points):
        norm = norm * b[k - 1]
        inverse = inverse + p[k] * p[k] / norm
    w = 1.0 / inverse
    total = w[0]  # added in this order, not by numpy.sum, whose order is NumPy's
    for j in range(1, points):
        total = total + w[j]
    offsets[points + 1 :] = (nodes * scale).T
    # The weights add up to L, as the pixels do.
    weights[points + 1 :] = (w * (L / total)).T
    return offsets, weights


def _gram_polynomials(t, b, degree):
    """``[p_0(t), ..., p_degree(t)]`` for the monic orthogonal polynomials of the
    uniform measure on ``L`` equispaced points (discrete Chebyshev, or Gram,
    polynomials): ``p_{k+1}(t) = t p_k(t) - b_k p_{k-1}(t)``, with ``b[k - 1]`` holding
    ``b_k = k² (L² - k²) / (4 (4 k² - 1))`` in the units of ``t`` squared."""
    p = [np.ones_like(t), t]
    for k in range(1, degree):
        p.append(t * p[k] - b[k - 1] * p[k - 1])
    return p[: degree + 1]


@njit(cache=True, nogil=True)
def _label_runs(labels):
    """The row runs of each label ``1..n``, from one pass over the image:
    ``(starts, runs)`` with ``runs[i]`` the row, first column and last column of a
    run, and label ``lab`` owning ``runs[starts[lab]:starts[lab + 1]]`` in raster
    order."""
    H, W = labels.shape
    found = np.empty((1024 + W, 4), np.int64)  # as ``runs``, plus the label
    m = 0
    n = 0
    for r in range(H):
        # Room for a row of single pixels, checked per row: the same check per run
        # made this loop several times slower.
        if m + W > found.shape[0]:
            grown = np.empty((2 * found.shape[0], 4), np.int64)
            grown[:m] = found[:m]
            found = grown
        c = 0
        while c < W:
            lab = labels[r, c]
            first = c
            c += 1
            while c < W and labels[r, c] == lab:
                c += 1
            if lab > 0:
                found[m, 0] = r
                found[m, 1] = first
                found[m, 2] = c - 1
                found[m, 3] = lab
                m += 1
                n = max(n, lab)
    starts = np.zeros(n + 2, np.int64)  # counting sort by label
    for i in range(m):
        starts[found[i, 3] + 1] += 1
    for lab in range(n + 1):
        starts[lab + 1] += starts[lab]
    fill = starts[:-1].copy()
    runs = np.empty((m, 3), np.int64)
    for i in range(m):
        lab = found[i, 3]
        runs[fill[lab]] = found[i, :3]
        fill[lab] += 1
    return starts, runs


# error_model="numpy": NaN coordinates for a single-pixel object, as _object_coords.
@njit(cache=True, nogil=True, error_model="numpy")
def _run_points(starts, runs, centers, radii, offsets, weights):
    """Each run as the points of its rule (:func:`_run_rules`) in its object's
    normalised frame: ``(seg, ym, xm, w)`` as :func:`zernike_moments` takes them,
    and the ``(n,)`` pixel counts."""
    points = offsets.shape[1]
    size = 0
    for i in range(runs.shape[0]):
        size += min(runs[i, 2] - runs[i, 1] + 1, points)
    seg = np.empty(size, np.int64)
    ym = np.empty(size)
    xm = np.empty(size)
    w = np.empty(size)
    counts = np.zeros(radii.size)
    p = 0
    for o in range(radii.size):
        for i in range(starts[o + 1], starts[o + 2]):
            length = runs[i, 2] - runs[i, 1] + 1
            counts[o] += length
            y = (runs[i, 0] - centers[o, 0]) / radii[o]
            # The run's midpoint from the centre first: an offset added to the
            # column itself would be rounded at the column's magnitude.
            mid = 0.5 * (runs[i, 1] + runs[i, 2]) - centers[o, 1]
            for k in range(min(length, points)):
                seg[p] = o
                ym[p] = y
                xm[p] = (mid + offsets[length, k]) / radii[o]
                w[p] = weights[length, k]
                p += 1
    return seg, ym, xm, w, counts


@njit(cache=True, nogil=True)
def _shape_sums(labels, lut, nterms, m_arr, offsets, weights):
    """Unweighted (shape) Zernike sums ``(vr, vi)`` of shape ``(n, K)``, the radii and
    the pixel counts, in one call, from the image's row runs. ``offsets`` and
    ``weights`` are :func:`_run_rules` for the basis's degree, with a row for every
    run length up to the image's width."""
    starts, runs = _label_runs(labels)
    centers, radii = _segment_circles(starts, runs[:, 0], runs[:, 1], runs[:, 2])
    seg, ym, xm, w, counts = _run_points(starts, runs, centers, radii, offsets, weights)
    vr, vi = zernike_moments(w, xm, ym, seg, lut, nterms, m_arr, radii.size)
    return vr, vi, radii, counts


@njit(cache=True, nogil=True)
def _weighted_coords(labels, pixels):
    """:func:`_object_coords` plus each foreground pixel's value in every image of the
    tuple ``pixels``, as float64 ``(C, M)`` weights."""
    seg, rows, cols, ym, xm, radii, counts = _object_coords(labels)
    weights = np.empty((len(pixels), seg.size))
    for c in range(len(pixels)):
        image = pixels[c]
        for i in range(seg.size):
            weights[c, i] = image[rows[i], cols[i]]
    return seg, ym, xm, radii, counts, weights


def _pixel_tuple(pixels):
    """The images as a tuple numba can index with a loop variable: all of one array type,
    so they are passed as views; otherwise as float64 copies (the weights are float64).
    Non-native byte orders are converted first. Float16 is widened to float64
    because numba cannot lower float16 arrays."""
    pixels = [native(p) for p in pixels]
    pixels = [p.astype(np.float64) if p.dtype == np.float16 else p for p in pixels]
    if len({numba.typeof(p) for p in pixels}) == 1:
        return tuple(pixels)
    return tuple(np.ascontiguousarray(p, dtype=np.float64) for p in pixels)


def zernike_moments_per_object(
    labels, pixels, coeffs, *, legacy_boundary=False, ones_row=False
):
    """Per-object weighted-complex Zernike sums shared by both 2D backends.

    Same contract as :func:`cp_measure.utils._zernike_scores` for every intensity image
    in ``pixels`` (a list; the weighted, radial case) or for ``None`` (the unweighted
    shape case, summed over row runs: :func:`_shape_sums`). The coordinates and the
    basis are computed once for all images.
    ``ones_row`` (weighted only) adds the unweighted sums after the images'. They are
    the shape case's own sums, so they do not depend on the images: from the row
    runs, or in legacy mode from one more weight row of ones.
    ``coeffs`` is :func:`zernike_coeffs`. Returns ``(vr, vi, radii, counts)`` with
    ``vr``/``vi`` of shape ``(C, n, K)``.
    Legacy mode uses the NumPy backend's coordinate setup, with CellProfiler's
    enclosing circle, as well as the strict cutoff: a different circle calculation
    can change rounding and boundary membership.
    """
    lut, nterms, m_arr = coeffs
    # native-endian, contiguous intp: one compiled signature
    labels = np.ascontiguousarray(labels, dtype=np.intp)
    runs = None  # the unweighted sums, when they come from the row runs
    if legacy_boundary:
        seg, keep, ym, xm, radii = _zernike_coords(labels)
        counts = np.bincount(seg, minlength=len(radii)).astype(np.float64)
        rows = 1 if pixels is None else len(pixels) + ones_row
        weights = np.ones((rows, len(seg)))
        for c, image in enumerate(() if pixels is None else pixels):
            weights[c] = image[keep]
    else:
        if pixels is None or ones_row:
            # A degree-d basis has d // 2 + 1 radial terms, the points a run needs.
            # The rules go up to the image width's next power of two, so that images
            # of many widths share a few cached tables.
            longest = 1 << (labels.shape[1] - 1).bit_length()
            rules = _run_rules(longest, lut.shape[1])
            runs = _shape_sums(labels, lut, nterms, m_arr, *rules)
        if pixels is None:
            vr, vi, radii, counts = runs
            return vr[None], vi[None], radii, counts
        seg, ym, xm, radii, counts, weights = _weighted_coords(
            labels, _pixel_tuple(pixels)
        )
    unit_disk_edge = 1.0 if legacy_boundary else _UNIT_DISK_EDGE
    n = len(radii)
    if n == 0:
        vr = vi = np.zeros((len(weights), 0, len(lut)))
    else:
        vr, vi = zernike_moments_channels(
            weights, xm, ym, seg, lut, nterms, m_arr, n, unit_disk_edge
        )
    if runs is not None:
        vr = np.concatenate([vr, runs[0][None]])
        vi = np.concatenate([vi, runs[1][None]])
    return vr, vi, radii, counts


def zernike_per_image(
    labels,
    pixels,
    degree,
    features,
    *,
    max_workers=None,
    legacy_boundary=False,
    shape=None,
):
    """Batch driver shared by the numba ``get_zernike`` and ``get_radial_zernikes``.

    Accepts a single 2D image or a batch (list/tuple of images, or a 4D
    ``(B, Z, Y, X)`` array) and returns a dict or a list of dicts. Singleton-Z
    volumes use the 2D measurements; other volumes give ``{}``, consistently for
    individual inputs and batches. ``pixels`` is ``None`` for the unweighted
    shape moments. For measured entries, weighted
    inputs must have matching shapes and dimensionality, before axis promotion.
    ``features(vr, vi, radii, counts, zernike_indexes)`` names and normalises one
    image's moment sums.
    ``shape`` (weighted only) is the same for the unweighted shape moments of each
    entry's mask, measured in the same call (``ones_row`` of
    :func:`zernike_moments_per_object`). Each entry then becomes
    ``(features, shape features)``; entries of one mask share the shape features.
    """
    is_sequence = isinstance(labels, (list, tuple))
    if not is_sequence and np.ndim(labels) == 3 and labels.shape[0] != 1:
        return {}
    weighted = pixels is not None
    # Views, no batch copy: images that share a mask keep sharing its memory.
    # each_volume also checks that labels and pixels match in shape and rank.
    volumes, unwrap = each_volume(labels, pixels if weighted else labels)
    masks_bzyx = [m for m, _, _ in volumes]
    pixels_bzyx = [p for _, p, _ in volumes]
    # degree-only work, hoisted out of the per-image loop (computed once per batch)
    zernike_indexes = get_zernike_indexes(degree + 1)
    coeffs = zernike_coeffs(zernike_indexes)

    measured = [i for i in range(len(masks_bzyx)) if masks_bzyx[i].shape[0] == 1]
    # Images that share a mask (the featurizer passes one mask per channel) share
    # its coordinates and basis: one group per mask, keyed by the memory it views.
    groups: dict = {}
    for i in measured:
        groups.setdefault(memory_key(masks_bzyx[i]), []).append(i)

    def one(items):
        sums = zernike_moments_per_object(
            masks_bzyx[items[0]][0],
            [pixels_bzyx[i][0] for i in items] if weighted else None,
            coeffs,
            legacy_boundary=legacy_boundary,
            ones_row=shape is not None,
        )
        vr, vi, radii, counts = sums
        if shape is not None:
            mask_shape = shape(vr[-1], vi[-1], radii, counts, zernike_indexes)
            return [
                (features(vr[c], vi[c], radii, counts, zernike_indexes), mask_shape)
                for c in range(len(items))
            ]
        if weighted:
            return [
                features(vr[c], vi[c], radii, counts, zernike_indexes)
                for c in range(len(items))
            ]
        result = features(vr[0], vi[0], radii, counts, zernike_indexes)
        # the first item keeps the arrays, the others get copies (callers may edit)
        return [result] + [
            {key: values.copy() for key, values in result.items()} for _ in items[1:]
        ]

    # Groups are independent; map_images runs them across a thread pool (the nogil
    # zernike_moments kernel releases the GIL) and a single group serially.
    # A fresh dict per entry: callers may edit the results.
    results: list = [
        ({}, {}) if shape is not None else {} for _ in range(len(masks_bzyx))
    ]
    grouped = list(groups.values())
    for items, outs in zip(
        grouped,
        map_images(
            one,
            grouped,
            max_workers=max_workers,
            pixels=sum(masks_bzyx[i].size for items in grouped for i in items),
        ),
    ):
        for i, out in zip(items, outs):
            results[i] = out
    return unwrap(results)


# --- Minimum enclosing circle ---------------------------------------------------------------
# centrosome's minimum_enclosing_circle (convex hull of the pixel centres, then Chrystal's
# algorithm) was ~1/3 of the coordinate setup. The minimum enclosing circle of a point set is
# unique, so any correct algorithm returns the same circle up to rounding: here the hull is
# built from each row's leftmost and rightmost pixel (whose hull is the object's), already in
# (row, col) order for Andrew's monotone chain, and the circle comes from Welzl's incremental
# algorithm on the hull vertices.


@njit(cache=True, nogil=True)
def _cross(ox, oy, ax, ay, bx, by):
    return (ax - ox) * (by - oy) - (ay - oy) * (bx - ox)


@njit(cache=True, nogil=True)
def _covers(cx, cy, r, x, y):
    """Point (x, y) is inside the circle, allowing for rounding at the boundary."""
    return (x - cx) ** 2 + (y - cy) ** 2 <= r * r * (1.0 + 1e-12) + 1e-12


@njit(cache=True, nogil=True)
def _circle_through_2(ax, ay, bx, by):
    cx = (ax + bx) / 2.0
    cy = (ay + by) / 2.0
    return cx, cy, np.sqrt((ax - cx) ** 2 + (ay - cy) ** 2)


@njit(cache=True, nogil=True)
def _circle_through_3(ax, ay, bx, by, px, py):
    d = 2.0 * (ax * (by - py) + bx * (py - ay) + px * (ay - by))
    a2 = ax * ax + ay * ay
    b2 = bx * bx + by * by
    p2 = px * px + py * py
    cx = (a2 * (by - py) + b2 * (py - ay) + p2 * (ay - by)) / d
    cy = (a2 * (px - bx) + b2 * (ax - px) + p2 * (bx - ax)) / d
    return cx, cy, np.sqrt((ax - cx) ** 2 + (ay - cy) ** 2)


@njit(cache=True, nogil=True)
def enclosing_circles(labels, n):
    """Minimum enclosing circle of each label ``1..n``'s pixel centres.

    Returns ``(centers, radii)`` with ``centers[:, 0]`` the row and ``[:, 1]`` the
    column, as centrosome's ``minimum_enclosing_circle``; an absent label gets a NaN
    centre and radius 0, also as centrosome.
    """
    H, W = labels.shape
    # Each label's occupied rows and their min/max column, grouped by label in
    # ascending row order (CSR), instead of a dense (n + 1, H) row_min/row_max that
    # is O(n*H) however few rows a label spans (megabytes per image for ~1e4 labels
    # on a tall image, times the worker threads). Pass 1 counts each label's occupied
    # rows; pass 2 writes one (row, min_col, max_col) entry per occupied row. The
    # per-label (row, min, max) sequence is identical to the dense scan's, so the
    # hull and circle below are unchanged.
    counts = np.zeros(n + 1, np.int64)
    last_row = np.full(n + 1, -1, np.int64)
    for r in range(H):
        for c in range(W):
            lab = labels[r, c]
            if lab > 0 and last_row[lab] != r:
                last_row[lab] = r
                counts[lab] += 1
    starts = np.zeros(n + 2, np.int64)
    for lab in range(1, n + 1):
        starts[lab + 1] = starts[lab] + counts[lab]
    rows = np.empty(starts[n + 1], np.int64)
    mincol = np.empty(starts[n + 1], np.int64)
    maxcol = np.empty(starts[n + 1], np.int64)
    cursor = starts.copy()
    last_row[:] = -1
    for r in range(H):
        for c in range(W):
            lab = labels[r, c]
            if lab <= 0:
                continue
            if last_row[lab] != r:
                last_row[lab] = r
                idx = cursor[lab]
                cursor[lab] += 1
                rows[idx] = r
                mincol[idx] = c
                maxcol[idx] = c
            else:
                idx = cursor[lab] - 1
                if c < mincol[idx]:
                    mincol[idx] = c
                if c > maxcol[idx]:
                    maxcol[idx] = c
    return _segment_circles(starts, rows, mincol, maxcol)


@njit(cache=True, nogil=True)
def _segment_circles(starts, rows, mincol, maxcol):
    """:func:`enclosing_circles` from row segments: label ``lab`` owns entries
    ``starts[lab]:starts[lab + 1]``, in raster order, each the first and last column
    of a stretch of the label in row ``rows``. Only the convex hull's vertices reach
    the circle, so a row given as several runs yields the same circle, bit for bit,
    as its one extent."""
    n = starts.size - 2
    most = 0
    for lab in range(1, n + 1):
        most = max(most, starts[lab + 1] - starts[lab])
    centers = np.full((n, 2), np.nan)
    radii = np.zeros(n)
    px = np.empty(2 * most)
    py = np.empty(2 * most)
    hx = np.empty(4 * most + 2)
    hy = np.empty(4 * most + 2)
    for lab in range(1, n + 1):
        m = 0  # each segment's end pixels, in (row, col) order
        for idx in range(starts[lab], starts[lab + 1]):
            px[m] = rows[idx]
            py[m] = mincol[idx]
            m += 1
            if maxcol[idx] != mincol[idx]:
                px[m] = rows[idx]
                py[m] = maxcol[idx]
                m += 1
        if m == 0:
            continue
        k = 0  # Andrew's monotone chain: lower then upper hull
        for i in range(m):
            while (
                k >= 2
                and _cross(hx[k - 2], hy[k - 2], hx[k - 1], hy[k - 1], px[i], py[i])
                <= 0
            ):
                k -= 1
            hx[k] = px[i]
            hy[k] = py[i]
            k += 1
        lower = k + 1
        for i in range(m - 2, -1, -1):
            while (
                k >= lower
                and _cross(hx[k - 2], hy[k - 2], hx[k - 1], hy[k - 1], px[i], py[i])
                <= 0
            ):
                k -= 1
            hx[k] = px[i]
            hy[k] = py[i]
            k += 1
        h = k - 1 if k > 1 else k  # the chain repeats its first point
        cx, cy, rad = hx[0], hy[0], 0.0  # Welzl, iterative
        for i in range(1, h):
            if _covers(cx, cy, rad, hx[i], hy[i]):
                continue
            cx, cy, rad = hx[i], hy[i], 0.0
            for j in range(i):
                if _covers(cx, cy, rad, hx[j], hy[j]):
                    continue
                cx, cy, rad = _circle_through_2(hx[i], hy[i], hx[j], hy[j])
                for q in range(j):
                    if _covers(cx, cy, rad, hx[q], hy[q]):
                        continue
                    cx, cy, rad = _circle_through_3(
                        hx[i], hy[i], hx[j], hy[j], hx[q], hy[q]
                    )
        centers[lab - 1, 0] = cx
        centers[lab - 1, 1] = cy
        radii[lab - 1] = rad
    return centers, radii
