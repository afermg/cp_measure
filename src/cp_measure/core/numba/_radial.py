"""Numba kernels for radial intensity distribution (single-threaded, cached).

Kernels backing :func:`cp_measure.core.numba.measureobjectintensitydistribution.get_radial_distribution`:

- :func:`geodesic_chamfer_fifo`: geodesic distance from the object centre within
  the object mask, as a 1/sqrt(2) chamfer shortest path (FIFO Bellman-Ford with a
  ring-buffer queue). Shortest paths do not depend on the algorithm, so it equals
  centrosome's ``propagate(zeros, seed, mask, 1)`` exactly (tested on convex,
  concave, ring and single-pixel shapes) and is ~35x faster on small crops.
- :func:`radial_all`: every object of an image in every channel measured with its
  labels; :func:`radial_boxes` and :func:`radial_objects` are its two passes, so a
  range of an image's labels can run as its own task. An object's geometry (centre,
  geodesic, each pixel's bin and wedge) depends only on the labels, so
  :func:`_pixel_codes` computes it once and :func:`_channel_sums` then adds up each
  channel. These sums replace the reference's repeated
  ``scipy.sparse.coo_matrix(...).toarray()`` builds.
- :func:`radial_object`: the same two steps for one crop in one channel.
- :func:`radial_cv`: ``RadialCV`` from the per-(bin, wedge) sums, reproducing the
  reference's ``numpy.ma`` expression value for value.

Serial per call; the kernels release the GIL so batches can run on threads.
"""

import numpy as np
from numba import njit

from cp_measure.primitives._edt_numba import squared_edt_2d
from cp_measure.primitives._segment_numba import numpy_sum

_SQ2 = np.sqrt(2.0)

# Sentinel for unreached pixels (disconnected from the centre seed).
UNREACHED = 1e18


@njit(cache=True, nogil=True, error_model="numpy")
def geodesic_chamfer_fifo(dist, stride, seed, queue, queued):
    """1/sqrt(2) chamfer geodesic distance from ``seed`` within an object, in place.

    ``dist`` is the object's crop as a flat grid of row length ``stride`` with a
    border of one cell. It holds ``UNREACHED`` at object pixels and -1 at every
    other cell, so a step out of the object never shortens a distance and needs no
    bounds or mask test. Pixels the seed cannot reach keep ``UNREACHED``.

    FIFO Bellman-Ford: each pixel is (re)queued when a shorter path is found.
    ``queue`` is a ring buffer with more entries than the object has pixels, and
    ``queued`` (all False on entry and on return) keeps a pixel in it at most once,
    so the work is O(N) amortised and bounded for any shape.

    The order of the visits cannot change a bit of the result. On the pixels the
    seed reaches, the final distances solve ``d[v] = min(fl(d[u] + w))`` over the
    neighbours ``u`` of ``v``, with ``d[seed] = 0``. A rounded step ``fl(d[u] + w)``
    never decreases when ``d[u]`` grows and always exceeds ``d[u]``, so the only
    solution is each pixel's smallest path length, summed with rounding from the
    seed outwards. This is also why the result is bit-exact to
    ``centrosome.propagate.propagate(zeros, seed, mask, 1)``.
    """
    cap = len(queue)
    dist[seed] = 0.0
    queue[0] = seed
    queued[seed] = True
    head = 0
    tail = 1
    # 8 neighbours: orthogonal steps of 1 first, then diagonal steps of sqrt(2).
    offsets = (
        -stride,
        stride,
        -1,
        1,
        -stride - 1,
        -stride + 1,
        stride - 1,
        stride + 1,
    )
    while head != tail:
        p = queue[head]
        head += 1
        if head == cap:
            head = 0
        queued[p] = False
        straight = dist[p] + 1.0
        diagonal = dist[p] + _SQ2
        for step in range(8):
            o = p + offsets[step]
            nd = straight if step < 4 else diagonal
            if nd < dist[o]:
                dist[o] = nd
                if not queued[o]:
                    queued[o] = True
                    queue[tail] = o
                    tail += 1
                    if tail == cap:
                        tail = 0


@njit(cache=True, nogil=True)
def _workspace(cells, size, C, bin_count):
    """Scratch arrays of :func:`_pixel_codes` and :func:`_channel_sums` for crops of
    up to ``cells`` cells (border included) and objects of up to ``size`` pixels:
    ``(dist, queue, queued, code, counts, hist, wsum)``. That is 17 bytes per cell
    and 8 per object pixel, plus the sums: 72 bytes per channel and bin."""
    nb = bin_count + 1
    return (
        np.empty(cells),  # dist: geodesic grid of geodesic_chamfer_fifo
        np.empty(size + 1, np.int64),  # queue: its ring buffer
        np.zeros(cells, np.bool_),  # queued: its in-queue flags
        np.empty(cells, np.int64),  # code: bin * 8 + wedge per pixel, -1 if unmeasured
        np.empty(nb * 8, np.int64),  # counts: pixels per code
        np.empty((C, nb)),  # hist: intensity per channel and bin
        np.empty((C, nb * 8)),  # wsum: intensity per channel and code
    )


@njit(cache=True, nogil=True, error_model="numpy")
def _pixel_codes(m, d_to_edge, scaled, bin_count, maximum_radius, work):
    """The geometry of one cropped object ``m``, which no channel changes: the
    centre, the chamfer geodesic from it, and from these each pixel's radial bin
    and one of 8 wedges around the centre.

    Fills ``code`` with ``bin * 8 + wedge`` for every pixel the centre reaches and
    -1 for the other cells, on the flat grid of :func:`geodesic_chamfer_fifo`, and
    ``counts`` with the pixels per code. The last bin, ``bin_count``, is the
    overflow bin.

    The centre is the first maximal ``d_to_edge`` pixel in C order, the
    reference's rule (``_center_distances``).
    """
    dist, queue, queued, code, counts, _, _ = work
    h, w = m.shape
    stride = w + 2
    dist[: (h + 2) * stride] = -1.0
    best = -1.0
    ci = 0
    cj = 0
    for r in range(h):
        for q in range(w):
            if m[r, q]:
                dist[(r + 1) * stride + q + 1] = UNREACHED
                if d_to_edge[r, q] > best:
                    best = d_to_edge[r, q]
                    ci = r
                    cj = q
    geodesic_chamfer_fifo(dist, stride, (ci + 1) * stride + cj + 1, queue, queued)

    counts[:] = 0
    for r in range(h):
        for q in range(w):
            p = (r + 1) * stride + q + 1
            df = dist[p]
            if not 0.0 <= df < UNREACHED:  # background, or unreached from the centre
                code[p] = -1
                continue
            if scaled:
                nd = df / (df + d_to_edge[r, q] + 0.001)
            else:
                nd = df / maximum_radius
            x = nd * bin_count
            if not np.isfinite(x):
                # Never cast non-finite values into unchecked array indices.
                # The host delegates zero/NaN radii to the NumPy reference.
                raise ValueError("non-finite radial bin")
            if x >= bin_count + 1:
                b = bin_count
            elif x <= -1:  # would index out of bounds; NumPy raises here too
                raise ValueError("negative radial bin; maximum_radius must be > 0")
            else:
                b = int(x)
            wedge = 0
            if r > ci:
                wedge += 1
            if q > cj:
                wedge += 2
            if abs(r - ci) > abs(q - cj):
                wedge += 4
            code[p] = b * 8 + wedge
            counts[b * 8 + wedge] += 1


@njit(cache=True, nogil=True, error_model="numpy")
def _channel_sums(pixels, row, col, h, w, k, work, out):
    """Object ``k``'s rows of ``out`` from the codes of :func:`_pixel_codes`, for
    each channel of ``pixels``; the object's ``h`` x ``w`` crop starts at
    ``(row, col)`` in them.

    The crop is read once with the channels innermost. Each sum still receives its
    pixels in raster order, so a channel's values do not depend on the channels
    measured with it. ``error_model="numpy"`` gives ``nan`` for a ``0/0`` like the
    reference.
    """
    _, _, _, code, counts, hist, wsum = work
    frac_at_d, mean_frac, wedge_sums, wedge_counts, _ = out
    nb = hist.shape[1]
    stride = w + 2
    hist[:, :] = 0.0
    wsum[:, :] = 0.0
    for r in range(h):
        for q in range(w):
            cd = code[(r + 1) * stride + q + 1]
            if cd >= 0:
                for ch in range(len(pixels)):
                    v = pixels[ch][row + r, col + q]
                    hist[ch, cd // 8] += v
                    wsum[ch, cd] += v

    eps = np.finfo(np.float64).eps
    size = counts.sum()
    for ch in range(len(pixels)):
        total = hist[ch].sum()
        for b in range(nb):
            frac = hist[ch, b] / total
            frac_at_d[ch, k, b] = frac
            mean_frac[ch, k, b] = frac / (counts[b * 8 : b * 8 + 8].sum() / size + eps)
            for wedge in range(8):
                wedge_sums[ch, k, b, wedge] = wsum[ch, b * 8 + wedge]
                wedge_counts[ch, k, b, wedge] = counts[b * 8 + wedge]


@njit(cache=True, nogil=True)
def radial_outputs(C, n, bin_count):
    """Zeroed ``(frac_at_d, mean_frac, wedge_sums, wedge_counts, fallback)`` for ``n``
    objects measured in ``C`` channels, as :func:`radial_all` returns them."""
    nb = bin_count + 1
    return (
        np.zeros((C, n, nb)),
        np.zeros((C, n, nb)),
        np.zeros((C, n, nb, 8)),
        np.zeros((C, n, nb, 8)),
        np.zeros(n, np.bool_),
    )


@njit(cache=True, nogil=True)
def radial_boxes(labels, n):
    """Bounding box ``(r0, r1, c0, c1)`` and pixel count of labels ``1..n`` of a 2D
    image. An absent label keeps ``r1 == -1`` and a count of 0."""
    H, W = labels.shape
    r0 = np.full(n, H, np.int64)
    r1 = np.full(n, -1, np.int64)
    c0 = np.full(n, W, np.int64)
    c1 = np.full(n, -1, np.int64)
    count = np.zeros(n, np.int64)
    for r in range(H):
        for c in range(W):
            k = np.int64(labels[r, c]) - 1  # unsigned labels must not wrap
            if k >= 0:
                r0[k] = min(r0[k], r)
                r1[k] = max(r1[k], r)
                c0[k] = min(c0[k], c)
                c1[k] = max(c1[k], c)
                count[k] += 1
    return r0, r1, c0, c1, count


@njit(cache=True, nogil=True, error_model="numpy")
def radial_objects(
    labels, pixels, boxes, lo, hi, scaled, bin_count, maximum_radius, out
):
    """The per-object loop of :func:`radial_all` for labels ``lo + 1..hi``, given
    the image's :func:`radial_boxes`. Writes their rows of ``out`` (from
    :func:`radial_outputs`) and no other, so ranges of one image can run on
    separate threads.

    One :func:`_workspace` serves the whole range, sized by its largest bounding
    box (grown by 2 pixels on each side: the crop margin and the grid border) and
    its largest object."""
    if bin_count < 0:
        raise ValueError("bin_count must be >= 0")
    r0, r1, c0, c1, count = boxes
    fallback = out[4]
    H, W = labels.shape
    cells = 0
    size = 0
    for k in range(lo, hi):
        if r1[k] >= 0:
            cells = max(cells, (r1[k] - r0[k] + 5) * (c1[k] - c0[k] + 5))
            size = max(size, count[k])
    work = _workspace(cells, size, len(pixels), bin_count)
    for k in range(lo, hi):
        if r1[k] < 0:
            continue
        a, b = max(r0[k] - 1, 0), min(r1[k] + 2, H)
        c, d = max(c0[k] - 1, 0), min(c1[k] + 2, W)
        m = np.empty((b - a, d - c), np.bool_)
        background = False
        for r in range(a, b):
            for q in range(c, d):
                inside = np.int64(labels[r, q]) == k + 1
                m[r - a, q - c] = inside
                background |= not inside
        if not background:
            fallback[k] = True
            continue
        d_to_edge = np.sqrt(squared_edt_2d(m).astype(np.float64))
        _pixel_codes(m, d_to_edge, scaled, bin_count, maximum_radius, work)
        _channel_sums(pixels, a, c, b - a, d - c, k, work, out)


@njit(cache=True, nogil=True, error_model="numpy")
def radial_all(labels, pixels, n, scaled, bin_count, maximum_radius):
    """Every label ``1..n`` of a 2D image in one call, for each channel of
    ``pixels`` (a tuple of ``(H, W)`` images) measured with these labels.

    Each object is cropped to its bounding box grown by 1 pixel and clipped to the
    image, as the host loop did (the margin gives the distance transform its
    background edge, the clip keeps the image border from counting as one). The
    distance to edge is the exact EDT (:func:`squared_edt_2d`, then ``sqrt``, as
    scipy forms it). A crop without background, which scipy measures differently,
    is flagged in ``fallback`` for the host to measure. Absent labels stay zero.
    The crop, the distance to edge, the centre, the geodesic and each pixel's bin
    and wedge depend only on the labels, so they are computed once per object; the
    channels differ only in their sums. Returns ``(frac_at_d, mean_frac,
    wedge_sums, wedge_counts, fallback)``, the first four with a leading channel
    axis.
    """
    out = radial_outputs(len(pixels), n, bin_count)
    radial_objects(
        labels,
        pixels,
        radial_boxes(labels, n),
        0,
        n,
        scaled,
        bin_count,
        maximum_radius,
        out,
    )
    return out


@njit(cache=True, nogil=True, error_model="numpy")
def radial_object(m, pix, d_to_edge, scaled, bin_count, maximum_radius):
    """One cropped object ``m`` in one channel ``pix``, given its distance to edge:
    the host measures with it the crops :func:`radial_all` flags in ``fallback``.

    Returns ``(frac_at_d, mean_frac, wedge_sums, wedge_counts)``: two arrays of
    length ``bin_count + 1`` (last entry = overflow bin) and two ``(bin_count + 1,
    8)`` arrays from which the host computes ``RadialCV``.
    """
    if bin_count < 0:
        raise ValueError("bin_count must be >= 0")
    h, w = m.shape
    out = radial_outputs(1, 1, bin_count)
    work = _workspace((h + 2) * (w + 2), h * w, 1, bin_count)
    _pixel_codes(m, d_to_edge, scaled, bin_count, maximum_radius, work)
    _channel_sums((pix,), 0, 0, h, w, 0, work, out)
    return out[0][0, 0], out[1][0, 0], out[2][0, 0], out[3][0, 0]


# numpy.ma's _DomainSafeDivide tolerance: a / b is masked when |a| * tiny >= |b|.
_TINY = np.finfo(np.float64).tiny


@njit(cache=True, nogil=True)
def _ma_divide(a, b, a_masked, b_masked):
    """``numpy.ma.true_divide`` on one element: ``(data, mask)``. A masked result keeps
    ``0 + a``, an unmasked one is ``a / b + 0 * a``, exactly as numpy.ma computes them."""
    q = a / b
    m = not np.isfinite(q) or a_masked or b_masked or abs(a) * _TINY >= abs(b)
    flag = 1.0 if m else 0.0
    return (0.0 if m else q) + flag * a, m


@njit(cache=True, nogil=True, error_model="numpy")
def radial_cv(wedge_sums, wedge_counts, chunk):
    """``RadialCV`` per ``(..., object, bin)`` from ``(..., object, bin, 8)`` wedge sums and
    pixel counts, bit-identical to the reference ``numpy.ma`` expression::

        means = numpy.ma.MaskedArray(sums / counts, counts == 0)
        cv = numpy.std(means, 1) / numpy.mean(means, 1)
        cv[no unmasked wedge] = 0

    Each step follows numpy.ma: masked wedges are summed as 0 with NumPy's pairwise sum
    (``numpy_sum``; ``chunk`` is ``numpy_sum_chunk()``), divisions go through
    :func:`_ma_divide`, ``sqrt`` keeps its input where the result is masked, and the
    output is the data of the final masked array (masked entries included).
    """
    shape = wedge_sums.shape[:-1]
    sums = wedge_sums.reshape(-1, 8)
    counts = wedge_counts.reshape(-1, 8)
    out = np.zeros(sums.shape[0])
    means = np.empty(8)
    terms = np.empty(8)
    for row in range(sums.shape[0]):
        k = 0
        for j in range(8):
            means[j] = sums[row, j] / counts[row, j]
            if counts[row, j] != 0:
                k += 1
        if k == 0:
            continue  # the reference sets rows without any pixel to 0
        for j in range(8):
            terms[j] = means[j] if counts[row, j] != 0 else 0.0
        total = numpy_sum(terms, chunk)
        mean, mean_masked = _ma_divide(total * 1.0, float(k), False, False)
        # variance: masked wedges (and every wedge when the mean is masked) sum as 0
        for j in range(8):
            if counts[row, j] == 0 or mean_masked:
                terms[j] = 0.0
            else:
                d = means[j] - mean
                terms[j] = d * d
        # the sum is masked only when every wedge is; var then drops that mask
        var = _ma_divide(numpy_sum(terms, chunk), float(k), mean_masked, False)[0]
        std = np.sqrt(var)
        std_masked = not np.isfinite(std) or var < 0
        if std_masked:
            std = var
        out[row] = _ma_divide(std, mean, std_masked, mean_masked)[0]
    return out.reshape(shape)
