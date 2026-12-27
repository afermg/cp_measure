"""Numba Haralick texture kernels (single-threaded, cached).

Replace ``mahotas.features.haralick(crop, distance, ignore_zeros=True)`` — nearly
all of ``measuretexture.get_texture``'s cost — with one kernel per image: count
each object's pixel pairs into a grey-level co-occurrence matrix (GLCM) per
direction, leaving out the pairs touching background (``ignore_zeros``), and
reduce each GLCM to the 13 Haralick features. See
:func:`cp_measure.core.measuretexture.get_texture` for what those features mean.

The GLCM counts are integers and match ``mahotas`` exactly. The features are
float reductions of them and agree to ~1e-5 relative, with two deliberate
differences from ``mahotas/features/texture.py::haralick_features``
(``preserve_haralick_bug=False``, ``use_x_minus_y_variance=False``):

- Variance (and Correlation, through it) uses the centred ``sum((k - ux)**2 * px)``
  where mahotas uses the algebraically equal ``dot(px, k**2) - ux**2``. Against a
  high-precision reference the centred form is the accurate one; mahotas loses up
  to ~1e-6 relative to cancellation on low-contrast objects.
- ``HXY1`` and ``HXY2`` are collapsed to ``2 * HX``, exact for a symmetric GLCM,
  turning two O(fm1^2) loops into O(fm1). This is worth ~2.2x on the backend; see
  ``_haralick_13`` for the one regime where the residual would matter.

The GLCM is sized to the object's highest level + 1, not a fixed 256, because
feature 9 (``px_minus_y.var()``) is taken over a length-``fm1`` array.

The GLCM is 1-5% dense for a typical object, so the kernel lists each
direction's non-zero cells and touches only those. The reduction therefore sums
in first-touch (raster) order instead of (i, j) order, which moves the float
features by ~1e-11 relative, far inside the ~1e-5 agreement with mahotas; see
``haralick_all``.

``quantise`` is ``img_as_ubyte`` for the float images it covers; the driver
leaves the others to scikit-image. The kernels release the GIL (``nogil``), so
batch images can run on threads; there is no ``prange``.
"""

import numpy as np
from numba import njit

from cp_measure.core._haralick import DELTAS_2D as DELTAS_2D, DELTAS_3D as DELTAS_3D

# The cells (a, b), 1 <= a <= b <= 255, of a GLCM without its zero level.
_MAX_CELLS = 255 * 256 // 2


@njit(cache=True, nogil=True, error_model="numpy")
def _entropy(a):
    """``-sum(a * log2(a))`` over positive entries (0*log2(1)=0), as mahotas."""
    s = 0.0
    for i in range(a.shape[0]):
        v = a[i]
        if v > 0.0:
            s -= v * np.log2(v)
    return s


@njit(cache=True, nogil=True, error_model="numpy")
def quantise(pixels, levels):
    """``skimage.util.img_as_ubyte`` of a flat float image, written to ``levels``:
    ``pixels * 255`` in the image's own precision, rounded half to even, with
    negative values at 0.

    Returns False, with nothing written, for the images ``img_as_ubyte`` raises
    or warns about: empty, or holding a NaN or a value outside ``[-1, 1]``.
    """
    zero = pixels.dtype.type(0)
    one = pixels.dtype.type(1)
    top = pixels.dtype.type(255)
    plain = pixels.size > 0
    for i in range(pixels.size):
        plain &= abs(pixels[i]) <= one  # False for a NaN
    if not plain:
        return False
    for i in range(pixels.size):
        r = np.rint(pixels[i] * top)
        levels[i] = np.uint8(zero if r < zero else r)
    return True


@njit(cache=True, nogil=True, error_model="numpy")
def object_runs(labels):
    """The pixels of every label of a ``(Z, Y, X)`` label image, as row runs.

    Returns ``(start, runs)``: label ``k + 1`` owns ``runs[start[k]:start[k + 1]]``,
    rows of ``(z, y, x_begin, x_end)`` (end exclusive) in raster order. A label
    without pixels owns no rows. The runs depend on the labels alone, so one scan
    serves every channel measured with them.
    """
    Z, Y, X = labels.shape
    flat = labels.ravel()
    n = 0
    for i in range(flat.shape[0]):
        n = max(n, np.int64(flat[i]))  # unsigned labels must not wrap
    # Two scans: count each label's runs, then write them at their offsets.
    start = np.zeros(n + 1, np.int64)
    for z in range(Z):
        for y in range(Y):
            previous = 0
            for x in range(X):
                v = np.int64(labels[z, y, x])
                if v != previous:
                    if v > 0:
                        start[v] += 1
                    previous = v
    for k in range(n):
        start[k + 1] += start[k]
    runs = np.empty((start[n], 4), np.int32)
    free = start[:n].copy()  # each label's next unwritten row
    for z in range(Z):
        for y in range(Y):
            previous = 0
            r = 0
            for x in range(X):
                v = np.int64(labels[z, y, x])
                if v != previous:
                    if previous > 0:
                        runs[r, 3] = x
                    if v > 0:
                        r = free[v - 1]
                        free[v - 1] += 1
                        runs[r, 0] = z
                        runs[r, 1] = y
                        runs[r, 2] = x
                    previous = v
            if previous > 0:
                runs[r, 3] = X
    return start, runs


@njit(cache=True, nogil=True, error_model="numpy")
def _haralick_13(cmat, occ, fm1, T, out, d, work):
    """Fill ``out[d, :]`` with the 13 Haralick features of a GLCM (size fm1) with
    ``T`` counts in all.

    The GLCM is symmetric and ``cmat`` holds its cells ``(i, j)`` with ``i <= j``.
    ``occ`` lists the non-zero ones as ``(i, j)`` rows, in the order the build
    first touched them; a row stands for its mirror image ``(j, i)`` too, which
    is summed right after it. Which of the two is summed first does not matter:
    both add the same term to every sum except ``px``, where they add it to two
    different entries. The raster-order sum moves the float results by ~1e-11
    against an ``(i, j)``-order one. ``work`` is the caller's scratch.
    """
    p_occ, px, px_plus_y, px_minus_y = work
    px = px[:fm1]  # marginal (== row & col marginal; GLCM is symmetric)
    px_plus_y = px_plus_y[: 2 * fm1]  # P(i+j)
    px_minus_y = px_minus_y[:fm1]  # P(|i-j|)
    px[:] = 0.0
    px_plus_y[:] = 0.0
    px_minus_y[:] = 0.0
    asm = 0.0
    entropy = 0.0
    idm = 0.0
    for t in range(occ.shape[0]):
        i = np.int64(occ[t, 0])
        j = np.int64(occ[t, 1])
        # c / T, never c * (1/T): the reciprocal is a ulp off for most T, which
        # leaves a uniform-intensity object with a tiny non-zero variance and so
        # slips past the vx == 0 guard below (Correlation ~1e15 instead of 1).
        p = cmat[i, j] / T
        p_occ[t] = p
        plogp = p * np.log2(p)
        asm += p * p
        entropy -= plogp
        idm += p / ((i - j) * (i - j) + 1)
        px[j] += p
        px_plus_y[i + j] += p
        px_minus_y[j - i] += p
        if i != j:  # the mirror image (j, i): the same terms once more
            asm += p * p
            entropy -= plogp
            idm += p / ((i - j) * (i - j) + 1)
            px[i] += p
            px_plus_y[i + j] += p
            px_minus_y[j - i] += p

    ux = 0.0
    vx = 0.0
    for k in range(fm1):
        ux += k * px[k]
    for k in range(fm1):
        vx += (k - ux) * (k - ux) * px[k]
    # Covariance and the sum variance are summed about their means: the raw
    # moments minus the squared mean cancel on a low-contrast object.
    covariance = 0.0
    for t in range(occ.shape[0]):
        i = np.int64(occ[t, 0])
        j = np.int64(occ[t, 1])
        term = (i - ux) * (j - ux) * p_occ[t]
        covariance += term
        if i != j:
            covariance += term

    sum_avg = 0.0
    sum_var = 0.0
    for s in range(2 * fm1):
        sum_avg += s * px_plus_y[s]
    for s in range(2 * fm1):
        sum_var += (s - sum_avg) * (s - sum_avg) * px_plus_y[s]

    contrast = 0.0
    for dd in range(fm1):
        contrast += dd * dd * px_minus_y[dd]

    # difference variance = var of the length-fm1 px_minus_y array (population)
    dm = 0.0
    for dd in range(fm1):
        dm += px_minus_y[dd]
    dm /= fm1
    diff_var = 0.0
    for dd in range(fm1):
        diff_var += (px_minus_y[dd] - dm) * (px_minus_y[dd] - dm)
    diff_var /= fm1

    # Info measures of correlation. For a SYMMETRIC GLCM both cross-entropies
    # collapse to the marginals: HXY1 = HXY2 = 2*HX (verified vs mahotas to ~1e-15).
    # (HXY1 = -sum p*log2(px*py) = -sum_i py[i]log2 px[i] - sum_j px[j]log2 py[j]
    # = 2*HX when px == py; likewise HXY2.)
    #
    # Feature 11 divides by HX, so the collapse is harmless there. Feature 12 feeds
    # HXY2 - entropy through sqrt(1 - exp(-2*diff)), which amplifies any residual as
    # diff goes to zero. An independent GLCM is possible even for a two-level
    # uint8 image: mahotas can return 0 while this gives ~2.1e-8. Tests allow
    # atol=1e-7 for InfoMeas2 only, accepting this negligible rounding residual
    # without changing the computation. Evaluating HXY2 over the outer product
    # instead costs 2.2x the runtime of the whole backend, so the collapse stays.
    hx = _entropy(px)
    hxy1 = 2.0 * hx
    hxy2 = 2.0 * hx

    out[d, 0] = asm
    out[d, 1] = contrast
    out[d, 2] = 1.0 if vx == 0.0 else covariance / vx
    out[d, 3] = vx
    out[d, 4] = idm
    out[d, 5] = sum_avg
    out[d, 6] = sum_var
    out[d, 7] = _entropy(px_plus_y)
    out[d, 8] = entropy
    out[d, 9] = diff_var
    out[d, 10] = _entropy(px_minus_y)
    out[d, 11] = (entropy - hxy1) if hx == 0.0 else (entropy - hxy1) / hx
    diff = hxy2 - entropy
    arg = 1.0 - np.exp(-2.0 * diff)
    out[d, 12] = np.sqrt(arg if arg > 0.0 else 0.0)


@njit(cache=True, nogil=True, error_model="numpy")
def haralick_all(levels, start, runs, offsets, empty_value=np.nan):
    """The 13 Haralick features per direction of every label present in a
    ``(Z, Y, X)`` image: ``(n_dir, 13, n_present)``, labels in increasing order.

    ``levels`` holds the image's uint8 grey levels (a 2D image arrives as
    ``Z == 1``) and ``start``/``runs`` each label's pixels (:func:`object_runs`).
    ``offsets`` is a contiguous ``(n_dir, 3)`` int64 array of ``distance * (dz, dy,
    dx)`` steps, one row per direction. A pair is two pixels of one object a step
    apart, neither at grey level 0 (``ignore_zeros``). If ANY direction of an
    object has no pair, its block is filled with ``empty_value``.
    """
    n_dir = offsets.shape[0]
    pad = np.zeros(3, np.int64)  # the longest step along each axis
    for d in range(n_dir):
        for axis in range(3):
            pad[axis] = max(pad[axis], abs(offsets[d, axis]))
    n = start.shape[0] - 1
    present = 0
    most = 0  # runs of the object with the most
    for k in range(n):
        present += start[k + 1] > start[k]
        most = max(most, start[k + 1] - start[k])
    out = np.empty((n_dir, 13, present))

    # One workspace for all objects. The GLCM is symmetric, so ``cmat`` keeps
    # cells (a, b) and (b, a) as one, at [min(a, b), max(a, b)], and ``occ`` lists
    # it when its count leaves zero. Row 0 holds the pairs with a zero level:
    # ``occ`` never lists its cells, so it is never reset and its counts run on
    # over directions and objects. The counting loop loads them only to add to
    # them; no feature reads row 0.
    crop = np.empty(0, np.uint8)  # grown to the largest object
    span = np.empty((most, 2), np.int64)  # a run's first and last + 1 crop index
    cmat = np.zeros((256, 256), np.int64)
    occ = np.empty((_MAX_CELLS + 1, 2), np.uint8)
    work = (np.empty(_MAX_CELLS), np.empty(256), np.empty(512), np.empty(256))

    j = 0
    for k in range(n):
        first, last = start[k], start[k + 1]
        if first == last:
            continue
        # The object's levels in its bounding box, zero elsewhere and zero-padded
        # by ``pad``, so a neighbour needs no bounds test and reads 0 outside it.
        z0, z1 = runs[first, 0], runs[last - 1, 0]
        y0, y1 = runs[first, 1], runs[first, 1]
        x0, x1 = runs[first, 2], runs[first, 3]
        for r in range(first, last):
            y0, y1 = min(y0, runs[r, 1]), max(y1, runs[r, 1])
            x0, x1 = min(x0, runs[r, 2]), max(x1, runs[r, 3])
        nz, ny, nx = z1 - z0 + 1, y1 - y0 + 1, x1 - x0
        if pad[0] >= nz or pad[1] >= ny or pad[2] >= nx:
            # Narrower than the longest step along an axis, so the direction with
            # that step has no pair. This also keeps the padded crop within three
            # times the object's extent per axis, whatever the scale.
            out[:, :, j] = empty_value
            j += 1
            continue
        sy = ny + 2 * pad[1]
        sx = nx + 2 * pad[2]
        size = (nz + 2 * pad[0]) * sy * sx
        if size > crop.size:
            crop = np.empty(size, np.uint8)
        crop[:size] = 0
        # crop index of image pixel (z, y, x): (z * sy + y) * sx + x + origin
        origin = ((pad[0] - z0) * sy + pad[1] - y0) * sx + pad[2] - x0
        top = np.uint8(0)
        for r in range(first, last):
            z, y = runs[r, 0], runs[r, 1]
            row = (z * sy + y) * sx + origin
            span[r - first, 0] = row + runs[r, 2]
            span[r - first, 1] = row + runs[r, 3]
            for x in range(runs[r, 2], runs[r, 3]):
                crop[row + x] = levels[z, y, x]
                top = max(top, levels[z, y, x])
        # int64 before + 1: uint8 + 1 wraps at 255 in plain Python
        # (NUMBA_DISABLE_JIT) under NumPy 2's promotion rules
        fm1 = np.int64(top) + 1

        for d in range(n_dir):
            step = (offsets[d, 0] * sy + offsets[d, 1]) * sx + offsets[d, 2]
            nocc = 0
            pairs = 0
            for r in range(last - first):
                for i in range(span[r, 0], span[r, 1]):
                    a = np.int64(crop[i])
                    b = np.int64(crop[i + step])
                    low, high = min(a, b), max(a, b)
                    c = cmat[low, high]
                    # Without a branch: a pair with a zero level counts into row
                    # 0, which nothing reads, and its ``occ`` row is overwritten.
                    occ[nocc, 0] = low
                    occ[nocc, 1] = high
                    nocc += (c == 0) & (low != 0)
                    cmat[low, high] = c + 1 + (a == b)  # (a, a) is its own mirror
                    pairs += low != 0
            if pairs == 0:
                out[:, :, j] = empty_value
                break
            # T counts a pair in both orders.
            _haralick_13(cmat, occ[:nocc], fm1, 2 * pairs, out[:, :, j], d, work)
            for t in range(nocc):
                cmat[occ[t, 0], occ[t, 1]] = 0
        j += 1
    return out
