"""Numba Haralick texture kernel (single-threaded, cached).

Replaces ``mahotas.features.haralick(crop, distance, ignore_zeros=True)`` — nearly
all of ``measuretexture.get_texture``'s cost — with one fused per-object kernel:
count pixel pairs into a grey-level co-occurrence matrix (GLCM) per direction,
drop the pairs touching background (``ignore_zeros``), reduce each GLCM to the 13
Haralick features. See :func:`cp_measure.core.measuretexture.get_texture` for what
those features mean.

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

The GLCM is sized to ``crop.max() + 1``, not a fixed 256, because feature 9
(``px_minus_y.var()``) is taken over a length-``fm1`` array.

The GLCM is 1-5% dense for a typical object, so the kernel tracks each
direction's non-zero cells and touches only those: zeroing and reducing the
matrix were both O(fm1^2), now O(occupied) (~2.7x faster at 256 grey levels).
The reduction then sums in first-touch (raster) order instead of (i, j) order,
which moves the float features by ~1e-11 relative, far inside the ~1e-5
agreement with mahotas; see ``haralick_object``.

``img_as_ubyte`` stays host-side (skimage). The kernels release the GIL
(``nogil``), so batch images can run on threads; there is no ``prange``.
"""

import numpy as np
from numba import njit

# Direction deltas as (dz, dy, dx). 2D uses dz=0 (crop is (1, Y, X)); these mirror
# mahotas ``_2d_deltas`` [(0,1),(1,1),(1,0),(1,-1)] (as (dy,dx)) and ``_3d_deltas``.
DELTAS_2D = np.array([[0, 0, 1], [0, 1, 1], [0, 1, 0], [0, 1, -1]], np.int64)
DELTAS_3D = np.array(
    [
        [1, 0, 0],
        [1, 1, 0],
        [0, 1, 0],
        [1, -1, 0],
        [0, 0, 1],
        [1, 0, 1],
        [0, 1, 1],
        [1, 1, 1],
        [1, -1, 1],
        [1, 0, -1],
        [0, 1, -1],
        [1, 1, -1],
        [1, -1, -1],
    ],
    np.int64,
)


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
def haralick_object(crop, offsets):
    """The 13 Haralick features per direction for one ``(Z, Y, X)`` object crop.

    ``crop`` is a contiguous ``(Z, Y, X)`` integer array of grey levels in
    ``0..gray_levels - 1`` (0 is background); a 2D crop arrives as ``Z == 1``.
    ``offsets`` is a contiguous ``(n_dir, 3)`` int64 array of ``distance * (dz, dy,
    dx)`` steps, one row per direction, each component signed and no larger than
    the crop.

    Returns ``(n_dir, 13)`` float64. If ANY direction's GLCM is empty after
    ``ignore_zeros`` (no non-background pairs), the whole object's block is NaN —
    matching mahotas raising ``ValueError`` and cp_measure catching it.
    """
    n_dir = offsets.shape[0]
    out = np.empty((n_dir, 13), np.float64)
    Z, Y, X = crop.shape
    fm1 = 0
    for z in range(Z):
        for y in range(Y):
            for x in range(X):
                # int64 before + 1: uint8 + 1 wraps at 255 in plain Python
                # (NUMBA_DISABLE_JIT) under NumPy 2's promotion rules
                fm1 = max(fm1, np.int64(crop[z, y, x]) + 1)

    # cmat is zeroed once; each direction records its first-touched cells in
    # occ_i/occ_j (<= 2 per source pixel), reduces over only those, then resets
    # just those cells for the next direction, instead of a fresh fm1^2 zero and
    # a dense fm1^2 scan. The reduction order is first-touch, not (i, j); see the
    # module docstring for the ~1e-11 effect on the float features.
    cmat = np.zeros((fm1, fm1), np.int64)
    cap = crop.size * 2 + 1
    occ_i = np.empty(cap, np.int64)
    occ_j = np.empty(cap, np.int64)
    for d in range(n_dir):
        dz, dy, dx = offsets[d, 0], offsets[d, 1], offsets[d, 2]
        nocc = 0
        total = 0
        for z in range(Z):
            for y in range(Y):
                for x in range(X):
                    z2 = z + dz
                    y2 = y + dy
                    x2 = x + dx
                    if 0 <= z2 < Z and 0 <= y2 < Y and 0 <= x2 < X:
                        a = crop[z, y, x]
                        b = crop[z2, y2, x2]
                        if cmat[a, b] == 0:
                            occ_i[nocc] = a
                            occ_j[nocc] = b
                            nocc += 1
                        cmat[a, b] += 1
                        if cmat[b, a] == 0:  # symmetric=True
                            occ_i[nocc] = b
                            occ_j[nocc] = a
                            nocc += 1
                        cmat[b, a] += 1
                        total += 2
        # ignore_zeros: T excludes pairs touching background (grey level 0), i.e.
        # row 0 + col 0 (symmetric, so 2*row0 - cmat[0,0]) -> O(fm1), no fm1^2 sum.
        row0 = 0
        for j in range(fm1):
            row0 += cmat[0, j]
        T = total - 2 * row0 + cmat[0, 0]
        if T == 0:  # mahotas raises -> cp_measure -> whole object NaN
            for dd in range(n_dir):
                for f in range(13):
                    out[dd, f] = np.nan
            return out

        _haralick_13(cmat, occ_i, occ_j, nocc, fm1, T, out, d)
        for t in range(nocc):
            cmat[occ_i[t], occ_j[t]] = 0
    return out


@njit(cache=True, nogil=True, error_model="numpy")
def _haralick_13(cmat, occ_i, occ_j, nocc, fm1, T, out, d):
    """Fill ``out[d, :]`` with the 13 Haralick features of GLCM ``cmat`` (size fm1).

    ``occ_i``/``occ_j`` list the ``nocc`` cells with a non-zero count, in the order
    the build first touched them. Iterating those (skipping the grey-level-0
    background row and column, the ``ignore_zeros`` exclusion) replaces the dense
    ``fm1*fm1`` scan; the raster-order sum moves the float results by ~1e-11.
    """
    px = np.zeros(fm1)  # marginal (== row & col marginal; GLCM is symmetric)
    px_plus_y = np.zeros(2 * fm1)  # P(i+j)
    px_minus_y = np.zeros(fm1)  # P(|i-j|)
    asm = 0.0
    entropy = 0.0
    ij_sum = 0.0  # sum_{i,j} i*j*p
    idm = 0.0
    for t in range(nocc):
        i = occ_i[t]
        j = occ_j[t]
        if i == 0 or j == 0:  # ignore_zeros background row/col
            continue
        c = cmat[i, j]
        # c / T, never c * (1/T): the reciprocal is a ulp off for most T, which
        # leaves a uniform-intensity object with a tiny non-zero variance and so
        # slips past the sx == 0 guard below (Correlation ~1e15 instead of 1).
        p = c / T
        asm += p * p
        entropy -= p * np.log2(p)
        ij_sum += i * j * p
        idm += p / ((i - j) * (i - j) + 1)
        px[j] += p
        px_plus_y[i + j] += p
        px_minus_y[i - j if i >= j else j - i] += p

    ux = 0.0
    vx = 0.0
    for k in range(fm1):
        ux += k * px[k]
    for k in range(fm1):
        vx += (k - ux) * (k - ux) * px[k]
    sx = np.sqrt(vx)

    sum_avg = 0.0
    sum_var = 0.0
    for s in range(2 * fm1):
        sum_avg += s * px_plus_y[s]
    for s in range(2 * fm1):
        sum_var += s * s * px_plus_y[s]
    sum_var -= sum_avg * sum_avg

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
    out[d, 2] = 1.0 if sx == 0.0 else (ij_sum - ux * ux) / (sx * sx)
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
def haralick_all(labels, levels, offsets):
    """:func:`haralick_object` for every label present in a ``(Z, Y, X)`` image.

    Each crop is the label's bounding box with the grey levels of its own pixels
    and 0 elsewhere, as ``skimage.measure.regionprops(...).image_intensity`` gives
    it. Labels are visited in increasing order, as regionprops lists them. Returns
    ``(n_dir, 13, n_present)``.
    """
    Z, Y, X = labels.shape
    n = 0
    for v in labels.ravel():
        if np.int64(v) > n:
            n = np.int64(v)
    lo = np.full((n, 3), np.iinfo(np.int64).max, np.int64)
    hi = np.full((n, 3), -1, np.int64)
    for z in range(Z):
        for y in range(Y):
            for x in range(X):
                k = np.int64(labels[z, y, x]) - 1  # unsigned labels must not wrap
                if k >= 0:
                    lo[k, 0] = min(lo[k, 0], z)
                    lo[k, 1] = min(lo[k, 1], y)
                    lo[k, 2] = min(lo[k, 2], x)
                    hi[k, 0] = max(hi[k, 0], z)
                    hi[k, 1] = max(hi[k, 1], y)
                    hi[k, 2] = max(hi[k, 2], x)
    present = 0
    for k in range(n):
        if hi[k, 0] >= 0:
            present += 1
    out = np.empty((offsets.shape[0], 13, present))
    j = 0
    for k in range(n):
        if hi[k, 0] < 0:
            continue
        crop = np.zeros(
            (hi[k, 0] - lo[k, 0] + 1, hi[k, 1] - lo[k, 1] + 1, hi[k, 2] - lo[k, 2] + 1),
            np.uint8,
        )
        for z in range(lo[k, 0], hi[k, 0] + 1):
            for y in range(lo[k, 1], hi[k, 1] + 1):
                for x in range(lo[k, 2], hi[k, 2] + 1):
                    if np.int64(labels[z, y, x]) == k + 1:
                        crop[z - lo[k, 0], y - lo[k, 1], x - lo[k, 2]] = levels[z, y, x]
        out[:, :, j] = haralick_object(crop, offsets)
        j += 1
    return out
