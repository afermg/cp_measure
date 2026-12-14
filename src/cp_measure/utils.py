""" "
Utilities reused in multiple measurements.
"""

import numpy
from numpy.typing import NDArray

from cp_measure import _hull


def _ensure_np_array(value):
    """Convert a result from scipy.ndimage to a numpy array

    scipy.ndimage has the annoying habit of returning a single, bare
    value instead of an array if the indexes passed in are of length 1.
    For instance:
    scind.maximum(image, labels, [1]) returns a float
    but
    scind.maximum(image, labels, [1,2]) returns a list
    """
    return numpy.array([value]) if numpy.isscalar(value) else numpy.array(value)


def _ensure_np_scalar(value):
    return value if numpy.isscalar(value) else numpy.array(value).squeeze()


def get_test_pixels_mask():
    pixels = numpy.random.randint(100, size=64**2).reshape((64, 64))
    mask = numpy.zeros_like(pixels, dtype=bool)
    mask[2:-3, 2:-3] = True
    return pixels, mask


def masks_to_ijv(masks: numpy.ndarray) -> numpy.ndarray:
    """
    input: 2d integer label array
    output: (n, 3) integer array of rows (i, j, label) sorted by label
    """
    i, j = numpy.nonzero(masks)
    v = masks[i, j]
    order = numpy.argsort(v, kind="stable")
    return numpy.column_stack((i[order], j[order], v[order])).astype(int, copy=False)


def labels_to_binmasks(masks: numpy.ndarray) -> numpy.ndarray:
    """
    Convert a label matrix to a boolean masks.

    Returns a list of binary masks.
    """
    labels = numpy.arange(
        1, int(masks.max()) + 1
    )  # contiguous 1..N (see cp_measure._sanitize)
    return masks == labels.reshape((-1,) + (1,) * masks.ndim)


def get_zernike_indexes(limit: int = 10) -> NDArray[numpy.intc]:
    """All Zernike indexes ``(n, m)`` with ``n < limit`` and ``0 <= m <= n``,
    ``n - m`` even, as CellProfiler's ``centrosome.zernike.get_zernike_indexes``."""
    return numpy.array(
        [(n, m) for n in range(limit) for m in range(n % 2, n + 1, 2)], numpy.intc
    ).reshape(-1, 2)


def construct_zernike_lookuptable(
    zernike_indexes: NDArray[numpy.integer],
) -> NDArray[numpy.floating]:
    """Coefficients of the Zernike radial polynomials, one row per ``(n, m)``.

    Row ``(n, m)`` holds ``(-1)**k (n - k)! / (k! ((n + m)/2 - k)! ((n - m)/2 - k)!)``
    for ``k = 0 .. (n - m)/2``, the coefficient of ``r**(n - 2k)``. Same values as
    ``centrosome.zernike.construct_zernike_lookuptable``.
    """
    n_max = int(numpy.max(zernike_indexes[:, 0]))
    factorial = numpy.ones(n_max + 1)
    factorial[1:] = numpy.cumprod(numpy.arange(1, n_max + 1, dtype=float))
    lut = numpy.zeros((len(zernike_indexes), n_max // 2 + 1))
    for row, (n, m) in enumerate(zernike_indexes):
        for k in range((n - m) // 2 + 1):
            lut[row, k] = (
                (-1) ** k
                * factorial[n - k]
                / (
                    factorial[k]
                    * factorial[(n + m) // 2 - k]
                    * factorial[(n - m) // 2 - k]
                )
            )
    return lut


# Unit-disk cutoff for the Zernike basis. Every object pixel lies inside or on its
# minimum enclosing circle, and the circle passes exactly through 2-3 boundary pixels
# (r^2 == 1). A strict ``r^2 > 1`` let float rounding, which changes with the object's
# absolute coordinates, drop those pixels, so values depended on where the object sat in
# the image. The tolerance keeps on-circle pixels, as centrosome's cutoff intends.
_UNIT_DISK_EDGE = 1.0 + 1e-9


def _zernike_coords(
    masks: NDArray[numpy.integer],
    enclosing_circle=_hull.minimum_enclosing_circle,
) -> tuple[
    NDArray[numpy.integer],
    NDArray[numpy.bool_],
    NDArray[numpy.floating],
    NDArray[numpy.floating],
    NDArray[numpy.floating],
]:
    """Foreground pixels in each object's unit disk, for the Zernike moment sums.

    Returns ``(seg, keep, ym, xm, radii)``: the 0-based object index of each foreground
    pixel, the foreground mask, the pixels' row/column offsets from their object's
    enclosing-circle centre divided by its radius, and the ``(n,)`` radii. No full
    ``(H, W)`` coordinate grid is materialised. Shared by the numpy and numba backends;
    ``enclosing_circle(masks, labels) -> (centers, radii)`` defaults to
    CellProfiler's (:func:`cp_measure._hull.minimum_enclosing_circle`); the numba
    backend passes its own.
    """
    # Contiguous 1..N contract: segment index is label - 1, so the label->index lookup is a
    # plain arange. masks.max() raises on a size-0 array, so guard it.
    n = 0 if masks.size == 0 else int(masks.max())
    lut = numpy.arange(-1, n)  # lut[0] = -1 (background); lut[label] = label - 1
    centers, radii = enclosing_circle(masks, numpy.arange(1, n + 1))
    radii = numpy.asarray(radii, dtype=float)
    if n == 0:  # before the lut gather, which needs integer labels
        empty = numpy.zeros(0)
        return (
            numpy.zeros(0, int),
            numpy.zeros(numpy.shape(masks), bool),
            empty,
            empty,
            radii,
        )
    seg_full = lut[masks]
    keep = seg_full >= 0
    rows, cols = numpy.nonzero(keep)
    seg = seg_full[keep]
    # Single-pixel objects have an enclosing-circle radius of 0; the resulting 0/0 yields NaN
    # coordinates and so NaN features, matching centrosome — suppress the warning since it is
    # expected, not a fault.
    with numpy.errstate(invalid="ignore", divide="ignore"):
        ym = (rows - centers[seg, 0]) / radii[seg]
        xm = (cols - centers[seg, 1]) / radii[seg]
    return seg, keep, ym, xm, radii


def _zernike_scores(
    masks: NDArray[numpy.integer],
    zernike_indexes: NDArray[numpy.integer],
    weight: NDArray[numpy.floating] | None = None,
    *,
    legacy_boundary: bool = False,
) -> tuple[
    NDArray[numpy.floating],
    NDArray[numpy.floating],
    NDArray[numpy.floating],
    NDArray[numpy.floating],
]:
    """Per-object real/imaginary Zernike moment sums, vectorised on foreground pixels.

    Mirrors ``centrosome.zernike.zernike`` without its two area-scaling costs: the basis is never
    scattered into a full ``(H, W, K)`` complex array, and each moment is segment-summed by
    label with one ``numpy.bincount`` instead of a whole-image ``scipy.ndimage.sum``. The Horner
    basis evaluation is copied from ``centrosome.construct_zernike_polynomials`` (same lookup
    table and ``z = y + i*x`` convention). By default the cutoff includes boundary
    pixels within a rounding tolerance. ``legacy_boundary=True`` restores the strict
    ``r**2 > 1`` cutoff and the previous position-dependent boundary membership.

    Labels must be the contiguous ``1..N`` cp_measure guarantees (see
    :mod:`cp_measure._sanitize`); the segment index is ``label - 1``.

    ``weight`` (co-shaped with ``masks``, e.g. an intensity image) scales each pixel's
    contribution; ``None`` gives the unweighted shape moments. Returns
    ``(real_sums, imag_sums, radii, counts)`` of shapes ``(n, K)``, ``(n, K)``, ``(n,)`` and
    ``(n,)``, ordered by ascending label, where ``radii`` is the enclosing-circle radius and
    ``counts`` the object pixel count. ``get_zernike`` normalises by ``pi * radii**2``; the
    intensity-weighted radial Zernikes normalise by ``counts``.
    """
    seg, keep, ym, xm, radii = _zernike_coords(masks)
    n, k = len(radii), len(zernike_indexes)
    real_sums = numpy.zeros((n, k))
    imag_sums = numpy.zeros((n, k))
    if n == 0:
        return real_sums, imag_sums, radii, numpy.zeros(0)
    counts = numpy.bincount(seg, minlength=n).astype(float)

    coeffs = construct_zernike_lookuptable(zernike_indexes)
    unit_disk_edge = 1.0 if legacy_boundary else _UNIT_DISK_EDGE
    r_square = xm * xm + ym * ym
    z = ym + 1j * xm
    w = None if weight is None else weight[keep].astype(float)
    # z**m via `**` is ~20x slower than repeated multiply; build the powers iteratively.
    z_pows = {}
    zp = z
    for m in range(1, int(zernike_indexes[:, 1].max()) + 1):
        z_pows[m] = zp
        zp = zp * z
    for idx, (zn, zm) in enumerate(zernike_indexes):
        s = numpy.zeros_like(xm)
        for c in coeffs[idx, : (zn - zm) // 2 + 1]:  # Horner scheme on r**2
            s *= r_square
            s += c
        s[r_square > unit_disk_edge] = 0
        if w is not None:
            s *= w
        if zm == 0:  # purely real moment; the imaginary segment-sum is identically zero
            real_sums[:, idx] = numpy.bincount(seg, weights=s, minlength=n)
        else:
            zf = s * z_pows[zm]
            real_sums[:, idx] = numpy.bincount(seg, weights=zf.real, minlength=n)
            imag_sums[:, idx] = numpy.bincount(seg, weights=zf.imag, minlength=n)

    return real_sums, imag_sums, radii, counts
