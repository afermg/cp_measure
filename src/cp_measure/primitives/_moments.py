"""Per-object spatial-moment matrices via batched separable matrix products.

``skimage.measure.regionprops_table`` computes ``moments`` / ``moments_central`` /
``moments_normalized`` / ``moments_hu`` per region with an ``einsum``-based routine whose
contraction path is re-derived for every object. Spatial moments are separable — for one object
``M = R.T @ image @ C`` where ``R`` / ``C`` hold the row / column coordinate powers — so the whole
set over all objects is two batched ``numpy.matmul`` calls over the stacked per-object bounding
boxes: no per-object Python loop, no ``einsum`` path re-derivation, and no full-image scatter. The
matmuls are tall-and-thin (inner size 4), so BLAS runs them single-threaded — parallelism stays
the batch layer's job, not this kernel's.

Raw moments are bit-exact to ``regionprops``; the centroid-dependent matrices
(``central`` / ``normalized`` / ``hu``) match to floating-point round-off. Objects are ordered by
ascending label, exactly as ``regionprops_table``. The per-object boxes are padded to the largest
box of their stack; a mask mixing one very large object with many tiny ones is measured in several
stacks of at most ``_STACK_ELEMENTS`` (see :func:`_stack_chunks`).
"""

import numpy
import scipy.ndimage
from numpy.typing import NDArray

# Moments up to order 3 (indices 0..3), matching skimage's order-3 regionprops matrices.
_ORDER = 4
# Elements of one padded float64 mask stack (256 MiB).
_STACK_ELEMENTS = 2**25


def _powers(x: NDArray[numpy.floating]) -> NDArray[numpy.floating]:
    """Coordinate powers ``0..3`` stacked on a trailing axis (via multiply; ``x**k`` is ~20x slower)."""
    x2 = x * x
    return numpy.stack([numpy.ones_like(x), x, x2, x2 * x], axis=-1)


def _hu_from_normalized(nu: NDArray[numpy.floating]) -> NDArray[numpy.floating]:
    """The 7 Hu invariants from normalized central moments (skimage convention)."""
    n20, n02, n11 = nu[:, 2, 0], nu[:, 0, 2], nu[:, 1, 1]
    n30, n03, n21, n12 = nu[:, 3, 0], nu[:, 0, 3], nu[:, 2, 1], nu[:, 1, 2]
    a, b = n30 + n12, n21 + n03  # recurring (rotation-coupled) pairs
    hu = numpy.zeros((nu.shape[0], 7))
    hu[:, 0] = n20 + n02
    hu[:, 1] = (n20 - n02) ** 2 + 4 * n11**2
    hu[:, 2] = (n30 - 3 * n12) ** 2 + (3 * n21 - n03) ** 2
    hu[:, 3] = a**2 + b**2
    hu[:, 4] = (n30 - 3 * n12) * a * (a**2 - 3 * b**2) + (3 * n21 - n03) * b * (
        3 * a**2 - b**2
    )
    hu[:, 5] = (n20 - n02) * (a**2 - b**2) + 4 * n11 * a * b
    hu[:, 6] = (3 * n21 - n03) * a * (a**2 - 3 * b**2) - (n30 - 3 * n12) * b * (
        3 * a**2 - b**2
    )
    return hu


def spatial_moments_2d(
    labels: NDArray[numpy.integer],
) -> tuple[
    NDArray[numpy.floating],
    NDArray[numpy.floating],
    NDArray[numpy.floating],
    NDArray[numpy.floating],
]:
    """Per-object ``(raw, central, normalized, hu)`` spatial moments for a 2D label image.

    ``raw`` / ``central`` / ``normalized`` are ``(n, 4, 4)`` and ``hu`` is ``(n, 7)``, ordered by
    ascending label. Drop-in for the matching ``regionprops_table`` columns
    (``moments-p-q`` etc.); ``normalized`` is NaN where ``p + q < 2`` (skimage convention).
    """
    # Contiguous 1..N (see cp_measure._sanitize): find_objects index i is label i + 1.
    boxes = list(enumerate(scipy.ndimage.find_objects(labels), 1))
    if not boxes:
        empty = numpy.zeros((0, _ORDER, _ORDER))
        return empty, empty, empty, numpy.zeros((0, 7))
    heights = numpy.array([box[0].stop - box[0].start for _, box in boxes])
    widths = numpy.array([box[1].stop - box[1].start for _, box in boxes])
    raw = numpy.empty((len(boxes), _ORDER, _ORDER))
    central = numpy.empty_like(raw)
    for chunk in _stack_chunks(heights, widths):
        raw[chunk], central[chunk] = _stacked_moments(
            labels,
            [boxes[i] for i in chunk],
            heights[chunk].max(),
            widths[chunk].max(),
        )
    return raw, central, *normalized_and_hu(central)


def _stack_chunks(
    heights: NDArray[numpy.integer], widths: NDArray[numpy.integer]
) -> list[NDArray[numpy.intp]]:
    """Object indices in groups, each measured as one padded mask stack: one group
    for an image whose stack holds at most ``_STACK_ELEMENTS``. Otherwise largest
    boxes first, closing a group before it passes that size or is more than half
    padding, so one large object does not pad every small one to its size. A box
    above the budget is measured alone."""
    count = len(heights)
    if count * heights.max() * widths.max() <= _STACK_ELEMENTS:
        return [numpy.arange(count)]
    areas = heights * widths
    order = numpy.argsort(-areas, kind="stable")
    chunks, start = [], 0
    while start < count:
        height = width = filled = 0
        stop = start
        while stop < count:
            h = max(height, heights[order[stop]])
            w = max(width, widths[order[stop]])
            stack = (stop - start + 1) * h * w
            used = filled + areas[order[stop]]
            if stop > start and (stack > _STACK_ELEMENTS or stack > 2 * used):
                break
            height, width, filled, stop = h, w, used, stop + 1
        chunks.append(order[start:stop])
        start = stop
    return chunks


def _stacked_moments(labels, boxes, height, width):
    """``(raw, central)`` moments of the objects in ``boxes``, as ``(label, slices)``."""
    # Stack each object's bounding-box mask into (n, H, W), padded to the largest box;
    # moments are taken in each object's local (bounding-box) frame, exactly as regionprops.
    masks = numpy.zeros((len(boxes), height, width))
    for i, (label, sl) in enumerate(boxes):
        box = labels[sl] == label
        masks[i, : box.shape[0], : box.shape[1]] = box

    rows = numpy.arange(height, dtype=float)
    cols = numpy.arange(width, dtype=float)
    # Separable raw moments R.T @ (mask @ C), batched over objects as one BLAS matmul each.
    raw = _powers(rows).T @ (masks @ _powers(cols))
    centre_r = raw[:, 1, 0] / raw[:, 0, 0]
    centre_c = raw[:, 0, 1] / raw[:, 0, 0]
    # Central moments by direct centred summation with per-object shifted grids (binomial-from-raw
    # loses ~1e-4 to cancellation).
    col_moments = masks @ _powers(cols[None, :] - centre_c[:, None])
    central = (
        _powers(rows[None, :] - centre_r[:, None]).transpose(0, 2, 1) @ col_moments
    )
    return raw, central


def normalized_and_hu(
    central: NDArray[numpy.floating],
) -> tuple[NDArray[numpy.floating], NDArray[numpy.floating]]:
    """Normalized moments ``(n, 4, 4)`` (NaN where ``p + q < 2``) and the 7 Hu invariants
    ``(n, 7)`` from per-object central moments ``(n, 4, 4)``."""
    normalized = numpy.full(central.shape, numpy.nan)
    mu00 = central[:, 0, 0]
    for p in range(_ORDER):
        for q in range(_ORDER):
            if p + q >= 2:
                normalized[:, p, q] = central[:, p, q] / mu00 ** ((p + q) / 2 + 1)
    return normalized, _hu_from_normalized(normalized)


def inertia_2d(
    central: NDArray[numpy.floating],
) -> tuple[
    NDArray[numpy.floating],
    NDArray[numpy.floating],
    NDArray[numpy.floating],
    NDArray[numpy.floating],
    NDArray[numpy.floating],
]:
    """2D inertia tensor and its eigenvalues from per-object central moments.

    Matches ``skimage.measure.regionprops`` ``inertia_tensor`` / ``inertia_tensor_eigvals`` to
    floating-point round-off. The tensor is ``[[c, -b], [-b, a]]`` with ``a = mu20/mu00``,
    ``b = mu11/mu00``, ``c = mu02/mu00`` (skimage's row/col convention); eigenvalues are returned
    in descending order. Reuses the central moments from :func:`spatial_moments_2d`, so the
    inertia features need no separate regionprops einsum.

    Returns ``(t00, t_offdiag, t11, eig_major, eig_minor)`` — ``t_offdiag`` is both
    off-diagonal entries (the tensor is symmetric).
    """
    mu00 = central[:, 0, 0]
    a = central[:, 2, 0] / mu00
    b = central[:, 1, 1] / mu00
    c = central[:, 0, 2] / mu00
    half_trace = (a + c) / 2
    disc = numpy.sqrt(((c - a) / 2) ** 2 + b**2)
    # Clip eigenvalues to >= 0 (skimage does the same): tiny-negative float error on degenerate /
    # thin objects would otherwise give NaN axis lengths and eccentricity > 1.
    eig_major = numpy.clip(half_trace + disc, 0.0, None)
    eig_minor = numpy.clip(half_trace - disc, 0.0, None)
    return c, -b, a, eig_major, eig_minor


def axes_eccentricity_orientation(
    inertia: tuple[
        NDArray[numpy.floating],
        NDArray[numpy.floating],
        NDArray[numpy.floating],
        NDArray[numpy.floating],
        NDArray[numpy.floating],
    ],
) -> tuple[
    NDArray[numpy.floating],
    NDArray[numpy.floating],
    NDArray[numpy.floating],
    NDArray[numpy.floating],
]:
    """``(axis_major, axis_minor, eccentricity, orientation)`` from the per-object inertia tuple.

    Takes the output of :func:`inertia_2d` (so the eigendecomposition is computed once and shared
    with the inertia features) and matches ``skimage.measure.regionprops`` to floating-point
    round-off, including the symmetric fallback (``it00 == it11`` -> ±pi/4). CellProfiler reports
    orientation in degrees; callers apply the ``180/pi`` conversion.
    """
    it00, it_off, it11, eig_major, eig_minor = inertia
    axis_major = 4 * numpy.sqrt(eig_major)
    axis_minor = 4 * numpy.sqrt(eig_minor)
    with numpy.errstate(invalid="ignore", divide="ignore"):
        eccentricity = numpy.where(
            eig_major == 0, 0.0, numpy.sqrt(1 - eig_minor / eig_major)
        )
    orientation = numpy.where(
        it00 - it11 == 0,
        numpy.where(it_off < 0, numpy.pi / 4, -numpy.pi / 4),
        0.5 * numpy.arctan2(-2 * it_off, it11 - it00),
    )
    return axis_major, axis_minor, eccentricity, orientation


def moment_feature_dict(
    raw: NDArray[numpy.floating],
    central: NDArray[numpy.floating],
    normalized: NDArray[numpy.floating],
    hu: NDArray[numpy.floating],
    inertia: tuple[
        NDArray[numpy.floating],
        NDArray[numpy.floating],
        NDArray[numpy.floating],
        NDArray[numpy.floating],
        NDArray[numpy.floating],
    ],
) -> dict[str, NDArray[numpy.floating]]:
    """Assemble the ``calculate_advanced`` moment + inertia features of 2D ``get_sizeshape``.

    Single source of truth for these 53 feature names and the ``(p, q)`` orders. Keys are emitted
    in the *grouped* order of the CellProfiler / PyPI release (all Spatial, then Central, then
    Normalized, then Hu, then the inertia tensor) so the output column order is unchanged. ``raw``
    and ``central`` are ``(n, 4, 4)`` with only ``p in {0, 1, 2}`` exposed; ``normalized`` is the
    full ``(n, 4, 4)``; ``hu`` is ``(n, 7)``. ``inertia`` is :func:`inertia_2d`'s
    ``(it_0_0, it_off_diag, it_1_1, eig_0, eig_1)`` — the off-diagonal fills both
    ``InertiaTensor_0_1`` and ``_1_0`` (symmetric tensor).
    """
    it_00, it_off, it_11, eig_0, eig_1 = inertia
    features: dict[str, NDArray[numpy.floating]] = {}
    for p in range(3):  # spatial / central expose p in {0,1,2}, q in {0,1,2,3}
        for q in range(_ORDER):
            features[f"SpatialMoment_{p}_{q}"] = raw[:, p, q]
    for p in range(3):
        for q in range(_ORDER):
            features[f"CentralMoment_{p}_{q}"] = central[:, p, q]
    for p in range(_ORDER):  # normalized full 4x4
        for q in range(_ORDER):
            features[f"NormalizedMoment_{p}_{q}"] = normalized[:, p, q]
    for k in range(7):
        features[f"HuMoment_{k}"] = hu[:, k]
    features["InertiaTensor_0_0"] = it_00
    features["InertiaTensor_0_1"] = it_off
    features["InertiaTensor_1_0"] = it_off
    features["InertiaTensor_1_1"] = it_11
    features["InertiaTensorEigenvalues_0"] = eig_0
    features["InertiaTensorEigenvalues_1"] = eig_1
    return features
