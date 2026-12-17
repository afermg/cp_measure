import numpy
import scipy.ndimage
import skimage.segmentation
from numpy.typing import NDArray
from cp_measure.primitives.shapes import batch_dispatch

__doc__ = """
MeasureObjectIntensity
======================

**MeasureObjectIntensity** measures several intensity features for
identified objects.

Given an image with objects identified (e.g., nuclei or cells), this
module extracts intensity features for each object based on one or more
corresponding grayscale images. Measurements are recorded for each
object.

Intensity measurements are made for all combinations of the images and
objects entered. If you want only specific image/object measurements,
you can use multiple MeasureObjectIntensity modules for each group of
measurements desired.

============ ============ ===============
Supports 2D? Supports 3D? Respects masks?
============ ============ ===============
YES          YES          YES
============ ============ ===============

See also
^^^^^^^^

See also **NamesAndTypes**, **MeasureImageIntensity**.

Measurements made by this module
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

-  *IntegratedIntensity:* The sum of the pixel intensities within an
   object.
-  *MeanIntensity:* The average pixel intensity within an object.
-  *StdIntensity:* The standard deviation of the pixel intensities
   within an object.
-  *MaxIntensity:* The maximal pixel intensity within an object.
-  *MinIntensity:* The minimal pixel intensity within an object.
-  *IntegratedIntensityEdge:* The sum of the edge pixel intensities of
   an object.
-  *MeanIntensityEdge:* The average edge pixel intensity of an object.
-  *StdIntensityEdge:* The standard deviation of the edge pixel
   intensities of an object.
-  *MaxIntensityEdge:* The maximal edge pixel intensity of an object.
-  *MinIntensityEdge:* The minimal edge pixel intensity of an object.
-  *MassDisplacement:* The distance between the centers of gravity in
   the gray-level representation of the object and the binary
   representation of the object.
-  *LowerQuartileIntensity:* The intensity value of the pixel for which
   25% of the pixels in the object have lower values.
-  *MedianIntensity:* The median intensity value within the object.
-  *MADIntensity:* The median absolute deviation (MAD) value of the
   intensities within the object. The MAD is defined as the
   median(\|x\ :sub:`i` - median(x)\|).
-  *UpperQuartileIntensity:* The intensity value of the pixel for which
   75% of the pixels in the object have lower values.
-  *Location\_CenterMassIntensity\_X, Location\_CenterMassIntensity\_Y:*
   The (X,Y) coordinates of the intensity weighted centroid (=
   center of mass = first moment) of all pixels within the object.
-  *Location\_MaxIntensity\_X, Location\_MaxIntensity\_Y:* The
   (X,Y) coordinates of the pixel with the maximum intensity within the
   object.
"""

INTENSITY = "Intensity"
INTEGRATED_INTENSITY = "IntegratedIntensity"
MEAN_INTENSITY = "MeanIntensity"
STD_INTENSITY = "StdIntensity"
MIN_INTENSITY = "MinIntensity"
MAX_INTENSITY = "MaxIntensity"
INTEGRATED_INTENSITY_EDGE = "IntegratedIntensityEdge"
MEAN_INTENSITY_EDGE = "MeanIntensityEdge"
STD_INTENSITY_EDGE = "StdIntensityEdge"
MIN_INTENSITY_EDGE = "MinIntensityEdge"
MAX_INTENSITY_EDGE = "MaxIntensityEdge"
MASS_DISPLACEMENT = "MassDisplacement"
LOWER_QUARTILE_INTENSITY = "LowerQuartileIntensity"
MEDIAN_INTENSITY = "MedianIntensity"
MAD_INTENSITY = "MADIntensity"
UPPER_QUARTILE_INTENSITY = "UpperQuartileIntensity"
C_LOCATION = "Location"
LOC_CMI_X = "CenterMassIntensity_X"
LOC_CMI_Y = "CenterMassIntensity_Y"
LOC_CMI_Z = "CenterMassIntensity_Z"
LOC_MAX_X = "MaxIntensity_X"
LOC_MAX_Y = "MaxIntensity_Y"
LOC_MAX_Z = "MaxIntensity_Z"

ALL_MEASUREMENTS = [
    INTEGRATED_INTENSITY,
    MEAN_INTENSITY,
    STD_INTENSITY,
    MIN_INTENSITY,
    MAX_INTENSITY,
    INTEGRATED_INTENSITY_EDGE,
    MEAN_INTENSITY_EDGE,
    STD_INTENSITY_EDGE,
    MIN_INTENSITY_EDGE,
    MAX_INTENSITY_EDGE,
    MASS_DISPLACEMENT,
    LOWER_QUARTILE_INTENSITY,
    MEDIAN_INTENSITY,
    MAD_INTENSITY,
    UPPER_QUARTILE_INTENSITY,
]
ALL_LOCATION_MEASUREMENTS = [
    LOC_CMI_X,
    LOC_CMI_Y,
    LOC_CMI_Z,
    LOC_MAX_X,
    LOC_MAX_Y,
    LOC_MAX_Z,
]


def _interp(sorted_arr: numpy.ndarray, n: int, frac: float, legacy: bool) -> float:
    """Linear interpolation within a sorted segment at the chosen convention.

    ``legacy=True`` uses ``pos = n * frac`` (CellProfiler / cumsum-offset);
    ``legacy=False`` uses ``pos = (n - 1) * frac`` (``numpy.percentile`` 'linear').
    The upper neighbour is clamped at the last element either way.
    """
    pos = n * frac if legacy else (n - 1) * frac
    lo = int(pos)
    if lo > n - 1:
        lo = n - 1
    hi = lo + 1
    if hi > n - 1:
        hi = n - 1
    f = pos - lo
    return float(sorted_arr[lo] * (1.0 - f) + sorted_arr[hi] * f)


def _indexed_maximum(masks, pixels, object_ids, axes):
    """Write XYZ locations from a single indexed reduction on finite foreground."""
    finite = (masks > 0) & numpy.isfinite(pixels)
    labels = masks[finite]
    if not labels.size:
        return
    ids = numpy.unique(labels)
    positions = scipy.ndimage.maximum_position(pixels[finite], labels, ids)
    flat = numpy.flatnonzero(finite)[numpy.asarray(positions).ravel()]
    rows = numpy.searchsorted(object_ids, ids)
    for axis, coords in zip(axes, reversed(numpy.unravel_index(flat, masks.shape))):
        axis[rows] = coords


@batch_dispatch
def get_intensity(
    masks: NDArray[numpy.integer],
    pixels: NDArray[numpy.floating],
    edge_measurements: bool = True,
    legacy: bool = False,
    *,
    ieee_zero_mass: bool = False,
    ordinary_mad: bool = False,
    indexed_maximum: bool = False,
) -> dict[str, NDArray[numpy.floating]] | list[dict[str, NDArray[numpy.floating]]]:
    """Per-object intensity features.

    Labels must be contiguous ``1..N`` (see :func:`cp_measure._sanitize.sanitize`).

    Walks each object on its ``scipy.ndimage.find_objects`` bounding box rather
    than the full image; for each label the per-pixel reductions, quantiles, MAD,
    max position, and centroid run on the bbox crop only. 2D inputs are promoted
    to ``(1, Y, X)`` so the same code path handles 2D and 3D. ``find_boundaries``
    is called once on the whole label image for edge features.

    Parameters
    ----------
    legacy
        Selects the percentile convention for the four quantile features (Q1,
        median, Q3, MAD). When False (default) quartiles use ``numpy.percentile``
        'linear' ``(n-1)*q`` and MAD is the textbook ``median(|x - median(x)|)``.
        When True, reproduce the original cp_measure / CellProfiler behavior:
        quartiles at ``n*q`` and MAD as the ``(1/ndim)``-quantile of
        ``|x - median(x)|``. All other features are unaffected.
    ieee_zero_mass : bool, default False
        At zero total intensity, divide each weighted coordinate sum by zero
        as CellProfiler does (signed infinity or NaN). By default all three
        centroid coordinates and the displacement are NaN in this case.
    ordinary_mad : bool, default False
        Use the ordinary median of deviations from the selected median, even
        with legacy quartiles. Does not change the median itself.
    indexed_maximum : bool, default False
        Select maximum coordinates with SciPy's indexed maximum_position on
        the full finite foreground in pixel dtype, rather than last raster tie.
    """
    # Labels and pixels must match in shape and rank; no implicit mask
    # broadcasting over a 3D stack (mirrors the numba backend and the to_bzyx
    # contract, which also refuses to broadcast a lower-rank mask).
    if numpy.shape(masks) != numpy.shape(pixels):
        raise ValueError("labels and pixels must have matching shapes and rank")

    # Captured before the (1, Y, X) reshape so the MAD quantile fraction matches
    # the original implementation (1/2 for 2D, 1/3 for 3D).
    source_ndim = pixels.ndim

    # Normalize to (Z, Y, X).
    if pixels.ndim == 2:
        pixels = pixels[numpy.newaxis, ...]
    if masks.ndim == 2:
        masks = masks[numpy.newaxis, ...]

    if not numpy.issubdtype(masks.dtype, numpy.integer):
        masks = masks.astype(numpy.intp, copy=False)

    # find_objects returns one slice per label in 1..max(masks), with None
    # for missing labels. We use it both for bbox crops below and to derive
    # the present-label list — np.unique on a multi-MB mask is much slower
    # (e.g. ~200 ms on a 32x240x240 volume).
    bboxes = scipy.ndimage.find_objects(masks)
    present = [(i + 1, sl) for i, sl in enumerate(bboxes) if sl is not None]
    nobjects = len(present)

    integrated_intensity = numpy.zeros(nobjects)
    mean_intensity = numpy.zeros(nobjects)
    std_intensity = numpy.zeros(nobjects)
    min_intensity = numpy.zeros(nobjects)
    max_intensity = numpy.zeros(nobjects)
    lower_quartile_intensity = numpy.zeros(nobjects)
    median_intensity = numpy.zeros(nobjects)
    mad_intensity = numpy.zeros(nobjects)
    upper_quartile_intensity = numpy.zeros(nobjects)

    cmi_z = numpy.zeros(nobjects)
    cmi_y = numpy.zeros(nobjects)
    cmi_x = numpy.zeros(nobjects)
    max_z = numpy.zeros(nobjects)
    max_y = numpy.zeros(nobjects)
    max_x = numpy.zeros(nobjects)
    mass_displacement = numpy.zeros(nobjects)

    for out_i, (label_value, sl) in enumerate(present):
        mask_crop = masks[sl] == label_value
        pixels_crop = pixels[sl]
        finite = mask_crop & numpy.isfinite(pixels_crop)
        if not finite.any():
            continue
        # Sum in float64 whatever the pixel dtype, as CellProfiler's ndimage sums do.
        raw = pixels_crop[finite]
        vals = raw.astype(numpy.float64, copy=False)
        n = vals.size

        integrated = vals.sum()
        integrated_intensity[out_i] = integrated
        mean_intensity[out_i] = vals.mean()
        std_intensity[out_i] = vals.std()

        # Sort in the pixel dtype (faster); widening to float64 keeps the order.
        sorted_vals = numpy.sort(raw).astype(numpy.float64, copy=False)
        min_intensity[out_i] = sorted_vals[0]
        max_intensity[out_i] = sorted_vals[-1]
        median = _interp(sorted_vals, n, 0.5, legacy)
        lower_quartile_intensity[out_i] = _interp(sorted_vals, n, 0.25, legacy)
        median_intensity[out_i] = median
        upper_quartile_intensity[out_i] = _interp(sorted_vals, n, 0.75, legacy)
        sorted_dev = numpy.sort(numpy.abs(vals - median))
        # MAD: legacy uses (1/ndim)-quantile of |x - median|; otherwise the
        # textbook median.
        legacy_mad = legacy and not ordinary_mad
        mad_frac = (1.0 / source_ndim) if legacy_mad else 0.5
        mad_intensity[out_i] = _interp(sorted_dev, n, mad_frac, legacy_mad)

        # Positions / centroids on the bbox crop, then shift by the bbox offset.
        # On a tie, keep the LAST max pixel in C (raster) order, matching
        # the numba backend, not necessarily CellProfiler's indexed SciPy call
        # (segment_moments uses >=). numpy.argmax returns the FIRST, so index the
        # reversed array; on real continuous data (no ties) the two coincide.
        coords = numpy.argwhere(finite)
        offset = numpy.array([s.start for s in sl], dtype=coords.dtype)
        coords = coords + offset

        if not indexed_maximum:
            argmax = len(raw) - 1 - int(numpy.argmax(raw[::-1]))
            max_z[out_i], max_y[out_i], max_x[out_i] = coords[argmax]

        cm = coords.mean(axis=0)
        if integrated != 0:
            cmi = (coords * vals[:, numpy.newaxis]).sum(axis=0) / integrated
        elif ieee_zero_mass:
            with numpy.errstate(invalid="ignore", divide="ignore"):
                cmi = (coords * vals[:, numpy.newaxis]).sum(axis=0) / integrated
        else:
            cmi = numpy.full(coords.shape[1], numpy.nan)
        cmi_z[out_i] = cmi[0]
        cmi_y[out_i] = cmi[1]
        cmi_x[out_i] = cmi[2]

        diff = cmi - cm
        mass_displacement[out_i] = numpy.sqrt((diff * diff).sum())

    if indexed_maximum:
        _indexed_maximum(
            masks, pixels, [label for label, _ in present], (max_x, max_y, max_z)
        )

    result: dict[str, NDArray[numpy.floating]] = {
        f"{INTENSITY}_{INTEGRATED_INTENSITY}": integrated_intensity,
        f"{INTENSITY}_{MEAN_INTENSITY}": mean_intensity,
        f"{INTENSITY}_{STD_INTENSITY}": std_intensity,
        f"{INTENSITY}_{MIN_INTENSITY}": min_intensity,
        f"{INTENSITY}_{MAX_INTENSITY}": max_intensity,
        f"{INTENSITY}_{MASS_DISPLACEMENT}": mass_displacement,
        f"{INTENSITY}_{LOWER_QUARTILE_INTENSITY}": lower_quartile_intensity,
        f"{INTENSITY}_{MEDIAN_INTENSITY}": median_intensity,
        f"{INTENSITY}_{MAD_INTENSITY}": mad_intensity,
        f"{INTENSITY}_{UPPER_QUARTILE_INTENSITY}": upper_quartile_intensity,
        f"{C_LOCATION}_{LOC_CMI_X}": cmi_x,
        f"{C_LOCATION}_{LOC_CMI_Y}": cmi_y,
        f"{C_LOCATION}_{LOC_CMI_Z}": cmi_z,
        f"{C_LOCATION}_{LOC_MAX_X}": max_x,
        f"{C_LOCATION}_{LOC_MAX_Y}": max_y,
        f"{C_LOCATION}_{LOC_MAX_Z}": max_z,
    }

    if edge_measurements:
        integrated_intensity_edge = numpy.zeros(nobjects)
        mean_intensity_edge = numpy.zeros(nobjects)
        std_intensity_edge = numpy.zeros(nobjects)
        min_intensity_edge = numpy.zeros(nobjects)
        max_intensity_edge = numpy.zeros(nobjects)

        # One pass to compute the inner boundary of every object, then
        # index into the bbox crop per label.
        boundaries = skimage.segmentation.find_boundaries(masks, mode="inner")

        for out_i, (label_value, sl) in enumerate(present):
            mask_crop = masks[sl] == label_value
            pixels_crop = pixels[sl]
            edge = mask_crop & boundaries[sl] & numpy.isfinite(pixels_crop)
            if not edge.any():
                continue
            evals = pixels_crop[edge].astype(numpy.float64, copy=False)
            integrated_intensity_edge[out_i] = evals.sum()
            mean_intensity_edge[out_i] = evals.mean()
            std_intensity_edge[out_i] = evals.std()
            min_intensity_edge[out_i] = evals.min()
            max_intensity_edge[out_i] = evals.max()

        result[f"{INTENSITY}_{INTEGRATED_INTENSITY_EDGE}"] = integrated_intensity_edge
        result[f"{INTENSITY}_{MEAN_INTENSITY_EDGE}"] = mean_intensity_edge
        result[f"{INTENSITY}_{STD_INTENSITY_EDGE}"] = std_intensity_edge
        result[f"{INTENSITY}_{MIN_INTENSITY_EDGE}"] = min_intensity_edge
        result[f"{INTENSITY}_{MAX_INTENSITY_EDGE}"] = max_intensity_edge

    return result
