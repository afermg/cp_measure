import functools

import numpy
import numpy.ma
import scipy.ndimage
import scipy.sparse
from skimage.graph import MCP_Geometric

from cp_measure._hull import _color_labels
from cp_measure.primitives.shapes import as_2d_pair, batch_dispatch, feature_dict
from cp_measure.utils import _zernike_scores, get_zernike_indexes
from numpy.typing import NDArray

""""
============ ============ ===============
Supports 2D? Supports 3D? Respects masks?
============ ============ ===============
YES          NO           YES
============ ============ ===============

See also
^^^^^^^^

See also **MeasureObjectIntensity** and **/MeasureTexture**.

Measurements made by this module
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

-  *FracAtD:* Fraction of total stain in an object at a given radius.
-  *MeanFrac:* Mean fractional intensity at a given radius; calculated
   as fraction of total intensity normalized by fraction of pixels at a
   given radius.
-  *RadialCV:* Coefficient of variation of intensity within a ring,
   calculated across 8 slices.
-  *Zernike:* The Zernike features characterize the distribution of
   intensity across the object. For instance, Zernike 1,1 has a high
   value if the intensity is low on one side of the object and high on
   the other. The ZernikeMagnitude feature records the rotationally
   invariant degree magnitude of the moment and the ZernikePhase feature
   gives the moment’s orientation.

"""

Z_NONE = "None"
Z_MAGNITUDES = "Magnitudes only"
Z_MAGNITUDES_AND_PHASE = "Magnitudes and phase"
Z_ALL = [Z_NONE, Z_MAGNITUDES, Z_MAGNITUDES_AND_PHASE]

M_CATEGORY = "RadialDistribution"
F_FRAC_AT_D = "FracAtD"
F_MEAN_FRAC = "MeanFrac"
F_RADIAL_CV = "RadialCV"
F_BIN_NUMBER = "BinNumber"
F_ALL = [F_FRAC_AT_D, F_MEAN_FRAC, F_RADIAL_CV]

FF_SCALE = "%dof%d"
FF_OVERFLOW = "Overflow"
FF_GENERIC = FF_SCALE

MF_FRAC_AT_D = "_".join((M_CATEGORY, F_FRAC_AT_D, FF_GENERIC))
MF_MEAN_FRAC = "_".join((M_CATEGORY, F_MEAN_FRAC, FF_GENERIC))
MF_RADIAL_CV = "_".join((M_CATEGORY, F_RADIAL_CV, FF_GENERIC))
OF_FRAC_AT_D = "_".join((M_CATEGORY, F_FRAC_AT_D, FF_OVERFLOW))
OF_MEAN_FRAC = "_".join((M_CATEGORY, F_MEAN_FRAC, FF_OVERFLOW))
OF_RADIAL_CV = "_".join((M_CATEGORY, F_RADIAL_CV, FF_OVERFLOW))
MF_BIN_NUMBER = "_".join((M_CATEGORY, F_BIN_NUMBER, FF_GENERIC))
OF_BIN_NUMBER = "_".join((M_CATEGORY, F_BIN_NUMBER, FF_OVERFLOW))

"""# of settings aside from groups"""
SETTINGS_STATIC_COUNT = 3
"""# of settings in image group"""
SETTINGS_IMAGE_GROUP_COUNT = 1
"""# of settings in object group"""
SETTINGS_OBJECT_GROUP_COUNT = 3
"""# of settings in bin group, v1"""
SETTINGS_BIN_GROUP_COUNT_V1 = 1
"""# of settings in bin group, v2"""
SETTINGS_BIN_GROUP_COUNT_V2 = 3
SETTINGS_BIN_GROUP_COUNT = 3
"""# of settings in heatmap group, v4"""
SETTINGS_HEATMAP_GROUP_COUNT_V4 = 7
SETTINGS_HEATMAP_GROUP_COUNT = 7
"""Offset of center choice in object group"""
SETTINGS_CENTER_CHOICE_OFFSET = 1

A_FRAC_AT_D = "Fraction at Distance"
A_MEAN_FRAC = "Mean Fraction"
A_RADIAL_CV = "Radial CV"
MEASUREMENT_CHOICES = [A_FRAC_AT_D, A_MEAN_FRAC, A_RADIAL_CV]

MEASUREMENT_ALIASES = {
    A_FRAC_AT_D: MF_FRAC_AT_D,
    A_MEAN_FRAC: MF_MEAN_FRAC,
    A_RADIAL_CV: MF_RADIAL_CV,
}


# The 8 neighbors, in skimage's default order; passing them skips MCP's setup.
_NEIGHBORS = numpy.array(
    [[-1, -1], [-1, 0], [-1, 1], [0, -1], [0, 1], [1, -1], [1, 0], [1, 1]]
)


def _center_distances(labels, nobjects, center_tie_break="first"):
    """Each object's center and each pixel's distances, as CellProfiler computes them.

    Returns ``(d_to_edge, (i, j), d_from_center, cl)``:

    - ``d_to_edge``: Euclidean distance to the nearest pixel outside the object.
    - ``(i, j)``: each object's center, the point farthest from its edge. This does
      better than the centroid, because the center is within the object, and it
      tends to be an interesting point, like the center of the nucleus or of one
      of two touching cells. By default, tied maxima use the first position in
      C order. ``global_quicksort`` instead reproduces the legacy whole-image
      sort, including background and other objects.
    - ``d_from_center``: geodesic distance from the center within the object, with
      steps of 1, or sqrt(2) on the diagonal.
    - ``cl``: the object's label where the center reaches, else 0.

    Objects are measured a color at a time, where no two touching objects share a
    color, so each step covers many objects. Equal to centrosome's
    ``distance_to_edge`` and ``propagate``.
    """
    colors = _color_labels(labels) if nobjects else numpy.zeros(labels.shape, int)
    d_to_edge = numpy.zeros(labels.shape)
    for color in range(1, colors.max() + 1):
        mask = colors == color
        d_to_edge[mask] = scipy.ndimage.distance_transform_edt(mask)[mask]
    if center_tie_break == "global_quicksort":
        i, j = _legacy_radial_centers(d_to_edge, labels, nobjects)
    elif center_tie_break == "scipy" and nobjects:
        i, j = numpy.asarray(
            scipy.ndimage.maximum_position(
                d_to_edge, labels, numpy.arange(1, nobjects + 1)
            )
        ).T
    else:
        i, j = _first_maximum(d_to_edge, labels, nobjects)
    present = labels[i, j] == numpy.arange(1, nobjects + 1)
    d_from_center = numpy.zeros(labels.shape)
    cl = numpy.zeros(labels.shape, int)
    for color in range(1, colors.max() + 1):
        mask = colors == color
        starts = present & (colors[i, j] == color)
        costs, _ = MCP_Geometric(
            numpy.where(mask, 1.0, numpy.inf), offsets=_NEIGHBORS
        ).find_costs(numpy.column_stack((i[starts], j[starts])))
        reached = mask & numpy.isfinite(costs)
        d_from_center[reached] = costs[reached]
        cl[reached] = labels[reached]
    return d_to_edge, (i, j), d_from_center, cl


def _first_maximum(image, labels, nobjects):
    """Each label's first position in C order where ``image`` is largest."""
    index = numpy.arange(1, nobjects + 1)
    peak = numpy.zeros(nobjects + 1)
    peak[1:] = scipy.ndimage.maximum(image, labels, index)
    at_peak = numpy.flatnonzero((labels > 0) & (image == peak[labels]))
    found, first = numpy.unique(labels.ravel()[at_peak], return_index=True)
    position = numpy.zeros(nobjects, numpy.intp)
    position[found - 1] = at_peak[first]
    return numpy.unravel_index(position, labels.shape)


_LEGACY_RADIAL_SORT_DTYPE = (
    numpy.longdouble
    if numpy.finfo(numpy.longdouble).nmant > numpy.finfo(numpy.float64).nmant
    else numpy.dtype([("distance", numpy.float64)])
)


def _legacy_radial_centers(image, labels, nobjects):
    """Select the last maximum per label in the legacy global scalar sort.

    Extended precision and single-field records both keep the sort off the
    float64 SIMD path, which permutes ties differently. Include background
    and all labels, as in SciPy 1.9's list-index maximum-position calculation.
    """
    if nobjects == 0:
        empty = numpy.empty(0, dtype=numpy.intp)
        return empty, empty
    order = image.ravel().astype(_LEGACY_RADIAL_SORT_DTYPE).argsort(kind="quicksort")
    last_rank = numpy.zeros(nobjects + 1, dtype=numpy.intp)
    numpy.maximum.at(last_rank, labels.ravel()[order], numpy.arange(order.size))
    return numpy.unravel_index(order[last_rank[1:]], labels.shape)


@batch_dispatch
def get_radial_distribution(
    labels: NDArray[numpy.integer],
    pixels: NDArray[numpy.floating],
    scaled: bool = True,
    bin_count: int = 4,
    maximum_radius: int = 100,
    *,
    center_tie_break: str = "first",
    accumulation_dtype: str = "float64",
    include_bin_number: bool = True,
) -> dict[str, NDArray] | list[dict[str, NDArray]]:
    """
    Radial features (2D calculations, including singleton-Z volumes).

    For measured inputs, labels and intensities must have matching shapes and
    spatial rank. Singleton-Z volumes use the 2D calculation; volumes with more
    than one slice return an empty result. By default, intensities are accumulated
    in float64.

    Labels must be contiguous ``1..N`` (see :func:`cp_measure._sanitize.sanitize`).
    By default, ties for the greatest distance from an object's edge are resolved
    independently for each object by choosing the first pixel in C order.

    scaled : bool
        Scale the bins?

        When True divide the object radially into the number of bins
        that you specify. Otherwise create the number of bins you specify
        based on distance. If True, it will use a maximum distance so
        that each object will have the same measurements (which might be zero
        for small objects) and so that the measurements can be taken without
        knowing the maximum object radius before the run starts.

    bin_count : int
        Number of bins, a non-negative integer.

        Specify the number of bins that you want to use to measure the distribution.
        Radial distribution is measured with respect to a series of concentric
        rings starting from the object center (or more generally, between contours
        at a normalized distance from the object center). This number specifies
        the number of rings into which the distribution is to be divided.

    maximum_radius : int
        Maximum radius

        Specify the maximum radius for the unscaled bins. The unscaled binning method
        creates the number of bins that you specify and creates equally spaced bin
        boundaries up to the maximum radius. Parts of the object that are beyond this
        radius will be counted in an overflow bin. The radius is measured in pixels.

    center_tie_break : {"first", "global_quicksort", "scipy"}
        ``"first"`` selects the first maximum in C order. ``"global_quicksort"``
        selects the last maximum per label in the legacy whole-field scalar
        quicksort order. Cropping or changing other objects can move tied centers.
        ``"scipy"`` uses the installed SciPy's whole-field, list-index
        ``maximum_position`` as in CellProfiler f4f7a371. Tie order is not
        guaranteed across NumPy/SciPy versions or CPU sort implementations.

    accumulation_dtype : {"float64", "input"}
        ``"float64"`` always accumulates in double precision. ``"input"`` uses
        float32 for float32 images and float64 otherwise, avoiding overflow on
        integer images.

    include_bin_number : bool
        Emit CellProfiler f4f7a371's one-based BinNumber per object and bin
        (including ``bin_count + 1`` for unscaled overflow), as float64. On by
        default, as in CellProfiler; pass False for CellProfiler 4.2.8's columns.

    Use ``center_tie_break="global_quicksort"`` and ``accumulation_dtype="input"``
    together with the original masks and normalized float32 images to match
    CellProfiler 4.2.8 radial bins centered on the measured objects. Neither
    option changes radial Zernikes.
    """
    if center_tie_break not in ("first", "global_quicksort", "scipy"):
        raise ValueError(
            "center_tie_break must be 'first', 'global_quicksort' or 'scipy'"
        )
    if accumulation_dtype not in ("float64", "input"):
        raise ValueError("accumulation_dtype must be 'float64' or 'input'")
    measured = as_2d_pair(labels, pixels)
    if measured is None:
        return {}
    labels, pixels = measured

    if labels.dtype == bool:
        labels = labels.astype(numpy.int64)
    # The histograms below sum in the pixel dtype, so integer images would wrap
    # around (uint8: 300 x 200 sums to 96) and float32 would lose precision.
    if (
        accumulation_dtype == "input"
        and pixels.dtype.kind == "f"
        and pixels.dtype.itemsize == 4
    ):
        pixels = numpy.asarray(pixels, dtype=numpy.float32)
    else:
        pixels = numpy.asarray(pixels, dtype=numpy.float64)

    nobjects = int(labels.max())
    d_to_edge, (i, j), d_from_center, cl = _center_distances(
        labels, nobjects, center_tie_break
    )

    good_mask = cl > 0

    i_center = numpy.zeros(cl.shape)

    i_center[good_mask] = i[cl[good_mask] - 1]

    j_center = numpy.zeros(cl.shape)

    j_center[good_mask] = j[cl[good_mask] - 1]

    normalized_distance = numpy.zeros(labels.shape)

    if scaled:
        total_distance = d_from_center + d_to_edge

        normalized_distance[good_mask] = d_from_center[good_mask] / (
            total_distance[good_mask] + 0.001
        )
    else:
        normalized_distance[good_mask] = d_from_center[good_mask] / maximum_radius

    ngood_pixels = numpy.sum(good_mask)

    good_labels = labels[good_mask]

    bin_indexes = (normalized_distance * bin_count).astype(int)

    bin_indexes[bin_indexes > bin_count] = bin_count

    labels_and_bins = (good_labels - 1, bin_indexes[good_mask])

    histogram = scipy.sparse.coo_matrix(
        (pixels[good_mask], labels_and_bins), (nobjects, bin_count + 1)
    ).toarray()

    sum_by_object = numpy.sum(histogram, 1)

    sum_by_object_per_bin = numpy.dstack([sum_by_object] * (bin_count + 1))[0]

    fraction_at_distance = histogram / sum_by_object_per_bin

    number_at_distance = scipy.sparse.coo_matrix(
        (numpy.ones(int(ngood_pixels)), labels_and_bins), (nobjects, bin_count + 1)
    ).toarray()

    sum_by_object = numpy.sum(number_at_distance, 1)

    sum_by_object_per_bin = numpy.dstack([sum_by_object] * (bin_count + 1))[0]

    fraction_at_bin = number_at_distance / sum_by_object_per_bin

    mean_pixel_fraction = fraction_at_distance / (
        fraction_at_bin + numpy.finfo(float).eps
    )

    # Anisotropy calculation.  Split each cell into eight wedges, then
    # compute coefficient of variation of the wedges' mean intensities
    # in each ring.
    #
    # Compute each pixel's delta from the center object's centroid
    i, j = numpy.mgrid[0 : labels.shape[0], 0 : labels.shape[1]]

    imask = i[good_mask] > i_center[good_mask]

    jmask = j[good_mask] > j_center[good_mask]

    absmask = abs(i[good_mask] - i_center[good_mask]) > abs(
        j[good_mask] - j_center[good_mask]
    )

    radial_index = imask.astype(int) + jmask.astype(int) * 2 + absmask.astype(int) * 4

    results = {}

    for bin in range(bin_count + (0 if scaled else 1)):
        bin_mask = good_mask & (bin_indexes == bin)

        bin_pixels = numpy.sum(bin_mask)

        bin_labels = labels[bin_mask]

        bin_radial_index = radial_index[bin_indexes[good_mask] == bin]

        labels_and_radii = (bin_labels - 1, bin_radial_index)

        radial_values = scipy.sparse.coo_matrix(
            (pixels[bin_mask], labels_and_radii), (nobjects, 8)
        ).toarray()

        pixel_count = scipy.sparse.coo_matrix(
            (numpy.ones(bin_pixels), labels_and_radii), (nobjects, 8)
        ).toarray()

        mask = pixel_count == 0

        radial_means: numpy.ma.MaskedArray = numpy.ma.MaskedArray(
            radial_values / pixel_count, mask
        )

        radial_cv = numpy.std(radial_means, 1) / numpy.mean(radial_means, 1)

        radial_cv[numpy.sum(~mask, 1) == 0] = 0

        for measurement, feature, overflow_feature in (
            (fraction_at_distance[:, bin], MF_FRAC_AT_D, OF_FRAC_AT_D),
            (mean_pixel_fraction[:, bin], MF_MEAN_FRAC, OF_MEAN_FRAC),
            (numpy.array(radial_cv), MF_RADIAL_CV, OF_RADIAL_CV),
        ):
            if bin == bin_count:
                measurement_name = overflow_feature
            else:
                measurement_name = feature % (bin + 1, bin_count)

            results[measurement_name] = measurement

        if include_bin_number:
            name = (
                OF_BIN_NUMBER
                if bin == bin_count
                else MF_BIN_NUMBER % (bin + 1, bin_count)
            )
            results[name] = numpy.full(nobjects, bin + 1.0)

    return results


@batch_dispatch
def get_radial_zernikes(
    labels: NDArray[numpy.integer],
    pixels: NDArray[numpy.floating],
    zernike_degree: int = 9,
    *,
    legacy_boundary: bool = False,
) -> dict[str, NDArray[numpy.floating]] | list[dict[str, NDArray[numpy.floating]]]:
    """Per-object radial Zernikes (2D calculations, including singleton-Z volumes).

    Measure one intensity channel at a time. For labels shaped ``(Y, X)``, pass
    a matching ``(Y, X)`` intensity image, not a channel or volume stack.
    Matching ``(1, Y, X)`` volumes use 2D measurements; volumes with ``Z > 1``
    return an empty result.

    Phases follow CellProfiler's ``arctan2(real, imag)`` convention. Compare
    phases modulo 2π; near-zero moments have numerically unstable phases.

    Labels must be contiguous ``1..N`` (see :func:`cp_measure._sanitize.sanitize`).
    ``legacy_boundary=True`` restores the previous strict unit-disk cutoff,
    including its position-dependent exclusion of rounded boundary pixels.
    The default includes boundary pixels within a squared-radius tolerance of 1e-9.
    """
    measured = as_2d_pair(labels, pixels)
    if measured is None:
        return {}
    labels, pixels = measured
    zernike_indexes = get_zernike_indexes(zernike_degree + 1)

    # Intensity-weighted moment sums via the shared helper (pixels as the per-pixel weight);
    # radial Zernikes normalise by pixel count, not the enclosing-circle area. See _zernike_scores.
    vr, vi, _radii, counts = _zernike_scores(
        labels, zernike_indexes, weight=pixels, legacy_boundary=legacy_boundary
    )
    return _radial_zernike_features(vr, vi, counts, zernike_indexes)


def _radial_zernike_features(
    vr: NDArray[numpy.floating],
    vi: NDArray[numpy.floating],
    counts: NDArray[numpy.floating],
    zernike_indexes: NDArray[numpy.integer],
) -> dict[str, NDArray[numpy.floating]]:
    """Name and normalise the moment sums; shared with the numba backend."""
    return feature_dict(_radial_zernike_block(vr, vi, counts, zernike_indexes))


def _radial_zernike_block(vr, vi, counts, zernike_indexes):
    """:func:`_radial_zernike_features` as ``(names, (features, objects) array)``:
    each index's magnitude row, then its phase row."""
    magnitude = numpy.sqrt(vr * vr + vi * vi) / counts[:, numpy.newaxis]
    # CellProfiler convention: arctan2(real, imag), not textbook arctan2(imag, real).
    # Kept for 1:1 parity — do not "fix" the argument order.
    phase = numpy.arctan2(vr, vi)

    # Names Zernike{Magnitude|Phase}_{n}_{m}: n the radial moment, m the azimuthal.
    values = numpy.empty(
        (2 * magnitude.shape[1], magnitude.shape[0]),
        numpy.result_type(magnitude, phase),
    )
    values[0::2] = magnitude.T
    values[1::2] = phase.T
    return _radial_zernike_names(tuple(map(tuple, zernike_indexes.tolist()))), values


@functools.cache
def _radial_zernike_names(indexes: tuple) -> tuple[str, ...]:
    return tuple(
        name
        for n, m in indexes
        for name in (
            f"{M_CATEGORY}_ZernikeMagnitude_{n}_{m}",
            f"{M_CATEGORY}_ZernikePhase_{n}_{m}",
        )
    )
