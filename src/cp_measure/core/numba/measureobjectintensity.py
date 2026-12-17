"""Numba-backed MeasureObjectIntensity.

Drop-in for :func:`cp_measure.core.measureobjectintensity.get_intensity`,
producing the identical dict of features for 2D and 3D input. 2D images use the kernel
in :mod:`cp_measure.core.numba._intensity`: one row-run layout per mask, shared by the
images measured with it, and quartiles read from a histogram of each object's values.
3D volumes use the flat segment kernels of :mod:`cp_measure.primitives`. The max
position uses a deterministic ``>=``-last rule that is bit-identical to
``scipy.ndimage.maximum_position`` on real (tie-free) data; only exact-value ties can
differ (scipy's tie pick is quicksort-dependent and not stable across numpy versions).
"""

import numpy
import skimage.segmentation
from numpy.typing import NDArray

from cp_measure.core.measureobjectintensity import (
    C_LOCATION,
    INTEGRATED_INTENSITY,
    INTEGRATED_INTENSITY_EDGE,
    INTENSITY,
    LOC_CMI_X,
    LOC_CMI_Y,
    LOC_CMI_Z,
    LOC_MAX_X,
    LOC_MAX_Y,
    LOC_MAX_Z,
    LOWER_QUARTILE_INTENSITY,
    MAD_INTENSITY,
    MASS_DISPLACEMENT,
    MAX_INTENSITY,
    MAX_INTENSITY_EDGE,
    MEAN_INTENSITY,
    MEAN_INTENSITY_EDGE,
    MEDIAN_INTENSITY,
    MIN_INTENSITY,
    MIN_INTENSITY_EDGE,
    STD_INTENSITY,
    STD_INTENSITY_EDGE,
    UPPER_QUARTILE_INTENSITY,
    _indexed_maximum,
)
from cp_measure.core.numba._intensity import (
    N_BASE,
    N_EDGE,
    cancelling_sums,
    fill_intensity_2d,
    intensity_layout_2d,
)
from cp_measure.primitives.parallel import map_images
from cp_measure.primitives.shapes import each_volume, feature_dicts, memory_key, native
from cp_measure.primitives._segment_numba import (
    flatten_numba,
    inner_boundary,
    numpy_sum_chunk,
    segment_moments,
    segment_quantiles,
    segment_resid_sumsq,
    segment_stats,
)

# Column order of the 2D kernel output, matching ``measurement_names`` below.
_BASE_KEYS = (
    f"{INTENSITY}_{INTEGRATED_INTENSITY}",
    f"{INTENSITY}_{MEAN_INTENSITY}",
    f"{INTENSITY}_{STD_INTENSITY}",
    f"{INTENSITY}_{MIN_INTENSITY}",
    f"{INTENSITY}_{MAX_INTENSITY}",
    f"{INTENSITY}_{MASS_DISPLACEMENT}",
    f"{INTENSITY}_{LOWER_QUARTILE_INTENSITY}",
    f"{INTENSITY}_{MEDIAN_INTENSITY}",
    f"{INTENSITY}_{MAD_INTENSITY}",
    f"{INTENSITY}_{UPPER_QUARTILE_INTENSITY}",
    f"{C_LOCATION}_{LOC_CMI_X}",
    f"{C_LOCATION}_{LOC_CMI_Y}",
    f"{C_LOCATION}_{LOC_CMI_Z}",
    f"{C_LOCATION}_{LOC_MAX_X}",
    f"{C_LOCATION}_{LOC_MAX_Y}",
    f"{C_LOCATION}_{LOC_MAX_Z}",
)
_EDGE_KEYS = (
    f"{INTENSITY}_{INTEGRATED_INTENSITY_EDGE}",
    f"{INTENSITY}_{MEAN_INTENSITY_EDGE}",
    f"{INTENSITY}_{STD_INTENSITY_EDGE}",
    f"{INTENSITY}_{MIN_INTENSITY_EDGE}",
    f"{INTENSITY}_{MAX_INTENSITY_EDGE}",
)


def _layout_2d(mask, edge):
    """:func:`intensity_layout_2d` of a 2D mask. Labels are read as a dtype that numba
    combines with int64: bool as uint8, uint64 as int64 (no label reaches 2**63), and
    float labels as int64."""
    mask = native(mask)
    if mask.dtype == numpy.bool_:
        mask = mask.view(numpy.uint8)
    elif mask.dtype == numpy.uint64:
        mask = mask.view(numpy.int64)
    elif mask.dtype.kind == "f":
        mask = mask.astype(numpy.int64)
    return intensity_layout_2d(mask, edge)


def _intensity_2d(
    layout, masks, pixels, edge, legacy, ieee_zero_mass, ordinary_mad, indexed_maximum
):
    """One 2D image through :func:`fill_intensity_2d`, with its mask's layout."""
    pixels = native(pixels)
    floating = pixels.dtype.char in "efd"  # sums can cancel; integer sums are exact
    # Numba cannot lower float16 arrays; widen losslessly to float64.
    kernel_pixels = (
        pixels.astype(numpy.float64) if pixels.dtype == numpy.float16 else pixels
    )
    nobj = layout[0].size - 1
    out = numpy.zeros((N_BASE + (N_EDGE if edge else 0), nobj))
    fill_intensity_2d(
        *layout,
        kernel_pixels,
        legacy,
        edge,
        floating,
        numpy_sum_chunk(),
        out,
        ieee_zero_mass,
        ordinary_mad,
    )
    if indexed_maximum:
        _indexed_maximum(
            masks,
            pixels,
            numpy.arange(1, nobj + 1),
            out[_BASE_KEYS.index(f"{C_LOCATION}_{LOC_MAX_X}") : N_BASE],
        )
    # The names and the buffer, one row per feature: no dict or copy per feature.
    return (_BASE_KEYS + _EDGE_KEYS if edge else _BASE_KEYS), out


def get_intensity(
    masks,
    pixels,
    edge_measurements: bool = True,
    legacy: bool = False,
    *,
    ieee_zero_mass: bool = False,
    ordinary_mad: bool = False,
    indexed_maximum: bool = False,
):
    """Per-object intensity features for 2D or 3D images, individually or in batches.

    Returns a feature dict for a single image, or a list of dicts for a batch
    (4D ``(B, Z, Y, X)`` array or a list/tuple of images). See
    :func:`cp_measure.primitives.shapes.to_bzyx` for the accepted shapes.
    Labels must be contiguous ``1..N`` and match the pixels in shape and rank.
    ``legacy=True`` retains the original quartiles and rank-dependent MAD;
    a singleton-Z image uses the 3D convention. ``ieee_zero_mass=True`` divides
    weighted coordinate sums by zero at zero mass instead of masking all axes.
    ``ordinary_mad`` and ``indexed_maximum`` have the NumPy backend's semantics.
    """
    return feature_dicts(
        _intensity_blocks(
            masks,
            pixels,
            edge_measurements,
            legacy,
            ieee_zero_mass=ieee_zero_mass,
            ordinary_mad=ordinary_mad,
            indexed_maximum=indexed_maximum,
        )
    )


def _intensity_blocks(
    masks,
    pixels,
    edge_measurements=True,
    legacy=False,
    *,
    ieee_zero_mass=False,
    ordinary_mad=False,
    indexed_maximum=False,
):
    """:func:`get_intensity` before the dict step: each 2D result is
    ``(names, (features, objects) array)`` (the featurizer's form), each volume's a
    dict."""
    # each_volume validates the batch once (matching shapes and rank, ragged and
    # empty rejection) and yields per-image (Z, Y, X) views, the same normalizer the
    # other numba families use, instead of a hand-rolled copy of that logic.
    items, unwrap = each_volume(masks, pixels)
    # A 2D mask's layout depends only on the mask, so items that view one mask (the
    # featurizer passes one mask per channel) share it; layouts are built on threads.
    keys = [memory_key(m[0]) if ndim == 2 else None for m, _, ndim in items]
    flat = {key: m[0] for key, (m, _, _) in zip(keys, items) if key is not None}
    layouts = dict(
        zip(
            flat,
            map_images(
                lambda m: _layout_2d(m, edge_measurements),
                list(flat.values()),
                pixels=sum(m.size for m in flat.values()),
            ),
        )
    )

    def one(i):
        mask_zyx, pixels_zyx, spatial_ndim = items[i]
        if spatial_ndim == 2:
            # 2D convention (MAD fraction 1/2). A singleton-Z volume has spatial
            # rank 3 and keeps the 3D convention below.
            return _intensity_2d(
                layouts[keys[i]],
                mask_zyx[0],
                pixels_zyx[0],
                edge_measurements,
                legacy,
                ieee_zero_mass,
                ordinary_mad,
                indexed_maximum,
            )
        # Views, not whole-batch copies; native() fixes byte order for the kernels.
        mask_zyx, pixels_zyx = native(mask_zyx), native(pixels_zyx)
        return _intensity_volume(
            mask_zyx,
            pixels_zyx,
            edge_measurements,
            legacy,
            spatial_ndim=spatial_ndim,
            ieee_zero_mass=ieee_zero_mass,
            ordinary_mad=ordinary_mad,
            indexed_maximum=indexed_maximum,
        )

    # Volumes are independent and the segment kernels release the GIL, so
    # map_images runs a batch on threads.
    results = map_images(
        one, range(len(items)), pixels=sum(m.size for m, _, _ in items)
    )
    return unwrap(results)


def _intensity_volume(
    masks: NDArray[numpy.integer],
    pixels: NDArray[numpy.floating],
    edge_measurements: bool = True,
    legacy: bool = False,
    *,
    spatial_ndim: int,
    ieee_zero_mass: bool = False,
    ordinary_mad: bool = False,
    indexed_maximum: bool = False,
) -> dict[str, NDArray[numpy.floating]]:
    """Intensity features for one ``(Z, Y, X)`` volume (a 2D image is ``Z == 1``).

    ``masks`` is a labeled array where 0 is background and its shape matches
    ``pixels``. ``spatial_ndim`` preserves whether the caller supplied a
    2D image or a 3D volume after both are normalized to ``(Z, Y, X)``; in
    particular, a genuine singleton-Z volume retains the NumPy baseline's 1/3
    legacy MAD fraction rather than being treated as 2D.
    """
    nobjects = int(masks.max())

    integrated_intensity = numpy.zeros(nobjects)
    mean_intensity = numpy.zeros(nobjects)
    std_intensity = numpy.zeros(nobjects)
    min_intensity = numpy.zeros(nobjects)
    max_intensity = numpy.zeros(nobjects)
    mass_displacement = numpy.zeros(nobjects)
    lower_quartile_intensity = numpy.zeros(nobjects)
    median_intensity = numpy.zeros(nobjects)
    mad_intensity = numpy.zeros(nobjects)
    upper_quartile_intensity = numpy.zeros(nobjects)
    cmi_x = numpy.zeros(nobjects)
    cmi_y = numpy.zeros(nobjects)
    cmi_z = numpy.zeros(nobjects)
    max_x = numpy.zeros(nobjects)
    max_y = numpy.zeros(nobjects)
    max_z = numpy.zeros(nobjects)

    floating = pixels.dtype.char in "efd"  # sums can cancel; integer sums are exact
    original_pixels = pixels
    # Numba cannot lower float16 arrays; widen losslessly to float64.
    if pixels.dtype == numpy.float16:
        pixels = pixels.astype(numpy.float64)
    values, seg0, xc, yc, zc = flatten_numba(
        numpy.ascontiguousarray(masks),
        numpy.ascontiguousarray(pixels),
    )
    has_objects = values.size > 0

    if has_objects:
        (
            count,
            sumI,
            minI,
            maxI,
            max_x,
            max_y,
            max_z,
            sx,
            sy,
            sz,
            sxI,
            syI,
            szI,
        ) = segment_moments(values, seg0, xc, yc, zc, nobjects)
        cnt = count.astype(numpy.float64)
        # Objects whose pixels cancel sum as NumPy does, so a mass that cancels to
        # exactly zero gives NaN centroids on both backends.
        numpy_sums, cancelling = cancelling_sums(
            values,
            seg0,
            xc,
            yc,
            zc,
            count,
            sumI,
            minI,
            maxI,
            floating,
            numpy_sum_chunk(),
        )
        sumI, sxI, syI, szI = (
            numpy.where(cancelling, ours, theirs)
            for ours, theirs in zip(numpy_sums, (sumI, sxI, syI, szI))
        )
        with numpy.errstate(invalid="ignore", divide="ignore"):
            integrated_intensity = sumI
            mean_intensity = sumI / cnt
            ss = segment_resid_sumsq(values, seg0, nobjects, mean_intensity)
            std_intensity = numpy.sqrt(ss / cnt)
            min_intensity = minI
            max_intensity = maxI

            cm_x = sx / cnt
            cm_y = sy / cnt
            cm_z = sz / cnt
            mass = sumI if ieee_zero_mass else numpy.where(sumI != 0, sumI, numpy.nan)
            cmi_x = sxI / mass
            cmi_y = syI / mass
            cmi_z = szI / mass
            mass_displacement = numpy.sqrt(
                (cm_x - cmi_x) ** 2 + (cm_y - cmi_y) ** 2 + (cm_z - cmi_z) ** 2
            )
            # NumPy adds the squares in (z, y, x) order.
            mass_displacement[cancelling] = numpy.sqrt(
                (cm_z - cmi_z) ** 2 + (cm_y - cmi_y) ** 2 + (cm_x - cmi_x) ** 2
            )[cancelling]

        (
            lower_quartile_intensity,
            median_intensity,
            upper_quartile_intensity,
            mad_intensity,
        ) = segment_quantiles(
            values, seg0, count, nobjects, 1.0 / spatial_ndim, legacy, ordinary_mad
        )
        # Objects without a finite pixel keep NumPy's zeros (not 0/0 or +-inf).
        empty = count == 0
        for values_ in (
            integrated_intensity,
            mean_intensity,
            std_intensity,
            min_intensity,
            max_intensity,
            mass_displacement,
            lower_quartile_intensity,
            median_intensity,
            upper_quartile_intensity,
            mad_intensity,
            cmi_x,
            cmi_y,
            cmi_z,
            max_x,
            max_y,
            max_z,
        ):
            values_[empty] = 0

    if indexed_maximum:
        _indexed_maximum(
            masks, original_pixels, numpy.arange(1, nobjects + 1), (max_x, max_y, max_z)
        )

    if edge_measurements:
        integrated_intensity_edge = numpy.zeros(nobjects)
        mean_intensity_edge = numpy.zeros(nobjects)
        std_intensity_edge = numpy.zeros(nobjects)
        min_intensity_edge = numpy.zeros(nobjects)
        max_intensity_edge = numpy.zeros(nobjects)

        # 2D plane (Z==1): numba inner-boundary kernel, bit-identical to skimage
        # mode="inner" but ~12-27x faster. True 3D keeps skimage (6-neighbourhood).
        if masks.shape[0] == 1:
            emask = inner_boundary(numpy.ascontiguousarray(masks[0]))[numpy.newaxis] > 0
        else:
            emask = skimage.segmentation.find_boundaries(masks, mode="inner") > 0
        emask &= numpy.isfinite(pixels)  # as NumPy: finite edge pixels only
        e_values = pixels[emask].astype(numpy.float64)
        e_seg0 = masks[emask] - 1

        if e_values.size > 0:
            ecount, esum, emin, emax = segment_stats(e_values, e_seg0, nobjects)
            edge_obj = ecount > 0
            ecnt = ecount.astype(numpy.float64)
            with numpy.errstate(invalid="ignore", divide="ignore"):
                emean = esum / ecnt
                ess = segment_resid_sumsq(e_values, e_seg0, nobjects, emean)
                estd = numpy.sqrt(ess / ecnt)
            integrated_intensity_edge[edge_obj] = esum[edge_obj]
            mean_intensity_edge[edge_obj] = emean[edge_obj]
            std_intensity_edge[edge_obj] = estd[edge_obj]
            min_intensity_edge[edge_obj] = emin[edge_obj]
            max_intensity_edge[edge_obj] = emax[edge_obj]

    measurement_names = [
        (INTENSITY, INTEGRATED_INTENSITY, integrated_intensity),
        (INTENSITY, MEAN_INTENSITY, mean_intensity),
        (INTENSITY, STD_INTENSITY, std_intensity),
        (INTENSITY, MIN_INTENSITY, min_intensity),
        (INTENSITY, MAX_INTENSITY, max_intensity),
        (INTENSITY, MASS_DISPLACEMENT, mass_displacement),
        (INTENSITY, LOWER_QUARTILE_INTENSITY, lower_quartile_intensity),
        (INTENSITY, MEDIAN_INTENSITY, median_intensity),
        (INTENSITY, MAD_INTENSITY, mad_intensity),
        (INTENSITY, UPPER_QUARTILE_INTENSITY, upper_quartile_intensity),
        (C_LOCATION, LOC_CMI_X, cmi_x),
        (C_LOCATION, LOC_CMI_Y, cmi_y),
        (C_LOCATION, LOC_CMI_Z, cmi_z),
        (C_LOCATION, LOC_MAX_X, max_x),
        (C_LOCATION, LOC_MAX_Y, max_y),
        (C_LOCATION, LOC_MAX_Z, max_z),
    ]
    if edge_measurements:
        measurement_names.extend(
            [
                (INTENSITY, INTEGRATED_INTENSITY_EDGE, integrated_intensity_edge),
                (INTENSITY, MEAN_INTENSITY_EDGE, mean_intensity_edge),
                (INTENSITY, STD_INTENSITY_EDGE, std_intensity_edge),
                (INTENSITY, MIN_INTENSITY_EDGE, min_intensity_edge),
                (INTENSITY, MAX_INTENSITY_EDGE, max_intensity_edge),
            ]
        )

    return {
        "{}_{}".format(category, feature_name): measurement
        for category, feature_name, measurement in measurement_names
    }
