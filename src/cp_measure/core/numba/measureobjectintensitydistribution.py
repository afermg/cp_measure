"""Numba-accelerated MeasureObjectIntensityDistribution backend.

``get_radial_zernikes`` mirrors :func:`cp_measure.core.measureobjectintensitydistribution.get_radial_zernikes`
but replaces its per-moment Horner array operations and ``bincount`` reductions
with a single fused Numba kernel
(:func:`cp_measure.core.numba._zernike.zernike_moments`). The radial LUT
(degree-only) comes from :mod:`cp_measure.utils`; the enclosing circles and pixel
coordinates are numba kernels too. Batch handling is :func:`cp_measure.core.numba._zernike.zernike_per_image`.

``get_radial_distribution`` processes each object on its bounding-box crop,
grown by one pixel and clipped to the image, also for the reference's
``precision="input"`` sums and ``center_tie_break="scipy"`` centres. It replaces the NumPy
backend's geodesic distance with a numba chamfer geodesic plus centre and histogram/wedge
reductions, fused into one per-crop kernel
(:func:`cp_measure.core.numba._radial.radial_object`). The exact Euclidean
distance transform is the bit-identical numba port in
:mod:`cp_measure.primitives._edt_numba`, and ``RadialCV`` is
:func:`cp_measure.core.numba._radial.radial_cv`, a port of the reference's ``numpy.ma``
expression with identical results, run per image on the batch threads.
Results match the NumPy reference, which is label-independent since #96 (Issue #22).
"""

import functools
import operator

import numpy
import scipy.ndimage
from numpy.typing import NDArray

from cp_measure._precision import Precision
from cp_measure.core.measureobjectintensitydistribution import (
    FF_OVERFLOW,
    MF_BIN_NUMBER,
    MF_FRAC_AT_D,
    MF_MEAN_FRAC,
    MF_RADIAL_CV,
    OF_BIN_NUMBER,
    OF_FRAC_AT_D,
    OF_MEAN_FRAC,
    OF_RADIAL_CV,
    _radial_zernike_block,
    _radial_zernike_features,
    get_radial_distribution as _numpy_radial_distribution,
)
from cp_measure.core.numba._radial import (
    radial_all,
    radial_cv,
    radial_object,
)
from cp_measure.core.measureobjectsizeshape import _zernike_block
from cp_measure.core.numba._zernike import (
    _pixel_tuple,
    zernike_per_image,
)
from cp_measure.primitives._edt_numba import distance_transform_edt
from cp_measure.primitives._segment_numba import numpy_sum_chunk
from cp_measure.primitives.parallel import map_images
from cp_measure.primitives.shapes import each_volume, feature_dicts, memory_key, native


def get_radial_zernikes(
    labels,
    pixels,
    zernike_degree: int = 9,
    *,
    max_workers=None,
    legacy_boundary: bool = False,
):
    """Radial Zernike magnitude/phase per object; single image/volume or batch.

    Measure one intensity channel per entry, with matching label and intensity
    shapes. This also applies to list or tuple batches. Stacked singleton-Z
    batches use matching ``(B, 1, Y, X)`` arrays. Singleton-Z volumes use 2D
    measurements; entries with ``Z > 1`` return an empty result.

    Phases follow CellProfiler's ``arctan2(real, imag)`` convention. Compare phases
    modulo 2π; near-zero moments have numerically unstable phases. ``max_workers``
    caps the batch thread pool (default: the CPUs this process may use); pass it when nesting
    under an outer parallel map.
    ``legacy_boundary=True`` restores CellProfiler's enclosing circle (the NumPy
    backend's coordinates) and the strict unit-disk cutoff. The default includes rounded boundary pixels.
    """
    return zernike_per_image(
        labels,
        pixels,
        zernike_degree,
        lambda vr, vi, _radii, counts, indexes: _radial_zernike_features(
            vr, vi, counts, indexes
        ),
        max_workers=max_workers,
        legacy_boundary=legacy_boundary,
    )


def _radial_and_shape_zernikes(
    labels,
    pixels,
    zernike_degree: int = 9,
    *,
    legacy_boundary: bool = False,
):
    """Featurizer-only: :func:`get_radial_zernikes` of every entry and the numba
    ``get_zernike`` of its mask, from one basis pass per mask (the shape moments are
    one more weight row of ones). Returns ``(radial, shape)``, a list each, one
    entry per input entry as ``(names, (features, objects) array)``; entries of one
    mask share their shape result.
    """
    pairs = zernike_per_image(
        labels,
        pixels,
        zernike_degree,
        lambda vr, vi, _radii, counts, indexes: _radial_zernike_block(
            vr, vi, counts, indexes
        ),
        legacy_boundary=legacy_boundary,
        shape=lambda vr, vi, radii, _counts, indexes: _zernike_block(
            vr, vi, radii, indexes
        ),
    )
    return [radial for radial, _ in pairs], [shape for _, shape in pairs]


def get_radial_distribution(
    labels,
    pixels,
    scaled: bool = True,
    bin_count: int = 4,
    maximum_radius: int = 100,
    *,
    center_tie_break: str = "first",
    precision: Precision = "float64",
    include_bin_number: bool = True,
):
    """Radial intensity distribution per object, with one-based BinNumber by default.

    Matches the NumPy reference; each object is processed on its own crop. Single
    image/volume or batch; 2D only. Measured entries require matching label and
    intensity shapes and spatial rank, before axis promotion. Singleton-Z
    volumes use the 2D measurements; other volumes return {}, including in batches.
    ``bin_count`` must be a non-negative integer. Intensities are accumulated in
    float64, or with ``precision="input"`` in float32 for float32 images, in the
    reference's order. For unscaled bins with zero or NaN radius, nonempty measured
    entries use the NumPy reference and inherit its result or exception.
    ``center_tie_break="scipy"`` takes the centres from the reference's SciPy call
    on the whole image. ``center_tie_break="global_quicksort"`` uses the full-field
    NumPy implementation. See its docstring for the version-specific policies.
    """
    results = feature_dicts(
        _radial_distribution_blocks(
            labels,
            pixels,
            scaled,
            bin_count,
            maximum_radius,
            center_tie_break=center_tie_break,
            precision=precision,
            include_bin_number=include_bin_number,
        )
    )
    if precision == "input" and results:
        # The reference's float32 sums leave FracAtD in float32; the float64
        # blocks hold those values exactly.
        volumes, _ = each_volume(labels, pixels)
        for result, (_, p, _) in zip(
            results if isinstance(results, list) else [results], volumes
        ):
            if _sums_in_float32(p, precision):
                for name in result:
                    if name.startswith(_FRAC_AT_D):
                        result[name] = result[name].astype(numpy.float32)
    return results


_FRAC_AT_D = OF_FRAC_AT_D.removesuffix(FF_OVERFLOW)


def _sums_in_float32(pixels, precision):
    """Whether the reference sums this image in float32 (see its ``precision``)."""
    return (
        precision == "input" and pixels.dtype.kind == "f" and pixels.dtype.itemsize == 4
    )


def _radial_distribution_blocks(
    labels,
    pixels,
    scaled=True,
    bin_count=4,
    maximum_radius=100,
    *,
    center_tie_break="first",
    precision="float64",
    include_bin_number=True,
):
    """:func:`get_radial_distribution` before the dict step: each measured 2D
    result is ``(names, (features, objects) array)`` (the featurizer's form), in
    float64 for any ``precision``. The NumPy fallback and 3D volumes give dicts, as
    :func:`get_radial_distribution`."""
    if center_tie_break not in ("first", "scipy") or precision not in (
        "float64",
        "input",
    ):
        return _numpy_radial_distribution(
            labels,
            pixels,
            scaled=scaled,
            bin_count=bin_count,
            maximum_radius=maximum_radius,
            center_tie_break=center_tie_break,
            precision=precision,
            include_bin_number=include_bin_number,
        )
    is_sequence = isinstance(labels, (list, tuple))
    if not is_sequence and numpy.ndim(labels) == 3 and labels.shape[0] != 1:
        return {}
    # Views, no batch copy: images that share a mask keep sharing its memory.
    # each_volume also checks that labels and pixels match in shape and rank.
    volumes, unwrap = each_volume(labels, pixels)
    # Images that share a mask (the featurizer passes one mask per channel) are
    # measured together, so each object's crop and distance transform are built once.
    groups: dict = {}
    for i, (m, _, _) in enumerate(volumes):
        if m.shape[0] == 1:
            groups.setdefault(memory_key(m), []).append(i)

    def one(items):
        return _radial_measure(
            volumes[items[0]][0],
            [volumes[i][1] for i in items],
            scaled,
            bin_count,
            maximum_radius,
            include_bin_number,
            center_tie_break,
            precision,
        )

    # Groups are independent and the per-object kernel releases the GIL, so
    # map_images runs a batch on threads.
    measured: list = [{} for _ in volumes]
    grouped = list(groups.values())
    for items, outs in zip(
        grouped,
        map_images(
            one,
            grouped,
            pixels=sum(volumes[i][0].size for items in grouped for i in items),
        ),
    ):
        for i, out in zip(items, outs):
            measured[i] = out
    return unwrap(measured)


# (per-bin name template, overflow-bin name) per feature, in result order. The
# index (0,1,2,3) selects the (frac_at_d, mean_frac, radial_cv, bin_number) array.
_RADIAL_FEATURES = (
    (MF_FRAC_AT_D, OF_FRAC_AT_D),
    (MF_MEAN_FRAC, OF_MEAN_FRAC),
    (MF_RADIAL_CV, OF_RADIAL_CV),
    (MF_BIN_NUMBER, OF_BIN_NUMBER),
)


def _radial_features(scaled, bin_count, include_bin_number):
    """Yield ``(col, name, bin)`` for each output feature, in order — ``col`` picks
    the ``(frac_at_d, mean_frac, radial_cv, bin_number)`` array, ``bin`` its column."""
    features = _RADIAL_FEATURES[: 4 if include_bin_number else 3]
    for b in range(bin_count + (0 if scaled else 1)):
        for col, (mf, of) in enumerate(features):
            yield col, (of if b == bin_count else mf % (b + 1, bin_count)), b


@functools.cache
def _radial_names(
    scaled: bool, bin_count: int, include_bin_number: bool
) -> tuple[str, ...]:
    """Feature names in :func:`_radial_features` order."""
    return tuple(
        name for _, name, _ in _radial_features(scaled, bin_count, include_bin_number)
    )


def _radial_measure(
    labels_zyx: NDArray[numpy.integer],
    channels: list[NDArray[numpy.floating]],
    scaled: bool,
    bin_count: int,
    maximum_radius: int,
    include_bin_number: bool,
    center_tie_break: str,
    precision: Precision,
) -> list:
    """The ``(names, values)`` result of each channel image measured with
    ``labels_zyx``."""
    # Validate before the empty-image path and allocation. Unlike int(), index()
    # rejects fractional bin counts instead of silently changing the requested bins.
    bin_count = operator.index(bin_count)
    if bin_count < 0:
        raise ValueError("bin_count must be >= 0")
    labels = labels_zyx[0]
    # cp_measure labels are the contiguous 1..n of relabel_sequential, so the object
    # count is max() and the segment index is label-1 (matching the numpy baseline,
    # which indexes its (nobjects, ...) arrays by label-1).
    n = int(labels.max()) if labels.size else 0
    names = _radial_names(bool(scaled), bin_count, bool(include_bin_number))
    if n == 0:  # no objects (fringe) -> empty array per key
        return [{name: numpy.zeros(0) for name in names} for _ in channels]

    # Fixed scalar types keep the cached kernel to one compiled signature; the
    # radius is unused (and may be None, as NumPy allows) when scaled.
    scaled, bin_count = bool(scaled), int(bin_count)
    radius = 1.0 if scaled else float(maximum_radius)
    if not scaled and (radius == 0 or numpy.isnan(radius)):
        # Non-finite-to-int bin casts in NumPy are platform/version-dependent.
        # Preserve its result or exception without exposing unchecked kernel indices.
        return [
            _numpy_radial_distribution(
                labels,
                p[0],
                scaled=scaled,
                bin_count=bin_count,
                maximum_radius=maximum_radius,
                center_tie_break=center_tie_break,
                precision=precision,
                include_bin_number=include_bin_number,
            )
            for p in channels
        ]
    # Per-channel (H, W) views, no (C, H, W) copy. numba has no float16, so widen it
    # exactly to float64 first (the kernel reads float64 either way); _pixel_tuple then
    # makes the channels one numba type (same-dtype views, or float64 copies for a
    # mixed batch), as the Zernike backend does.
    chans = [
        p[0].astype(numpy.float64) if p.dtype == numpy.float16 else p[0]
        for p in channels
    ]
    pix_tuple = _pixel_tuple(chans)
    single = numpy.array([_sums_in_float32(p, precision) for p in channels])
    # The default options keep their serial bin total (see radial_object).
    default = center_tie_break == "first" and precision == "float64"
    chunk = -1 if default else numpy_sum_chunk()
    args = (
        numpy.ascontiguousarray(native(labels)),
        pix_tuple,
        n,
        scaled,
        bin_count,
        radius,
        single,
        chunk,
    )
    centers, no_field = numpy.empty((0, 2), numpy.intp), numpy.empty((0, 0))
    if center_tie_break == "scipy":
        # The reference's SciPy call on the same distances over the whole image, so
        # a tied centre is the installed SciPy's and NumPy's, whatever they sort by.
        field = numpy.zeros(labels.shape)
        if radial_all(*args, centers, field)[-1].any():
            # one object fills the image: scipy's own transform, as below
            field = distance_transform_edt(labels > 0)
        centers = numpy.asarray(
            scipy.ndimage.maximum_position(
                field, labels.astype(numpy.intp, copy=False), numpy.arange(1, n + 1)
            ),
            dtype=numpy.intp,
        )
    frac_at_d, mean_frac, wedge_sums, wedge_counts, fallback = radial_all(
        *args, centers, no_field
    )
    # A crop without background (an object filling its image-clipped box) gets
    # scipy's distance transform, whose result for that case differs.
    if fallback.any():
        # find_objects cannot index with bool labels; uint8 is a free view of them.
        slices = scipy.ndimage.find_objects(
            labels.view(numpy.uint8) if labels.dtype == bool else labels
        )
        for k in numpy.flatnonzero(fallback):
            sl = tuple(
                slice(max(s.start - 1, 0), min(s.stop + 1, dim))
                for s, dim in zip(slices[k], labels.shape)
            )
            m = numpy.ascontiguousarray(labels[sl] == k + 1)
            d_to_edge = distance_transform_edt(m)
            ci, cj = (
                centers[k] - (sl[0].start, sl[1].start) if len(centers) else (-1, -1)
            )
            for c, p in enumerate(channels):
                pix = numpy.ascontiguousarray(p[0][sl], dtype=numpy.float64)
                (
                    frac_at_d[c, k],
                    mean_frac[c, k],
                    wedge_sums[c, k],
                    wedge_counts[c, k],
                ) = radial_object(
                    m,
                    pix,
                    d_to_edge,
                    scaled,
                    bin_count,
                    radius,
                    single[c],
                    chunk,
                    ci,
                    cj,
                )

    cv = radial_cv(wedge_sums, wedge_counts, numpy_sum_chunk())
    # (F, C, n, bins) -> per channel (bins * F, n), bin-major as _radial_features.
    bins = bin_count + (0 if scaled else 1)
    stats = [frac_at_d[..., :bins], mean_frac[..., :bins], cv[..., :bins]]
    if include_bin_number:
        stats.append(
            numpy.broadcast_to(numpy.arange(1.0, bins + 1), cv[..., :bins].shape)
        )
    values = numpy.stack(stats)
    values = values.transpose(1, 3, 0, 2).reshape(len(channels), bins * len(stats), n)
    return [(names, channel_values) for channel_values in values]
