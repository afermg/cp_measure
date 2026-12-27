"""Numba-accelerated MeasureObjectIntensityDistribution backend.

``get_radial_zernikes`` mirrors :func:`cp_measure.core.measureobjectintensitydistribution.get_radial_zernikes`
but replaces its per-moment Horner array operations and ``bincount`` reductions
with a single fused Numba kernel
(:func:`cp_measure.core.numba._zernike.zernike_moments`). The radial LUT
(degree-only) comes from :mod:`cp_measure.utils`; the enclosing circles and pixel
coordinates are numba kernels too. Batch handling is :func:`cp_measure.core.numba._zernike.zernike_per_image`.

``get_radial_distribution`` processes each object on its bounding-box crop,
grown by one pixel and clipped to the image. It replaces the NumPy
backend's geodesic distance with a numba chamfer geodesic plus centre and histogram/wedge
reductions (:func:`cp_measure.core.numba._radial.radial_all`), with each object's
centre, distances, bins and wedges computed once for all channels measured with
its mask. The exact Euclidean
distance transform is the bit-identical numba port in
:mod:`cp_measure.primitives._edt_numba`, and ``RadialCV`` is
:func:`cp_measure.core.numba._radial.radial_cv`, a port of the reference's ``numpy.ma``
expression with identical results, run per image on the batch threads. When a
call has fewer 2D images than threads, each image's objects are split into label
ranges that run as separate tasks, with the same results.
Results match the NumPy reference, which is label-independent since #96 (Issue #22).
"""

import functools
import itertools
import operator

import numpy
import scipy.ndimage
from numpy.typing import NDArray

from cp_measure._precision import Precision
from cp_measure.core.measureobjectintensitydistribution import (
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
    radial_boxes,
    radial_cv,
    radial_object,
    radial_objects,
    radial_outputs,
)
from cp_measure.core.measureobjectsizeshape import _zernike_block
from cp_measure.core.numba._zernike import (
    _pixel_tuple,
    zernike_per_image,
)
from cp_measure.primitives._edt_numba import distance_transform_edt
from cp_measure.primitives._segment_numba import numpy_sum_chunk
from cp_measure.primitives.parallel import chunk_cuts, map_images, pool_workers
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
    max_workers: int | None = None,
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
        max_workers=max_workers,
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
    max_workers: int | None = None,
):
    """Radial intensity distribution per object, with one-based BinNumber by default.

    Matches the NumPy reference; each object is processed on its own crop. Single
    image/volume or batch; 2D only. Measured entries require matching label and
    intensity shapes and spatial rank, before axis promotion. Singleton-Z
    volumes use the 2D measurements; other volumes return {}, including in batches.
    ``bin_count`` must be a non-negative integer. Intensities are accumulated in
    float64. For unscaled bins with zero or NaN radius, nonempty measured entries
    use the NumPy reference and inherit its result or exception.
    Non-default center or accumulation options use the full-field NumPy
    implementation. See its docstring for the version-specific policies.
    ``max_workers`` caps the batch thread pool (default: the CPUs this process may
    use).
    """
    return feature_dicts(
        _radial_distribution_blocks(
            labels,
            pixels,
            scaled,
            bin_count,
            maximum_radius,
            center_tie_break=center_tie_break,
            precision=precision,
            include_bin_number=include_bin_number,
            max_workers=max_workers,
        )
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
    max_workers=None,
):
    """:func:`get_radial_distribution` before the dict step: each measured 2D
    result is ``(names, (features, objects) array)`` (the featurizer's form). The
    NumPy fallback and 3D volumes give dicts, as :func:`get_radial_distribution`."""
    if center_tie_break != "first" or precision != "float64":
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
    # measured together, so each object's centre, distances, bins and wedges are
    # computed once.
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
        )

    # Groups are independent and the per-object kernel releases the GIL, so
    # map_images runs a batch on threads. Fewer groups than threads would leave
    # threads idle: each group's objects are then split into label ranges.
    measured: list = [{} for _ in volumes]
    grouped = list(groups.values())
    pixels = sum(volumes[i][0].size for items in grouped for i in items)
    chunks = -(-pool_workers(max_workers, pixels) // len(grouped)) if grouped else 1
    if chunks > 1:
        results = _radial_chunked(
            volumes,
            grouped,
            scaled,
            bin_count,
            maximum_radius,
            include_bin_number,
            chunks=chunks,
            max_workers=max_workers,
            pixels=pixels,
        )
    else:
        results = map_images(one, grouped, max_workers=max_workers, pixels=pixels)
    for items, outs in zip(grouped, results):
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
) -> list:
    """The ``(names, values)`` result of each channel image measured with
    ``labels_zyx``."""
    results, kernel_args = _radial_prepare(
        labels_zyx, channels, scaled, bin_count, maximum_radius, include_bin_number
    )
    if kernel_args is None:
        return results
    return _radial_finish(
        channels, kernel_args, radial_all(*kernel_args), include_bin_number
    )


def _radial_chunked(
    volumes,
    grouped,
    scaled,
    bin_count,
    maximum_radius,
    include_bin_number,
    *,
    chunks,
    max_workers,
    pixels,
) -> list:
    """:func:`_radial_measure` of each group of entries of ``volumes``, with the
    group's objects split into up to ``chunks`` label ranges of about equal pixel
    count and one pool task per (group, range). A group's kernel inputs, bounding
    boxes and outputs are built once, before its ranges run; a range writes only its
    own objects' rows, so the results equal :func:`_radial_measure`'s."""

    def prepare(items):
        results, args = _radial_prepare(
            volumes[items[0]][0],
            [volumes[i][1] for i in items],
            scaled,
            bin_count,
            maximum_radius,
            include_bin_number,
        )
        if args is None:
            return results, None, None, None
        labels, pix, n, _, bins, _ = args
        return None, args, radial_boxes(labels, n), radial_outputs(len(pix), n, bins)

    kw = {"max_workers": max_workers, "pixels": pixels}
    prepared = map_images(prepare, grouped, **kw)
    tasks = [
        (g, lo, hi)
        for g, (_, args, boxes, _) in enumerate(prepared)
        if args is not None
        for lo, hi in itertools.pairwise(chunk_cuts(boxes[4], chunks))
    ]

    def measure(task):
        g, lo, hi = task
        _, (labels, pix, _, *options), boxes, out = prepared[g]
        radial_objects(labels, pix, boxes, lo, hi, *options, out)

    map_images(measure, tasks, **kw)

    def finish(g):
        results, args, _, out = prepared[g]
        if args is None:
            return results
        channels = [volumes[i][1] for i in grouped[g]]
        return _radial_finish(channels, args, out, include_bin_number)

    return map_images(finish, range(len(grouped)), **kw)


def _radial_prepare(
    labels_zyx, channels, scaled, bin_count, maximum_radius, include_bin_number
):
    """Validate the options and return ``(results, None)`` when no object needs the
    kernel, else ``(None, args)`` with ``args`` the inputs of :func:`radial_all`:
    ``(labels, pixels, n, scaled, bin_count, radius)``."""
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
        return [{name: numpy.zeros(0) for name in names} for _ in channels], None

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
                include_bin_number=include_bin_number,
            )
            for p in channels
        ], None
    # Per-channel (H, W) views, no (C, H, W) copy. numba has no float16, so widen it
    # exactly to float64 first (the kernel reads float64 either way); _pixel_tuple then
    # makes the channels one numba type (same-dtype views, or float64 copies for a
    # mixed batch), as the Zernike backend does.
    chans = [
        p[0].astype(numpy.float64) if p.dtype == numpy.float16 else p[0]
        for p in channels
    ]
    labels = numpy.ascontiguousarray(native(labels))
    return None, (labels, _pixel_tuple(chans), n, scaled, bin_count, radius)


def _radial_finish(channels, kernel_args, kernel_out, include_bin_number) -> list:
    """The ``(names, values)`` result of each channel image from the
    :func:`radial_all` inputs and outputs: objects the kernel flagged for the
    fallback, ``RadialCV`` and the feature layout."""
    labels, _, n, scaled, bin_count, radius = kernel_args
    frac_at_d, mean_frac, wedge_sums, wedge_counts, fallback = kernel_out
    names = _radial_names(scaled, bin_count, bool(include_bin_number))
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
            for c, p in enumerate(channels):
                pix = numpy.ascontiguousarray(p[0][sl], dtype=numpy.float64)
                (
                    frac_at_d[c, k],
                    mean_frac[c, k],
                    wedge_sums[c, k],
                    wedge_counts[c, k],
                ) = radial_object(m, pix, d_to_edge, scaled, bin_count, radius)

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
