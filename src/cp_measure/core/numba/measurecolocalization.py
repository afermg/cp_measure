"""Numba-backed colocalization with explicit numerical compatibility policies.

One grouped flatten and a fused per-object kernel handle float32/float64 images.
Percentage-threshold metrics opt into float16/32 promotion with precision="float64".
The default precision="input" preserves float32 threshold rounding and sums in
float64, as the NumPy reference and CellProfiler do.
Integer inputs of at most 16 bits are read as they are and each pixel is widened
exactly to float64 as the kernel groups it, with no float64 copy of the image.
Their float64 thresholds match the reference's. Their unweighted sums (Pearson
means, Manders, overlap/K) are exact, so equal the reference's, for objects of up
to 2**21 pixels; RWC's rank-weighted sums and larger objects agree to float64
rounding, as float64 images do. Wider integers,
float16 in input mode and wider floats use the reference, which sums in float64
too. Nonfinite overlap/K kernel results
use per-object reference evaluation to preserve its undefined-result conventions.
A zero channel yields NaN for overlap and its K coefficient, not a division error.

The public feature schema, label slots and per-object RWC scope are unchanged.
Overlap remains a direct API, not an extra default bulk feature. Costes keeps
NumPy's scale preparation and measures all objects in one compiled pass whose
sums reproduce NumPy's. There is no public combined dispatch; only the featurizer
fuses the families, through the private :func:`_featurize_pairs`.
"""

import functools
import inspect
import warnings

import numpy
from numpy.typing import NDArray
import scipy.stats

from cp_measure._precision import Precision, promote_float_pixels, validate_precision
from cp_measure.core import measurecolocalization as reference
from cp_measure.core._costes_compat import (
    CONSTANT_INPUT,
    _regression_line,
    _regression_stats,
)
from cp_measure.core.measurecolocalization import (
    F_CORRELATION_FORMAT,
    F_COSTES_FORMAT,
    F_K_FORMAT,
    F_MANDERS_FORMAT,
    F_OVERLAP_FORMAT,
    F_RWC_FORMAT,
    F_SLOPE_FORMAT,
    M_ACCURATE,
    M_FAST,
    M_FASTER,
)
from cp_measure.core.numba._colocalization import (
    channel_ranks,
    coloc_image,
    channel_stats,
    dense_ranks_grouped,
    object_set_ranks,
    object_set_ranks_grouped,
    pair_moments,
)
from cp_measure.core.numba._costes import (
    CONSTANT_CHANNEL,
    EMPTY_OBJECT,
    FEW_NONZERO,
    FEW_OR_NONFINITE,
    OUT_OF_RANGE,
    REPLAY,
    RESUME,
    SEARCHED,
    STEPS_DONE,
    STEPS_NOT_CONVERGED,
    ZERO_DENOMINATOR,
    _bisection_end,
    _bisection_steps,
    _canonicalize,
    _coefficients,
    _moment_totals,
    channel_entries,
    compat_label_count,
    compat_label_sums,
    compat_outside_unit,
    compat_regression,
    compat_search,
    compat_unit_float32,
    costes_faster_grouped,
    costes_faster_image,
    costes_linear_image,
    grid_steps,
)
from cp_measure.primitives._segment_numba import (
    gather_grouped,
    group_offsets,
    numpy_sum_chunk,
)
from cp_measure.primitives.parallel import _usable_cpus, map_images
from cp_measure.primitives.shapes import each_volume, is_batch, memory_key, native

# The reference's warning text for each undefined Costes status.
_UNDEFINED_REASONS = {
    EMPTY_OBJECT: "missing or empty object label",
    FEW_OR_NONFINITE: "fewer than three paired pixels or non-finite signal",
    FEW_NONZERO: "fewer than three nonzero paired pixels",
    CONSTANT_CHANNEL: "constant channel in the regression subset",
    ZERO_DENOMINATOR: "zero above-threshold intensity denominator",
}

# NumPy's default ufunc buffer size (``numpy.getbufsize()``).
_DEFAULT_BUFSIZE = 8192

# Pixel dtypes the fused kernel reproduces: float64, and float32 (widened exactly; its
# percentage thresholds keep NumPy's float32 rounding, see coloc_per_object).
_KERNEL_DTYPES = (numpy.dtype(numpy.float64), numpy.dtype(numpy.float32))
# Integer pixel dtypes the kernel reads directly, widening each value exactly to
# float64 as it groups the pixels (numba compiles a version per dtype). Their sums
# and products (|v| <= 2**16, squares <= 2**32) stay exact in float64 up to 2**21
# pixels per object, so they equal the reference's exact integer / float64 sums;
# beyond that, and for RWC's fractional weights, the serial kernel and NumPy's
# pairwise sums round differently.
# Wider integers can exceed float64's exact range and stay on the reference.
_KERNEL_INTEGER_DTYPES = tuple(
    numpy.dtype(t) for t in (numpy.uint8, numpy.int8, numpy.uint16, numpy.int16)
)


def _kernel_labels(masks):
    """Contiguous native integer labels, without copying them if they are."""
    # Numba requires native-endian labels; convert values, never reinterpret or
    # byteswap the caller's array in place.
    masks = numpy.ascontiguousarray(masks, dtype=masks.dtype.newbyteorder("="))
    return masks if masks.dtype.kind in "iu" else masks.astype(numpy.intp)


def _kernel_pixels(pixels):
    """Contiguous native pixels the kernel reads, without copying them if they are.

    Float32/float64 and the integer dtypes in ``_KERNEL_INTEGER_DTYPES`` keep their
    dtype: the kernel widens each value exactly to float64 as it groups the pixels,
    so no float64 copy of the image is made. Other dtypes are converted to float64.
    """
    dtype = pixels.dtype.newbyteorder("=")
    if dtype not in _KERNEL_DTYPES and dtype not in _KERNEL_INTEGER_DTYPES:
        dtype = numpy.dtype(numpy.float64)
    return numpy.ascontiguousarray(pixels, dtype=dtype)


def _run(
    masks_zyx,
    pixels_1_zyx,
    pixels_2_zyx,
    thr_frac,
    compute_rwc,
    compute_pearson=False,
    frac32=None,
    ranks=(None, None),
    chunk=0,
):
    """Group one ``(Z, Y, X)`` image triple and run the fused kernel, in one call.

    Returns the nine per-object arrays from ``coloc_per_object`` (empty when the
    image holds no objects).
    ``frac32`` is the float32 threshold fraction (:func:`_float32_fraction`), or
    ``None`` when NumPy keeps float32 thresholds in float64.
    ``ranks`` are the channels' precomputed RWC ranks (:func:`_channel_ranks`).
    ``chunk`` is ``numpy_sum_chunk()``, read by the caller on its own thread
    (``np.setbufsize`` is thread-local, so worker threads would read the default).
    """
    # Pearson's means use NumPy's pairwise summation (see coloc_per_object). A
    # Python float holds the float32 fraction exactly.
    return coloc_image(
        _kernel_labels(masks_zyx),
        _kernel_pixels(pixels_1_zyx),
        _kernel_pixels(pixels_2_zyx),
        thr_frac,
        compute_rwc,
        compute_pearson,
        chunk,
        0.0 if frac32 is None else float(frac32),
        frac32 is not None and pixels_1_zyx.dtype == numpy.float32,
        frac32 is not None and pixels_2_zyx.dtype == numpy.float32,
        *ranks,
    )


def _channel_ranks(mask, pixels):
    """One channel's RWC ranks over the object blocks of ``mask``, as ``_run``
    groups them."""
    return channel_ranks(_kernel_labels(mask), _kernel_pixels(pixels))


def _object_set_ranks(mask, pixels):
    """One channel's object-set RWC ranks (:func:`object_set_ranks`), grouped as
    ``_run`` groups them. Raises the reference's error for nonfinite pixels."""
    ranks, rmax, finite = object_set_ranks(_kernel_labels(mask), _kernel_pixels(pixels))
    if not finite:
        raise ValueError("object_set ranking requires finite foreground intensities")
    return ranks, rmax


def _kernel_dtype(dtype, precision):
    """The pixel dtype ``compute`` hands the kernel, without converting pixels."""
    dtype = dtype.newbyteorder("=")
    if precision == "float64" and dtype.kind == "f" and dtype.itemsize < 8:
        return numpy.dtype(numpy.float64)
    return dtype


def _integer_kernel_dtypes(threshold, precision, thresholded):
    """The integer pixel dtypes whose reference threshold the kernel reproduces.

    The reference thresholds an integer channel at ``(thr / 100) * max``. That is
    float64, as the kernel computes it, unless a float16/float32 NumPy ``thr`` in
    input mode makes NumPy round it to float32; those dtypes stay on the reference.
    """
    if not thresholded or precision == "float64":
        return frozenset(_KERNEL_INTEGER_DTYPES)
    return frozenset(
        dtype
        for dtype in _KERNEL_INTEGER_DTYPES
        if ((threshold / 100) * numpy.ones(1, dtype)).dtype == numpy.float64
    )


def _float32_fraction(threshold):
    """The reference's float32 threshold fraction, or ``None``.

    The reference thresholds a float32 channel at ``(thr / 100) * max``, which NumPy
    rounds to float32 unless the scalar type forces float64 (a ``numpy.float64``
    ``thr`` under NumPy 2). The same expression on a float32 one gives the fraction,
    rounded as NumPy rounds it for any ``thr`` type and NumPy version.
    """
    fraction = (threshold / 100) * numpy.ones(1, numpy.float32)
    return fraction[0] if fraction.dtype == numpy.float32 else None


def _featurize(
    pixels_1,
    pixels_2,
    masks,
    threshold,
    compute_rwc,
    build,
    ref,
    ref_ind=None,
    *,
    object_set=False,
    **kwargs,
):
    """Split the triple into per-image ``(Z, Y, X)`` views and map each through ``build``.

    ``build(result)`` picks one image's feature arrays from the kernel tuple. ``unwrap`` then collapses a single image to that
    dict, or returns the list for a batch — matching the numba intensity backend.
    ``object_set`` ranks RWC over each image's whole object set (CellProfiler's
    ``rank_scope="object_set"``) instead of per object.
    """
    precision = kwargs.get("precision", "input")
    validate_precision(precision)
    # Preserve historical scalar division in input mode, including NumPy 2's
    # float32 rounding. Only the opt-in mode widens before dividing.
    frac = (float(threshold) if precision == "float64" else threshold) / 100.0
    frac32 = _float32_fraction(threshold)
    integer_dtypes = _integer_kernel_dtypes(
        threshold, precision, ref is not reference.get_correlation_pearson
    )

    def kernel_ready(dtype):
        """Whether ``compute`` hands pixels of (native) ``dtype`` to the kernel."""
        return dtype in _KERNEL_DTYPES or dtype in integer_dtypes

    chunk = numpy_sum_chunk()  # on the calling thread: np.setbufsize is per thread
    # Views, no batch copy. each_volume checks that each image's labels and pixels
    # match in shape and rank before unchecked JIT indexing (no mask broadcasting).
    first, unwrap = each_volume(masks, pixels_1)
    second, _ = each_volume(masks, pixels_2)

    def compute(item):
        # One kernel call (the GIL is released): map_images runs batches on threads.
        (m, p1, p2), ranks = item
        # big-endian channels would otherwise miss the kernel dtypes
        p1, p2 = native(p1), native(p2)
        if ref is not reference.get_correlation_pearson:
            p1, p2 = (
                promote_float_pixels(p1, precision),
                promote_float_pixels(p2, precision),
            )
        if not (kernel_ready(p1.dtype) and kernel_ready(p2.dtype)):
            return m, p1, p2, None
        compute_pearson = ref is reference.get_correlation_pearson
        res = _run(m, p1, p2, frac, compute_rwc, compute_pearson, frac32, ranks, chunk)
        return m, p1, p2, res

    # Kwargs the single-object reference accepts (e.g. thr/precision); only used by
    # the per-object fallback, which only overlap needs (see finish).
    ind_params = set(inspect.signature(ref_ind).parameters) if ref_ind else set()

    def finish(staged):
        m, p1, p2, res = staged
        # Dtypes the kernel cannot handle go to the whole-image reference.
        if res is None:
            return ref(p1, p2, m, **kwargs)
        arrays = build(res)
        # The kernel's centred second moments reproduce the reference's for every
        # object, including the NaN of a degenerate object (zero variance / zero
        # signal is 0/0, as in numpy.cov and the Manders denominators), so Pearson,
        # Manders and RWC use the kernel result directly (ref_ind is None). An
        # earlier guard re-ran the reference whenever ANY object was non-finite,
        # which on real FOVs full of signal-less objects discarded the kernel work
        # for nearly every pair and made the batch serial. Only overlap passes a
        # ref_ind: each object with nonfinite overlap/K values is replayed through
        # the single-object reference to retain its undefined-result conventions,
        # including NaN for a zero channel's denominator (not a division error).
        if ref_ind is not None:
            bad = numpy.zeros(next(iter(arrays.values())).shape[0], dtype=bool)
            for values in arrays.values():
                bad |= ~numpy.isfinite(values)
            if bad.any():
                ind_kwargs = {k: v for k, v in kwargs.items() if k in ind_params}
                arrays = {key: numpy.array(values) for key, values in arrays.items()}
                for k in numpy.nonzero(bad)[0]:
                    obj = ref_ind(p1, p2, m == (k + 1), **ind_kwargs)
                    for key in arrays:
                        arrays[key][k] = obj[key]
        if kwargs.get("empty_intersection") == "object_set":
            reference._apply_empty_intersections(
                arrays, p1, p2, m, threshold, precision
            )
        return arrays

    items = [(m, p1, p2) for (m, p1, _), (_, p2, _) in zip(first, second)]
    ranks = [(None, None)] * len(items)
    # RWC's rank sort dominates it. In a batch of channel pairs each channel recurs
    # (once per pair it is in), so rank each (mask, channel) once, on threads, and
    # let every pair read the ranks. Ranks of the exactly widened float64 values
    # equal those of the input, so they are keyed on the caller's arrays, here on
    # the calling thread.
    # Object-set ranks span the image, so the kernel needs them even for one pair.
    if compute_rwc and (object_set or len(items) > 1):
        keys = [
            [(memory_key(m), memory_key(p)) for p in (p1, p2)] for m, p1, p2 in items
        ]
        channels = {}
        for (m, p1, p2), pair in zip(items, keys):
            for p, key in zip((p1, p2), pair):
                if kernel_ready(_kernel_dtype(p.dtype, precision)):
                    channels.setdefault(key, (m, p))
        unique = list(channels)
        rank = _object_set_ranks if object_set else _channel_ranks
        shared = dict(
            zip(
                unique,
                map_images(
                    lambda k: rank(*channels[k]),
                    unique,
                    pixels=sum(channels[k][0].size for k in unique),
                ),
            )
        )
        found = [tuple(shared.get(key) for key in pair) for pair in keys]
        ranks = [r if None not in r else (None, None) for r in found]
    staged = map_images(
        compute, list(zip(items, ranks)), pixels=sum(m.size for m, _, _ in items)
    )
    return unwrap([finish(s) for s in staged])


def get_correlation_pearson(
    pixels_1: NDArray[numpy.floating],
    pixels_2: NDArray[numpy.floating],
    masks: NDArray[numpy.integer],
) -> dict[str, NDArray[numpy.float64]] | list[dict[str, NDArray[numpy.float64]]]:
    """Per-object Pearson correlation and slope; see the NumPy API for details."""

    def build(res):
        return {F_CORRELATION_FORMAT: res[0], F_SLOPE_FORMAT: res[1]}

    return _featurize(
        pixels_1,
        pixels_2,
        masks,
        15,
        False,
        build,
        reference.get_correlation_pearson,
    )


def get_correlation_manders_fold(
    pixels_1: NDArray[numpy.floating],
    pixels_2: NDArray[numpy.floating],
    masks: NDArray[numpy.integer],
    thr: int = 15,
    *,
    precision: Precision = "input",
) -> dict[str, NDArray[numpy.float64]] | list[dict[str, NDArray[numpy.float64]]]:
    """Measure per-object Manders fold coefficients.

    ``precision="input"`` (default) keeps thresholds in the pixel dtype, as
    CellProfiler does, and sums in float64.
    ``"float64"`` widens float16 and float32 pixels before computing and applying
    thresholds. This can change which pixels pass the threshold; see the
    NumPy :func:`cp_measure.core.measurecolocalization.get_correlation_manders_fold` API.
    """

    def build(res):
        return {f"{F_MANDERS_FORMAT}_1": res[2], f"{F_MANDERS_FORMAT}_2": res[3]}

    return _featurize(
        pixels_1,
        pixels_2,
        masks,
        thr,
        False,
        build,
        reference.get_correlation_manders_fold,
        thr=thr,
        precision=precision,
    )


def get_correlation_rwc(
    pixels_1: NDArray[numpy.floating],
    pixels_2: NDArray[numpy.floating],
    masks: NDArray[numpy.integer],
    thr: int = 15,
    *,
    precision: Precision = "input",
    rank_scope: str = "object",
) -> dict[str, NDArray[numpy.float64]] | list[dict[str, NDArray[numpy.float64]]]:
    """Rank-weighted colocalization; both rank scopes run in the fused kernel.

    ``precision="input"`` (default) keeps thresholds in the pixel dtype, as
    CellProfiler does, and sums in float64.
    ``"float64"`` widens float16 and float32 pixels before computing and applying
    thresholds. This can change which pixels pass the threshold; see the
    NumPy :func:`cp_measure.core.measurecolocalization.get_correlation_rwc` API.
    """
    if rank_scope not in ("object", "object_set"):
        raise ValueError("rank_scope must be 'object' or 'object_set'")

    def build(res):
        return {f"{F_RWC_FORMAT}_1": res[7], f"{F_RWC_FORMAT}_2": res[8]}

    return _featurize(
        pixels_1,
        pixels_2,
        masks,
        thr,
        True,
        build,
        reference.get_correlation_rwc,
        object_set=rank_scope == "object_set",
        thr=thr,
        precision=precision,
        rank_scope=rank_scope,
    )


_PEARSON_NAMES = (F_CORRELATION_FORMAT, F_SLOPE_FORMAT)
_MANDERS_NAMES = (f"{F_MANDERS_FORMAT}_1", f"{F_MANDERS_FORMAT}_2")
_RWC_NAMES = (f"{F_RWC_FORMAT}_1", f"{F_RWC_FORMAT}_2")


def _featurize_pairs(
    pixels_1,
    pixels_2,
    masks,
    *,
    pearson: bool,
    manders_fold: bool,
    rwc: bool,
    thr: int = 15,
    precision: Precision = "input",
    rank_scope: str = "object",
    costes: dict | None = None,
) -> list[dict[str, dict | tuple]]:
    """Featurizer-only: Pearson, Manders fold, RWC and Costes of channel pairs.

    The batch is ``(B, Z, Y, X)`` arrays or lists of ``(Z, Y, X)`` images, as the
    featurizer passes them: one entry per (image, unordered channel pair), with
    float32 or float64 pixels (the featurizer measures other dtypes family by
    family, as their NumPy references emit warnings in that order). Each mask
    is grouped by object once and each of its channels gathered (and ranked) once;
    each pair then runs the fused kernel once for all enabled families. ``thr``,
    ``precision`` and ``rank_scope`` are Manders' and RWC's (the featurizer fuses
    them only when they agree). Returns, per entry, a dict mapping ``"pearson"``,
    ``"pearson_swapped"`` (the pair in the other order), ``"manders_fold"`` and
    ``"rwc"`` (the enabled ones) to their features as ``(names, (arrays))``, equal
    to the public functions'.
    ``costes`` (the keyword arguments of :func:`get_correlation_costes`, at its
    default Faster search, object scope and float64 precision) adds ``"costes"``:
    after the other families, each pair runs the Costes search on the shared grouped
    pixels.
    """
    validate_precision(precision)
    if rank_scope not in ("object", "object_set"):
        raise ValueError("rank_scope must be 'object' or 'object_set'")
    frac = (float(thr) if precision == "float64" else thr) / 100.0
    frac32 = _float32_fraction(thr)
    chunk = numpy_sum_chunk()  # on the calling thread: np.setbufsize is per thread
    object_set = rank_scope == "object_set"
    items = [
        (m, p1, p2)
        for (m, p1, _), (_, p2, _) in zip(
            each_volume(masks, pixels_1)[0], each_volume(masks, pixels_2)[0]
        )
    ]

    def compute_mask(group):
        labels = _kernel_labels(items[group[0]][0])
        offsets = group_offsets(labels)
        n = offsets.size - 1
        # Per-object ranks are below each object's pixel count: int32 halves them.
        rank_dtype = (
            numpy.int32 if numpy.diff(offsets).max(initial=0) < 2**31 else numpy.int64
        )
        no_ranks = numpy.zeros(0, rank_dtype), numpy.zeros(n, numpy.int64)
        grouped = {}  # caller channel -> (gathered values, stats, ranks)

        def channel(p, key):
            if key not in grouped:
                g = gather_grouped(labels, _kernel_pixels(p), offsets)
                stats = channel_stats(
                    g,
                    offsets,
                    frac,
                    pearson,  # Pearson's means use NumPy's pairwise summation
                    chunk,
                    0.0 if frac32 is None else float(frac32),
                    frac32 is not None and p.dtype == numpy.float32,
                )
                ranks = no_ranks
                if rwc and object_set:
                    *ranks, finite = object_set_ranks_grouped(g, n)
                    if not finite:
                        raise ValueError(
                            "object_set ranking requires finite foreground intensities"
                        )
                    ranks = tuple(ranks)
                elif rwc:
                    ranks = dense_ranks_grouped(
                        g, offsets, numpy.zeros(g.size, rank_dtype)
                    )
                grouped[key] = g, stats, ranks
            return grouped[key]

        out = []
        for i in group:
            m, c1, c2 = items[i]
            p1 = promote_float_pixels(native(c1), precision)
            p2 = promote_float_pixels(native(c2), precision)
            (g1, s1, r1), (g2, s2, r2) = (
                channel(p1, memory_key(c1)),
                channel(p2, memory_key(c2)),
            )
            features = {}
            out.append(features)
            if not (pearson or manders_fold or rwc):
                continue
            res = pair_moments(g1, g2, offsets, s1, s2, rwc, r1, r2)
            # (names, values) per family, the featurizer's form (see its _block).
            if pearson:
                features["pearson"] = _PEARSON_NAMES, (res[0], res[1])
                features["pearson_swapped"] = _PEARSON_NAMES, (res[6], res[7])
            if manders_fold:
                features["manders_fold"] = _MANDERS_NAMES, (res[2], res[3])
            if rwc:
                features["rwc"] = _RWC_NAMES, (res[4], res[5])
        if costes is not None:
            # Costes canonicalizes the grouped pixels in place (it snaps encoded
            # levels; idempotent), so it runs after the other families read them:
            # each channel once. A channel's first-channel grid entries are the same
            # for every pair it is first in, which arrive in a row (combinations
            # order), so only the current first channel's are kept.
            for g, _, _ in grouped.values():
                _canonicalize(g, float(scale))
            entries = {}
            no_entries = numpy.empty(0, numpy.int32)  # no grid (scale too large)
            for i, features in zip(group, out):
                _, c1, c2 = items[i]
                key = memory_key(c1)
                if steps.size and key not in entries:
                    entries = {
                        key: channel_entries(grouped[key][0], steps, float(scale))
                    }
                c_1, c_2, status, states, g1, g2 = costes_faster_grouped(
                    grouped[key][0],
                    grouped[memory_key(c2)][0],
                    offsets,
                    float(scale),
                    scipy_ties,
                    chunk,
                    steps,
                    entries.get(key, no_entries),
                )
                features["costes"] = (g1, g2, offsets, c_1, c_2, status, states, scale)
        return out

    if costes is not None:
        scipy_ties = costes.get("scipy_ties", False)
        # Checked on the calling thread, before any work, as the Costes call does.
        # Featurizer entries share one image dtype, hence one scale.
        scale = reference._costes_scale(
            items[0][1], items[0][2], costes.get("scale_max")
        )
        steps = grid_steps(float(scale))  # empty: no grid search at this scale
    by_mask: dict[tuple, list[int]] = {}
    for i, (m, _, _) in enumerate(items):
        by_mask.setdefault(memory_key(m), []).append(i)
    # Each mask's pairs (it recurs once per channel pair) are cut into consecutive
    # parts, each gathering its own channels, in proportion to the mask's share of
    # the batch's foreground: a mask broadcast over the batch, or one dense mask
    # among sparse ones, spreads over the threads instead of running as one task.
    # The pool hands out tasks in order, so the heaviest parts go first.
    cpus = _usable_cpus()
    fg = {k: numpy.count_nonzero(items[g[0]][0]) for k, g in by_mask.items()}
    total = sum(fg[k] * len(g) for k, g in by_mask.items()) or 1
    weighted = [
        (fg[k] * part.size, part.tolist())
        for k, group in by_mask.items()
        for part in numpy.array_split(
            group, min(len(group), max(1, round(cpus * fg[k] * len(group) / total)))
        )
    ]
    groups = [part for _, part in sorted(weighted, key=lambda w: -w[0])]
    results: list = [None] * len(items)
    outs = map_images(compute_mask, groups, pixels=sum(m.size for m, _, _ in items))
    for group, out in zip(groups, outs):
        for i, features in zip(group, out):
            results[i] = features
    if costes is not None:
        # Replays, errors and warnings in item order, as the Costes call emits them.
        for features in results:
            features["costes"] = _finish_costes(features["costes"], M_FASTER, chunk)
    return results


def get_correlation_overlap(
    pixels_1: NDArray[numpy.floating],
    pixels_2: NDArray[numpy.floating],
    masks: NDArray[numpy.integer],
    thr: int = 15,
    *,
    precision: Precision = "input",
    empty_intersection: str = "object",
) -> dict[str, NDArray[numpy.float64]] | list[dict[str, NDArray[numpy.float64]]]:
    """Measure per-object overlap and k1/k2 coefficients.

    For floating-point inputs, ``precision="input"`` (default) preserves
    historical arithmetic.
    ``"float64"`` widens float16 and float32 pixels before computing and applying
    thresholds. This can change which pixels pass the threshold; see the
    NumPy :func:`cp_measure.core.measurecolocalization.get_correlation_overlap` API.
    Integer and boolean inputs use their original values for thresholds and
    comparisons; selected pixels always widen to float64 before products and
    sums, regardless of ``precision``, to prevent integer overflow. Floating-point
    behavior is unchanged. ``empty_intersection="object_set"`` uses the NumPy
    API's empty-selection rule without replacing any selected object's result.
    """

    if empty_intersection not in ("object", "object_set"):
        raise ValueError("empty_intersection must be 'object' or 'object_set'")

    def build(res):
        return {
            F_OVERLAP_FORMAT: res[4],
            f"{F_K_FORMAT}_1": res[5],
            f"{F_K_FORMAT}_2": res[6],
        }

    return _featurize(
        pixels_1,
        pixels_2,
        masks,
        thr,
        False,
        build,
        reference.get_correlation_overlap,
        reference.get_correlation_overlap_ind,
        thr=thr,
        precision=precision,
        empty_intersection=empty_intersection,
    )


def _resume_bisection(g1, g2, lo, hi, scale, state, chunk):
    """Finish a bisection the kernel paused at an ambiguous step.

    The reference decides each ambiguous step (SciPy's last bits pick the side of
    r = 0, and SciPy emits its own warnings); the kernel runs the steps in between.
    Same result as replaying ``reference._costes_pair``, ``(c1, c2, reason)``, with
    one SciPy call per ambiguous step instead of one per step.
    """
    fi, si = g1[lo:hi], g2[lo:hi]
    a, b = float(state[6]), float(state[7])
    totals = _moment_totals(g1, g2, lo, hi)
    code = None
    while code != STEPS_DONE:
        # bisection_costes' update on Python floats, as the reference computes it.
        left, right, mid = (float(v) for v in state[:3])
        thr_fi = mid / scale
        selected = (fi < thr_fi) | (si < (a * thr_fi) + b)
        if numpy.count_nonzero(selected) <= 2:
            left = mid - 1
        else:
            r, _ = reference._costes_background_correlation(fi, si, selected)
            if r < 0:
                left = mid - 1
            elif r >= 0:
                right = mid + 1
                state[4] = mid
            # NaN (constant background) leaves the bounds unchanged, as in CP.
        state[3] = mid
        divisor = 6 / 5 if right - left > 6 else 2
        state[0], state[1], state[2] = left, right, ((right - left) // divisor) + left
        code = _bisection_steps(g1, g2, lo, hi, scale, state, totals, True)
        if code == STEPS_NOT_CONVERGED:
            return numpy.nan, numpy.nan, "bisection did not converge"
    thr1, thr2 = _bisection_end(scale, state)
    status, c1, c2 = _coefficients(
        g1,
        g2,
        lo,
        hi,
        thr1,
        thr2,
        numpy.empty((4, hi - lo)),
        chunk,
    )
    if status != SEARCHED:
        return numpy.nan, numpy.nan, _UNDEFINED_REASONS[status]
    return c1, c2, None


def get_correlation_costes(
    pixels_1: NDArray[numpy.number],
    pixels_2: NDArray[numpy.number],
    masks: NDArray[numpy.integer],
    fast_costes: str = M_FASTER,
    thr: int = 15,
    *,
    scale_max: int | None = None,
    scipy_ties: bool = False,
    precision: Precision = "float64",
    scope: str = "object",
    joint_cutoff: str = "strict",
) -> dict[str, NDArray[numpy.float64]] | list[dict[str, NDArray[numpy.float64]]]:
    """Costes coefficients using the current NumPy scale and warning contracts.

    ``fast_costes`` accepts the same search modes as the NumPy API: ``"Faster"``
    (default, bisection), ``"Accurate"`` (original descending search), and
    ``"Fast"`` (descending search that skips some candidates). In one measurement
    at ``scale_max=65535``, ``"Fast"`` took about 5 times and ``"Accurate"`` about
    10 times as long as ``"Faster"`` (see the measurement notes).

    Floats require an explicit acquisition ``scale_max``; same-dtype unsigned
    integers infer it. ``thr`` is retained but unused. One compiled pass measures
    all objects; its regression and coefficient sums reproduce NumPy's, so the
    same pixels count. Undefined results warn as the reference does, once per reason
    and image with the number of objects. With ``scipy_ties=True``, near-constant
    searches replay the reference for its diagnostics. See the NumPy API for details.

    The kernel decides every search step itself. When r is within rounding of a
    decision point (often exactly 0 on small integer-grid objects) or the subset is
    nearly constant, the NumPy backend's result depends on SciPy's last bits; there
    the two backends can differ (see the measurement notes). ``scipy_ties=True``
    asks SciPy for those steps, as the NumPy backend does, and also emits SciPy's
    near-constant warnings: the result is then bit-identical to the NumPy backend.

    ``scope="object"`` and float64 arithmetic remain the defaults.
    ``scope="image"`` fits thresholds over the whole image, including background.
    Independently, ``precision="input"`` selects historical input-precision
    arithmetic. Their combination with ``"Faster"`` (the CellProfiler recipe) runs
    compiled, one image per thread (:func:`_compat_image_costes`). Other
    combinations, and NumPy error policies that do not ignore underflow, use the
    shared serial reference path. See the NumPy API for its contract.
    """
    validate_precision(precision)
    reference._validate_joint_cutoff(joint_cutoff, scope, precision, fast_costes)
    if scope not in ("object", "image"):
        raise ValueError("scope must be 'object' or 'image'")
    if (
        precision == "input"
        and scope == "image"
        and fast_costes == M_FASTER
        # On validated pixels in [0, 1] the compiled search can only hide an
        # underflow: a zero covariance (division) is left to the reference, and the
        # final division runs under the caller's error policy.
        and numpy.geterr()["under"] == "ignore"
    ):
        return _compat_image_costes(pixels_1, pixels_2, masks, scale_max, joint_cutoff)
    if precision == "input" or scope == "image":
        return reference.get_correlation_costes(
            pixels_1,
            pixels_2,
            masks,
            fast_costes,
            thr,
            scale_max=scale_max,
            scipy_ties=scipy_ties,
            precision=precision,
            scope=scope,
            joint_cutoff=joint_cutoff,
        )
    if fast_costes not in (M_FASTER, M_FAST, M_ACCURATE):
        raise ValueError("Unknown Costes threshold-search mode")
    chunk = numpy_sum_chunk()  # on the calling thread: np.setbufsize is per thread

    def compute(item):
        # Per-image preparation and kernel work (the kernel releases the GIL):
        # map_images runs batches on threads, with no whole-batch float64 copy.
        (p1, p2, mask), offsets = item
        first, second = numpy.asarray(p1), numpy.asarray(p2)
        scale = reference._costes_scale(first, second, scale_max)
        # The kernel widens float32/float64 pixels itself; others convert here.
        first, second = (
            p if p.dtype in _KERNEL_DTYPES else reference._costes_float64(p, scale)
            for p in (first, second)
        )
        labels = numpy.asarray(mask)
        if labels.shape != first.shape or labels.dtype.kind not in "iu":
            raise ValueError(
                "Costes labels must be an integer array matching the images"
            )
        if labels.ndim not in (2, 3):
            raise ValueError(f"Costes expects 2D or 3D images, got {labels.ndim}D")
        if labels.ndim != 3:
            labels, first, second = labels[None], first[None], second[None]
        zyx = (_kernel_labels(labels), _kernel_pixels(first), _kernel_pixels(second))
        # One kernel call; the grouped pixels come back only for replays.
        states = None
        if fast_costes == M_FASTER:
            c1, c2, status, states, g1, g2, offsets = costes_faster_image(
                *zyx, offsets, float(scale), scipy_ties, chunk
            )
        else:
            accurate = fast_costes == M_ACCURATE
            c1, c2, status, g1, g2, offsets = costes_linear_image(
                *zyx, offsets, float(scale), accurate, scipy_ties, chunk
            )
        return g1, g2, offsets, c1, c2, status, states, scale

    # Single arrays keep their original rank, including singleton Z.
    if not is_batch(masks):
        return _finish_costes(
            compute(((pixels_1, pixels_2, masks), _NO_OFFSETS)), fast_costes, chunk
        )
    items = _costes_items(pixels_1, pixels_2, masks, scale_max)
    offsets = _mask_offsets([m for _, _, m in items])
    staged = map_images(
        compute, list(zip(items, offsets)), pixels=sum(m.size for _, _, m in items)
    )
    return [_finish_costes(s, fast_costes, chunk) for s in staged]


# Tells the kernels to compute a mask's object offsets themselves.
_NO_OFFSETS = numpy.empty(0, numpy.int64)


def _mask_offsets(masks):
    """Object offsets (:func:`group_offsets`) of each mask in a batch, computed once
    per mask: the featurizer passes the same mask view for every channel pair, and
    the label pass is a large share of grouping a pair. Masks the kernels reject get
    ``_NO_OFFSETS``, so the per-image checks raise for them as before."""
    distinct = {}
    for m in masks:
        distinct.setdefault(memory_key(m), m)

    def offsets(mask):
        labels = numpy.asarray(mask)
        if labels.dtype.kind not in "iu" or labels.ndim not in (2, 3):
            return _NO_OFFSETS
        return group_offsets(
            _kernel_labels(labels if labels.ndim == 3 else labels[None])
        )

    found = dict(
        zip(
            distinct,
            map_images(
                offsets,
                list(distinct.values()),
                pixels=sum(m.size for m in distinct.values()),
            ),
        )
    )
    return [found[memory_key(m)] for m in masks]


def _finish_costes(staged, fast_costes, chunk):
    """One image's Costes result from its kernel output: replays, errors and
    warnings on the calling thread, in object order, as the reference emits them."""
    g1, g2, offsets, c1, c2, status, states, scale = staged
    # Only flagged objects need Python.
    flagged = numpy.flatnonzero(status)
    codes = status[flagged]
    undefined = []  # (first object, reason, number of objects)
    replays = (codes == RESUME) | (codes == REPLAY)
    for k, code in zip(flagged[replays].tolist(), codes[replays].tolist()):
        lo, hi = offsets[k], offsets[k + 1]
        if code == RESUME:
            c1[k], c2[k], reason = _resume_bisection(
                g1, g2, lo, hi, scale, states[k], chunk
            )
        else:
            c1[k], c2[k], reason = reference._costes_pair(
                g1[lo:hi], g2[lo:hi], scale, fast_costes
            )
        if reason is not None:
            undefined.append((k, reason, 1))
    # The kernel stops at the first out-of-range object, so it is the last one.
    if codes.size and codes[-1] == OUT_OF_RANGE:
        raise ValueError("Costes expects normalized pixels in [0, 1]; check scale_max")
    found, first, count = numpy.unique(
        codes[~replays], return_index=True, return_counts=True
    )
    others = flagged[~replays]
    for code, i, n in zip(found.tolist(), first.tolist(), count.tolist()):
        undefined.append((others[i], _UNDEFINED_REASONS[code], n))
    counts = {}  # in the order the reasons first occur, as the reference
    for _, reason, n in sorted(undefined, key=lambda entry: entry[0]):
        counts[reason] = counts.get(reason, 0) + n
    reference._warn_undefined_costes(counts)
    return {f"{F_COSTES_FORMAT}_1": c1, f"{F_COSTES_FORMAT}_2": c2}


def _costes_items(pixels_1, pixels_2, masks, scale_max):
    """A batch's ``(pixels_1, pixels_2, labels)`` items, each at its original rank;
    a missing ``scale_max`` raises here, on the calling thread."""
    first, _ = each_volume(masks, pixels_1)
    second, _ = each_volume(masks, pixels_2)
    items = [
        tuple(x if ndim == 3 else x[0] for x in (p1, p2, m))
        for (m, p1, ndim), (_, p2, _) in zip(first, second)
    ]
    if scale_max is None:
        reference._costes_scale(items[0][0], items[0][1], scale_max)
    return items


def _compat_image_costes(pixels_1, pixels_2, masks, scale_max, joint_cutoff):
    """CellProfiler-compatible image-wide Faster Costes, one image per thread.

    Images the kernel cannot decide like the reference go to the reference, which
    also emits its warnings. Results, warnings and errors follow batch order.
    """
    if not is_batch(masks):
        shared = _compat_costes_shared(
            [pixels_1], [pixels_2], [[masks]], scale_max, joint_cutoff
        )
        return shared[0][0]()
    p1, p2, m = zip(*_costes_items(pixels_1, pixels_2, masks, scale_max))
    shared = _compat_costes_shared(p1, p2, [[x] for x in m], scale_max, joint_cutoff)
    return [finish() for (finish,) in shared]


def _compat_costes_shared(
    pixels_1, pixels_2, mask_lists, scale_max, joint_cutoff="strict"
):
    """:func:`_compat_image_costes` of several mask types per image pair: per pair,
    one function per mask in ``mask_lists[i]`` returning its ``{feature: values}``.

    The threshold search depends on the image pair alone, so it runs once per pair
    and only the per-label sums run per mask; each result equals the call with
    that mask alone. A mask's warnings, reference fallback and errors come when its
    function is called, so the featurizer keeps them in family order.
    """

    reference._validate_joint_cutoff(joint_cutoff, "image", "input", M_FASTER)

    def finish(item, sums):
        if isinstance(sums, Exception):
            raise sums
        if sums is None:
            return reference.get_correlation_costes(
                *item,
                M_FASTER,
                scale_max=scale_max,
                precision="input",
                scope="image",
                joint_cutoff=joint_cutoff,
            )
        num1, den1, num2, den2, joint, constant = sums
        # The reference's warnings: SciPy's for a constant search background, then
        # 0/0 for an object with no pixel above threshold, each once.
        with warnings.catch_warnings(record=True) as recorded:
            warnings.simplefilter("always", RuntimeWarning)
            if constant:
                warnings.warn(CONSTANT_INPUT, scipy.stats.ConstantInputWarning)
            if joint:
                c1, c2 = num1 / den1, num2 / den2
            else:
                c1, c2 = numpy.zeros(num1.size), numpy.zeros(num2.size)
        reference._reemit_warnings(recorded)
        return {f"{F_COSTES_FORMAT}_1": c1, f"{F_COSTES_FORMAT}_2": c2}

    items = list(zip(pixels_1, pixels_2, mask_lists))
    if numpy.geterr()["under"] != "ignore":  # see get_correlation_costes
        staged = [[None] * len(masks) for _, _, masks in items]
    else:
        if scale_max is None and items:  # raise here, on the calling thread
            reference._costes_scale(*map(numpy.asarray, items[0][:2]), None)
        # Pool threads sum with NumPy's default buffer size; before NumPy 2.3 a
        # custom one changes the regression, and np.setbufsize is not thread-safe.
        serial = numpy_sum_chunk() not in (0, _DEFAULT_BUFSIZE)

        def compute(item):
            try:
                return _compat_sums(*item, scale_max, joint_cutoff == "inclusive")
            except Exception as error:  # raised by finish, in batch order
                return [error] * len(item[2])

        staged = map_images(
            compute,
            items,
            max_workers=1 if serial else None,
            pixels=sum(numpy.size(p) for p in pixels_1),
        )
    return [
        [functools.partial(finish, (p1, p2, m), x) for m, x in zip(masks, sums)]
        for (p1, p2, masks), sums in zip(items, staged)
    ]


def _compat_unit_pixels(image, scale):
    """One channel's input-precision pixels (``reference._input_precision_pixels``),
    flattened, with the range check, in compiled code that releases the GIL."""
    image = native(image).ravel()
    if image.dtype.kind in "ui":
        image, outside = compat_unit_float32(image, numpy.float32(scale))
    else:
        outside = compat_outside_unit(image)
    if outside:
        raise ValueError(reference.OUTSIDE_UNIT)
    return image


def _compat_search(first, second, scale):
    """The image pair's ``(thr1, thr2, constant)``, or ``None`` for the reference.

    The line is fitted from the reference's own statistics, summed in its dtypes
    and order, so it is bit-identical.
    """
    f, s, nonzero, mean1, mean2, var1, var2, sum_var = compat_regression(
        first, second, numpy_sum_chunk()
    )
    # On valid pixels, only a zero covariance (or fewer than two nonzero pairs)
    # makes the reference's regression warn; leave those images to it.
    if nonzero < 2:
        return None
    # The kernel returns Python floats; the line needs the reference's scalar types.
    t1, t2 = first.dtype.type, second.dtype.type
    t12 = numpy.result_type(first, second).type
    moments = _regression_stats(t1(mean1), t2(mean2), t1(var1), t2(var2), t12(sum_var))
    if moments[-1] == 0:
        return None
    a, b = _regression_line(*moments)
    decided, *search = compat_search(
        f,
        s,
        float(a),
        float(b),
        float(scale),
        first.dtype.itemsize == 4,
        second.dtype.itemsize == 4,
    )
    return search if decided else None


def _compat_sums(pixels_1, pixels_2, masks, scale_max, inclusive):
    """Each mask's :func:`compat_label_sums` plus the search's ``constant`` flag,
    or ``None`` where the reference must measure it.

    The full-image passes run in compiled code that releases the GIL, so pool
    threads do not queue on it. Checks follow the reference's order for each mask.
    """
    checked = [
        reference._input_precision_arrays(pixels_1, pixels_2, m, scale_max, M_FASTER)
        for m in masks
    ]
    first, second, _, scale = checked[0]
    if any(x.dtype.kind == "f" and not x.dtype.isnative for x in (first, second)):
        return [None] * len(masks)  # NumPy sums byte-swapped floats in buffer chunks
    labels = [_kernel_labels(m).ravel() for _, _, m, _ in checked]
    counts = [compat_label_count(x) for x in labels]
    if min(counts) < 0:
        raise ValueError(reference.NEGATIVE_LABELS)
    first, second = (_compat_unit_pixels(x, scale) for x in (first, second))
    search = _compat_search(first, second, scale) if max(counts) else None
    if search is None:
        return [None] * len(masks)
    thr1, thr2, constant = search
    return [
        (*compat_label_sums(first, second, x, n, thr1, thr2, inclusive), constant)
        if n
        else None
        for x, n in zip(labels, counts)
    ]
