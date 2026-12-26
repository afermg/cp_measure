"""Relabel non-contiguous mask label IDs (gaps or arbitrary values) to contiguous
``1..N`` without mutating the caller's array, applied at the entry points. See
:func:`sanitize`.
"""

import functools
import inspect
from typing import Callable

import numpy
from numpy.typing import NDArray

# Argument names that hold the label image across the ``get_*`` functions.
_MASK_PARAMS = ("masks", "labels", "mask")


def sanitize_masks(
    masks: NDArray, *, skip_empty: bool = False
) -> tuple[NDArray, NDArray[numpy.integer]]:
    """Relabel positive labels to contiguous ``1..N``.

    Returns ``(clean, ids)`` where ``clean`` has labels ``1..N`` (the input is
    returned unchanged when already contiguous and neither bool nor uint64) and
    ``ids[i]`` is the original
    label of rank ``i + 1`` (int64, or uint64 for labels beyond int64). ``clean``
    is never bool or uint64, which NumPy's bincount refuses. Never mutates the
    input. With ``skip_empty=True``, an all-background mask returns an empty
    array instead of a full label image. Raises ``ValueError`` for non-integer
    (non-boolean) or negative labels.
    """
    if masks.dtype != bool and not numpy.issubdtype(masks.dtype, numpy.integer):
        raise ValueError(f"labels must be an integer array, got dtype {masks.dtype!r}")
    if masks.min(initial=0) < 0:
        raise ValueError("labels must be non-negative")
    mx = int(masks.max(initial=0))
    needs_signed = masks.dtype == bool or masks.dtype.type is numpy.uint64
    if mx == 0:
        if skip_empty:
            return numpy.empty(0, dtype=numpy.intp), numpy.empty(0, dtype=numpy.int64)
        clean = masks.astype(numpy.intp) if needs_signed else masks
        return clean, numpy.empty(0, dtype=numpy.int64)
    # A presence table is faster than unique but needs a bounded range; fall back
    # for huge labels. Setting flags by label holds the GIL far shorter than bincount.
    small = mx <= masks.size
    from cp_measure import _ACCELERATOR

    if (
        _ACCELERATOR == "numba"
        and small
        and masks.dtype != bool
        and masks.dtype.isnative
    ):
        # One GIL-free kernel marks, ranks and rewrites; it writes nothing
        # when the labels are already 1..N.
        from cp_measure.primitives._segment_numba import relabel_by_table

        out = numpy.empty(masks.size, dtype=masks.dtype)
        ids, written = relabel_by_table(masks.ravel(), mx, out)
        clean = out.reshape(masks.shape) if written else masks
    else:
        clean, ids = _relabel_numpy(masks, mx, small)
    if needs_signed:
        # downstream bincounts refuse both; labels are now <= N, which fits intp
        clean = clean.astype(numpy.intp)
    return clean, ids


def _relabel_numpy(
    masks: NDArray, mx: int, small: bool
) -> tuple[NDArray, NDArray[numpy.integer]]:
    """:func:`sanitize_masks` without numba, for non-native byte order and for
    labels too large for a table of ``mx + 1`` entries."""
    if small:
        flat = masks.ravel().astype(numpy.intp, copy=False)
        present = numpy.zeros(mx + 1, dtype=bool)
        present[flat] = True
        ids = numpy.flatnonzero(present)
    else:
        foreground = masks > 0
        ids = numpy.unique(masks[foreground])
    id_dtype = numpy.uint64 if mx >= 2**63 else numpy.int64
    ids = ids[ids > 0].astype(id_dtype, copy=False)
    if ids.size == mx:
        return masks, ids  # already 1..N: no copy
    # One gather into a new array of the input's dtype in native byte order:
    # through a table of new labels when the ids fit one, else by a binary
    # search of each foreground pixel among the sorted ids.
    dtype = masks.dtype.newbyteorder("=")
    if small:
        table = numpy.zeros(mx + 1, dtype=dtype)
        table[ids] = numpy.arange(1, ids.size + 1)
        return table[masks], ids
    clean = numpy.zeros(masks.shape, dtype=dtype)
    clean[foreground] = numpy.searchsorted(ids, masks[foreground]) + 1
    return clean, ids


def _sanitize_arg(masks: NDArray | list | tuple) -> list[NDArray] | NDArray:
    """Relabel one image, or every image of a batch.

    A batch is a list/tuple of images or a 4D ``(B, Z, Y, X)`` array (3D is a
    single volume — the convention :func:`cp_measure.primitives.shapes.each_volume`
    uses). Each image is relabelled on its own, because results are per image:
    relabelling a batch as a whole would leave an image whose labels start above
    1, and the measurements index their output by label. Dense input is returned
    unchanged, so an already-clean batch costs one pass per image and no copy.

    The return mirrors the input shape rather than a single type: a ``list`` for
    a list/tuple batch, a stacked 4D array for a 4D batch (the input untouched
    when already clean), and a single array otherwise.
    """
    if isinstance(masks, (list, tuple)):
        return [sanitize_masks(m)[0] for m in masks]
    if numpy.ndim(masks) == 4:
        images = list(masks)  # views, no copy
        clean = [sanitize_masks(m)[0] for m in images]
        if all(c is m for c, m in zip(clean, images)):
            return masks
        return numpy.stack(clean)
    return sanitize_masks(masks)[0]


def sanitize(func: Callable) -> Callable:
    """Wrap a ``get_*`` function to relabel its label argument (named in
    :data:`_MASK_PARAMS`) to ``1..N`` before the call — per image when the
    argument is a batch (see :func:`_sanitize_arg`); functions with no such
    argument are returned unchanged. Use this only to call a raw measurement
    function directly with gapped IDs — the entry points already sanitize.
    """
    sig = inspect.signature(func)
    params = [name for name in _MASK_PARAMS if name in sig.parameters]
    if not params:
        return func

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        bound = sig.bind(*args, **kwargs)
        # A deprecated alias (numba granularity's ``masks``) may stand in for it.
        for name in params:
            if bound.arguments.get(name) is not None:
                bound.arguments[name] = _sanitize_arg(bound.arguments[name])
        return func(*bound.args, **bound.kwargs)

    return wrapper
