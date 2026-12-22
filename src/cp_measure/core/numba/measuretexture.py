"""Numba-accelerated MeasureTexture (Haralick) backend.

Drop-in for :func:`cp_measure.core.measuretexture.get_texture`, which documents
what the measurement is. This backend computes the co-occurrence matrices and
features with one fused Numba kernel per object,
:func:`cp_measure.core.numba._texture.haralick_object`.

Host preparation and output packing are the numpy backend's ``_prep_levels``/``_haralick_block``,
so both backends resolve dimensionality and name their features identically.
Values agree with mahotas to ~1e-5 relative — see ``_texture`` for the two
expressions where they differ, and why.
"""

import numpy
from numpy.typing import NDArray

from cp_measure.core.measuretexture import (
    _empty_pair_value,
    _haralick_block,
    _prep_levels,
)
from cp_measure.core.numba._texture import DELTAS_2D, DELTAS_3D, haralick_all
from cp_measure.primitives.parallel import map_images
from cp_measure.primitives.shapes import _reject_ragged, feature_dicts, native


def get_texture(
    masks: NDArray[numpy.integer],
    pixels: NDArray[numpy.floating],
    scale: int = 3,
    gray_levels: int = 256,
    empty_pair_policy: str = "nan",
) -> dict[str, NDArray[numpy.floating]] | list[dict[str, NDArray[numpy.floating]]]:
    """Haralick texture features per object; a single image/volume, or a batch.

    Each image is 2D ``(Y, X)`` or 3D ``(Z, Y, X)``, mask and pixels the same
    shape, as in the numpy backend. A batch is a list/tuple of such images or a
    4D ``(B, Z, Y, X)`` array, and yields one result dict per image — matching
    the ``each_volume`` convention that 3D is a single volume, never a batch. Images
    are measured as given rather than
    normalised to ``(Z, Y, X)`` first: the direction count follows
    ``pixels.ndim``, and normalising would make a 2D image indistinguishable from
    a single-slice volume. If any direction has no nonzero pairs, the whole
    object's texture is NaN; set ``empty_pair_policy="zero"`` for CellProfiler
    reporting. Missing labels are not measured.
    """
    return feature_dicts(
        _texture_blocks(masks, pixels, scale, gray_levels, empty_pair_policy)
    )


def _texture_blocks(masks, pixels, scale=3, gray_levels=256, empty_pair_policy="nan"):
    """:func:`get_texture` before the dict step: ``(names, (features, objects)
    array)`` per image (the featurizer's form), a list for a batch."""
    empty_value = _empty_pair_value(empty_pair_policy)
    masks_batched = isinstance(masks, (list, tuple)) or numpy.ndim(masks) == 4
    pixels_batched = isinstance(pixels, (list, tuple)) or numpy.ndim(pixels) == 4
    if masks_batched != pixels_batched:
        raise ValueError("masks and pixels must both be batches, or both single images")
    if not masks_batched:
        return _texture_image(masks, pixels, scale, gray_levels, empty_value)
    # A list/tuple batch must be equal-shape, as ``each_volume`` requires. Its images
    # are measured as views at the batch's common dtype (what stacking gave), cast
    # per image on its worker: stacking copied every image on the calling thread.
    if isinstance(masks, (list, tuple)):
        _reject_ragged([numpy.shape(m) for m in masks], "masks")
    if isinstance(pixels, (list, tuple)):
        _reject_ragged([numpy.shape(p) for p in pixels], "pixels")
    if len(masks) != len(pixels):
        raise ValueError(
            f"batch size mismatch: {len(masks)} masks vs {len(pixels)} images"
        )
    if len(masks) == 0:
        raise ValueError("a batch must contain at least one image")
    mask_dtype = numpy.result_type(*(numpy.asarray(m).dtype for m in masks))
    pixel_dtype = numpy.result_type(*(numpy.asarray(p).dtype for p in pixels))

    def one(item):
        mask, image = item
        return _texture_image(
            numpy.asarray(mask).astype(mask_dtype, copy=False),
            numpy.asarray(image).astype(pixel_dtype, copy=False),
            scale,
            gray_levels,
            empty_value,
        )

    # Images are independent and the Haralick kernel releases the GIL, so
    # map_images runs a batch on threads.
    return map_images(
        one,
        list(zip(masks, pixels)),
        pixels=sum(numpy.size(m) for m in masks),
    )


def _texture_image(
    masks: NDArray[numpy.integer],
    pixels: NDArray[numpy.floating],
    scale: int,
    gray_levels: int,
    empty_value: float,
) -> tuple[tuple[str, ...], NDArray[numpy.floating]]:
    levels, n_directions = _prep_levels(masks, pixels, scale, gray_levels)
    deltas = DELTAS_2D if n_directions == 4 else DELTAS_3D
    offsets = numpy.ascontiguousarray(scale * deltas)
    labels = native(masks)
    if labels.ndim == 2:  # the kernel always takes (Z, Y, X)
        labels, levels = labels[numpy.newaxis], levels[numpy.newaxis]
    features = haralick_all(
        numpy.ascontiguousarray(labels),
        numpy.ascontiguousarray(levels),
        offsets,
        empty_value,
    )
    return _haralick_block(features, scale, gray_levels)
