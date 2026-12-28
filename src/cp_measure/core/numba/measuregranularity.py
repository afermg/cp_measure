"""Numba-accelerated granularity backend (2D and 3D).

Mirrors :func:`cp_measure.core.measuregranularity.get_granularity` but swaps the
skimage morphology (background opening, per-iteration disk(1) erosion, geodesic
reconstruction) for the bit-exact numba kernels in :mod:`._granularity`, and the
16 ``scipy.ndimage.mean`` calls (each on a full-resolution order-1 upsample of the
reconstructed image) for per-object sums of fixed bilinear weights: one pass over
the mask (:func:`._granularity.readback_tables`) sums each object's corner weights
on a block over its bounding box in the working grid, and each spectrum step then
reads only those blocks (:func:`._granularity.readback_sums`). This matches the
upsample-then-mean to floating-point summation order (~1e-12 absolute on the
spectrum, inside this backend's ``rtol=1e-7, atol=1e-10`` contract), and is
bit-exact when no resampling is needed. ``readback="direct"`` instead keeps the
steps and interpolates every object pixel of every step in the image dtype, bit
for bit the upsample-then-mean
(:func:`._granularity.granularity_spectrum_direct_2d`). The three one-off grid
resamples (subsample / background) run in numba too, bit-exact with ``map_coordinates``
order 1 (:func:`._granularity.bilinear_resample_2d` and
:func:`._granularity.trilinear_resample_3d`), so each image or volume is three
GIL-free kernel calls.

A batch is read as one ``(Z, Y, X)`` view per image, and a single image is a batch
of one (see :func:`cp_measure.primitives.shapes.each_volume`). Each
2D image runs the numba 2D path, and a 3D volume (including singleton Z, as in
NumPy) the same scheme in 3D: ``ball`` footprints, 6-connectivity and trilinear
per-object means that follow the baseline's 3D upsample voxel by voxel
(:func:`_granularity_3d`).
"""

import functools
import warnings
from typing import Literal

import numpy
from numpy.typing import NDArray

from cp_measure._precision import Precision, promote_float_pixels, validate_precision
from cp_measure.core.measuregranularity import (
    Readback,
    Resampling,
    _check_readback,
    _check_resampling,
    _resampling_geometry,
    get_granularity as numpy_granularity,
)
from cp_measure.core.numba._granularity import (
    bilinear_resample_2d,
    granularity_spectrum_2d,
    granularity_spectrum_direct_2d,
    label_sums,
    spectrum_steps_2d,
    spectrum_sums_2d,
    _spectrum_values,
    granularity_spectrum_3d,
    readback_tables,
    subtract_background_2d,
    subtract_background_3d,
    trilinear_resample_3d,
)
from cp_measure.primitives.parallel import map_images
from cp_measure.primitives.shapes import each_volume, feature_dict, memory_key, native


def get_granularity(
    mask=None,
    pixels=None,
    subsample_size: float = 0.25,
    image_sample_size: float = 0.25,
    element_size: int = 10,
    granular_spectrum_length: int = 16,
    *,
    precision: Precision = "input",
    max_workers: int | None = None,
    zero_signal_policy: Literal["nan", "epsilon_floor"] = "nan",
    resampling: Resampling = "exact",
    readback: Readback = "optimized",
    masks=None,
):
    """Granularity spectrum per object; accepts a single image/volume or a batch.

    Returns a single ``{Granularity_k: array}`` dict for a lone 2D image or 3D
    volume, or a list of such dicts for a batch (4D ``(B,Z,Y,X)`` array or a list
    of same-shaped images). Ragged batches are rejected by the shared normalizer.
    Batch images should share one dtype: a same-dtype batch gives the same values
    as measuring each image separately. Mixed-dtype lists are not checked and their
    results are not guaranteed (they are currently measured at the common dtype).
    These raw/bulk shapes are distinct from the featurizer's explicit batch and
    channel axes. Output arrays are indexed densely by label ``1..max(mask)``.
    ``precision="input"`` retains the pre-policy mixed-precision path;
    ``"float64"`` widens float16/32 before resampling/background operations.
    A batch runs on a thread pool; ``max_workers`` caps it (default: the CPUs
    this process may use), e.g. when nesting under an outer parallel map.
    Objects without signal (raw mean intensity <= float64 eps) get NaN;
    ``zero_signal_policy="epsilon_floor"`` restores CellProfiler's eps floor (#132).
    ``resampling="exact"`` maps pixel ``i`` back to subsampled coordinate
    ``i * subsample_size``, so moving an object and its surroundings by a multiple
    of ``1 / (subsample_size * image_sample_size)`` pixels keeps its values;
    ``"cellprofiler"`` maps pixel ``n - 1`` onto ``n * subsample_size - 1`` as
    CellProfiler 4.2.8 does, exactly so when both sizes are ``1 / m`` (see the
    NumPy backend).
    ``readback="direct"`` restores every spectrum step to the image's size in
    the image dtype before the per-object means, as the NumPy backend does and
    with its values bit for bit (:func:`_direct_readback`); a volume is measured
    by the NumPy backend.
    ``masks`` is a deprecated alias of ``mask``, as the NumPy backend names it.
    """
    if masks is not None:
        if mask is not None:
            raise TypeError("get_granularity() got both mask and masks")
        warnings.warn(
            "get_granularity(masks=...) is deprecated, use mask=...",
            FutureWarning,
            stacklevel=2,
        )
        mask = masks
    if mask is None or pixels is None:
        raise TypeError("get_granularity() requires mask and pixels")
    if zero_signal_policy not in ("nan", "epsilon_floor"):
        raise ValueError("zero_signal_policy must be 'nan' or 'epsilon_floor'")
    epsilon_floor = zero_signal_policy == "epsilon_floor"
    validate_precision(precision)
    _check_readback(readback)
    _check_resampling(resampling)
    # Python floats: a NumPy float32 size would keep ``n * size`` and the
    # resampling coordinates in float32 (NEP 50).
    subsample_size, image_sample_size = float(subsample_size), float(image_sample_size)
    is_sequence = isinstance(mask, (list, tuple))
    # The kernels index the pixels with the mask's geometry: reject mismatches.
    pairs = zip(mask, pixels) if is_sequence else [(mask, pixels)]
    if any(numpy.shape(m) != numpy.shape(p) for m, p in pairs):
        raise ValueError("labels and pixels must have matching shapes and rank")
    # Views of the caller's images: no whole-batch copy (stacking a featurizer
    # batch copied every image and channel on the calling thread).
    volumes, unwrap = each_volume(mask, pixels)
    # A mixed-dtype batch is measured at its common dtype, as when it was stacked;
    # each image is cast on its own worker thread.
    dtype = numpy.result_type(*(image.dtype for _, image, _ in volumes))
    pixel_count = sum(mask.size for mask, _, _ in volumes)
    direct = _direct_readback(readback, subsample_size)
    if readback == "direct" and volumes[0][2] == 3:

        def reference(volume):
            labels, image, _ = volume
            return numpy_granularity(
                labels,
                image.astype(dtype, copy=False),
                subsample_size,
                image_sample_size,
                element_size,
                granular_spectrum_length,
                precision=precision,
                zero_signal_policy=zero_signal_policy,
                resampling=resampling,
                readback=readback,
            )

        return unwrap(
            map_images(reference, volumes, max_workers=max_workers, pixels=pixel_count)
        )
    # The readback tables depend only on the mask, so items that view one mask (the
    # featurizer passes one mask per channel) share them; they are built on threads.
    keys = [memory_key(mask) for mask, _, _ in volumes]
    first = {key: i for i, key in reversed(list(enumerate(keys)))}

    def build_readback(i):
        mask, _, ndim = volumes[i]
        return _readback(
            mask[0] if ndim == 2 else mask,
            subsample_size,
            image_sample_size,
            resampling,
            direct,
        )

    built = map_images(
        build_readback,
        list(first.values()),
        max_workers=max_workers,
        pixels=pixel_count * len(first) // len(volumes),
    )
    readbacks = dict(zip(first, built))

    def one(i):
        mask_zyx, pixels_zyx, ndim = volumes[i]
        return _granularity_one(
            mask_zyx,
            pixels_zyx.astype(dtype, copy=False),
            subsample_size,
            image_sample_size,
            element_size,
            granular_spectrum_length,
            precision=precision,
            spatial_ndim=ndim,
            readback=readbacks[keys[i]],
            epsilon_floor=epsilon_floor,
            resampling=resampling,
            direct=direct,
        )

    # Images are independent; map_images runs a batch on a thread pool (the
    # granularity kernels release the GIL) and a single image serially.
    return unwrap(
        map_images(
            one, range(len(volumes)), max_workers=max_workers, pixels=pixel_count
        )
    )


def _granularity_one(
    mask_zyx,
    pixels_zyx,
    subsample_size,
    image_sample_size,
    element_size,
    ng,
    *,
    spatial_ndim,
    precision: Precision = "input",
    readback=None,
    epsilon_floor: bool = False,
    resampling: Resampling = "exact",
    direct: bool = False,
):
    """Preserve original spatial rank, including singleton-Z volumes (NumPy 3D)."""
    pixels_zyx = _measured_pixels(pixels_zyx, precision)
    if spatial_ndim == 2:
        return _granularity_2d(
            mask_zyx[0],
            pixels_zyx[0],
            subsample_size,
            image_sample_size,
            element_size,
            ng,
            readback,
            epsilon_floor,
            resampling,
            direct,
        )
    return _granularity_3d(
        mask_zyx,
        pixels_zyx,
        subsample_size,
        image_sample_size,
        element_size,
        ng,
        readback,
        epsilon_floor,
        resampling,
    )


def _measured_pixels(pixels, precision: Precision):
    """The pixels in the dtype the spectrum is measured in."""
    # Per image, before interpolation and background operations; no batch-wide
    # float64 copy and no changes to labels or dimensional dispatch.
    pixels = promote_float_pixels(native(pixels), precision)
    # Integer images are measured as their exact float64 values: the float-dtype
    # handling below (#123) would otherwise subtract the background in the integer
    # dtype, which wraps around (or rounds) where it exceeds a pixel.
    if pixels.dtype.kind in "biu":
        pixels = pixels.astype(numpy.float64)
    return pixels


def _granularity_2d(
    orig_mask: NDArray[numpy.integer],
    orig_pixels: NDArray[numpy.floating],
    subsample_size: float,
    image_sample_size: float,
    element_size: int,
    ng: int,
    readback=None,
    epsilon_floor: bool = False,
    resampling: Resampling = "exact",
    direct: bool = False,
) -> dict[str, NDArray[numpy.floating]]:
    """:func:`_granularity_2d_masks` of one mask."""
    if readback is None:
        readback = _readback(
            orig_mask, subsample_size, image_sample_size, resampling, direct
        )
    return feature_dict(
        _granularity_2d_masks(
            [orig_mask],
            orig_pixels,
            subsample_size,
            image_sample_size,
            element_size,
            ng,
            [readback],
            epsilon_floor,
            resampling,
            direct,
        )[0]
    )


def _check_resample_dtype(pixels, subsample_size, image_sample_size):
    if (subsample_size < 1 or image_sample_size < 1) and pixels.dtype not in (
        numpy.float32,
        numpy.float64,
    ):
        # scipy's map_coordinates error, which the baseline raises here (float16)
        raise RuntimeError("data type not supported")


def _working_image_2d(
    orig_pixels, geometry, subsample_size, image_sample_size, element_size
):
    """The 2D spectrum's working image: the subsampled image minus its background.
    It depends only on the image, not on the mask. ``geometry`` is the
    :func:`~cp_measure.core.measuregranularity._resampling_geometry` of the image."""
    new_shape, _, back_shape, _, back_scales, clamp = geometry
    # 1. Subsample image (bit-exact with the baseline's order-1 map_coordinates).
    # The baseline also resamples the mask here but never reads it (the spectrum
    # loop uses orig_mask), so we skip that dead order-0 resample.
    if subsample_size < 1:
        pixels = bilinear_resample_2d(
            orig_pixels,
            new_shape[0],
            new_shape[1],
            subsample_size,
            subsample_size,
            True,
            clamp,
        )
    else:
        pixels = orig_pixels

    # 2. Background subtraction via greyscale disk opening, on the baseline's
    # background grid. The whole step stays in the input dtype, as the NumPy
    # opening does: promoting it changes float32 rounding (#123). The baseline's
    # background mask is all ones, so its masked re-zeroing is a no-op.
    pixels = subtract_background_2d(
        pixels,
        element_size,
        image_sample_size,
        *back_shape,
        *back_scales,
        clamp,
    )

    return pixels


def _granularity_2d_masks(
    orig_masks,
    orig_pixels,
    subsample_size,
    image_sample_size,
    element_size,
    ng,
    readbacks,
    epsilon_floor=False,
    resampling="exact",
    direct=False,
):
    """Granularity spectra of one 2D image for several masks, one result per mask:
    ``(names, (ng, objects) array)``, or a dict for an image too small to
    resample. The working image and its spectrum steps depend only on the image,
    so they are computed once, and every step is read back for all masks in one
    pass over their concatenated readback tables (labels offset per mask). Each
    label's sums run in the same order, so each result equals measuring that mask
    alone. ``readbacks`` are the masks' :func:`_readback` results. With ``direct``
    (:func:`_direct_readback`) the steps are kept and each mask reads them back
    pixel by pixel."""
    # Shapes as Python numbers: under a batch, every small NumPy call on the
    # calling thread waits for the GIL.
    geometry = _resampling_geometry(
        orig_pixels.shape, subsample_size, image_sample_size, resampling
    )
    if geometry is None or not numpy.isfinite(orig_pixels).all():
        # Match the baseline's undefined-spectrum contract before resampling or
        # padding an empty/single-sample axis (issue #90), and for a non-finite
        # pixel, which background removal and reconstruction spread image-wide.
        return [
            {
                f"Granularity_{g}": numpy.full(
                    int(mask.max()) if mask.size else 0, numpy.nan
                )
                for g in range(1, ng + 1)
            }
            for mask in orig_masks
        ]
    if orig_pixels.dtype == numpy.float16 and subsample_size >= 1:
        orig_pixels = orig_pixels.astype(numpy.float64)
    _check_resample_dtype(orig_pixels, subsample_size, image_sample_size)
    present = [i for i, rb in enumerate(readbacks) if rb is not None]
    spectra = {}
    if present:
        pixels = _working_image_2d(
            orig_pixels, geometry, subsample_size, image_sample_size, element_size
        )
    if present and direct:
        # 3. Spectrum steps, then one pass per mask that restores them to the
        # image's size and dtype under its objects, as the baseline does
        steps = spectrum_steps_2d(pixels, ng)
        _, scales, _, _, _, clamp = geometry
        for i in present:
            spectra[i] = granularity_spectrum_direct_2d(
                steps, *readbacks[i], orig_pixels, *scales, clamp, epsilon_floor
            )
    elif len(present) == 1:
        # 3. Spectrum: disk(1) erosion + cascaded reconstruction and the per-object
        # readback (dense labels 1..max, like the baseline), all in one kernel call
        mask, counts, tables = readbacks[present[0]]
        spectra[present[0]] = granularity_spectrum_2d(
            pixels, ng, mask, orig_pixels, counts, *tables, epsilon_floor
        )
    elif present:
        tables = [readbacks[i][2] for i in present]
        nnz = numpy.cumsum([0] + [cells.size for _, cells, _ in tables])
        bases = numpy.cumsum([0] + [starts.size - 1 for starts, _, _ in tables])
        steps = spectrum_sums_2d(
            pixels,
            ng,
            numpy.concatenate(
                [starts[:-1] + n for (starts, _, _), n in zip(tables, nnz)] + [nnz[-1:]]
            ).astype(numpy.int64, copy=False),
            numpy.concatenate([cells for _, cells, _ in tables]),
            numpy.concatenate([values for _, _, values in tables]),
        )
        for i, lo, hi in zip(present, bases[:-1], bases[1:]):
            spectra[i] = _spectrum_values(
                label_sums(readbacks[i][0], orig_pixels, hi - lo - 1),
                numpy.ascontiguousarray(steps[:, lo:hi]),
                readbacks[i][1],
                epsilon_floor,
            )
    # no objects -> the baseline returns empty arrays
    names = _granularity_names(ng)
    return [
        (names, spectra[i] if i in spectra else numpy.zeros((len(names), 0)))
        for i in range(len(readbacks))
    ]


@functools.cache
def _granularity_names(ng: int) -> tuple[str, ...]:
    return tuple(f"Granularity_{g}" for g in range(1, ng + 1))


def _granularity_shared(
    masks,
    pixels,
    subsample_size: float = 0.25,
    image_sample_size: float = 0.25,
    element_size: int = 10,
    granular_spectrum_length: int = 16,
    *,
    precision: Precision = "input",
    max_workers: int | None = None,
    zero_signal_policy: Literal["nan", "epsilon_floor"] = "nan",
    resampling: Resampling = "exact",
    readback: Readback = "optimized",
):
    """Featurizer-only: :func:`get_granularity` of 2D images, each measured with
    several masks. ``masks[i]`` is the list of masks of ``pixels[i]``; entries
    whose masks are the same arrays (the channels of one image) share their
    readback tables. Returns, per entry, one result per mask as
    :func:`_granularity_2d_masks` gives it, equal to :func:`get_granularity` of
    that mask and image; the image-only work (subsample, background, spectrum
    steps) runs once per entry instead of once per mask.
    """
    if zero_signal_policy not in ("nan", "epsilon_floor"):
        raise ValueError("zero_signal_policy must be 'nan' or 'epsilon_floor'")
    validate_precision(precision)
    _check_readback(readback)
    _check_resampling(resampling)
    # Python floats: a NumPy float32 size would keep ``n * size`` and the
    # resampling coordinates in float32 (NEP 50).
    subsample_size, image_sample_size = float(subsample_size), float(image_sample_size)
    direct = _direct_readback(readback, subsample_size)
    distinct: dict[tuple, numpy.ndarray] = {}
    for entry in masks:
        for mask in entry:
            distinct.setdefault(memory_key(mask), mask)
    keys = list(distinct)
    readbacks = dict(
        zip(
            keys,
            map_images(
                lambda k: _readback(
                    distinct[k], subsample_size, image_sample_size, resampling, direct
                ),
                keys,
                max_workers=max_workers,
                pixels=sum(m.size for m in distinct.values()),
            ),
        )
    )

    def one(i):
        return _granularity_2d_masks(
            masks[i],
            _measured_pixels(pixels[i], precision),
            subsample_size,
            image_sample_size,
            element_size,
            granular_spectrum_length,
            [readbacks[memory_key(m)] for m in masks[i]],
            zero_signal_policy == "epsilon_floor",
            resampling,
            direct,
        )

    return map_images(
        one,
        range(len(pixels)),
        max_workers=max_workers,
        pixels=sum(numpy.size(p) for p in pixels),
    )


def _granularity_3d(
    orig_mask: NDArray[numpy.integer],
    orig_pixels: NDArray[numpy.floating],
    subsample_size: float,
    image_sample_size: float,
    element_size: int,
    ng: int,
    readback=None,
    epsilon_floor: bool = False,
    resampling: Resampling = "exact",
) -> dict[str, NDArray[numpy.floating]]:
    """:func:`_granularity_2d` for a ``(Z, Y, X)`` volume, following the baseline's
    3D path step by step. With ``resampling="cellprofiler"`` that includes its
    background resample, which reuses the subsample grid instead of the background
    grid, as CellProfiler does; only a corner of it is read back."""
    geometry = _resampling_geometry(
        orig_pixels.shape, subsample_size, image_sample_size, resampling
    )
    # Undefined spectrum, as the baseline (issue #90 and non-finite pixels).
    if geometry is None or not numpy.isfinite(orig_pixels).all():
        n_objects = int(orig_mask.max()) if orig_mask.size else 0
        return {
            f"Granularity_{i}": numpy.full(n_objects, numpy.nan)
            for i in range(1, ng + 1)
        }
    _check_resample_dtype(orig_pixels, subsample_size, image_sample_size)
    new_shape, _, back_shape, back_factor, back_scales, clamp = geometry
    if readback is None:
        readback = _readback(orig_mask, subsample_size, image_sample_size, resampling)
    if readback is None:  # no objects -> baseline returns empty arrays
        return {f"Granularity_{g}": numpy.zeros((0,)) for g in range(1, ng + 1)}

    # 1. Subsample (the baseline's mask resample is never read, so it is skipped)
    if subsample_size < 1:
        pixels = trilinear_resample_3d(
            orig_pixels,
            new_shape[0],
            new_shape[1],
            new_shape[2],
            subsample_size,
            subsample_size,
            subsample_size,
            True,
            clamp,
        )
    else:
        pixels = orig_pixels

    # 2. Background subtraction via greyscale ball opening, in the input dtype as
    # the NumPy opening (#123).
    pixels = subtract_background_3d(
        pixels,
        element_size,
        image_sample_size < 1,
        back_factor,
        back_shape,
        back_scales,
        clamp,
    )

    # 3. Spectrum (ball(1) erosion + 6-connectivity reconstruction, cascaded) and
    # per-object readback (dense labels 1..max, like baseline), in one kernel call
    mask, counts, scales = readback
    # The baseline's upsample keeps the reconstruction's dtype (that of ``pixels``),
    # so a float32 volume's samples are rounded to float32 before the mean.
    spectrum = granularity_spectrum_3d(
        pixels,
        ng,
        mask,
        orig_pixels,
        counts,
        scales,
        pixels.dtype == numpy.float32,
        epsilon_floor,
        clamp,
    )
    return {f"Granularity_{g}": spectrum[g - 1] for g in range(1, ng + 1)}


def _direct_readback(readback, subsample_size):
    """Whether the 2D spectrum is read back pixel by pixel
    (:func:`._granularity.granularity_spectrum_direct_2d`), as
    ``readback="direct"`` asks. Without subsampling every object pixel reads its
    own grid cell with weight 1, so the readback tables already give the direct
    readback's sums bit for bit and stay in use."""
    return readback == "direct" and subsample_size < 1


def _readback(orig_mask, subsample_size, image_sample_size, resampling, direct=False):
    """Mask-only readback tables for the 2D spectrum: ``(mask, counts, tables)``.

    Object pixel ``(y, x)`` samples the working grid at ``(y * scale_y, x *
    scale_x)``, the baseline's order-1 upsample of the grid back to the original
    shape (see :func:`._granularity.readback_tables`). ``None`` when there is no
    spectrum to read back (undefined grid or no objects). With ``direct``
    (:func:`_direct_readback`) there are no tables: ``(mask, max label)``.
    """
    geometry = _resampling_geometry(
        orig_mask.shape, subsample_size, image_sample_size, resampling
    )
    max_label = int(orig_mask.max()) if orig_mask.size else 0
    if geometry is None or max_label == 0:
        return None
    new_shape, scales, _, _, _, clamp = geometry
    # The caller's labels when they are native contiguous integers that fit intp
    # (no copy: the readbacks of a batch would otherwise hold a copy of every mask).
    # uint64 is cast: 3D ``bincount`` rejects it.
    if orig_mask.dtype.kind in "iu" and numpy.can_cast(orig_mask.dtype, numpy.intp):
        mask = numpy.ascontiguousarray(orig_mask, orig_mask.dtype.newbyteorder("="))
    else:
        mask = numpy.ascontiguousarray(orig_mask, dtype=numpy.intp)
    # A read-only view, whether or not it is the caller's array: no kernel can write
    # it, and every mask has one numba type (the shared tuple needs that).
    mask = mask.view()
    mask.flags.writeable = False
    if mask.ndim == 3:  # 3D reads every voxel per step: counts and grid scales only
        counts = numpy.bincount(mask.ravel(), minlength=max_label + 1).astype(float)
        return mask, counts[1:], scales
    if direct:  # labels that are all negative are no objects, as in the baseline
        return (mask, max_label) if max_label > 0 else None
    counts, *tables = readback_tables(mask, max_label, *scales, *new_shape, clamp)
    return mask, counts[1:], tables
