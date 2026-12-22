"""
MeasureGranularity
==================
**MeasureGranularity** outputs spectra of size measurements of the
textures in the image.

Image granularity is a texture measurement that tries to fit a series of
structure elements of increasing size into the texture of the image and outputs a spectrum of measures
based on how well they fit.
Granularity is measured as described by Ilya Ravkin (references below).

Basically, MeasureGranularity:
1 - Downsamples the image (if you tell it to). This is set in
**Subsampling factor for granularity measurements** or **Subsampling factor for background reduction**.
2 - Background subtracts anything larger than the radius in pixels set in
**Radius of structuring element.**
3 - For as many times as you set in **Range of the granular spectrum**, it gets rid of bright areas
that are only 1 pixel across, reports how much signal was lost by doing that, then repeats.
i.e. The first time it removes one pixel from all bright areas in the image,
(effectively deleting those that are only 1 pixel in size) and then reports what % of the signal was lost.
It then takes the first-iteration image and repeats the removal and reporting (effectively reporting
the amount of signal that is two pixels in size). etc.

============ ============ ===============
Supports 2D? Supports 3D? Respects masks?
============ ============ ===============
YES          YES          YES
============ ============ ===============

Measurements made by this module
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

-  *Granularity:* The module returns one measurement for each instance
   of the granularity spectrum set in **Range of the granular spectrum**.

References
^^^^^^^^^^

-  Serra J. (1989) *Image Analysis and Mathematical Morphology*, Vol. 1.
   Academic Press, London
-  Maragos P. “Pattern spectrum and multiscale shape representation”,
   *IEEE Transactions on Pattern Analysis and Machine Intelligence*, 11,
   N 7, pp. 701-716, 1989
-  Vincent L. (2000) “Granulometries and Opening Trees”, *Fundamenta
   Informaticae*, 41, No. 1-2, pp. 57-90, IOS Press, 2000.
-  Vincent L. (1992) “Morphological Area Opening and Closing for
   Grayscale Images”, *Proc. NATO Shape in Picture Workshop*,
   Driebergen, The Netherlands, pp. 197-208.
-  Ravkin I, Temov V. (1988) “Bit representation techniques and image
   processing”, *Applied Informatics*, v.14, pp. 41-90, Finances and
   Statistics, Moskow, (in Russian)
"""

import math
from functools import partial
from typing import Callable, Literal

import numpy
import scipy.ndimage
import scipy.sparse
import skimage.morphology
from cp_measure._precision import Precision, promote_float_pixels
from cp_measure.utils import _ensure_np_array as fix
from numpy.typing import NDArray
from cp_measure.primitives.shapes import batch_dispatch, each_volume


Resampling = Literal["exact", "cellprofiler"]
Readback = Literal["optimized", "direct"]


def _check_readback(readback):
    if readback not in ("optimized", "direct"):
        raise ValueError("readback must be 'optimized' or 'direct'")


def _resampling_geometry(shape, subsample_size, image_sample_size, resampling):
    """Sample counts and coordinate scales of granularity's three resamples.

    Returns ``(grid, up_scales, back_grid, back_factor, back_scales, clamp)``, or
    ``None`` when the subsampled grid has fewer than the 2 samples per axis that
    bilinear interpolation needs (issue #90). Pixel ``k`` of the subsampled
    ``grid`` samples the image at ``k / subsample_size`` and pixel ``k`` of
    ``back_grid`` samples the subsampled image at ``k / back_factor``. On the way
    back, subsampled pixel ``k`` reads the background at ``k * back_scales`` and
    original pixel ``i`` reads the subsampled image at ``i * up_scales``.

    Both modes take ``ceil(n * s)`` samples per axis, as CellProfiler's ``mgrid``
    over a float shape does. ``"exact"`` maps back with the inverse of the
    sampling, clamping (``clamp``) coordinates past the last sample to it.
    ``"cellprofiler"`` maps pixel ``n - 1`` onto ``n * s - 1``, a stretch, and in
    3D samples the background on the subsample grid, as CellProfiler 4.2.8 does.
    The sizes are Python floats; the public functions convert them.
    """
    shape = tuple(int(n) for n in shape)
    ndim = len(shape)
    sub = [n * subsample_size if subsample_size < 1 else n for n in shape]
    grid = tuple(math.ceil(n) for n in sub)
    if min(grid) < 2:
        return None
    if resampling == "exact":
        up_scales = (subsample_size if subsample_size < 1 else 1.0,) * ndim
    else:
        up_scales = tuple(float(g - 1) / float(n - 1) for g, n in zip(sub, shape))
    if image_sample_size >= 1:  # no background resampling
        return grid, up_scales, grid, 1.0, (1.0,) * ndim, resampling == "exact"
    back = [n * image_sample_size for n in sub]
    back_grid = tuple(math.ceil(n) for n in back)
    if resampling == "exact":
        back_scales = (image_sample_size,) * ndim
        return grid, up_scales, back_grid, image_sample_size, back_scales, True
    back_scales = tuple(float(b - 1) / float(g - 1) for b, g in zip(back, sub))
    if ndim == 3:
        return grid, up_scales, grid, subsample_size, back_scales, False
    return grid, up_scales, back_grid, image_sample_size, back_scales, False


def _check_resampling(resampling):
    if resampling not in ("exact", "cellprofiler"):
        raise ValueError("resampling must be 'exact' or 'cellprofiler'")


def _resample(image, grid, factors, clamp, divide=False):
    """``scipy.ndimage.map_coordinates(order=1)`` of ``image`` on a ``grid``-shaped
    grid of coordinates ``k * factor`` per axis (``k / factor`` with ``divide``),
    clamped to the last sample of ``image`` with ``clamp``."""
    coords = numpy.mgrid[tuple(slice(0, n) for n in grid)].astype(float)
    for c, factor, n in zip(coords, factors, image.shape):
        if divide:
            c /= factor
        else:
            c *= factor
        if clamp:
            numpy.minimum(c, n - 1, out=c)
    return scipy.ndimage.map_coordinates(image, coords, order=1)


def _interpolation_matrix(size, grid_size, scale, clamp):
    """``map_coordinates(order=1)`` along one axis as a sparse ``(size, grid_size)``
    matrix: row ``i`` holds the two weights of grid coordinate ``i * scale``
    (clamped to the last sample with ``clamp``). Coordinates outside the grid, even
    by one ULP, give an empty row (``mode="constant"``, ``cval=0``); at the last
    sample the second tap has weight 0."""
    coords = numpy.arange(size) * scale
    if clamp:
        numpy.minimum(coords, grid_size - 1, out=coords)
    inside = numpy.flatnonzero((coords >= 0) & (coords <= grid_size - 1))
    coords = coords[inside]
    lo = numpy.floor(coords).astype(numpy.intp)
    frac = coords - lo
    hi = numpy.minimum(lo + 1, grid_size - 1)
    return scipy.sparse.csr_matrix(
        (
            numpy.concatenate([1 - frac, frac]),
            (numpy.tile(inside, 2), numpy.concatenate([lo, hi])),
        ),
        shape=(size, grid_size),
    )


def _make_fused_upsample_mean(
    orig_mask: NDArray[numpy.integer],
    new_shape: tuple[int, ...],
    scales: tuple[float, ...],
    clamp: bool,
) -> Callable[[NDArray[numpy.floating]], NDArray[numpy.floating]]:
    """Build a callable ``rec -> per-object mean of rec restored to the original scale``.

    Each granular-spectrum step restores the downsampled reconstruction ``rec`` to the original
    scale with a bilinear ``scipy.ndimage.map_coordinates`` (order=1) and then takes the
    per-object mean with ``scipy.ndimage.mean``. Both depend only on ``rec`` (the sampling
    geometry and the labels are fixed across iterations), and both are linear in ``rec``:
    ``map_coordinates(order=1)`` is bilinear interpolation, so every original pixel is a fixed
    weighted average of the four downsampled pixels surrounding its source location (the
    interpolation weights are non-negative and sum to 1), and the per-object mean just adds up
    those per-pixel averages. So the whole "upsample then average per object" is one sparse
    ``(n_labels x n_downsampled)`` operator, built once here and applied as a single mat-vec per
    step instead of a full-resolution interpolation + label reduction every iteration.

    The result matches the direct ``map_coordinates`` + ``ndimage.mean`` path to floating-point
    round-off (~1e-12, sparse-accumulation order), including objects on the last row/column where
    the source coordinate floats just outside the grid. 2D only; the rarely used 3D path keeps the
    direct interpolation. Labels are the contiguous ``1..N`` cp_measure guarantees (see
    :mod:`cp_measure._sanitize`), so operator/count row ``L`` is object ``L``.
    """
    # Bilinear interpolation is separable: object L's operator row, as an
    # (grid rows x grid columns) block, is rows.T @ M_L @ cols, with M_L the
    # indicator of L's pixels. Sum the column taps along each image row of each
    # object first, then the row taps: a few nonzeros per object and image row,
    # instead of four entries per object pixel to sort and sum.
    height, width = orig_mask.shape
    grid_rows, grid_cols = (int(n) for n in new_shape)
    max_label = int(orig_mask.max())
    n = max_label + 1  # row 0 is background
    rows = _interpolation_matrix(height, grid_rows, scales[0], clamp)
    cols = _interpolation_matrix(width, grid_cols, scales[1], clamp)
    y, x = numpy.nonzero(orig_mask)
    labels = orig_mask[y, x].astype(numpy.intp)
    pixels = scipy.sparse.csr_matrix(
        (numpy.ones(y.size), (labels * height + y, x)), shape=(n * height, width)
    )
    per_row = (pixels @ cols).tocoo()  # row (L, y): L's column taps along image row y
    label, image_row = numpy.divmod(per_row.row, height)
    stacked = scipy.sparse.csr_matrix(
        (per_row.data, (image_row, label * grid_cols + per_row.col)),
        shape=(height, n * grid_cols),
    )
    blocks = (rows.T @ stacked).tocoo()  # column (L, c), row r: L's weight on (r, c)
    label, col = numpy.divmod(blocks.col, grid_cols)
    operator = scipy.sparse.csr_matrix(
        (blocks.data, (label, blocks.row * grid_cols + col)),
        shape=(n, grid_rows * grid_cols),
    )
    objects = slice(1, n)  # rows for labels 1..N
    # Row L accumulates sum_{pixel in L} weight; dividing the mat-vec by the pixel
    # count gives the per-object mean. Pixels whose source lies outside the grid
    # have no weight but still count, as in map_coordinates(mode="constant").
    counts = numpy.bincount(orig_mask.ravel(), minlength=n)[objects].astype(float)

    return partial(_fused_upsample_mean, operator, objects, counts)


def _fused_upsample_mean(operator, objects, counts, rec):
    """Restore one reconstruction ``rec`` to the original scale and take its per-object mean.

    ``operator``/``objects``/``counts`` are the prebuilt pieces from
    :func:`_make_fused_upsample_mean`; row ``L`` of ``operator @ rec.ravel()`` sums the bilinear
    contributions for object ``L``, and dividing by its pixel count gives the mean.
    """
    return (operator @ rec.ravel())[objects] / counts


@batch_dispatch
def get_granularity(
    mask: NDArray[numpy.integer],
    pixels: NDArray[numpy.floating],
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
) -> dict[str, NDArray[numpy.floating]] | list[dict[str, NDArray[numpy.floating]]]:
    """Per-object granularity spectrum features.

    Labels must be contiguous ``1..N`` (see :func:`cp_measure._sanitize.sanitize`).

    1. (Outcommented) Subsample image
    2.  Remove background pixels using a greyscale tophat filter
    3.  Calculate granular spectrum (size distribution) for all masks

    Parameters
    ----------
    subsample_size : float, optional
        Subsampling factor for granularity measurements.
        If the textures of interest are larger than a few pixels, we recommend
        you subsample the image with a factor <1 to speed up the processing.
        Downsampling the image will let you detect larger structures with a
        smaller sized structure element. A factor >1 might increase the accuracy
        but also require more processing time. Images are typically of higher
        resolution than is required for granularity measurements, so the default
        value is 0.25. For low-resolution images, increase the subsampling
        fraction; for high-resolution images, decrease the subsampling fraction.
        Subsampling by 1/4 reduces computation time by (1/4) :sup:`3` because the
        size of the image is (1/4) :sup:`2` of original and the range of granular
        spectrum can be 1/4 of original. Moreover, the results are sometimes
        actually a little better with subsampling, which is probably because
        with subsampling the individual granular spectrum components can be used
        as features, whereas without subsampling a feature should be a sum of
        several adjacent granular spectrum components. The recommendation on the
        numerical value cannot be determined in advance; an analysis as in this
        reference may be required before running the whole set. See this `pdf`_,
        slides 27-31, 49-50.

        .. _pdf:     http://www.ravkin.net/presentations/Statistical%20properties%20of%20algorithms%20for%20analysis%20of%20cell%20images.pdf"

    image_sample_size : float, optional
        Subsampling factor for background reduction.
        It is important to remove low frequency image background variations as
        they will affect the final granularity measurement. Any method can be
        used as a pre-processing step prior to this module; we have chosen to
        simply subtract a highly open image. To do it quickly, we subsample the
        image first. The subsampling factor for background reduction is usually
        [0.125 – 0.25]. This is highly empirical, but a small factor should be
        used if the structures of interest are large. The significance of
        background removal in the context of granulometry is that image volume
        at certain granular size is normalized by total image volume, which
        depends on how the background was removed.

    element_size : int, optional
        Radius of structuring element.
        This radius should correspond to the radius of the textures of interest
        *after* subsampling; i.e., if textures in the original image scale have
        a radius of 40 pixels, and a subsampling factor of 0.25 is used, the
        structuring element size should be 10 or slightly smaller, and the range
        of the spectrum defined below will cover more sizes.

    granular_spectrum_length : int, optional
        Range of the granular spectrum.
        You may need a trial run to see which granular
        spectrum range yields informative measurements. Start by using a wide
        spectrum and narrow it down to the informative range to save time.

    precision : {"input", "float64"}, keyword-only
        Preserve the pre-policy dtype path (default), or widen float16/32
        before resampling and background arithmetic. See measurement notes.

    max_workers : int, keyword-only
        The NumPy backend ignores it. It only caps the numba backend's threads.

    zero_signal_policy : {"nan", "epsilon_floor"}, keyword-only
        Return NaN for raw mean intensity at or below float64 eps (default),
        or floor the start mean at eps as CellProfiler's MeasureGranularity
        does (#132).

    resampling : {"exact", "cellprofiler"}, keyword-only
        How the subsampled image and its background map back to the original
        pixels. ``"exact"`` (default) inverts the subsampling: pixel ``i`` reads
        subsampled coordinate ``i * subsample_size`` (clamped at the last
        sample), so moving an object and its surroundings by a multiple of
        ``1 / (subsample_size * image_sample_size)`` pixels keeps its values.
        ``"cellprofiler"`` maps pixel ``n - 1`` onto ``n * subsample_size - 1``,
        as CellProfiler 4.2.8 does; it reproduces CellProfiler exactly when both
        sizes are ``1 / m`` for whole ``m`` (as the defaults are) and may differ
        otherwise, where CellProfiler also masks background samples past the
        image edge.
    readback : {"optimized", "direct"}, keyword-only
        The default can fuse 2D interpolation with label reduction. Direct
        readback restores each reconstruction at its own dtype before taking
        label means, as in CellProfiler f4f7a371. It uses more memory and may
        be slower. This does not select coordinate geometry or zero handling.

    Returns
    -------
    Dictionary of 1-d arrays where each value contains the specific granularity feature for a given cells.
    Objects without signal (raw mean intensity <= float64 eps) get NaN.

    Examples

    """
    if zero_signal_policy not in ("nan", "epsilon_floor"):
        raise ValueError("zero_signal_policy must be 'nan' or 'epsilon_floor'")
    _check_readback(readback)
    each_volume(mask, pixels)  # labels and pixels must share one shape, as in numba
    # Promote before every resampling/morphology/subtraction stage, not just
    # the final reduction. Preserve the stored acquisition values exactly.
    pixels = promote_float_pixels(pixels, precision)
    # Integer images are measured as their exact float64 values: subtracting the
    # background in an integer dtype wraps (unsigned) or rounds where it exceeds a
    # pixel, so cast up front, before any resampling/morphology/subtraction. This
    # mirrors the numba backend (measuregranularity._granularity_image); float
    # inputs are already float and unchanged.
    if pixels.dtype.kind in "biu":
        pixels = pixels.astype(numpy.float64)
    _check_resampling(resampling)
    # Python floats: a NumPy float32 size would keep ``n * size`` and the
    # resampling coordinates in float32 (NEP 50).
    subsample_size, image_sample_size = float(subsample_size), float(image_sample_size)
    orig_shape = pixels.shape
    orig_pixels = pixels  # original, non-background-subtracted, used for start_mean
    orig_mask = mask
    geometry = _resampling_geometry(
        orig_shape, subsample_size, image_sample_size, resampling
    )
    if geometry is None:  # no meaningful spectrum (issue #90): NaN
        n_objects = int(orig_mask.max()) if orig_mask.size else 0
        return {
            f"Granularity_{i}": numpy.full(n_objects, numpy.nan)
            for i in range(1, granular_spectrum_length + 1)
        }
    new_shape, up_scales, back_shape, back_factor, back_scales, clamp = geometry
    ndim = pixels.ndim
    #
    # Downsample the image
    #
    if subsample_size < 1:
        pixels = _resample(
            pixels, new_shape, (subsample_size,) * ndim, clamp, divide=True
        )
    else:
        pixels = pixels.copy()
    #
    # Remove background pixels using a greyscale tophat filter
    #
    if image_sample_size < 1:
        back_pixels = _resample(
            pixels, back_shape, (back_factor,) * ndim, clamp, divide=True
        )
    else:
        back_pixels = pixels
    # Use all pixels for background estimation (matches CellProfiler which
    # uses a binary image-validity mask, True everywhere for full-frame images).
    # Using object labels here would restrict background to within-object
    # regions only, causing incomplete background subtraction.
    back_mask = numpy.ones(back_pixels.shape, dtype=bool)
    radius = element_size
    if pixels.ndim == 2:
        footprint = skimage.morphology.disk(radius, dtype=bool)
    else:
        footprint = skimage.morphology.ball(radius, dtype=bool)
    back_pixels_mask = numpy.zeros_like(back_pixels)
    back_pixels_mask[back_mask == 1] = back_pixels[back_mask == 1]
    # mode="nearest": the background grid can have only 2 samples along an axis
    # (e.g. 8-11 Z slices at default sizes with resampling="cellprofiler"), where SciPy's "reflect" padding for a
    # footprint this wide reads outside the array (nondeterministic results).
    # Min/max over a symmetric ball is otherwise the same in either mode.
    back_pixels = skimage.morphology.erosion(
        back_pixels_mask, footprint=footprint, mode="nearest"
    )
    back_pixels_mask = numpy.zeros_like(back_pixels)
    back_pixels_mask[back_mask == 1] = back_pixels[back_mask == 1]
    back_pixels = skimage.morphology.dilation(
        back_pixels_mask, footprint=footprint, mode="nearest"
    )
    if image_sample_size < 1:
        back_pixels = _resample(back_pixels, new_shape, back_scales, clamp)
    pixels -= back_pixels
    pixels[pixels < 0] = 0

    # Transcribed from the Matlab module: granspectr function
    #
    # CALCULATES GRANULAR SPECTRUM, ALSO KNOWN AS SIZE DISTRIBUTION,
    # GRANULOMETRY, AND PATTERN SPECTRUM, SEE REF.:
    # J.Serra, Image Analysis and Mathematical Morphology, Vol. 1. Academic Press, London, 1989
    # Maragos,P. "Pattern spectrum and multiscale shape representation", IEEE Transactions on Pattern Analysis and Machine Intelligence, 11, N 7, pp. 701-716, 1989
    # L.Vincent "Granulometries and Opening Trees", Fundamenta Informaticae, 41, No. 1-2, pp. 57-90, IOS Press, 2000.
    # L.Vincent "Morphological Area Opening and Closing for Grayscale Images", Proc. NATO Shape in Picture Workshop, Driebergen, The Netherlands, pp. 197-208, 1992.
    # I.Ravkin, V.Temov "Bit representation techniques and image processing", Applied Informatics, v.14, pp. 41-90, Finances and Statistics, Moskow, 1988 (in Russian)
    # THIS IMPLEMENTATION INSTEAD OF OPENING USES EROSION FOLLOWED BY RECONSTRUCTION
    #
    ng = granular_spectrum_length

    if pixels.ndim == 2:
        footprint = skimage.morphology.disk(1, dtype=bool)
    else:
        footprint = skimage.morphology.ball(1, dtype=bool)

    ero = pixels.copy()

    # Per-object stats use original-scale labels so the cell boundaries are exact.
    # start_mean uses the raw (non-background-subtracted) original pixels, matching
    # CellProfiler's ObjectRecord initialisation which also uses im_pixel_data directly.
    range_ = numpy.arange(1, numpy.max(orig_mask) + 1)

    current_mean = fix(scipy.ndimage.mean(orig_pixels, orig_mask, range_))
    # Granularity is a percentage of the object's signal, so an object without
    # signal gets NaN. CellProfiler floors the mean at eps instead, which turns the
    # signal a bright neighbour leaks in through upsampling into ~1e15 (#132).
    eps = numpy.finfo(float).eps
    if zero_signal_policy == "epsilon_floor":
        start_mean = numpy.maximum(current_mean, eps)
    else:
        start_mean = numpy.where(current_mean > eps, current_mean, numpy.nan)

    # The per-step "restore to original scale + per-object mean" is linear in the
    # reconstruction and uses fixed geometry, so precompute it once as a sparse operator
    # (2D only; the 3D path keeps the direct interpolation below).
    fused_mean = None
    if readback == "optimized" and pixels.ndim == 2 and range_.size:
        fused_mean = _make_fused_upsample_mean(orig_mask, new_shape, up_scales, clamp)

    results: dict[str, NDArray[numpy.floating]] = {}
    for granularity_id in range(1, ng + 1):
        ero_mask = ero.copy()
        # Shrink bright regions
        ero = skimage.morphology.erosion(ero_mask, footprint=footprint)
        # Reconstruct: undo erosion for pixels that were already small
        rec = skimage.morphology.reconstruction(ero, pixels, footprint=footprint)

        # Calculate the means for the objects
        gss = numpy.zeros((0,))
        if range_.size:
            if fused_mean is not None:
                new_mean = fused_mean(rec)
            else:
                rec_orig = _resample(rec, orig_shape, up_scales, clamp)
                new_mean = fix(scipy.ndimage.mean(rec_orig, orig_mask, range_))
            gss = (current_mean - new_mean) * 100 / start_mean
            current_mean = new_mean  # update running mean for next iteration

        results[f"Granularity_{granularity_id}"] = gss

    return results
