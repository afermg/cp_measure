__doc__ = r"""MeasureTexture
==============

**MeasureTexture** measures the degree and nature of textures within
images and objects to quantify their roughness and smoothness.

This module measures intensity variations in grayscale images. An object or
entire image without much texture has a smooth appearance; an object or
image with a lot of texture will appear rough and show a wide variety of
pixel intensities.

Note that any input objects specified will have their texture measured
against *all* input images specified, which may lead to image-object
texture combinations that are unnecessary. If you do not want this
behavior, use multiple **MeasureTexture** modules to specify the
particular image-object measures that you want.

Note also that CellProfiler in all 2.X versions increased speed by binning 
the image into only 8 grayscale levels before calculating Haralick features;
in all 3.X CellProfiler versions the images were binned into 256 grayscale
levels. CellProfiler 4 allows you to select your own preferred number of
grayscale levels, but note that since we use a slightly different
implementation than CellProfiler 2 we do not guarantee concordance with
CellProfiler 2.X-generated texture values.

|

============ ============ ===============
Supports 2D? Supports 3D? Respects masks?
============ ============ ===============
YES          YES          YES
============ ============ ===============

Measurements made by this module
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

-  *Haralick Features:* Haralick texture features are derived from the
   co-occurrence matrix, which contains information about how image
   intensities in pixels with a certain position in relation to each
   other occur together. **MeasureTexture** can measure textures at
   different scales; the scale you choose determines how the
   co-occurrence matrix is constructed. For example, if you choose a
   scale of 2, each pixel in the image (excluding some border pixels)
   will be compared against the one that is two pixels to the right.

   Thirteen measurements are then calculated for the image by performing
   mathematical operations on the co-occurrence matrix (the formulas can
   be found `here`_):

   -  *AngularSecondMoment:* Measure of image homogeneity. A higher
      value of this feature indicates that the intensity varies less in
      an image. Has a value of 1 for a uniform image.
   -  *Contrast:* Measure of local variation in an image, with 0 for a
      uniform image and a high value indicating a high degree of local
      variation.
   -  *Correlation:* Measure of linear dependency of intensity values in
      an image. For an image with large areas of similar intensities,
      correlation is much higher than for an image with noisier,
      uncorrelated intensities. Has a value of 1 or -1 for a perfectly
      positively or negatively correlated image, respectively.
   -  *Variance:* Measure of the variation of image intensity values.
      For an image with uniform intensity, the texture variance would be
      zero.
   -  *InverseDifferenceMoment:* Another feature to represent image
      contrast. Has a low value for inhomogeneous images, and a
      relatively higher value for homogeneous images.
   -  *SumAverage:* The average of the normalized grayscale image in the
      spatial domain.
   -  *SumVariance:* The variance of the normalized grayscale image in
      the spatial domain.
   -  *SumEntropy:* A measure of randomness within an image.
   -  *Entropy:* An indication of the complexity within an image. A
      complex image produces a high entropy value.
   -  *DifferenceVariance:* The image variation in a normalized
      co-occurrence matrix.
   -  *DifferenceEntropy:* Another indication of the amount of
      randomness in an image.
   -  *InfoMeas1:* A measure of the total amount of information contained
      within a region of pixels derived from the recurring spatial
      relationship between specific intensity values.
   -  *InfoMeas2:* An additional measure of the total amount of information
      contained within a region of pixels derived from the recurring spatial
      relationship between specific intensity values. It is a complementary
      value to InfoMeas1 and is on a different scale.

**Note**: each of the above measurements are computed for different 
'directions' in the image, specified by a series of correspondence vectors. 
These are indicated in the results table in the *scale* column as n_00, n_01,
n_02... for each scale *n*. In 2D, the directions and correspondence vectors *(y, x)* 
for each measurement are given below:

- _00 = horizontal -, 0 degrees   (0, 1)
- _01 = diagonal \\, 135 degrees or NW-SE   (1, 1)
- _02 = vertical \|, 90 degrees   (1, 0)
- _03 = diagonal /, 45 degrees or NE-SW  (1, -1)

When analyzing 3D images, there are 13 correspondence vectors *(z, y, x)*:

- (1, 0, 0)
- (1, 1, 0)
- (0, 1, 0)
- (1,-1, 0)
- (0, 0, 1)
- (1, 0, 1)
- (0, 1, 1)
- (1, 1, 1)
- (1,-1, 1)
- (1, 0,-1)
- (0, 1,-1)
- (1, 1,-1)
- (1,-1,-1)

The origin (0, 0, 0) is the upper left corner of the first image in the
z-stack. The vectors are numbered _00 to _12 in the order above, so _00 is a
step along z, _02 along y and _04 along x.

Technical notes
^^^^^^^^^^^^^^^

**MeasureTexture** quantizes intensities before extracting objects, using
one fixed mapping for the whole image. It does not stretch the observed
image or per-object minimum and maximum to fill the available gray levels.
This follows the intensity-quantization convention in
`CellProfiler 4.2.8 <https://github.com/CellProfiler/CellProfiler/blob/v4.2.8/cellprofiler/modules/measuretexture.py#L589-L607>`_.
Each object's co-occurrence counts are normalized to probabilities, but
that is distinct from rescaling its intensity range.

Dim or low-contrast objects can therefore lose intensity variation during
quantization. Zero-valued pixels, including foreground pixels quantized
to zero, are excluded from co-occurrence pairs. A single retained nonzero
level can yield finite features with zero contrast; a direction with no
valid pairs makes all texture features for that object NaN. The requested
number of gray levels does not guarantee that every object occupies them.

References
^^^^^^^^^^

-  Haralick RM, Shanmugam K, Dinstein I. (1973), “Textural Features for
   Image Classification” *IEEE Transaction on Systems Man, Cybernetics*,
   SMC-3(6):610-621. `(link) <https://doi.org/10.1109/TSMC.1973.4309314>`__

.. _here: http://murphylab.web.cmu.edu/publications/boland/boland_node26.html
"""

import functools

import numpy
import skimage.exposure
import skimage.measure
from numpy.typing import NDArray
import skimage.util
from cp_measure.primitives.shapes import batch_dispatch, feature_dict
from cp_measure.core._haralick import NoPairsError, haralick

F_HARALICK = """AngularSecondMoment Contrast Correlation Variance
InverseDifferenceMoment SumAverage SumVariance SumEntropy Entropy
DifferenceVariance DifferenceEntropy InfoMeas1 InfoMeas2""".split()


def _prep(
    masks: NDArray[numpy.integer],
    pixels: NDArray[numpy.floating],
    scale: int,
    gray_levels: int,
) -> tuple[list, int]:
    """Host preparation shared by every texture backend.

    Returns ``(props, n_directions)``: the per-object crops, and how many
    directions this image has (4 in 2D, 13 in 3D). Resolving the dimensionality
    here keeps that rule in one place — a backend must not re-derive it from an
    array it has already normalised, or a 2D image and a single-slice volume
    become indistinguishable.
    """
    pixels, n_directions = _prep_levels(masks, pixels, scale, gray_levels)
    return skimage.measure.regionprops(masks, pixels), n_directions


def _prep_levels(masks, pixels, scale, gray_levels):
    """Validate, then return the image as ``uint8`` grey levels
    ``0..gray_levels - 1``, zero outside the objects, and the direction count
    (4 in 2D, 13 in 3D)."""
    pixels, n_directions = _prep_pixels(masks, pixels, scale, gray_levels)
    pixels = skimage.util.img_as_ubyte(pixels, force_copy=True)
    pixels[~masks.astype(bool)] = 0
    if gray_levels != 256:
        pixels = _rescale_levels(pixels, gray_levels)
    return pixels, n_directions


def _prep_pixels(masks, pixels, scale, gray_levels):
    """Validate, then return the image, an integer one scaled to ``[0, 1]`` by
    its dtype's range, and the direction count (4 in 2D, 13 in 3D)."""
    if scale < 1:
        raise ValueError(f"scale must be at least 1 pixel, got {scale}")
    if not 2 <= gray_levels <= 256:  # the levels are stored as uint8
        raise ValueError(f"gray_levels must be between 2 and 256, got {gray_levels}")
    if masks.shape != pixels.shape:
        raise ValueError(
            f"masks and pixels must have the same shape, got {masks.shape} "
            f"and {pixels.shape}"
        )
    n_directions = 13 if pixels.ndim > 2 else 4
    if pixels.dtype.kind in "ui":
        # By the dtype's range, as the featurizer scales integer images. skimage
        # alone skips the scaling when the values fit in uint8, so the levels
        # would depend on the image's maximum.
        info = numpy.iinfo(pixels.dtype)
        pixels = numpy.divide(
            pixels.astype(numpy.float64) - info.min,
            float(info.max) - info.min,
            dtype=numpy.float32,
        )
    return pixels, n_directions


def _rescale_levels(levels, gray_levels):
    """``uint8`` grey levels ``0..255`` as levels ``0..gray_levels - 1``."""
    return skimage.exposure.rescale_intensity(
        levels, in_range=(0, 255), out_range=(0, gray_levels - 1)
    ).astype(numpy.uint8)


@functools.cache
def _names(n_directions: int, scale: str, gray_levels: str) -> tuple[str, ...]:
    """Feature names in :func:`_pack` order, direction-major."""
    return tuple(
        f"{name}_{scale}_{direction_i:02d}_{gray_levels}"
        for direction_i in range(n_directions)
        for name in F_HARALICK
    )


def _haralick_block(
    features: NDArray[numpy.floating], scale: int, gray_levels: int
) -> tuple[tuple[str, ...], NDArray[numpy.floating]]:
    """``(n_directions, 13, n_objects)`` -> ``(names, (n_directions * 13, n_objects))``."""
    n_directions, n_features, n_objects = features.shape
    # Format before the cache, which would treat 8 and 8.0 as one key: ``:d``
    # raises ValueError for a float, as on main.
    names = _names(n_directions, f"{scale:d}", f"{gray_levels:d}")
    return names, features.reshape(n_directions * n_features, n_objects)


def _pack(
    features: NDArray[numpy.floating], scale: int, gray_levels: int
) -> dict[str, NDArray[numpy.floating]]:
    """``(n_directions, 13, n_objects)`` -> ``{Feature_scale_direction_levels: values}``."""
    return feature_dict(_haralick_block(features, scale, gray_levels))


def _empty_pair_value(policy):
    if policy not in ("nan", "zero"):
        raise ValueError("empty_pair_policy must be 'nan' or 'zero'")
    return numpy.nan if policy == "nan" else 0.0


@batch_dispatch
def get_texture(
    masks: NDArray[numpy.integer],
    pixels: NDArray[numpy.floating],
    scale: int = 3,
    gray_levels: int = 256,
    empty_pair_policy: str = "nan",
) -> dict[str, NDArray[numpy.floating]] | list[dict[str, NDArray[numpy.floating]]]:
    """Per-object Haralick texture features.

    Haralick features measure how often brightness values appear next to one
    another inside each object:

    1. Quantize the whole intensity image (see Notes), then crop the object.
    2. Choose a direction and distance — for example, "3 pixels to the right".
    3. For every valid pixel pair, record the brightness of the first pixel and
       the brightness of the neighbouring pixel.
    4. Store those counts in a table, the gray-level co-occurrence matrix (GLCM).
    5. Turn that table into 13 summary measurements describing properties such as
       contrast, uniformity, randomness/entropy and correlation.
    6. Repeat for 4 directions in 2D, 13 directions in 3D.

    Labels must be contiguous ``1..N`` (see :func:`cp_measure._sanitize.sanitize`).

    Parameters
    ----------
    masks : integer array, 2D ``(Y, X)`` or 3D ``(Z, Y, X)``
        Label image, contiguous ``1..N``, same shape as ``pixels``.
    pixels : float array, same shape as ``masks``
        Intensity image. Its dimensionality selects the directions measured:
        4 in 2D, 13 in 3D.
    gray_levels : int, optional (default is 256)
        Number of possible quantized levels, including zero, which is excluded
        from co-occurrence pairs. Objects may occupy fewer levels. More levels
        can retain finer intensity differences, at increased computational cost.
    scale : int, optional (default is 3)
        You can specify the scale of texture to be measured, in pixel units; the
        texture scale is the distance between correlated intensities in the
        image. A higher number for the scale of texture measures larger patterns
        of texture whereas smaller numbers measure more localized patterns of
        texture. It is best to measure texture on a scale smaller than your
        objects’ sizes, so be sure that the value entered for scale of texture
        is smaller than most of your objects. For very small objects (smaller
        than the scale of texture you are measuring), the texture cannot be
        measured.
    empty_pair_policy : {"nan", "zero"}, default "nan"
        If any direction lacks a nonzero pair, report this value for every
        feature and direction of that object. Use ``"zero"`` for CellProfiler
        reporting, or ``texture_params={"empty_pair_policy": "zero"}`` with
        the featurizer. Missing labels are not measured.

    Returns
    -------
    Dictionary of list of floats.

    Notes
    -----
    Intensities are converted to uint8 with ``skimage.util.img_as_ubyte``
    before objects are extracted. Nonnegative float values in ``[0, 1]`` are
    mapped to ``[0, 255]``. Integer images are first scaled to ``[0, 1]`` by the
    range of their dtype, as the featurizer scales them.
    For ``gray_levels != 256``, these uint8 values are then rescaled from the
    fixed input range ``[0, 255]`` to ``[0, gray_levels - 1]`` and cast to uint8.
    Neither step uses the observed image or per-object minimum and maximum.

    Co-occurrence pairs containing zero are excluded, including foreground
    pixels whose intensities quantize to zero. Dim or low-contrast objects can
    collapse to a single nonzero level and return finite but uninformative
    texture features (e.g. zero contrast). If any measured direction has no
    valid pairs at the requested scale, all texture features for that object
    are NaN by default. A genuinely uniform object with a nonzero quantized intensity
    and valid pairs in every direction instead returns finite features,
    including zero contrast and an angular second moment of one.

    In all CellProfiler 2 versions, this value was fixed at 8; in all
    CellProfiler 3 versions it was fixed at 256.  The minimum number of levels is
    2, the maximum is 256.
    """
    # MODIFIED: We assume that the mask provided has the same shape
    # as pixels, thus no cropping is performed
    empty_value = _empty_pair_value(empty_pair_policy)
    props, n_directions = _prep(masks, pixels, scale, gray_levels)

    features = numpy.empty((n_directions, 13, len(props)))
    for index, prop in enumerate(props):
        try:
            features[:, :, index] = haralick(prop.image_intensity, distance=scale)
        except NoPairsError:
            features[:, :, index] = empty_value

    # MODIFIED: Reconstructed name:
    # Texture_{X}_{scale}_{direction_id}_{graylevels}
    return _pack(features, scale, gray_levels)
