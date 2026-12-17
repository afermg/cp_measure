"""
MeasureColocalization
=====================

**MeasureColocalization** measures the colocalization and correlation
between intensities in different images (e.g., different color channels)
on a pixel-by-pixel basis, within identified objects or across an entire
image.

Given two or more images, this module calculates the correlation &
colocalization (Overlap, Manders, Costes’ Automated Threshold & Rank
Weighted Colocalization) between the pixel intensities. The correlation
/ colocalization can be measured for entire images, or a correlation
measurement can be made within each individual object. Correlations /
Colocalizations will be calculated between all pairs of images that are
selected in the module, as well as between selected objects. For
example, if correlations are to be measured for a set of red, green, and
blue images containing identified nuclei, measurements will be made
between the following:

-  The blue and green, red and green, and red and blue images.
-  The nuclei in each of the above image pairs.

A good primer on colocalization theory can be found on the `SVI website`_.

You can find a helpful review on colocalization from Aaron *et al*. `here`_.

|

============ ============ ===============
Supports 2D? Supports 3D? Respects masks?
============ ============ ===============
YES          YES          YES
============ ============ ===============

Measurements made by this module
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

-  *Correlation:* The correlation between a pair of images *I* and *J*,
   calculated as Pearson’s correlation coefficient. The formula is
   covariance(\ *I* ,\ *J*)/[std(\ *I* ) × std(\ *J*)].
-  *Slope:* The slope of the least-squares regression between a pair of
   images I and J. Calculated using the model *A* × *I* + *B* = *J*, where *A* is the slope.
-  *Overlap coefficient:* The overlap coefficient is a modification of
   Pearson’s correlation where average intensity values of the pixels are
   not subtracted from the original intensity values. For a pair of
   images R and G, the overlap coefficient is measured as r = sum(Ri \*
   Gi) / sqrt (sum(Ri\*Ri)\*sum(Gi\*Gi)).
-  *Manders coefficient:* The Manders coefficient for a pair of images R
   and G is measured as M1 = sum(Ri_coloc)/sum(Ri) and M2 =
   sum(Gi_coloc)/sum(Gi), where Ri_coloc = Ri when Gi > 0, 0 otherwise
   and Gi_coloc = Gi when Ri >0, 0 otherwise.
-  *Manders coefficient (Costes Automated Threshold):* Costes’ automated
   threshold estimates maximum threshold of intensity for each image
   based on correlation. Manders coefficient is applied on thresholded
   images as Ri_coloc = Ri when Gi > Gthr and Gi_coloc = Gi when Ri >
   Rthr where Gthr and Rthr are thresholds calculated using Costes’
   automated threshold method.
-  *Rank Weighted Colocalization coefficient:* The RWC coefficient for a
   pair of images R and G is measured as RWC1 =
   sum(Ri_coloc\*Wi)/sum(Ri) and RWC2 = sum(Gi_coloc\*Wi)/sum(Gi),
   where Wi is Weight defined as Wi = (Rmax - Di)/Rmax where Rmax is the
   maximum of Ranks among R and G based on the max intensity, and Di =
   abs(Rank(Ri) - Rank(Gi)) (absolute difference in ranks between R and
   G) and Ri_coloc = Ri when Gi > 0, 0 otherwise and Gi_coloc = Gi
   when Ri >0, 0 otherwise. (Singan et al. 2011, BMC Bioinformatics
   12:407).

References
^^^^^^^^^^

-  Aaron JS, Taylor AB, Chew TL. Image co-localization - co-occurrence versus correlation.
   J Cell Sci. 2018;131(3):jcs211847. Published 2018 Feb 8. doi:10.1242/jcs.211847



.. _SVI website: http://svi.nl/ColocalizationTheory
.. _here: https://jcs.biologists.org/content/joces/131/3/jcs211847.full.pdf
"""

from numbers import Integral
from typing import Iterator
import math
import warnings

import numpy
from numpy.typing import NDArray
import scipy.ndimage
import scipy.stats

from cp_measure._precision import Precision, promote_float_pixels, validate_precision
from cp_measure.primitives.shapes import each_volume, per_image_pair_batch

M_IMAGES = "Across entire image"
M_OBJECTS = "Within objects"
M_IMAGES_AND_OBJECTS = "Both"

M_FAST = "Fast"
M_FASTER = "Faster"
M_ACCURATE = "Accurate"

NEGATIVE_LABELS = "Costes labels must be nonnegative"
OUTSIDE_UNIT = "Costes expects normalized pixels in [0, 1]; check scale_max"

"""Feature name format for the correlation measurement"""
# Modified Correlation-Pearson
F_CORRELATION_FORMAT = "Correlation_Pearson"

"""Feature name format for the slope measurement"""
F_SLOPE_FORMAT = "Correlation_Slope"

"""Feature name format for the overlap coefficient measurement"""
F_OVERLAP_FORMAT = "Correlation_Overlap"

"""Feature name format for the Manders Coefficient measurement"""
F_K_FORMAT = "Correlation_K"

"""Feature name format for the Manders Coefficient measurement"""
F_KS_FORMAT = "Correlation_KS"

"""Feature name format for the Manders Coefficient measurement"""
F_MANDERS_FORMAT = "Correlation_Manders"

"""Feature name format for the RWC Coefficient measurement"""
F_RWC_FORMAT = "Correlation_RWC"

"""Feature name format for the Costes Coefficient measurement"""
F_COSTES_FORMAT = "Correlation_Costes"


"""
thr : int or float, optional
    Set threshold as percentage of maximum intensity for the images (default 15).
    You may choose to measure colocalization metrics only for those pixels above
    a certain threshold. Select the threshold as a percentage of the maximum intensity
    of the above image [0-99].
    This value is used by the Overlap, Manders, and Rank Weighted Colocalization
    measurements.

"""


# ---------------------------------------------------------------------------
# Per-pair primitives (operate on already-extracted 1D pixel arrays)
# ---------------------------------------------------------------------------


def _pearson_pair(
    fi: NDArray[numpy.floating], si: NDArray[numpy.floating]
) -> tuple[float, float]:
    if fi.size < 2 or numpy.all(fi == fi[0]):
        return numpy.nan, numpy.nan
    if numpy.all(si == si[0]) and numpy.isfinite(si[0]):
        return numpy.nan, 0.0 if numpy.isfinite(fi).all() else numpy.nan
    with numpy.errstate(invalid="ignore", divide="ignore"):
        moments = numpy.cov(fi, si)
        variance, covariance = moments[0]
        corr = numpy.clip(
            covariance / numpy.sqrt(variance) / numpy.sqrt(moments[1, 1]), -1, 1
        )
        slope = covariance / variance if variance else numpy.nan
    return float(corr), float(slope)


def _percentage_threshold(
    values: NDArray[numpy.floating], thr: float, precision: Precision = "input"
) -> NDArray[numpy.floating]:
    # Keep the pre-policy scalar rules in input mode. Explicit scalar conversion
    # and promoted pixels make float64 mode independent of weak-scalar rules.
    if precision == "float64":
        thr = float(thr)
    return (thr / 100) * values.max(keepdims=True)


def _manders_pair(
    fi: NDArray[numpy.floating],
    si: NDArray[numpy.floating],
    thr: float,
    *,
    precision: Precision = "input",
) -> tuple[float, float]:
    fi, si = promote_float_pixels(fi, precision), promote_float_pixels(si, precision)
    tff = _percentage_threshold(fi, thr, precision)
    tss = _percentage_threshold(si, thr, precision)
    combined = (fi >= tff) & (si >= tss)
    if not combined.any():
        return 0.0, 0.0
    # Thresholds stay in the input dtype; sums are float64, as CellProfiler's are.
    tot_fi = fi[fi >= tff].sum(dtype=numpy.float64)
    tot_si = si[si >= tss].sum(dtype=numpy.float64)
    # Match historical behaviour: when tot is 0, propagate NaN.
    with numpy.errstate(invalid="ignore", divide="ignore"):
        M1 = float(fi[combined].sum(dtype=numpy.float64) / tot_fi)
        M2 = float(si[combined].sum(dtype=numpy.float64) / tot_si)
    return M1, M2


def _overlap_intersection(fi, si, thr, precision):
    return (fi >= _percentage_threshold(fi, thr, precision)) & (
        si >= _percentage_threshold(si, thr, precision)
    )


def _overlap_pair(
    fi: NDArray[numpy.floating],
    si: NDArray[numpy.floating],
    thr: float,
    *,
    precision: Precision = "input",
) -> tuple[float, float, float]:
    fi, si = promote_float_pixels(fi, precision), promote_float_pixels(si, precision)
    combined = _overlap_intersection(fi, si, thr, precision)
    if not combined.any():
        return 0.0, 0.0, 0.0
    fi_t = fi[combined]
    si_t = si[combined]
    # Integer products wrap in the input dtype (e.g. uint16 * uint16) and float16
    # products overflow above 256, so form those products in float64. float32
    # products stay float32, as CellProfiler's are. Thresholds above are still
    # applied to the original values.
    if fi_t.dtype.kind in "biu" or fi_t.dtype.itemsize < 4:
        fi_t = fi_t.astype(numpy.float64)
    if si_t.dtype.kind in "biu" or si_t.dtype.itemsize < 4:
        si_t = si_t.astype(numpy.float64)
    # Keep NumPy float64 scalars so that a zero denominator (a channel that is
    # zero throughout the combined region) yields NaN instead of raising
    # ZeroDivisionError, matching the other percentage-threshold metrics.
    fpsq = numpy.sum(fi_t * fi_t, dtype=numpy.float64)
    spsq = numpy.sum(si_t * si_t, dtype=numpy.float64)
    prod = numpy.sum(fi_t * si_t, dtype=numpy.float64)
    with numpy.errstate(invalid="ignore", divide="ignore"):
        # Normalize sequentially: multiplying the squared sums can over/underflow
        # even when both sums and the correct overlap are representable.
        overlap = (prod / numpy.sqrt(fpsq)) / numpy.sqrt(spsq)
        K1 = float(prod / fpsq)
        K2 = float(prod / spsq)
    return overlap, K1, K2


def _rwc_pair(
    fi: NDArray[numpy.floating],
    si: NDArray[numpy.floating],
    thr: float,
    *,
    precision: Precision = "input",
) -> tuple[float, float]:
    fi, si = promote_float_pixels(fi, precision), promote_float_pixels(si, precision)
    # Equal values receive the same dense rank; stable ordering of ties is
    # unnecessary. A single-key argsort avoids lexsort's stable-sort overhead.
    Rank1 = numpy.argsort(fi)
    Rank2 = numpy.argsort(si)
    Rank1_U = numpy.hstack([[False], fi[Rank1[:-1]] != fi[Rank1[1:]]])
    Rank2_U = numpy.hstack([[False], si[Rank2[:-1]] != si[Rank2[1:]]])
    Rank1_S = numpy.cumsum(Rank1_U)
    Rank2_S = numpy.cumsum(Rank2_U)
    Rank_im1 = numpy.zeros(fi.shape, dtype=int)
    Rank_im2 = numpy.zeros(si.shape, dtype=int)
    Rank_im1[Rank1] = Rank1_S
    Rank_im2[Rank2] = Rank2_S

    R = max(Rank_im1.max(), Rank_im2.max()) + 1
    Di = abs(Rank_im1 - Rank_im2)
    weight = (R - Di) * 1.0 / R

    tff = _percentage_threshold(fi, thr, precision)
    tss = _percentage_threshold(si, thr, precision)
    combined = (fi >= tff) & (si >= tss)
    if not combined.any():
        return 0.0, 0.0
    fi_t = fi[combined]
    si_t = si[combined]
    w_t = weight[combined]
    tot_fi = fi[fi >= tff].sum(dtype=numpy.float64)
    tot_si = si[si >= tss].sum(dtype=numpy.float64)
    with numpy.errstate(invalid="ignore", divide="ignore"):
        RWC1 = float((fi_t * w_t).sum() / tot_fi)
        RWC2 = float((si_t * w_t).sum() / tot_si)
    return RWC1, RWC2


def _undefined_costes(reason: str) -> tuple[float, float]:
    # Single-object APIs warn for their one object.
    warnings.warn(f"Undefined Costes result: {reason}", RuntimeWarning, stacklevel=3)
    return numpy.nan, numpy.nan


def _warn_undefined_costes(counts: dict[str, int]) -> None:
    """One warning per undefined reason, with its number of objects."""
    for reason, count in counts.items():
        objects = "object" if count == 1 else "objects"
        warnings.warn(
            f"Undefined Costes result for {count} {objects}: {reason}",
            RuntimeWarning,
            stacklevel=3,
        )


def _validate_costes_scale(scale_max: int) -> int:
    # A one-step grid silently collapses the search. Limit grids to the integer
    # precisions historically supported here and representable by float64.
    if (
        isinstance(scale_max, (bool, numpy.bool_))
        or not isinstance(scale_max, Integral)
        or not 2 <= scale_max <= 2**32 - 1
    ):
        raise ValueError("scale_max must be an integer between 2 and 2**32 - 1")
    return int(scale_max)


def _canonical_costes_pixels(values, scale):
    """Use division encoding for exact reciprocal-normalized integer grid levels.

    Recognize the encodings used by img_as_float and by a float32 division (how
    CellProfiler and the featurizer scale integer images) without tolerance-snapping
    other floats. Float32 levels are distinct only below 2**24, so larger scales
    keep the float64 encodings alone. Apply per object to bound scratch memory and
    ignore background pixels.
    """
    # Only probe the nonzero grid range, avoiding nonfinite/overflow and subnormal
    # arithmetic on invalid or unrelated values. Zero is already canonical.
    eligible = (values >= 1.0 / scale) & (values <= 1)
    original = values[eligible]
    levels = numpy.rint(original * scale)
    canonical = levels / scale
    encoded = original == levels * (1.0 / scale)
    if scale < 2**24:
        encoded |= original == canonical.astype(numpy.float32)
    if numpy.any(encoded & (original != canonical)):
        values = values.copy()
        values[eligible] = numpy.where(encoded, canonical, original)
    return values


def _prepare_costes_inputs(pixels_1, pixels_2, scale_max):
    """Keep acquisition scale independent of the normalized array dtype."""
    first, second = numpy.asarray(pixels_1), numpy.asarray(pixels_2)
    scale = _costes_scale(first, second, scale_max)
    return _costes_float64(first, scale), _costes_float64(second, scale), scale


def _costes_scale(first, second, scale_max) -> int:
    """The acquisition scale for two Costes images, after checking them."""
    if first.shape != second.shape:
        raise ValueError("Costes images must have the same shape")
    if scale_max is None:
        if first.dtype != second.dtype or first.dtype.kind != "u":
            raise ValueError(
                "Costes requires explicit scale_max for float, signed, or mixed-dtype "
                "inputs (e.g. scale_max=65535 for normalized 16-bit images)"
            )
        scale_max = numpy.iinfo(first.dtype).max
    scale = _validate_costes_scale(scale_max)
    for image in (first, second):
        if image.dtype.kind not in "uif":
            raise ValueError(
                "Costes pixels must be real integer or floating-point arrays"
            )
    return scale


def _costes_float64(image, scale):
    """Normalized float64 pixels: integer images are divided by the scale."""
    values = image.astype(numpy.float64, copy=False)
    return values / scale if image.dtype.kind in "ui" else values


def _invalid_costes_reason(fi, si) -> str | None:
    """Why the object's Costes result is undefined, or ``None`` if it is valid."""
    if fi.shape != si.shape or fi.ndim != 1:
        raise ValueError("Costes threshold helpers require equal-shape 1D pixel arrays")
    if fi.size < 3 or not (numpy.isfinite(fi).all() and numpy.isfinite(si).all()):
        return "fewer than three paired pixels or non-finite signal"
    if fi.min() < 0 or si.min() < 0 or fi.max() > 1 or si.max() > 1:
        raise ValueError(OUTSIDE_UNIT)
    non_zero = (fi > 0) | (si > 0)
    if numpy.count_nonzero(non_zero) < 3:
        return "fewer than three nonzero paired pixels"
    if numpy.ptp(fi[non_zero]) == 0 or numpy.ptp(si[non_zero]) == 0:
        return "constant channel in the regression subset"
    return None


_COSTES_NEAR_CONSTANT = numpy.finfo(numpy.float64).eps ** 0.75
_COSTES_TINY = numpy.finfo(numpy.float64).tiny


def _costes_background_correlation(fi, si, selected) -> tuple[float, bool]:
    """Return the correlation and whether it is safe to reuse without warnings."""
    # Linear search permits two pairs; bisection skips them before calling here.
    first, second = fi[selected], si[selected]
    if first.size < 2:
        return numpy.nan, False
    # Costes uses only the statistic, not pearsonr's distribution/p-value.
    # Inputs are normalized to [0, 1]. Delegate numerically delicate inputs
    # back to SciPy (including its NearConstantInputWarning policy).
    # Nonempty, 1-D float64 arrays: sum/size is mean's exact reduction without
    # its generic axis/dtype/count validation on every search probe.
    first_mean = first.sum() / first.size
    second_mean = second.sum() / second.size
    xm, ym = first - first_mean, second - second_mean
    xx, yy = numpy.dot(xm, xm), numpy.dot(ym, ym)
    normxm, normym = math.sqrt(xx), math.sqrt(yy)
    if (
        first.size == 2
        or min(xx, yy) < _COSTES_TINY
        or not math.isfinite(xx + yy)
        or normxm < _COSTES_NEAR_CONSTANT * abs(first_mean)
        or normym < _COSTES_NEAR_CONSTANT * abs(second_mean)
    ):
        # Constants are a subset of this guard; avoid two full min/max scans
        # on the normal path while preserving the silent constant-subset NaN.
        if numpy.ptp(first) == 0 or numpy.ptp(second) == 0:
            return numpy.nan, False
        return float(scipy.stats.pearsonr(first, second)[0]), False
    r = float(numpy.dot(xm, ym) / normxm / normym)
    # Preserve Faster's sign and Fast's step-size decisions despite differences
    # in SciPy/NumPy reduction implementations across supported versions.
    if any(abs(r - boundary) < 1e-12 for boundary in (0.0, 0.25, 0.35, 0.45)):
        return float(scipy.stats.pearsonr(first, second)[0]), False
    # Only reuse the warning-free fast path. SciPy fallbacks must still run
    # on each probe so warning categories/counts/filter behavior survive.
    return min(1.0, max(-1.0, r)), True


def _costes_pair(
    fi: NDArray[numpy.floating],
    si: NDArray[numpy.floating],
    scale: int,
    fast_costes: str,
) -> tuple[float, float, str | None]:
    """One object's coefficients, and why they are undefined (``None`` if not)."""
    fi = _canonical_costes_pixels(fi, scale)
    si = _canonical_costes_pixels(si, scale)
    search = _bisection_search if fast_costes == M_FASTER else _linear_search
    thr_fi, thr_si, reason = search(fi, si, scale, fast_costes)
    if reason is not None:
        return numpy.nan, numpy.nan, reason
    return _costes_coefficients(fi, si, thr_fi, thr_si)


def _costes_coefficients(fi, si, thr_fi, thr_si):
    """Reduce one object's signals using thresholds fitted at either scope."""
    if not (numpy.isfinite(thr_fi) and numpy.isfinite(thr_si)):
        return numpy.nan, numpy.nan, None
    fi_above = fi > thr_fi
    si_above = si > thr_si
    combined = fi_above & si_above
    tot_fi = fi[fi >= thr_fi].sum()
    tot_si = si[si >= thr_si].sum()
    if tot_fi <= 0 or tot_si <= 0:
        return numpy.nan, numpy.nan, "zero above-threshold intensity denominator"
    c1 = float(fi[combined].sum() / tot_fi)
    return c1, float(si[combined].sum() / tot_si), None


# ---------------------------------------------------------------------------
# Per-label pixel iteration using find_objects (bounding box slicing)
# ---------------------------------------------------------------------------


def _iter_label_pixels(
    pixels_1: NDArray[numpy.floating],
    pixels_2: NDArray[numpy.floating],
    masks: NDArray[numpy.integer],
) -> Iterator[
    tuple[NDArray[numpy.floating], NDArray[numpy.floating]] | tuple[None, None]
]:
    """Yield (fi, si) per label using bounding boxes; (None, None) for empty labels."""
    objects = scipy.ndimage.find_objects(masks)
    for label_idx, sl in enumerate(objects, start=1):
        if sl is None:
            yield None, None
            continue
        local = masks[sl] == label_idx
        fi = pixels_1[sl][local]
        si = pixels_2[sl][local]
        yield fi, si


# ---------------------------------------------------------------------------
# Public single-mask (binary) entry points — kept for API compatibility.
# These accept a boolean mask and return scalar features for that single object.
# ---------------------------------------------------------------------------


def extract_pixels(
    pixels_1: NDArray[numpy.floating],
    pixels_2: NDArray[numpy.floating],
    mask: NDArray[numpy.integer],
) -> tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray, numpy.ndarray]:
    fi = pixels_1[mask]
    si = pixels_2[mask]
    labels = mask.astype(numpy.uint32)[mask]
    labels.setflags(write=False)
    lrange = numpy.arange(labels.max(), dtype=numpy.int32) + 1
    return fi, si, labels, lrange


def get_correlation_pearson_ind(
    pixels_1: NDArray[numpy.floating],
    pixels_2: NDArray[numpy.floating],
    mask: NDArray[numpy.integer],
) -> dict[str, float]:
    fi = pixels_1[mask]
    si = pixels_2[mask]
    corr, slope = _pearson_pair(fi, si)
    return {F_CORRELATION_FORMAT: corr, F_SLOPE_FORMAT: slope}


def get_correlation_manders_fold_ind(
    pixels_1: NDArray[numpy.floating],
    pixels_2: NDArray[numpy.floating],
    mask: NDArray[numpy.integer],
    thr: int = 15,
    *,
    precision: Precision = "input",
) -> dict[str, float]:
    """Measure Manders fold coefficients for one mask.

    See :func:`get_correlation_manders_fold` for the effect of ``precision``
    on threshold comparisons.
    """
    fi = pixels_1[mask]
    si = pixels_2[mask]
    M1, M2 = _manders_pair(fi, si, thr, precision=precision)
    return {f"{F_MANDERS_FORMAT}_1": M1, f"{F_MANDERS_FORMAT}_2": M2}


def get_correlation_rwc_ind(
    pixels_1: NDArray[numpy.floating],
    pixels_2: NDArray[numpy.floating],
    mask: NDArray[numpy.integer],
    thr: int = 15,
    *,
    precision: Precision = "input",
) -> dict[str, float]:
    """Measure rank-weighted colocalization coefficients for one mask.

    See :func:`get_correlation_rwc` for the effect of ``precision``
    on threshold comparisons.
    """
    fi = pixels_1[mask]
    si = pixels_2[mask]
    RWC1, RWC2 = _rwc_pair(fi, si, thr, precision=precision)
    return {f"{F_RWC_FORMAT}_1": RWC1, f"{F_RWC_FORMAT}_2": RWC2}


def get_correlation_costes_ind(
    pixels_1: NDArray[numpy.number],
    pixels_2: NDArray[numpy.number],
    mask: NDArray[numpy.bool_],
    fast_costes: str = M_FASTER,
    thr: int = 15,
    *,
    scale_max: int | None = None,
) -> dict[str, float]:
    """Single boolean-mask Costes measurement; see get_correlation_costes.

    ``thr`` is retained for API compatibility and is not used by Costes.
    """
    first, second, scale = _prepare_costes_inputs(pixels_1, pixels_2, scale_max)
    if mask.shape != first.shape or mask.dtype != bool:
        raise ValueError(
            "Costes single-object mask must be boolean and match the images"
        )
    if fast_costes not in (M_FASTER, M_FAST, M_ACCURATE):
        raise ValueError("Unknown Costes threshold-search mode")
    C1, C2, reason = _costes_pair(first[mask], second[mask], scale, fast_costes)
    if reason is not None:
        _undefined_costes(reason)
    return {f"{F_COSTES_FORMAT}_1": C1, f"{F_COSTES_FORMAT}_2": C2}


def get_correlation_overlap_ind(
    pixels_1: NDArray[numpy.floating],
    pixels_2: NDArray[numpy.floating],
    mask: NDArray[numpy.integer],
    thr: int = 15,
    *,
    precision: Precision = "input",
) -> dict[str, float]:
    """Measure overlap and k1/k2 coefficients for one mask.

    See :func:`get_correlation_overlap` for the effect of ``precision``
    on threshold comparisons.
    """
    fi = pixels_1[mask]
    si = pixels_2[mask]
    overlap, K1, K2 = _overlap_pair(fi, si, thr, precision=precision)
    return {
        F_OVERLAP_FORMAT: overlap,
        f"{F_K_FORMAT}_1": K1,
        f"{F_K_FORMAT}_2": K2,
    }


# ---------------------------------------------------------------------------
# Costes' automated threshold (CellProfiler boundary policy, explicit scale).
# first_pixels/second_pixels are compatibility args.
# ---------------------------------------------------------------------------


def _costes_step_multiplier(correlation: float) -> int:
    """Fast linear search takes larger steps while correlation is far above zero."""
    for cutoff, multiplier in ((0.45, 10), (0.35, 5), (0.25, 2)):
        if correlation > cutoff:
            return multiplier
    return 1


def linear_costes(
    first_pixels: NDArray[numpy.floating] | None,
    second_pixels: NDArray[numpy.floating] | None,
    fi: NDArray[numpy.floating],
    si: NDArray[numpy.floating],
    scale_max: int = 255,
    fast_costes: str = M_FASTER,
) -> tuple[float, float]:
    """
    Finds the Costes Automatic Threshold for colocalization using a linear algorithm.
    Candiate thresholds are gradually decreased until Pearson R falls below 0.
    If "Fast" mode is enabled the "steps" between tested thresholds will be increased
    when Pearson R is much greater than 0. Inputs must be normalized 1D arrays.
    As in CellProfiler, insufficient background pixels end the search at the
    current thresholds; no final background-validity veto is applied.
    """
    thr_fi, thr_si, reason = _linear_search(fi, si, scale_max, fast_costes)
    return (thr_fi, thr_si) if reason is None else _undefined_costes(reason)


def _linear_search(
    fi: NDArray[numpy.floating],
    si: NDArray[numpy.floating],
    scale_max: int,
    fast_costes: str,
) -> tuple[float, float, str | None]:
    """:func:`linear_costes`' thresholds, and why they are undefined (or ``None``)."""
    scale_max = _validate_costes_scale(scale_max)
    fi, si = numpy.asarray(fi, dtype=float), numpy.asarray(si, dtype=float)
    reason = _invalid_costes_reason(fi, si)
    if reason is not None:
        return numpy.nan, numpy.nan, reason
    i_step = 1 / scale_max
    non_zero = (fi > 0) | (si > 0)
    fz = fi[non_zero]
    sz = si[non_zero]
    xvar = numpy.var(fz, axis=0, ddof=1)
    yvar = numpy.var(sz, axis=0, ddof=1)

    xmean = numpy.mean(fz, axis=0)
    ymean = numpy.mean(sz, axis=0)

    z = fz + sz
    zvar = numpy.var(z, axis=0, ddof=1)

    covar = 0.5 * (zvar - (xvar + yvar))

    denom = 2 * covar
    num = (yvar - xvar) + numpy.sqrt(
        (yvar - xvar) * (yvar - xvar) + 4 * (covar * covar)
    )
    if abs(covar) <= 8 * numpy.finfo(float).eps * max(xvar, yvar):
        return numpy.nan, numpy.nan, "zero or ill-conditioned covariance"
    a = num / denom
    b = ymean - a * xmean
    if not (numpy.isfinite(a) and numpy.isfinite(b)):
        return numpy.nan, numpy.nan, "non-finite regression"

    # Start at 1 step above the maximum value
    img_max = max(fi.max(), si.max())
    i = i_step * ((img_max // i_step) + 1)

    num_true = None
    fi_max = fi.max()
    si_max = si.max()

    # Initialise without a threshold
    costReg, _ = scipy.stats.pearsonr(fi, si)
    thr_fi_c = i
    thr_si_c = (a * i) + b
    while i > fi_max and (a * i) + b > si_max:
        i -= i_step
    while i > i_step:
        thr_fi_c = i
        thr_si_c = (a * i) + b
        combt = (fi < thr_fi_c) | (si < thr_si_c)
        # CP returns the current thresholds when Pearson has too few pairs.
        positives = numpy.count_nonzero(combt)
        if positives < 2:
            break
        # Only run Pearson if the input has changed. Constant subsets yield NaN
        # and take the ordinary one-step descent, matching CP's comparisons.
        if positives != num_true:
            costReg, _ = _costes_background_correlation(fi, si, combt)
            num_true = positives
        if costReg <= 0:
            break
        # Accurate mode and thresholds below ten grid steps never skip candidates.
        multiplier = 1
        if fast_costes != M_ACCURATE and i >= i_step * 10:
            multiplier = _costes_step_multiplier(costReg)
        i -= i_step * multiplier
    return float(thr_fi_c), float(thr_si_c), None


def bisection_costes(
    first_pixels: NDArray[numpy.floating] | None,
    second_pixels: NDArray[numpy.floating] | None,
    fi: NDArray[numpy.floating],
    si: NDArray[numpy.floating],
    scale_max: int = 255,
    fast_costes: str = M_FASTER,
) -> tuple[float, float]:
    """
    Finds the Costes Automatic Threshold for colocalization using a bisection algorithm.
    Candidate thresholds are selected from within a window of possible intensities,
    this window is narrowed based on the R value of each tested candidate.
    We're looking for the first point below 0, and R value can become highly variable
    at lower thresholds in some samples. Therefore the candidate tested in each
    loop is 1/6th of the window size below the maximum value (as opposed to the midpoint).
    Inputs must be normalized 1D arrays. As in CellProfiler, the search retains
    its boundary fallback when no nonnegative candidate is found and does not
    validate the background again after choosing the final thresholds.
    """
    thr_fi, thr_si, reason = _bisection_search(fi, si, scale_max, fast_costes)
    return (thr_fi, thr_si) if reason is None else _undefined_costes(reason)


def _bisection_search(
    fi: NDArray[numpy.floating],
    si: NDArray[numpy.floating],
    scale_max: int,
    fast_costes: str,
) -> tuple[float, float, str | None]:
    """:func:`bisection_costes`' thresholds, and why they are undefined (or ``None``)."""
    scale_max = _validate_costes_scale(scale_max)
    fi, si = numpy.asarray(fi, dtype=float), numpy.asarray(si, dtype=float)
    reason = _invalid_costes_reason(fi, si)
    if reason is not None:
        return numpy.nan, numpy.nan, reason

    non_zero = (fi > 0) | (si > 0)
    fz = fi[non_zero]
    sz = si[non_zero]
    xvar = numpy.var(fz, axis=0, ddof=1)
    yvar = numpy.var(sz, axis=0, ddof=1)

    xmean = numpy.mean(fz, axis=0)
    ymean = numpy.mean(sz, axis=0)

    z = fz + sz
    zvar = numpy.var(z, axis=0, ddof=1)

    covar = 0.5 * (zvar - (xvar + yvar))

    denom = 2 * covar
    num = (yvar - xvar) + numpy.sqrt(
        (yvar - xvar) * (yvar - xvar) + 4 * (covar * covar)
    )
    if abs(covar) <= 8 * numpy.finfo(float).eps * max(xvar, yvar):
        return numpy.nan, numpy.nan, "zero or ill-conditioned covariance"
    a = num / denom
    b = ymean - a * xmean
    if not (numpy.isfinite(a) and numpy.isfinite(b)):
        return numpy.nan, numpy.nan, "non-finite regression"

    # Initialise variables
    left: float = 1
    right: float = scale_max
    mid: float = ((right - left) // (6 / 5)) + left
    lastmid: float = 0
    # CP's boundary fallback: if no nonnegative candidate is found, use zero
    # for the first threshold and the fitted intercept for the second.
    valid: float = 1
    iterations = 0
    previous_selected: NDArray[numpy.bool_] | slice | None = None
    combt: NDArray[numpy.bool_] | slice
    previous_count = -1
    previous_correlation = numpy.nan
    fi_max, si_max = fi.max(), si.max()
    while lastmid != mid:
        iterations += 1
        if iterations > 256:
            return numpy.nan, numpy.nan, "bisection did not converge"
        thr_fi_c = mid / scale_max
        thr_si_c = (a * thr_fi_c) + b
        if thr_fi_c > fi_max or thr_si_c > si_max:
            # The OR selects every pixel. Avoid mask construction, recounting,
            # and advanced-index copies on the high-threshold probes.
            combt = slice(None)
            count = fi.size
        else:
            selected: NDArray[numpy.bool_] = (fi < thr_fi_c) | (si < thr_si_c)
            count = int(numpy.count_nonzero(selected))
            combt = selected
        if count <= 2:
            left = mid - 1
        else:
            # For nonnegative slopes both cutoffs move together: subsets are
            # nested, so equal cardinality proves equality even on backtracking.
            same_subset = count == previous_count and (
                a >= 0
                # Every slice here is slice(None), denoting the full input.
                or (isinstance(combt, slice) and isinstance(previous_selected, slice))
                or (
                    isinstance(combt, numpy.ndarray)
                    and isinstance(previous_selected, numpy.ndarray)
                    and numpy.array_equal(combt, previous_selected)
                )
            )
            if same_subset:
                costReg = previous_correlation
            else:
                costReg, cacheable = _costes_background_correlation(fi, si, combt)
                previous_count = count if cacheable else -1
                previous_selected = combt if a < 0 else None
                previous_correlation = costReg
            if costReg < 0:
                left = mid - 1
            elif costReg >= 0:
                right = mid + 1
                valid = mid
            # NaN (constant background) leaves the bounds unchanged, as in CP.
        lastmid = mid
        divisor = 6 / 5 if right - left > 6 else 2
        mid = ((right - left) // divisor) + left

    thr_fi_c = (valid - 1) / scale_max
    thr_si_c = (a * thr_fi_c) + b
    return float(thr_fi_c), float(thr_si_c), None


# MODIFIED: This reproduces the behaviour of the block at
#  https://github.com/cellprofiler/CellProfiler/blob/450abdc2eaa0332cb6d1d4aaed4bf0a4b843368d/src/subpackages/core/cellprofiler_core/image/abstract_image/file/_file_image.py#L396-L405
def infer_scale(data: numpy.ndarray) -> int:
    if data.dtype in [numpy.int8, numpy.uint8]:
        scale = 255
    elif data.dtype in [numpy.int16, numpy.uint16]:
        scale = 65535
    elif data.dtype == numpy.int32:
        scale = 2**32 - 1
    elif data.dtype == numpy.uint32:
        scale = 2**32
    else:
        scale = 1

    return scale


# ---------------------------------------------------------------------------
# Public multi-label entry points. These iterate per label using find_objects
# (bounding-box slicing) and use plain numpy reductions per label rather than
# scipy.ndimage.sum / maximum across the full label image.
# ---------------------------------------------------------------------------


def _check_shapes(pixels_1, pixels_2, masks) -> None:
    """Reject labels and channels that differ in shape or rank, as the numba
    backend does (no mask broadcasting). Costes runs its own checks."""
    each_volume(masks, pixels_1)
    each_volume(masks, pixels_2)


def _values(per_object: list[float]) -> NDArray[numpy.float64]:
    """One feature's per-object values, in label order."""
    return numpy.array(per_object, dtype=numpy.float64)


@per_image_pair_batch
def get_correlation_pearson(
    pixels_1: NDArray[numpy.floating],
    pixels_2: NDArray[numpy.floating],
    masks: NDArray[numpy.integer],
) -> dict[str, NDArray[numpy.float64]] | list[dict[str, NDArray[numpy.float64]]]:
    """Per-object Pearson correlation and slope between two channels.

    For finite pixels, a constant first channel (including a singleton) gives
    NaN for both measurements. If only the second channel is constant, the
    correlation is NaN and the slope is zero.

    Labels must be contiguous ``1..N`` (see :func:`cp_measure._sanitize.sanitize`).
    """
    _check_shapes(pixels_1, pixels_2, masks)
    corrs: list[float] = []
    slopes: list[float] = []
    for fi, si in _iter_label_pixels(pixels_1, pixels_2, masks):
        if fi is None or si is None or fi.size == 0:
            corrs.append(0.0)
            slopes.append(0.0)
            continue
        corr, slope = _pearson_pair(fi, si)
        corrs.append(corr)
        slopes.append(slope)
    return {F_CORRELATION_FORMAT: _values(corrs), F_SLOPE_FORMAT: _values(slopes)}


@per_image_pair_batch
def get_correlation_manders_fold(
    pixels_1: NDArray[numpy.floating],
    pixels_2: NDArray[numpy.floating],
    masks: NDArray[numpy.integer],
    thr: int = 15,
    *,
    precision: Precision = "input",
) -> dict[str, NDArray[numpy.float64]] | list[dict[str, NDArray[numpy.float64]]]:
    """Per-object Manders fold coefficients between two channels.

    Labels must be contiguous ``1..N`` (see :func:`cp_measure._sanitize.sanitize`).
    ``precision="input"`` (default) keeps thresholds and comparisons in the
    pixel dtype, as CellProfiler does, and sums in float64. ``"float64"`` widens float16 and float32 pixels before
    calculating percentage-of-maximum thresholds, comparing pixels, and
    computing products and sums. Comparisons remain ``>=``, but rounding can
    change which pixels meet a threshold. Integer and wider floats are unchanged.
    """
    validate_precision(precision)
    _check_shapes(pixels_1, pixels_2, masks)
    m1_list: list[float] = []
    m2_list: list[float] = []
    for fi, si in _iter_label_pixels(pixels_1, pixels_2, masks):
        if fi is None or si is None or fi.size == 0:
            m1_list.append(0.0)
            m2_list.append(0.0)
            continue
        M1, M2 = _manders_pair(fi, si, thr, precision=precision)
        m1_list.append(M1)
        m2_list.append(M2)
    return {
        f"{F_MANDERS_FORMAT}_1": _values(m1_list),
        f"{F_MANDERS_FORMAT}_2": _values(m2_list),
    }


def _rwc_object_set(
    pixels_1: NDArray[numpy.floating],
    pixels_2: NDArray[numpy.floating],
    masks: NDArray[numpy.integer],
    thr: float,
) -> dict[str, NDArray[numpy.float64]]:
    """CP-style dense ranks across foreground, with per-object reductions."""
    nobjects = int(masks.max(initial=0))
    if nobjects == 0:
        return {
            f"{F_RWC_FORMAT}_1": numpy.zeros(0),
            f"{F_RWC_FORMAT}_2": numpy.zeros(0),
        }
    foreground = masks > 0
    labels = masks[foreground].astype(numpy.intp, copy=False)
    fi, si = pixels_1[foreground], pixels_2[foreground]
    if not (numpy.isfinite(fi).all() and numpy.isfinite(si).all()):
        raise ValueError("object_set ranking requires finite foreground intensities")
    _, rank1 = numpy.unique(fi, return_inverse=True)
    _, rank2 = numpy.unique(si, return_inverse=True)
    rank_count = max(rank1.max(), rank2.max()) + 1
    weights = (rank_count - numpy.abs(rank1 - rank2)) * 1.0 / rank_count

    indices = numpy.arange(1, nobjects + 1)
    # Array-valued maxima retain CP's float32 threshold arithmetic, including
    # boundary pixels. This is intentionally independent of the local API.
    threshold1 = (thr / 100) * scipy.ndimage.maximum(fi, labels, indices)
    threshold2 = (thr / 100) * scipy.ndimage.maximum(si, labels, indices)
    above1 = fi >= threshold1[labels - 1]
    above2 = si >= threshold2[labels - 1]
    joint = above1 & above2

    def reduce(
        values: NDArray[numpy.floating], selected: NDArray[numpy.bool_]
    ) -> NDArray[numpy.float64]:
        # bincount returns integer zeros for empty inputs even with weights.
        return numpy.bincount(labels[selected], weights=values, minlength=nobjects + 1)[
            1:
        ].astype(numpy.float64, copy=False)

    has_joint = numpy.bincount(labels[joint], minlength=nobjects + 1)[1:] > 0
    results: list[NDArray[numpy.float64]] = []
    for pixels, above in ((fi, above1), (si, above2)):
        numerator = reduce(pixels[joint] * weights[joint], joint)
        denominator = reduce(pixels[above], above)
        result = numpy.zeros(nobjects)
        # Preserve the existing API: absent/no-joint objects return zero;
        # an object with joint pixels but zero total signal returns NaN.
        with numpy.errstate(divide="ignore", invalid="ignore"):
            numpy.divide(numerator, denominator, out=result, where=has_joint)
        results.append(result)
    return {f"{F_RWC_FORMAT}_1": results[0], f"{F_RWC_FORMAT}_2": results[1]}


@per_image_pair_batch
def get_correlation_rwc(
    pixels_1: NDArray[numpy.floating],
    pixels_2: NDArray[numpy.floating],
    masks: NDArray[numpy.integer],
    thr: int = 15,
    *,
    precision: Precision = "input",
    rank_scope: str = "object",
) -> dict[str, NDArray[numpy.float64]] | list[dict[str, NDArray[numpy.float64]]]:
    """Per-object rank-weighted colocalization coefficients between two channels.

    ``rank_scope="object"`` preserves the historical default: rank each object's
    pixels independently. ``rank_scope="object_set"`` uses CellProfiler 4.2.8's
    dense ranks across all foreground objects, then reduces per object. Other
    objects can therefore affect an object's result in object-set mode.
    Background is excluded; object-set mode requires finite foreground pixels.
    Existing empty/absent and zero-signal return conventions are retained.

    Labels must be contiguous ``1..N`` (see :func:`cp_measure._sanitize.sanitize`).
    ``precision="input"`` (default) keeps thresholds and comparisons in the
    pixel dtype, as CellProfiler does, and sums in float64. ``"float64"`` widens float16 and float32 pixels before
    calculating percentage-of-maximum thresholds, comparing pixels, and
    computing products and sums. Comparisons remain ``>=``, but rounding can
    change which pixels meet a threshold. Integer and wider floats are unchanged.
    """
    validate_precision(precision)
    _check_shapes(pixels_1, pixels_2, masks)
    if rank_scope == "object_set":
        return _rwc_object_set(
            promote_float_pixels(pixels_1, precision),
            promote_float_pixels(pixels_2, precision),
            masks,
            float(thr) if precision == "float64" else thr,
        )
    if rank_scope != "object":
        raise ValueError("rank_scope must be 'object' or 'object_set'")
    r1: list[float] = []
    r2: list[float] = []
    for fi, si in _iter_label_pixels(pixels_1, pixels_2, masks):
        if fi is None or si is None or fi.size == 0:
            r1.append(0.0)
            r2.append(0.0)
            continue
        RWC1, RWC2 = _rwc_pair(fi, si, thr, precision=precision)
        r1.append(RWC1)
        r2.append(RWC2)
    return {f"{F_RWC_FORMAT}_1": _values(r1), f"{F_RWC_FORMAT}_2": _values(r2)}


@per_image_pair_batch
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
    """Per-object Costes coefficients with an explicit acquisition grid.

    For ``fast_costes``, use ``"Faster"`` (default, bisection) for general-purpose
    featurization. Choose ``"Accurate"`` for the original Costes descending
    threshold search, or ``"Fast"`` for a descending search that skips some
    candidate thresholds. The modes can produce different coefficients or
    differ in whether they return NaN. Set this option through the featurizer
    with ``correlation_costes_params={"fast_costes": "Accurate"}``, for example.

    Float pixels must already be in [0, 1] and require ``scale_max`` (e.g.
    65535 for normalized 16-bit data). Integer pixels are divided by this
    scale internally. If both images have the same unsigned integer dtype,
    its storage maximum is inferred when ``scale_max`` is omitted. Supply
    the acquisition maximum for lower-bit-depth data in a larger container.
    Signed or mixed-dtype inputs always require an explicit common scale.
    Exact reciprocal-multiply encodings of integer grid levels (as produced by
    ``img_as_float``) are mapped to the integer path's division encoding. Other
    float values are not quantized or tolerance-snapped to the grid.

    Small or constant threshold-search backgrounds do not veto the returned
    coefficients; boundary results (including zero/one) are left for downstream
    quality control. Invalid signals, undefined regressions and zero signal
    denominators still return NaN. Each image warns once per undefined reason
    (:class:`RuntimeWarning`), with the number of objects.
    ``thr`` is retained but unused. Input arrays are
    never modified. Labels must be contiguous ``1..N``; use the bulk API or
    :func:`cp_measure._sanitize.sanitize` for arbitrary IDs. ``scipy_ties`` only
    affects the numba backend (this backend always decides with SciPy); it is
    accepted here so the same parameters work with both backends.

    ``scope="object"`` fits thresholds independently for each object (default).
    ``scope="image"`` fits once over the whole image, including background.
    Coefficients remain per-object in either scope. Image scope is independent
    of ``scipy_ties``.

    ``precision="input"`` independently selects input-precision regression and
    historical NumPy 1.x / SciPy 1.9 arithmetic. It does not change fitting scope.
    Integer images normalize to float32; float32/64 inputs retain their dtype
    and values without grid canonicalization. Both backends return the same
    values, regardless of ``scipy_ties``; the numba backend compiles only the
    image-scope Faster search.
    To reproduce the tested CellProfiler 4.2.8 workflow, combine ``scope="image"``
    and ``precision="input"`` with matching normalized float32 inputs and scale.
    For image-scope input-precision Faster measurements, ``joint_cutoff="inclusive"``
    includes equality in both numerator comparisons (CP f4f7a371). It does not
    change the fitted thresholds, inclusive denominators, or division policy.
    Image masks/cropping and bitwise reproducibility across platforms are not
    provided. See the measurement notes for the validated reference environment.
    """
    validate_precision(precision)
    _validate_joint_cutoff(joint_cutoff, scope, precision, fast_costes)
    if scope not in ("object", "image"):
        raise ValueError("scope must be 'object' or 'image'")
    if precision == "input":
        return _input_precision_costes(
            pixels_1, pixels_2, masks, scale_max, fast_costes, scope, joint_cutoff
        )
    first, second, scale = _prepare_costes_inputs(pixels_1, pixels_2, scale_max)
    masks = numpy.asarray(masks)
    if masks.shape != first.shape or not numpy.issubdtype(masks.dtype, numpy.integer):
        raise ValueError("Costes labels must be an integer array matching the images")
    if fast_costes not in (M_FASTER, M_FAST, M_ACCURATE):
        raise ValueError("Unknown Costes threshold-search mode")
    if scope == "image":
        return _image_costes(first, second, masks, scale, fast_costes)
    c1: list[float] = []
    c2: list[float] = []
    undefined: dict[str, int] = {}  # objects per reason, in first-seen order
    reason: str | None
    for fi, si in _iter_label_pixels(first, second, masks):
        if fi is None or si is None or fi.size == 0:
            C1, C2, reason = numpy.nan, numpy.nan, "missing or empty object label"
        else:
            C1, C2, reason = _costes_pair(fi, si, scale, fast_costes)
        if reason is not None:
            undefined[reason] = undefined.get(reason, 0) + 1
        c1.append(C1)
        c2.append(C2)
    _warn_undefined_costes(undefined)
    return {f"{F_COSTES_FORMAT}_1": _values(c1), f"{F_COSTES_FORMAT}_2": _values(c2)}


def _image_costes(first, second, masks, scale, mode):
    """Native float64 image-wide fitting with per-object reductions."""
    if masks.ndim not in (2, 3):
        raise ValueError("Costes expects 2D or 3D images")
    if numpy.any(masks < 0):
        raise ValueError(NEGATIVE_LABELS)
    count = int(masks.max(initial=0))
    first_values = numpy.full(count, numpy.nan)
    second_values = numpy.full(count, numpy.nan)
    if count:
        first = _canonical_costes_pixels(first, scale)
        second = _canonical_costes_pixels(second, scale)
        search = _bisection_search if mode == M_FASTER else _linear_search
        first_threshold, second_threshold, fit_reason = search(
            first.ravel(), second.ravel(), scale, mode
        )
        undefined: dict[str, int] = {}
        for index, (object_first, object_second) in enumerate(
            _iter_label_pixels(first, second, masks)
        ):
            if object_first is None or object_second is None:
                reason = "missing or empty object label"
            elif fit_reason is not None:
                reason = fit_reason
            else:
                first_values[index], second_values[index], reason = (
                    _costes_coefficients(
                        object_first, object_second, first_threshold, second_threshold
                    )
                )
            if reason is not None:
                undefined[reason] = undefined.get(reason, 0) + 1
        _warn_undefined_costes(undefined)
    return {
        f"{F_COSTES_FORMAT}_1": first_values,
        f"{F_COSTES_FORMAT}_2": second_values,
    }


def _input_precision_arrays(pixels_1, pixels_2, masks, scale_max, mode):
    """``(first, second, masks, scale)`` for input-precision Costes, with every
    check that needs no pass over the pixels."""
    first, second = numpy.asarray(pixels_1), numpy.asarray(pixels_2)
    scale = _costes_scale(first, second, scale_max)
    masks = numpy.asarray(masks)
    if masks.shape != first.shape or masks.dtype.kind not in "iu":
        raise ValueError("Costes labels must be an integer array matching the images")
    if masks.ndim not in (2, 3):
        raise ValueError("Costes expects 2D or 3D images")
    if mode not in (M_FASTER, M_FAST, M_ACCURATE):
        raise ValueError("Unknown Costes threshold-search mode")
    for image in (first, second):
        if image.dtype.kind not in "ui" and image.dtype.itemsize not in (4, 8):
            raise ValueError(
                "CellProfiler compatibility requires float32 or float64 pixels"
            )
    return first, second, masks, scale


def _input_precision_pixels(pixels_1, pixels_2, masks, scale_max, mode):
    """Validated ``(first, second, masks, scale)`` for input-precision Costes."""
    first, second, masks, scale = _input_precision_arrays(
        pixels_1, pixels_2, masks, scale_max, mode
    )
    if numpy.any(masks < 0):
        raise ValueError(NEGATIVE_LABELS)
    prepared = []
    for image in (first, second):
        if image.dtype.kind in "ui":
            image = image.astype(numpy.float32) / numpy.float32(scale)
        if numpy.isinf(image).any() or numpy.any((image < 0) | (image > 1)):
            raise ValueError(OUTSIDE_UNIT)
        prepared.append(image)
    return prepared[0], prepared[1], masks, scale


def _reemit_warnings(recorded) -> None:
    """Emit each distinct recorded warning once (CellProfiler's search can repeat
    SciPy's warnings at every step)."""
    seen = set()
    for warning in recorded:
        identity = warning.category, str(warning.message)
        if identity not in seen:
            warnings.warn(str(warning.message), warning.category, stacklevel=4)
            seen.add(identity)


def _validate_joint_cutoff(cutoff, scope, precision, mode):
    if cutoff not in ("strict", "inclusive"):
        raise ValueError("joint_cutoff must be 'strict' or 'inclusive'")
    if cutoff == "inclusive" and (scope, precision, mode) != (
        "image",
        "input",
        M_FASTER,
    ):
        raise ValueError(
            "inclusive joint_cutoff requires scope='image', precision='input', Faster"
        )


def _input_precision_costes(
    pixels_1, pixels_2, masks, scale_max, mode, scope, joint_cutoff
):
    from cp_measure.core._costes_compat import image_costes

    *prepared, masks, scale = _input_precision_pixels(
        pixels_1, pixels_2, masks, scale_max, mode
    )
    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always", RuntimeWarning)
        if scope == "image":
            first_values, second_values = image_costes(
                *prepared, masks, scale, mode, inclusive=joint_cutoff == "inclusive"
            )
        else:
            count = int(masks.max(initial=0))
            first_values = numpy.full(count, numpy.nan)
            second_values = numpy.full(count, numpy.nan)
            undefined: dict[str, int] = {}
            for index, (object_first, object_second) in enumerate(
                _iter_label_pixels(*prepared, masks)
            ):
                reason = None
                if object_first is None or object_second is None:
                    reason = "missing or empty object label"
                elif (
                    numpy.count_nonzero(
                        ~numpy.isnan(object_first) & ~numpy.isnan(object_second)
                    )
                    < 2
                ):
                    reason = "fewer than two usable paired pixels"
                else:
                    values = image_costes(
                        object_first,
                        object_second,
                        numpy.ones(object_first.shape, dtype=numpy.int32),
                        scale,
                        mode,
                    )
                    first_values[index], second_values[index] = (
                        values[0][0],
                        values[1][0],
                    )
                if reason is not None:
                    undefined[reason] = undefined.get(reason, 0) + 1
            _warn_undefined_costes(undefined)
    _reemit_warnings(recorded)
    return {
        f"{F_COSTES_FORMAT}_1": first_values,
        f"{F_COSTES_FORMAT}_2": second_values,
    }


@per_image_pair_batch
def get_correlation_overlap(
    pixels_1: NDArray[numpy.floating],
    pixels_2: NDArray[numpy.floating],
    masks: NDArray[numpy.integer],
    thr: int = 15,
    *,
    precision: Precision = "input",
    empty_intersection: str = "object",
) -> dict[str, NDArray[numpy.float64]] | list[dict[str, NDArray[numpy.float64]]]:
    """Per-object overlap and k1/k2 colocalization coefficients between two channels.

    ``empty_intersection="object_set"`` returns NaN for a valid object without
    jointly selected pixels if another object has any. If none do, valid empty
    intersections return zero. Missing labels/data remain NaN in this mode.
    The default (``"object"``) handles each object independently.
    Labels must be contiguous ``1..N`` (see :func:`cp_measure._sanitize.sanitize`).
    For floating-point inputs, ``precision="input"`` (default) keeps thresholds,
    comparisons and float32 products in the pixel dtype, as CellProfiler does,
    and sums in float64. ``"float64"`` widens float16 and
    float32 pixels before calculating percentage-of-maximum thresholds,
    comparing pixels, and computing products and sums. Comparisons remain
    ``>=``, but rounding can change which pixels meet a threshold. Wider
    floating-point inputs are unchanged.
    Integer and boolean inputs use their original values for thresholds and
    comparisons; selected pixels always widen to float64 before products and
    sums, regardless of ``precision``, to prevent integer overflow.
    """
    validate_precision(precision)
    if empty_intersection not in ("object", "object_set"):
        raise ValueError("empty_intersection must be 'object' or 'object_set'")
    _check_shapes(pixels_1, pixels_2, masks)
    overlap_list: list[float] = []
    k1_list: list[float] = []
    k2_list: list[float] = []
    for fi, si in _iter_label_pixels(pixels_1, pixels_2, masks):
        if fi is None or si is None or fi.size == 0:
            overlap = K1 = K2 = 0.0
        else:
            overlap, K1, K2 = _overlap_pair(fi, si, thr, precision=precision)
        overlap_list.append(overlap)
        k1_list.append(K1)
        k2_list.append(K2)
    results = {
        F_OVERLAP_FORMAT: _values(overlap_list),
        f"{F_K_FORMAT}_1": _values(k1_list),
        f"{F_K_FORMAT}_2": _values(k2_list),
    }
    if empty_intersection == "object_set":
        _apply_empty_intersections(results, pixels_1, pixels_2, masks, thr, precision)
    return results


def _apply_empty_intersections(results, first, second, labels, thr, precision):
    """Only amend empty selections; do not reinterpret any computed coefficient."""
    missing = numpy.zeros(len(next(iter(results.values()))), bool)
    selected = numpy.zeros_like(missing)
    for index, (fi, si) in enumerate(_iter_label_pixels(first, second, labels)):
        if fi is None or si is None or numpy.isnan(fi).any() or numpy.isnan(si).any():
            missing[index] = True
        else:
            fi, si = (
                promote_float_pixels(fi, precision),
                promote_float_pixels(si, precision),
            )
            selected[index] = _overlap_intersection(fi, si, thr, precision).any()
    undefined = ~selected if selected.any() else missing
    for values in results.values():
        values[undefined] = numpy.nan
