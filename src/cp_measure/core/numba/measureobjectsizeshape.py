"""Numba-accelerated shape-Zernike backend (`get_zernike`).

Mirrors the NumPy ``_zernike_scores`` flow but replaces its per-moment array
operations and ``bincount`` reductions with the single fused kernel
(:func:`cp_measure.core.numba._zernike.zernike_moments`). This is the UNWEIGHTED
case (binary shape, ``weights ≡ 1``), so with the default boundary the kernel sums a
few Gauss points per row run of pixels instead of every pixel
(:func:`cp_measure.core.numba._zernike._shape_sums`); the normalisation denominator
is the enclosing-circle area ``π·r²`` (vs the radial backend's pixel count), and
only the magnitude is emitted.

The radial LUT (degree-only) comes from :mod:`cp_measure.utils`; the enclosing
circles and pixel coordinates are numba kernels too.
Batch handling is :func:`cp_measure.core.numba._zernike.zernike_per_image`.
"""

from cp_measure.core.measureobjectsizeshape import _zernike_features
from cp_measure.core.numba._zernike import zernike_per_image


def get_zernike(
    masks,
    pixels=None,
    zernike_degree: int = 9,
    *,
    max_workers=None,
    legacy_boundary: bool = False,
):
    """Shape Zernike magnitudes per object; single image/volume or batch.

    ``pixels`` is accepted for signature parity with the numpy baseline but unused
    (shape Zernike is a binary-mask descriptor). ``max_workers`` caps the batch
    thread pool (default: the CPUs this process may use); pass it when nesting under an outer
    parallel map.
    ``legacy_boundary=True`` restores CellProfiler's enclosing circle (the NumPy
    backend's coordinates) and the strict unit-disk cutoff. The default includes rounded boundary pixels.
    """
    return zernike_per_image(
        masks,
        None,
        zernike_degree,
        lambda vr, vi, radii, _counts, indexes: _zernike_features(
            vr, vi, radii, indexes
        ),
        max_workers=max_workers,
        legacy_boundary=legacy_boundary,
    )
