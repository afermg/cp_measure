"""
Wrapper to fetch measurement functions in bulk. We are keeping the ugly filenames to
match the original names. This may change in the future.
"""

from typing import Callable

from cp_measure._sanitize import sanitize as _sanitize
from cp_measure.core import (
    measurecolocalization,
    measuregranularity,
    measureobjectintensity,
    measureobjectintensitydistribution,
    measureobjectsizeshape,
    measuretexture,
)


_CORE: dict[str, Callable] = {
    "radial_distribution": measureobjectintensitydistribution.get_radial_distribution,
    "radial_zernikes": measureobjectintensitydistribution.get_radial_zernikes,
    "intensity": measureobjectintensity.get_intensity,
    "sizeshape": measureobjectsizeshape.get_sizeshape,
    "zernike": measureobjectsizeshape.get_zernike,
    "feret": measureobjectsizeshape.get_feret,
    "texture": measuretexture.get_texture,
    "granularity": measuregranularity.get_granularity,
}

_CORRELATION: dict[str, Callable] = {
    "costes": measurecolocalization.get_correlation_costes,
    "pearson": measurecolocalization.get_correlation_pearson,
    "manders_fold": measurecolocalization.get_correlation_manders_fold,
    "rwc": measurecolocalization.get_correlation_rwc,
    "overlap": measurecolocalization.get_correlation_overlap,
}

# _REGISTRIES holds the NumPy functions. _numba_registries builds the numba ones on
# demand, so numba is imported only when that backend is selected.
_REGISTRIES: dict[str, dict[str, Callable]] = {
    "core": _CORE,
    "correlation": _CORRELATION,
}

# 3D-capable subset of the core registry, by feature name. The 2D-only families are
# the rest of the core registry, derived here so the two lists cannot drift apart
# (the featurizer imports _2D_ONLY from this module).
_3D_FEATURES = ("intensity", "sizeshape", "texture", "granularity")
assert set(_3D_FEATURES) <= set(_CORE), "unknown feature in _3D_FEATURES"
_2D_ONLY = tuple(name for name in _CORE if name not in _3D_FEATURES)


def _numba_registries() -> dict[str, dict[str, Callable]]:
    """Return every family's numba function, in the order of the NumPy registries."""
    from cp_measure.core.numba.measurecolocalization import (
        get_correlation_costes as _numba_costes,
        get_correlation_manders_fold as _numba_manders_fold,
        get_correlation_pearson as _numba_pearson,
        get_correlation_rwc as _numba_rwc,
        get_correlation_overlap as _numba_overlap,
    )
    from cp_measure.core.numba._feret import get_feret as _numba_feret
    from cp_measure.core.numba._sizeshape import get_sizeshape as _numba_sizeshape
    from cp_measure.core.numba.measuregranularity import (
        get_granularity as _numba_granularity,
    )
    from cp_measure.core.numba.measureobjectintensity import (
        get_intensity as _numba_intensity,
    )
    from cp_measure.core.numba.measureobjectintensitydistribution import (
        get_radial_distribution as _numba_radial_distribution,
        get_radial_zernikes as _numba_radial_zernikes,
    )
    from cp_measure.core.numba.measureobjectsizeshape import (
        get_zernike as _numba_zernike,
    )
    from cp_measure.core.numba.measuretexture import get_texture as _numba_texture

    return {
        "core": {
            "radial_distribution": _numba_radial_distribution,
            "radial_zernikes": _numba_radial_zernikes,
            "intensity": _numba_intensity,
            "sizeshape": _numba_sizeshape,
            "zernike": _numba_zernike,
            "feret": _numba_feret,
            "texture": _numba_texture,
            "granularity": _numba_granularity,
        },
        "correlation": {
            "costes": _numba_costes,
            "pearson": _numba_pearson,
            "manders_fold": _numba_manders_fold,
            "rwc": _numba_rwc,
            "overlap": _numba_overlap,
        },
    }


def _dispatch(name: str) -> dict[str, Callable]:
    """Return the selected backend's ``"core"`` or ``"correlation"`` registry."""
    from cp_measure import _ACCELERATOR

    if _ACCELERATOR == "numba":
        return _numba_registries()[name]
    return _REGISTRIES[name]


def _maybe_sanitize(funcs: dict[str, Callable], sanitize: bool) -> dict[str, Callable]:
    """Wrap each function to relabel arbitrary IDs to ``1..N``; no-op when False."""
    if not sanitize:
        return funcs
    return {name: _sanitize(fn) for name, fn in funcs.items()}


def get_core_measurements(*, sanitize: bool = True) -> dict[str, Callable]:
    """Core per-object measurement functions.

    ``sanitize`` (default True) wraps each function so non-contiguous label IDs
    (gaps or arbitrary values) are relabelled to ``1..N`` before the call. Set
    False only when the caller has already guaranteed contiguous labels.
    """
    return _maybe_sanitize(_dispatch("core"), sanitize)


def get_core_measurements_3d(*, sanitize: bool = True) -> dict[str, Callable]:
    """Return the core measurement functions that support 3D input.

    ``sanitize`` works as in :func:`get_core_measurements`.
    """
    core = _dispatch("core")
    return _maybe_sanitize({name: core[name] for name in _3D_FEATURES}, sanitize)


def get_correlation_measurements(*, sanitize: bool = True) -> dict[str, Callable]:
    """Return the correlation and colocalization measurement functions.

    ``sanitize`` works as in :func:`get_core_measurements`.
    """
    return _maybe_sanitize(_dispatch("correlation"), sanitize)


def get_multimask_measurements() -> dict[str, Callable]:
    """Return the measurements that compare two label images: ``neighbors``."""
    from cp_measure.multimask.measureobjectneighbors import measureobjectneighbors

    return {"neighbors": measureobjectneighbors}
