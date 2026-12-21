"""Shared fixtures and markers."""

import os
import warnings

import numpy as np
import pytest

from cp_measure import set_accelerator
from cp_measure._detect import HAS_NUMBA
from cp_measure.featurizer import make_featurizer_config

requires_numba = pytest.mark.skipif(not HAS_NUMBA, reason="numba not installed")
# The coverage job runs the numba kernels as Python (NUMBA_DISABLE_JIT=1): tests that
# patch compiled dispatchers or expect numba's floating-point behaviour are skipped there.
JIT_DISABLED = os.environ.get("NUMBA_DISABLE_JIT", "0") != "0"
requires_jit = pytest.mark.skipif(JIT_DISABLED, reason="needs compiled numba kernels")


@pytest.fixture(autouse=True)
def _numpy_accelerator():
    """Start and end every test on the NumPy backend, so tests may switch freely."""
    set_accelerator(None)
    yield
    set_accelerator(None)


@pytest.fixture(
    params=[None, pytest.param("numba", marks=requires_numba)], ids=["numpy", "numba"]
)
def accelerator(request):
    """Run the test once per installed backend, with that backend selected."""
    set_accelerator(request.param)
    return request.param


def assert_results_equal(got, expected, *, rtol=0.0, atol=0.0):
    """Feature dicts match: same keys in order, shapes, dtypes and values (NaN == NaN).

    ``rtol``/``atol`` may be a number or a ``{feature: tolerance}`` dict, whose
    missing keys compare exactly.
    """
    assert list(got) == list(expected)
    for key in expected:
        g, e = np.asarray(got[key]), np.asarray(expected[key])
        assert (g.shape, g.dtype) == (e.shape, e.dtype), key
        r = rtol.get(key, 0.0) if isinstance(rtol, dict) else rtol
        a = atol.get(key, 0.0) if isinstance(atol, dict) else atol
        np.testing.assert_allclose(
            got[key], expected[key], rtol=r, atol=a, equal_nan=True, err_msg=key
        )


def record_warnings(func, *args, **kwargs):
    """Call ``func`` and return ``(result, [(category, message), ...])``."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = func(*args, **kwargs)
    return result, [(w.category, str(w.message)) for w in caught]


def forbid(monkeypatch, module, *names):
    """Make ``module.<name>`` fail the test if it is called."""
    for name in names:

        def forbidden(*args, _name=name, **kwargs):
            pytest.fail(f"{module.__name__}.{_name} must not be called")

        monkeypatch.setattr(module, name, forbidden)


# All feature flags set to False — tests override only what they need.
ALL_OFF = dict(
    intensity=False,
    texture=False,
    granularity=False,
    radial_distribution=False,
    radial_zernikes=False,
    sizeshape=False,
    zernike=False,
    feret=False,
    correlation_pearson=False,
    correlation_costes=False,
    correlation_manders_fold=False,
    correlation_rwc=False,
    correlation_overlap=False,
)


def featurizer_config(channels, *families, **kwargs):
    """A featurizer config with only ``families`` switched on."""
    return make_featurizer_config(
        channels, **{**ALL_OFF, **dict.fromkeys(families, True)}, **kwargs
    )


def get_rng(seed=42):
    """Return a fresh RNG with a fixed seed for reproducible test data.

    Each caller gets an independent generator so fixture output does not
    depend on execution order.
    """
    return np.random.default_rng(seed)


SIZE_2D = 64
SIZE_3D = 32
DEPTH_3D = 8


def _stamp_objects_2d(mask_2d, n_objects=2):
    """Stamp non-overlapping square objects into a 2D spatial slice."""
    size = mask_2d.shape[-1]
    step = size // (n_objects + 1)
    obj_size = max(step // 2, 8)
    for i in range(n_objects):
        r = step * (i + 1) - obj_size // 2
        c = step * (i + 1) - obj_size // 2
        mask_2d[r : r + obj_size, c : c + obj_size] = i + 1


def _stamp_objects_3d(mask_3d, n_objects=2):
    """Stamp non-overlapping cubes into a 3D spatial volume."""
    size = mask_3d.shape[-1]
    depth = mask_3d.shape[0]
    step = size // (n_objects + 1)
    obj_size = max(step // 2, 8)
    z0, z1 = depth // 4, 3 * depth // 4
    for i in range(n_objects):
        r = step * (i + 1) - obj_size // 2
        c = step * (i + 1) - obj_size // 2
        mask_3d[z0:z1, r : r + obj_size, c : c + obj_size] = i + 1


def onto_unit_disk(xm, ym):
    """Pull pixels that rounding put just outside the unit disk back onto it.

    Every object pixel lies inside or on its minimum enclosing circle, so a
    normalized radius above 1 can only come from float rounding. cp_measure keeps
    those on-circle pixels (``cp_measure.utils._UNIT_DISK_EDGE``); this lets a
    centrosome reference with its strict ``r^2 > 1`` cutoff do the same. The
    coordinates move by ~1e-12, far below the comparison tolerances.
    """
    xm, ym = np.array(xm, dtype=float), np.array(ym, dtype=float)
    r2 = xm * xm + ym * ym
    outside = r2 > 1  # NaN (zero-radius objects) stays as is
    assert (r2[outside] <= 1 + 1e-9).all(), "a pixel outside its enclosing circle"
    scale = (1 - 1e-12) / np.sqrt(r2[outside])
    xm[outside] *= scale
    ym[outside] *= scale
    return xm, ym


# -- colocalization ----------------------------------------------------------


@pytest.fixture(
    params=["numpy", pytest.param("numba", marks=requires_numba)],
    ids=["numpy", "numba"],
)
def coloc(request):
    """The NumPy or the numba colocalization module."""
    if request.param == "numba":
        from cp_measure.core.numba import measurecolocalization
    else:
        from cp_measure.core import measurecolocalization
    return measurecolocalization
