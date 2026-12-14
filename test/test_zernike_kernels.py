"""The fused numba Zernike kernel vs centrosome's basis plus a segment sum."""

import os
import subprocess
import sys

import centrosome.zernike
import numpy
import pytest

from cp_measure.core.numba._zernike import zernike_coeffs, zernike_moments


@pytest.mark.parametrize("weighted", [False, True], ids=["shape", "intensity"])
def test_zernike_moments_matches_centrosome(weighted):
    indexes = centrosome.zernike.get_zernike_indexes(10)
    rng = numpy.random.default_rng(1 + weighted)
    n = 4
    # Random points inside and outside the unit disk, plus points exactly on it:
    # centrosome keeps r^2 == 1 (strict > cutoff), so the kernel must too.
    xm = numpy.concatenate([rng.uniform(-1.2, 1.2, 600), [1.0, 0.0, -1.0, 0.0]])
    ym = numpy.concatenate([rng.uniform(-1.2, 1.2, 600), [0.0, 1.0, 0.0, -1.0]])
    seg0 = rng.integers(-1, n, size=xm.size)  # -1: background, skipped
    seg0[-4:] = numpy.arange(4)  # the on-circle points must count
    weights = rng.random(xm.size) if weighted else numpy.ones(xm.size)

    basis = centrosome.zernike.construct_zernike_polynomials(xm, ym, indexes)
    keep = seg0 >= 0
    vr_ref = numpy.zeros((n, len(indexes)))
    vi_ref = numpy.zeros((n, len(indexes)))
    numpy.add.at(vr_ref, seg0[keep], (weights[:, None] * basis.real)[keep])
    numpy.add.at(vi_ref, seg0[keep], (weights[:, None] * basis.imag)[keep])

    lut, nterms, m_arr = zernike_coeffs(indexes)
    vr, vi = zernike_moments(weights, xm, ym, seg0, lut, nterms, m_arr, n)
    numpy.testing.assert_allclose(vr, vr_ref, rtol=1e-9, atol=1e-12)
    numpy.testing.assert_allclose(vi, vi_ref, rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("seed", range(4))
def test_enclosing_circles_match_centrosome(seed):
    """The minimum enclosing circle is unique, so both backends must return
    centrosome's circle: the same centre, and the radius to rounding. The NumPy
    backend runs centrosome's algorithm, so it must match bit for bit. Shapes cover
    ragged and holed objects, thin diagonal lines, single pixels and pixel pairs,
    plus a label missing from the image (NaN centre, radius 0)."""
    from skimage.draw import line
    from skimage.measure import label

    from cp_measure._hull import minimum_enclosing_circle
    from cp_measure.core.numba._zernike import enclosing_circles

    rng = numpy.random.default_rng(seed)
    for _ in range(40):
        side = int(rng.integers(4, 60))
        kind = rng.integers(3)
        if kind == 0:
            labels = label(rng.random((side, side)) < rng.uniform(0.2, 0.6))
        elif kind == 1:
            labels = numpy.zeros((side, side), int)
            for k in range(int(rng.integers(1, 5))):
                rr, cc = line(*rng.integers(0, side, 4))
                labels[rr, cc] = k + 1
        else:
            labels = numpy.zeros((side, side), int)
            pts = rng.choice(side * side - 1, int(rng.integers(1, 6)), replace=False)
            labels.flat[pts] = numpy.arange(1, pts.size + 1)
            labels.flat[pts[::2] + 1] = numpy.arange(1, pts.size + 1)[::2]
        n = int(labels.max()) + 1  # label n is absent
        want_c, want_r = centrosome.zernike.minimum_enclosing_circle(
            labels, numpy.arange(1, n + 1)
        )
        got_c, got_r = minimum_enclosing_circle(labels, numpy.arange(1, n + 1))
        numpy.testing.assert_array_equal(got_c, want_c)
        numpy.testing.assert_array_equal(got_r, want_r)
        got_c, got_r = enclosing_circles(labels, n)
        numpy.testing.assert_array_equal(numpy.isnan(got_c), numpy.isnan(want_c))
        numpy.testing.assert_allclose(got_c, want_c, rtol=0, atol=1e-12)
        numpy.testing.assert_allclose(got_r, want_r, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("legacy_boundary", [False, True])
def test_object_moments_do_not_depend_on_other_objects(legacy_boundary):
    """Each object's sums are taken over its own pixels in a fixed order, so removing
    another object, or changing its size, leaves them bit for bit unchanged."""
    pytest.importorskip("numba")
    from cp_measure.core.numba._zernike import zernike_moments_per_object

    rng = numpy.random.default_rng(7)
    labels = numpy.zeros((80, 160), numpy.intp)
    labels[10:13, 5 : 5 + 37] = 1  # a strip ahead of the others in label order
    yy, xx = numpy.mgrid[:80, :160]
    labels[(yy - 40) ** 2 / 300 + (xx - 60) ** 2 / 500 < 1] = 2
    labels[(yy - 50) ** 2 / 200 + (xx - 125) ** 2 / 150 < 1] = 3
    pixels = [rng.random(labels.shape)]
    indexes = centrosome.zernike.get_zernike_indexes(10)
    coeffs = zernike_coeffs(indexes)
    full = zernike_moments_per_object(
        labels, pixels, coeffs, legacy_boundary=legacy_boundary
    )
    shorter = labels.copy()
    shorter[10:13, 30:42] = 0  # strip of another length
    fewer = labels.copy()
    fewer[labels == 3] = 0
    for other in (shorter, fewer):
        part = zernike_moments_per_object(
            other, pixels, coeffs, legacy_boundary=legacy_boundary
        )
        for k in (1, 2) if other is shorter else (0, 1):
            numpy.testing.assert_array_equal(part[0][:, k], full[0][:, k])
            numpy.testing.assert_array_equal(part[1][:, k], full[1][:, k])


def test_compiled_and_cached_kernels_agree(tmp_path):
    """Intent: results must not depend on whether numba compiled the kernel in this
    process or loaded it from its disk cache (fastmath ``contract`` made them
    differ). The first run compiles into an empty cache, the second loads it."""
    code = """
import sys
import centrosome.zernike
import numpy
from cp_measure.core.numba import _zernike
yy, xx = numpy.mgrid[:96, :96]
labels = numpy.zeros((96, 96), numpy.intp)
for k, (cy, cx, r) in enumerate([(20, 20, 15), (60, 30, 18), (40, 70, 22), (80, 80, 9)]):
    labels[(yy - cy) ** 2 + (xx - cx) ** 2 <= r * r] = k + 1
coeffs = _zernike.zernike_coeffs(centrosome.zernike.get_zernike_indexes(10))
vr, vi, _, _ = _zernike._shape_sums(labels, *coeffs)
numpy.save(sys.argv[1], numpy.concatenate([vr, vi]))
"""
    # x86-64's generic CPU (as CI sets) has no FMA, so compile for the host CPU; and
    # compile at all, even when the parent run disables the JIT.
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith("NUMBA_CPU_") and k != "NUMBA_DISABLE_JIT"
    }
    env["NUMBA_CACHE_DIR"] = str(tmp_path / "cache")
    for run in ("compiled", "cached"):
        subprocess.run(
            [sys.executable, "-c", code, str(tmp_path / run)], env=env, check=True
        )
    numpy.testing.assert_array_equal(
        numpy.load(tmp_path / "compiled.npy"), numpy.load(tmp_path / "cached.npy")
    )
