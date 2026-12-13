"""The Overlap EMD helpers must reproduce centrosome, which CellProfiler uses."""

import subprocess
import sys

import centrosome.cpmorphology
import centrosome.fastemd
import centrosome.filter
import centrosome.propagate
import numpy
import pytest
import scipy.ndimage
import scipy.optimize
from skimage.measure import label
from skimage.segmentation import expand_labels

from cp_measure.multimask import measureobjectoverlap as overlap
from cp_measure.multimask.measureobjectoverlap import (
    _branchpoint_table,
    _color_labels,
    _emd_hat,
    _endpoint_table,
    _neighborhood_index,
    _poisson_equation,
    _propagate,
    _skeletonize,
)

SEEDS = range(2)


def test_overlap_mask_helpers_remain_importable():
    labels = numpy.array([[0, 1, 1], [2, 0, 2]])
    masks = overlap.labels_to_binmasks(labels)
    numpy.testing.assert_array_equal(overlap.get_labels_mask(masks), labels > 0)


def test_compute_emd_avoids_per_object_mask_stack(monkeypatch):
    def unexpected_mask_stack(*args, **kwargs):
        pytest.fail("EMD must use the foreground mask directly")

    monkeypatch.setattr(overlap, "labels_to_binmasks", unexpected_mask_stack)
    monkeypatch.setattr(overlap, "get_labels_mask", unexpected_mask_stack)
    source = numpy.zeros((8, 8), dtype=numpy.int32)
    destination = numpy.zeros_like(source)
    source[1, 1] = 1
    destination[1, 5] = 1
    source.setflags(write=False)
    destination.setflags(write=False)
    assert overlap.compute_emd(source, destination, 10, 100, False) == 4


def random_labels(seed, size=150):
    """Irregular objects, many of them touching."""
    rng = numpy.random.default_rng(seed)
    smooth = scipy.ndimage.gaussian_filter(rng.random((size, size)), 4)
    return expand_labels(label(smooth > numpy.percentile(smooth, 70)), 5)


def ordering(mask):
    """The skeleton visiting order measureobjectoverlap uses."""
    return scipy.ndimage.distance_transform_edt(mask) * _poisson_equation(mask)


@pytest.mark.parametrize("seed", SEEDS)
def test_color_labels_matches_centrosome(seed):
    labels = random_labels(seed)
    numpy.testing.assert_array_equal(
        _color_labels(labels), centrosome.cpmorphology.color_labels(labels)
    )


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("size", [40, 150])  # 150 takes the half-resolution seed
def test_poisson_equation_matches_centrosome(seed, size):
    mask = random_labels(seed, size) > 0
    numpy.testing.assert_array_equal(
        _poisson_equation(mask), centrosome.filter.poisson_equation(mask)
    )


@pytest.mark.parametrize("seed", SEEDS)
def test_skeleton_points_match_centrosome(seed):
    """Skeleton, its branch and end points, and the spread from them.

    The many seeds on a thin skeleton make equal distances meet often.
    """
    mask = random_labels(seed) > 0
    mask[0, :30] = True  # the first row is never thinned
    skel = _skeletonize(mask, ordering(mask))
    numpy.testing.assert_array_equal(
        skel, centrosome.cpmorphology.skeletonize(mask, ordering=ordering(mask))
    )
    index = _neighborhood_index(skel)
    branch = skel & _branchpoint_table()[index]
    end = skel & _endpoint_table()[index]
    numpy.testing.assert_array_equal(branch, centrosome.cpmorphology.branchpoints(skel))
    numpy.testing.assert_array_equal(end, centrosome.cpmorphology.endpoints(skel))

    markers = numpy.zeros(skel.shape, numpy.int32)
    markers[branch | end] = numpy.arange(1, (branch | end).sum() + 1)
    got = _propagate(markers, skel)
    want = centrosome.propagate.propagate(numpy.zeros(skel.shape), markers, skel, 1)
    numpy.testing.assert_array_equal(got[0], want[0])
    numpy.testing.assert_array_equal(got[1], want[1])


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("penalty", [0, 37])
def test_emd_hat_matches_fastemd(seed, penalty):
    rng = numpy.random.default_rng(seed)
    n_src, n_dest = rng.integers(1, 40, 2)
    src = rng.integers(0, 50, n_src).astype(numpy.int32)
    dest = rng.integers(0, 50, n_dest).astype(numpy.int32)
    points_src = rng.integers(0, 100, (n_src, 2))
    points_dest = rng.integers(0, 100, (n_dest, 2))
    cost = numpy.sqrt(((points_src[:, None] - points_dest[None]) ** 2).sum(-1)).astype(
        numpy.int32
    )
    numpy.minimum(cost, 60, out=cost)
    assert _emd_hat(src, dest, cost, penalty) == centrosome.fastemd.emd_hat_int32(
        src, dest, cost, extra_mass_penalty=penalty
    )


@pytest.mark.skipif(
    not sys.platform.startswith(("linux", "darwin")), reason="counts native threads"
)
@pytest.mark.parametrize(
    "earlier_highs_options",
    [None, {}, {"threads": 1}, {"threads": 2}],
    ids=["fresh", "default", "1", "2"],
)
def test_emd_starts_no_solver_threads(earlier_highs_options):
    """In a fresh process, the EMD's linear program starts no threads of its own,
    also when another HiGHS call already started HiGHS's shared thread pool."""
    script = f"""
import os, subprocess, sys, warnings
import numpy
from scipy.optimize import OptimizeWarning, linprog
from cp_measure.multimask.measureobjectoverlap import measureobjectoverlap

def threads():
    if sys.platform.startswith("linux"):
        return len(os.listdir("/proc/self/task"))
    ps = subprocess.run(["ps", "-M", str(os.getpid())], capture_output=True, text=True)
    return len(ps.stdout.strip().splitlines()) - 1

options = {earlier_highs_options!r}
if options is not None:
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Unrecognized options detected", category=OptimizeWarning)
        result = linprog([1.0, 2.0], A_eq=[[1.0, 1.0]], b_eq=[1.0], method="highs", options=options)
    assert result.success, result.message
warnings.filterwarnings("error", message='Option .*parallel', category=OptimizeWarning)
masks = numpy.zeros((40, 40), int)
masks[5:15, 5:15] = 1
masks[20:30, 20:35] = 2
before = threads()
emd = measureobjectoverlap(masks, numpy.roll(masks, 2, axis=1), wants_emd=True)
print(before, threads(), emd["Overlap_EarthMoversDistance"])
"""
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=True
    )
    before, after, emd = map(int, result.stdout.split())
    assert after <= before
    assert emd == 445


@pytest.mark.parametrize(
    "status,message,retry",
    [
        (2, "infeasible", False),
        (3, "unbounded", False),
        (4, "numerical failure", False),
        (4, "(HiGHS Status 0: Not Set)", True),
    ],
)
def test_emd_propagates_solver_failures(monkeypatch, status, message, retry):
    calls = []

    def fail_solver(**kwargs):
        calls.append(kwargs["options"])
        return scipy.optimize.OptimizeResult(
            success=False,
            status=status,
            message="retry failed" if len(calls) > 1 else message,
        )

    monkeypatch.setattr(scipy.optimize, "linprog", fail_solver)
    with pytest.raises(RuntimeError, match="retry failed" if retry else message):
        _emd_hat(numpy.array([1]), numpy.array([1]), numpy.array([[1]]), 0)
    expected = [{"threads": 1}]
    if retry:
        expected.append({"threads": 0, "parallel": False})
    assert calls == expected
