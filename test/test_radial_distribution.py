"""Radial distribution: per-object independence, centres, input checks and Numba edge cases."""

import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
import scipy.ndimage

from conftest import (
    assert_results_equal,
    featurizer_config,
    forbid,
    record_warnings,
    requires_jit,
    requires_numba,
)
from cp_measure import set_accelerator
from cp_measure.bulk import get_core_measurements
from cp_measure.featurizer import featurize
from cp_measure.primitives import parallel
from cp_measure.core.measureobjectintensitydistribution import (
    _center_distances,
    get_radial_distribution as numpy_radial,
)

RTOL, ATOL = 1e-6, 1e-8  # Numba against NumPy


def radial(*args, **kwargs):
    """``get_radial_distribution`` of the selected backend."""
    return get_core_measurements(sanitize=False)["radial_distribution"](*args, **kwargs)


def issue22_masks():
    """Two objects with edge asymmetries; even-sized squares put each centre on a
    tied 2 x 2 plateau."""
    masks = np.zeros((240, 240), np.int32)
    masks[50:100, 50:100] = 1
    masks[80:120, 90:120] = 1
    masks[150:200, 150:200] = 2
    masks[175:180, 180:210] = 2
    return masks


def border_masks():
    """Objects cut by the image border and corners."""
    masks = np.zeros((60, 60), np.int32)
    masks[0:21, 0:31] = 1
    masks[10:41, 50:60] = 2
    masks[40:60, 0:25] = 3
    return masks


def disconnected_masks():
    """One label in two pieces: pixels unreachable from its centre are skipped."""
    masks = np.zeros((60, 60), np.int32)
    masks[5:30, 5:30] = 1
    masks[40:50, 40:50] = 1
    masks[35:55, 5:20] = 2
    return masks


def tie_masks():
    """Objects with many pixels tied for the greatest distance to the edge."""
    rows, columns = np.mgrid[0:72, 0:80]
    masks = np.zeros((72, 80), np.int32)
    masks[2:12, 3:23] = 1  # rectangle: a ridge of ties
    masks[14:20, 3:9] = 2  # even square: a 2 x 2 plateau
    masks[22, 5] = 3  # one pixel
    masks[24, 5:7] = 4  # two pixels
    masks[np.hypot(rows - 44, columns - 20) < 12] = 5  # disc
    ring = np.hypot(rows - 40, columns - 56)
    masks[(ring > 6) & (ring < 14)] = 6
    masks[0:5, 68:80] = 7  # on the image border
    masks[67:72, 0:9] = 8
    masks[2:8, 30:36] = 9  # two pieces
    masks[2:10, 40:50] = 9
    masks[58:70, 30:34] = 10  # an L around object 11, whose tied centres lie in
    masks[66:70, 34:60] = 10  # the L's bounding box; the two touch
    masks[58:66, 34:60] = 11
    return masks


def random_pixels(shape):
    return np.random.default_rng(42).random(shape)


@pytest.mark.parametrize(
    ("scaled", "maximum_radius"),
    [(True, 100), (False, 10)],
    ids=["scaled", "unscaled-with-overflow"],
)
def test_objects_are_independent_of_other_labels(accelerator, scaled, maximum_radius):
    """Issue #22: measuring objects together equals measuring each alone."""
    labels = issue22_masks().astype(np.int64)
    pixels = np.random.default_rng(42).integers(1, 255, size=labels.shape)
    kwargs = dict(scaled=scaled, maximum_radius=maximum_radius)
    with np.errstate(divide="ignore", invalid="ignore"):
        together = radial(labels, pixels, **kwargs)
        separate = [radial(labels == label, pixels, **kwargs) for label in (1, 2)]
    for key, actual in together.items():
        expected = np.concatenate([result[key] for result in separate])
        np.testing.assert_array_equal(actual, expected, err_msg=key)


def test_centre_is_first_c_order_maximum(accelerator):
    """Each 6 x 6 square has four tied distance maxima; a sub-pixel first bin holds
    only the first in C order."""
    labels = np.zeros((16, 8), np.int32)
    labels[1:7, 1:7] = 1
    labels[9:15, 1:7] = 2
    pixels = np.arange(1, 129, dtype=np.float64).reshape(labels.shape)
    with np.errstate(divide="ignore", invalid="ignore"):
        got = radial(labels, pixels, scaled=False, bin_count=1, maximum_radius=0.5)
    np.testing.assert_array_equal(
        got["RadialDistribution_FracAtD_1of1"],
        [
            pixels[3, 3] / pixels[labels == 1].sum(),
            pixels[11, 3] / pixels[labels == 2].sum(),
        ],
    )


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.float32])
def test_sums_in_float64(accelerator, dtype):
    """Integer images must not wrap around in the per-bin sums."""
    labels = np.zeros((40, 40), np.int32)
    labels[2:38, 2:38] = 1
    pixels = np.full(labels.shape, 200, dtype)
    pixels[::3] = 7
    assert_results_equal(
        radial(labels, pixels),
        radial(labels, pixels.astype(np.float64)),
        rtol=1e-12,
    )


@pytest.mark.parametrize("dtype", [np.uint8, np.int8, bool])
def test_label_dtype_does_not_change_the_result(accelerator, dtype):
    """A label dtype filled to its maximum (255 uint8 objects) measures like int32."""
    count = 1 if dtype is bool else np.iinfo(dtype).max
    labels = np.arange(1, count + 1).repeat(3)[None].repeat(3, 0)
    pixels = np.random.default_rng(0).random(labels.shape)
    assert_results_equal(
        radial(labels.astype(dtype), pixels), radial(labels.astype(np.int32), pixels)
    )


def test_numpy_empty_wedges_do_not_warn():
    """An object too small to fill every wedge divides 0 by 0 only where masked."""
    labels = issue22_masks()
    labels[10:12, 10:12] = 3
    pixels = np.random.default_rng(0).random(labels.shape)
    _, caught = record_warnings(numpy_radial, labels, pixels)
    assert not caught


@pytest.mark.parametrize("bin_count", [-1, 4.5])
@pytest.mark.parametrize("empty", [False, True])
def test_invalid_bin_count(accelerator, bin_count, empty):
    masks = border_masks() * (not empty)
    error = TypeError if isinstance(bin_count, float) else ValueError
    with pytest.raises(error):
        radial(masks, random_pixels(masks.shape), bin_count=bin_count)


def _pixels(kind, shape):
    pixels = random_pixels(shape)
    if kind == "zeros":
        return np.zeros(shape)
    if kind == "float16":  # Numba has no float16; the backend must widen it
        return pixels.astype(np.float16)
    if kind == "non-finite":
        pixels -= 0.5
        pixels[::7, ::7] = np.nan
        pixels[3::7, 3::7] = np.inf
    return pixels


@requires_numba
@pytest.mark.parametrize("masks_fn", [issue22_masks, border_masks, disconnected_masks])
@pytest.mark.parametrize(
    "pixels_kind,kwargs",
    [
        ("random", dict(scaled=True, maximum_radius=100)),
        ("zeros", dict(scaled=False, maximum_radius=10)),
        ("float16", dict(scaled=True, maximum_radius=100)),
        ("non-finite", dict(scaled=False, bin_count=9, maximum_radius=7)),
        ("random", dict(scaled=True, maximum_radius=None, bin_count=0)),
        ("random", dict(scaled=False, maximum_radius=np.inf, bin_count=np.int32(4))),
    ],
)
def test_numba_matches_numpy(monkeypatch, masks_fn, pixels_kind, kwargs):
    from cp_measure.core.numba import measureobjectintensitydistribution as backend

    masks = masks_fn()
    pixels = _pixels(pixels_kind, masks.shape)
    with np.errstate(all="ignore"):
        expected = numpy_radial(masks, pixels, **kwargs)
        forbid(monkeypatch, backend, "_numpy_radial_distribution")
        set_accelerator("numba")
        got = radial(masks, pixels, **kwargs)
    assert_results_equal(got, expected, rtol=RTOL, atol=ATOL)
    assert [v.dtype for v in got.values()] == [v.dtype for v in expected.values()]


@requires_numba
def test_numba_matches_numpy_on_a_ring():
    """Distances around the hole only come out right if the chamfer relaxes them."""
    yy, xx = np.mgrid[0:80, 0:80]
    radius = np.hypot(yy - 40, xx - 40)
    masks = ((radius > 20) & (radius < 35)).astype(np.int32)
    pixels = np.random.default_rng(42).random(masks.shape)
    expected = numpy_radial(masks, pixels, scaled=False, maximum_radius=80)
    set_accelerator("numba")
    got = radial(masks, pixels, scaled=False, maximum_radius=80)
    assert_results_equal(got, expected, rtol=RTOL, atol=ATOL)


def _matched_inputs(dtype):
    """``(labels, pixels)`` entries: the tie masks with random, constant, all-zero
    and NaN-containing intensities, an empty mask and an object filling its image."""
    rng = np.random.default_rng(7)
    masks = tie_masks()
    values = [
        rng.random(masks.shape),
        np.full(masks.shape, 0.25),
        np.zeros(masks.shape),
    ]
    if dtype != "uint16":
        values.append(np.where(rng.random(masks.shape) < 0.1, np.nan, values[0]))

    def cast(image):
        if dtype != "uint16":
            return image.astype(dtype)
        # The featurizer hands integer images to the family as float32 in [0, 1].
        return np.divide((image * 65535).astype(np.uint16), 65535, dtype=np.float32)

    labels = [masks] * len(values) + [masks * 0, np.ones_like(masks)]
    pixels = [cast(image) for image in [*values, values[0], values[0]]]
    return labels, pixels


# The options the Numba kernel measures itself, besides the defaults.
matched_options = pytest.mark.parametrize(
    "options",
    [
        dict(precision="input"),
        dict(center_tie_break="scipy"),
        dict(center_tie_break="scipy", precision="input"),
    ],
    ids=["input", "scipy", "scipy-input"],
)


@requires_numba
@matched_options
@pytest.mark.parametrize("dtype", ["float32", "float64", "uint16"])
@pytest.mark.parametrize(
    "kwargs",
    # Seven scaled bins and their overflow bin are the first total of eight values,
    # which NumPy adds pairwise.
    [dict(), dict(bin_count=7), dict(scaled=False, bin_count=9, maximum_radius=7)],
    ids=["scaled", "scaled-7-bins", "unscaled-9-bins"],
)
def test_numba_cellprofiler_options_match_numpy_bitwise(
    monkeypatch, options, dtype, kwargs
):
    from cp_measure.core.numba import measureobjectintensitydistribution as backend

    labels, pixels = _matched_inputs(dtype)
    with np.errstate(all="ignore"):
        expected = numpy_radial(labels, pixels, **kwargs, **options)
        forbid(monkeypatch, backend, "_numpy_radial_distribution")
        set_accelerator("numba")
        got = radial(labels, pixels, **kwargs, **options)
    for actual, reference in zip(got, expected, strict=True):
        assert_results_equal(actual, reference)


@requires_numba
@matched_options
def test_numba_float32_and_float64_channels_of_one_mask_match_numpy(
    monkeypatch, options
):
    """Channels that share a mask are measured in one kernel call, each summed in
    the dtype the reference uses for it."""
    from cp_measure.core.numba import measureobjectintensitydistribution as backend

    masks = tie_masks()
    image = np.random.default_rng(5).random(masks.shape)
    labels = [masks, masks, masks]
    pixels = [image.astype(np.float32), image, image[::-1].astype(np.float32)]
    measure, calls = backend._radial_measure, []
    monkeypatch.setattr(
        backend, "_radial_measure", lambda *a: calls.append(a) or measure(*a)
    )
    with np.errstate(all="ignore"):
        expected = numpy_radial(labels, pixels, **options)
        forbid(monkeypatch, backend, "_numpy_radial_distribution")
        set_accelerator("numba")
        got = radial(labels, pixels, **options)
    assert len(calls) == 1
    for actual, reference in zip(got, expected, strict=True):
        assert_results_equal(actual, reference)


@requires_numba
@matched_options
@pytest.mark.parametrize("batch", ["list", "stacked"])
def test_numba_threaded_batch_cellprofiler_options_match_numpy(
    monkeypatch, options, batch
):
    """Four images with their own masks, as a list and as a ``(B, 1, Y, X)`` stack.
    Each measurement waits for a second one, so two pool threads run at a time."""
    from cp_measure.core.numba import measureobjectintensitydistribution as backend

    masks = tie_masks()
    labels = [masks, masks[::-1], masks[:, ::-1], masks[::-1, ::-1]]
    rng = np.random.default_rng(11)
    pixels = [rng.random(masks.shape, dtype=np.float32) for _ in labels]
    if batch == "stacked":
        labels, pixels = np.stack(labels)[:, None], np.stack(pixels)[:, None]
    with np.errstate(all="ignore"):
        expected = numpy_radial(labels, pixels, **options)

    measure, threads, together = backend._radial_measure, set(), threading.Barrier(2)

    def on_two_threads(*args):
        together.wait(timeout=30)
        threads.add(threading.get_ident())
        return measure(*args)

    monkeypatch.setattr(backend, "_radial_measure", on_two_threads)
    forbid(monkeypatch, backend, "_numpy_radial_distribution")
    # A pool of its own: the shared one has a single thread on a one-CPU machine.
    monkeypatch.setattr(parallel, "PIXELS_PER_WORKER", 1)
    monkeypatch.setattr(parallel, "_usable_cpus", lambda: 2)
    set_accelerator("numba")
    with ThreadPoolExecutor(2, thread_name_prefix=parallel._THREAD_PREFIX) as pool:
        monkeypatch.setattr(parallel, "_pool", lambda pid: pool)
        got = radial(labels, pixels, **options)
    assert len(threads) == 2 and threading.get_ident() not in threads
    for actual, reference in zip(got, expected, strict=True):
        assert_results_equal(actual, reference)


@requires_numba
@pytest.mark.parametrize("layout", ["bool", "bool-filling-image", "strided"])
def test_numba_scipy_centres_for_bool_and_strided_labels(monkeypatch, layout):
    """Bool labels, also for an object that fills the image and is measured outside
    the kernel, and a strided view of 64-bit labels, which SciPy gets uncopied."""
    from cp_measure.core.numba import measureobjectintensitydistribution as backend

    masks, pixels = tie_masks().astype(np.intp), random_pixels((72, 80))
    if layout == "bool":
        masks = masks == 1  # the rectangle, with a ridge of tied centres
    elif layout == "bool-filling-image":
        masks = masks >= 0
    else:
        masks = np.repeat(masks, 2, axis=1)[:, ::2]
        pixels = np.repeat(pixels, 2, axis=1)[:, ::2]
        assert not (masks.flags.c_contiguous or masks.flags.f_contiguous)
    before = masks.copy(), pixels.copy()
    options = dict(center_tie_break="scipy")
    with np.errstate(all="ignore"):
        expected = numpy_radial(masks, pixels, **options)
        forbid(monkeypatch, backend, "_numpy_radial_distribution")
        set_accelerator("numba")
        got = radial(masks, pixels, **options)
    assert_results_equal(got, expected)
    np.testing.assert_array_equal(masks, before[0])
    np.testing.assert_array_equal(pixels, before[1])


# Default Numba output of cp_measure 0.5.0 for the input of the test below: FracAtD,
# MeanFrac and RadialCV of bins 1 to 7. Produced from a ``git archive v0.5.0``
# export on the import path, with ``set_accelerator("numba")`` and
# ``get_core_measurements(sanitize=False)["radial_distribution"](labels, pixels,
# bin_count=7)``, each value printed with ``float.hex``.
RADIAL_0_5_0 = """
0x1.4ad2a41e7f6b2p-9 0x1.a01cf26e5c347p-2 0x0.0p+0
0x1.49c9fb9b33d1fp-5 0x1.148ab450cf724p+0 0x1.b79bc019b4d0ap-2
0x1.b0232661700a5p-5 0x1.0fc61b2347753p+0 0x1.781a8896e5c5ap-2
0x1.8bf41c6e1a1aap-4 0x1.f2090bc27cd45p-1 0x1.329a91566787ap-2
0x1.72e225fe30d91p-3 0x1.1f13f87c2358dp+0 0x1.957f142c5b273p-2
0x1.407c0efd8b6fbp-2 0x1.e6c616c4b937cp-1 0x1.038097b88b738p-1
0x1.41428d600422ap-2 0x1.fb163980f7779p-1 0x1.0001a66b3925ap-4
"""


@requires_numba
@requires_jit  # as Python, the kernel's ``hist.sum()`` is NumPy's pairwise sum
def test_numba_default_output_is_that_of_0_5_0():
    """One object on the image border with tied centres; its eight bin sums add up
    differently in NumPy's order."""
    labels = np.zeros((16, 18), np.int32)
    labels[0:12, 2:12] = 1
    labels[8:15, 10:17] = 1
    pixels = (np.arange(labels.size) * 37 % 101 / 101).reshape(labels.shape)
    stored = [float.fromhex(value) for value in RADIAL_0_5_0.split()]
    reference = numpy_radial(labels, pixels, bin_count=7)
    set_accelerator("numba")
    got = radial(labels, pixels, bin_count=7)
    actual = [
        got[f"RadialDistribution_{name}_{number}of7"]
        for number in range(1, 8)
        for name in ("FracAtD", "MeanFrac", "RadialCV")
    ]
    np.testing.assert_array_equal(actual, np.reshape(stored, (21, 1)))
    key = "RadialDistribution_FracAtD_7of7"
    assert got[key][0] != reference[key][0]


@requires_jit  # as Python, the kernel's ``hist.sum()`` is NumPy's pairwise sum
def test_numba_default_bin_total_is_serial():
    """The default options add an object's bins one after another, as in 0.5.0.
    NumPy adds the ten values here pairwise, which rounds differently."""
    labels = np.zeros((64, 64), np.int32)
    for k in range(16):
        row, column = 2 + 16 * (k // 4), 2 + 16 * (k % 4)
        labels[row : row + 12, column : column + 12] = k + 1
    pixels = random_pixels(labels.shape)
    d_to_edge, _, d_from_center, reached = _center_distances(labels, 16)
    inside = reached > 0
    normalized = d_from_center[inside] / (
        d_from_center[inside] + d_to_edge[inside] + 0.001
    )
    # bincount adds each bin's pixels in C order, as the kernel does
    sums = np.bincount(
        (normalized * 9).astype(int) + 10 * (labels[inside] - 1),
        weights=pixels[inside],
        minlength=160,
    ).reshape(16, 10)
    totals = np.zeros(16)
    for column in sums.T:
        totals += column
    assert (totals != sums.sum(axis=1)).any()  # the two orders differ on this image
    set_accelerator("numba")
    got = radial(labels, pixels, bin_count=9)
    for number in range(1, 10):
        np.testing.assert_array_equal(
            got[f"RadialDistribution_FracAtD_{number}of9"], sums[:, number - 1] / totals
        )


@requires_numba
def test_numba_takes_tied_centres_from_scipy(monkeypatch):
    """SciPy's pick among tied maxima follows NumPy's sort; a stand-in that returns
    the last one in C order shows the Numba path uses SciPy's answer as it comes."""
    from cp_measure.core.numba import measureobjectintensitydistribution as backend

    def last_maximum(distances, labels, index):
        positions = [
            np.flatnonzero((labels == k) & (distances == distances[labels == k].max()))
            for k in index
        ]
        return [np.unravel_index(tied[-1], labels.shape) for tied in positions]

    monkeypatch.setattr(scipy.ndimage, "maximum_position", last_maximum)
    labels = tie_masks()
    pixels = random_pixels(labels.shape)
    with np.errstate(all="ignore"):
        first = numpy_radial(labels, pixels)
        expected = numpy_radial(labels, pixels, center_tie_break="scipy")
        forbid(monkeypatch, backend, "_numpy_radial_distribution")
        set_accelerator("numba")
        got = radial(labels, pixels, center_tie_break="scipy")
    assert_results_equal(got, expected)
    key = "RadialDistribution_RadialCV_1of4"
    assert not np.array_equal(expected[key], first[key], equal_nan=True)


@requires_numba
def test_numba_featurizer_cellprofiler_options_match_numpy(monkeypatch):
    """Integer images reach the family scaled to float32, summed in float32."""
    from cp_measure.core.numba import measureobjectintensitydistribution as backend

    labels = tie_masks()[None, None]
    image = np.random.default_rng(3).integers(
        0, 65536, (1, 2, *labels.shape[2:]), dtype=np.uint16
    )
    config = featurizer_config(
        ["DNA", "ER"],
        "radial_distribution",
        radial_distribution_params=dict(center_tie_break="scipy", precision="input"),
    )
    with np.errstate(all="ignore"):
        expected, columns, rows = featurize(image, labels, config)
        forbid(monkeypatch, backend, "_numpy_radial_distribution")
        set_accelerator("numba")
        got, numba_columns, numba_rows = featurize(image, labels, config)
    assert (numba_columns, numba_rows) == (columns, rows)
    np.testing.assert_array_equal(got, expected)


@requires_numba
@matched_options
def test_numba_featurizer_mask_types_cellprofiler_options_match_numpy(
    monkeypatch, options
):
    """Two images with three mask types, one with gaps in its label IDs, which the
    featurizer closes before it measures."""
    from cp_measure.core.numba import measureobjectintensitydistribution as backend

    masks = tie_masks()
    types = np.stack([masks, masks[::-1, ::-1], 3 * masks[:, ::-1]])
    labels = np.stack([types, types[::-1]])
    image = np.random.default_rng(13).random((2, 2, *masks.shape), dtype=np.float32)
    config = featurizer_config(
        ["DNA", "ER"],
        "radial_distribution",
        objects=["nuclei", "cells", "cytoplasm"],
        radial_distribution_params=options,
    )
    with np.errstate(all="ignore"):
        expected, columns, rows = featurize(image, labels, config)
        forbid(monkeypatch, backend, "_numpy_radial_distribution")
        set_accelerator("numba")
        got, numba_columns, numba_rows = featurize(image, labels, config)
    assert (numba_columns, numba_rows) == (columns, rows)
    assert got.shape == (2 * 3 * 11, 2 * 4 * 4)
    np.testing.assert_array_equal(got, expected)


@requires_numba
@pytest.mark.parametrize("layout", ["transpose", "strided"])
def test_numba_strided_inputs_are_not_modified(layout):
    masks, pixels = border_masks(), random_pixels((60, 60))
    if layout == "transpose":
        masks, pixels = masks.T, pixels.T
    else:
        masks, pixels = masks[::2, ::2], pixels[::2, ::2]
    before = masks.copy(), pixels.copy()
    kwargs = dict(scaled=False, bin_count=5, maximum_radius=7)
    expected = numpy_radial(masks, pixels, **kwargs)
    set_accelerator("numba")
    assert_results_equal(
        radial(masks, pixels, **kwargs), expected, rtol=RTOL, atol=ATOL
    )
    np.testing.assert_array_equal(masks, before[0])
    np.testing.assert_array_equal(pixels, before[1])


@requires_numba
@pytest.mark.parametrize(
    "masks,pixels,kwargs",
    [
        (border_masks(), random_pixels((50, 50)), {}),
        (border_masks(), random_pixels((3, 60, 60)), {}),
        (border_masks(), random_pixels((1, 60, 60)), {}),
        ([border_masks() * 0], [random_pixels((1, 60, 60))], {}),
        (
            border_masks(),
            random_pixels((60, 60)),
            dict(scaled=False, maximum_radius=-1),
        ),
        (border_masks(), random_pixels((60, 60)), dict(bin_count=-1)),
    ],
    ids=[
        "smaller-image",
        "channel-stack",
        "singleton-axis",
        "list-empty-singleton-axis",
        "negative-radius",
        "negative-bins",
    ],
)
def test_numba_rejects_inputs_the_kernel_cannot_index(masks, pixels, kwargs):
    set_accelerator("numba")
    with pytest.raises(ValueError):
        radial(masks, pixels, **kwargs)


@requires_numba
@pytest.mark.parametrize("maximum_radius", [0, np.nan])
@pytest.mark.parametrize("bin_count", [0, 4])
def test_numba_nonfinite_bin_indexes_match_numpy_outcome(maximum_radius, bin_count):
    """Non-finite-to-int casts give results or errors depending on the platform."""
    masks, pixels = border_masks(), random_pixels((60, 60))
    kwargs = dict(scaled=False, bin_count=bin_count, maximum_radius=maximum_radius)
    with np.errstate(all="ignore"):
        try:
            expected = numpy_radial(masks, pixels, **kwargs)
        except ValueError as error:
            set_accelerator("numba")
            with pytest.raises(ValueError, match=str(error)):
                radial(masks, pixels, **kwargs)
        else:
            set_accelerator("numba")
            got = radial(masks, pixels, **kwargs)
            assert_results_equal(got, expected, rtol=RTOL, atol=ATOL)


@requires_numba
@pytest.mark.parametrize("maximum_radius", [0, np.nan])
@pytest.mark.parametrize("raises", [False, True], ids=["result", "exception"])
@pytest.mark.parametrize("batch", ["single", "stacked"])
@pytest.mark.parametrize(
    "options",
    [
        dict(center_tie_break="first", precision="float64"),
        dict(center_tie_break="scipy", precision="input"),
    ],
    ids=["default", "scipy-input"],
)
def test_numba_hands_exceptional_radius_to_numpy(
    monkeypatch, maximum_radius, raises, batch, options
):
    """Both NumPy outcomes are passed through, even where the installed NumPy only
    has one of them."""
    from cp_measure.core.numba import measureobjectintensitydistribution as backend

    masks = border_masks()[::2, ::-1]
    pixels = random_pixels(masks.shape).astype(np.float32)
    expected, error, calls = {}, ValueError("reference outcome"), []

    def reference(
        labels,
        image,
        *,
        scaled,
        bin_count,
        maximum_radius,
        center_tie_break,
        precision,
        include_bin_number,
    ):
        calls.append(maximum_radius)
        assert scaled is False and bin_count == 5 and include_bin_number is True
        assert dict(center_tie_break=center_tie_break, precision=precision) == options
        np.testing.assert_array_equal(labels, masks)
        np.testing.assert_array_equal(image, pixels)
        assert labels.dtype == masks.dtype and image.dtype == pixels.dtype
        if raises:
            raise error
        return expected

    monkeypatch.setattr(backend, "_numpy_radial_distribution", reference)
    forbid(monkeypatch, backend, "radial_object")
    labels, image = (
        (masks, pixels)
        if batch == "single"
        else (masks[None, None], pixels[None, None])
    )
    kwargs = dict(scaled=False, bin_count=np.int32(5), maximum_radius=maximum_radius)
    if options["center_tie_break"] != "first":  # the default case passes no options
        kwargs.update(options)
    set_accelerator("numba")
    if raises:
        with pytest.raises(ValueError) as caught:
            radial(labels, image, **kwargs)
        assert caught.value is error
    else:
        got = radial(labels, image, **kwargs)
        assert (got if batch == "single" else got[0]) is expected
    np.testing.assert_equal(calls, [maximum_radius])


@requires_numba
@pytest.mark.parametrize("maximum_radius", [0, np.nan])
def test_numba_exceptional_radius_validates_before_handing_over(
    monkeypatch, maximum_radius
):
    from cp_measure.core.numba import measureobjectintensitydistribution as backend

    forbid(monkeypatch, backend, "_numpy_radial_distribution")
    set_accelerator("numba")
    masks, pixels = border_masks(), random_pixels((60, 60))
    kwargs = dict(scaled=False, maximum_radius=maximum_radius)
    with pytest.raises(ValueError, match="matching shapes"):
        radial(masks, pixels[None], **kwargs)
    for labels in (masks, masks * 0):
        with pytest.raises(ValueError, match="bin_count"):
            radial(labels, pixels, bin_count=-1, **kwargs)
    empty = radial(masks * 0, pixels, **kwargs)
    assert len(empty) == 20 and all(value.shape == (0,) for value in empty.values())
    volume = np.repeat(masks[None], 2, axis=0), np.repeat(pixels[None], 2, axis=0)
    assert radial(*volume, **kwargs) == {}


@requires_numba
def test_numba_radial_cv_matches_numpy_ma_bitwise():
    """RadialCV against the NumPy backend's numpy.ma expression: a ring with no
    pixels, a single pixel, a zero mean, overflowing and non-finite sums, and
    random rows with empty wedges."""
    from cp_measure.core.numba._radial import radial_cv
    from cp_measure.primitives._segment_numba import numpy_sum_chunk

    rng = np.random.default_rng(0)
    counts = rng.integers(0, 3, (500, 2, 8)).astype(float)
    sums = rng.normal(size=counts.shape) * counts
    counts[0, 0] = 0
    counts[1, 0] = 0
    counts[1, 0, 3], sums[1, 0, 3] = 1, 2.5
    counts[2, 0], sums[2, 0] = 2, np.arange(8.0) - 3.5
    counts[3, 0], sums[3, 0] = 1, [1e308] * 8
    sums[4, 0, 0], sums[5, 0, 0] = np.nan, np.inf

    expected = np.zeros(counts.shape[:2])
    with np.errstate(all="ignore"):
        for b in range(counts.shape[1]):
            mask = counts[:, b] == 0
            means = np.ma.MaskedArray(sums[:, b] / counts[:, b], mask)
            cv = np.std(means, 1) / np.mean(means, 1)
            cv[np.sum(~mask, 1) == 0] = 0
            expected[:, b] = np.array(cv)
    got = radial_cv(sums, counts, numpy_sum_chunk())
    np.testing.assert_array_equal(got.view(np.uint64), expected.view(np.uint64))


@requires_numba
@pytest.mark.parametrize("seed", range(2))
def test_numba_distance_transform_matches_scipy(seed):
    """Masks touching every edge, single background pixels, thin shapes, and the
    all-foreground fallback."""
    from cp_measure.primitives._edt_numba import distance_transform_edt

    rng = np.random.default_rng(seed)
    for _ in range(200):
        h, w = rng.integers(1, 40, 2)
        mask = rng.random((h, w)) < rng.uniform(0.3, 0.995)
        if rng.random() < 0.2:
            mask[:] = True
            mask.flat[rng.integers(mask.size)] = False
        np.testing.assert_array_equal(
            distance_transform_edt(mask), scipy.ndimage.distance_transform_edt(mask)
        )
    full = np.ones((4, 5), bool)
    np.testing.assert_array_equal(
        distance_transform_edt(full), scipy.ndimage.distance_transform_edt(full)
    )


def test_radial_center_uses_first_c_order_maximum_per_label():
    """Tied distances to the edge pick the first position in C order."""
    labels = np.zeros((6, 9), int)
    labels[1:3, 1:5] = 1  # 2 pixels thick: every pixel ties
    labels[3:5, 3:8] = 2  # touches object 1
    _, (rows, columns), _, _ = _center_distances(labels, 2)
    np.testing.assert_array_equal(rows, [1, 3])
    np.testing.assert_array_equal(columns, [1, 3])


@pytest.mark.parametrize("seed", range(3))
def test_numpy_center_distances_match_centrosome(seed):
    """Touching objects, a label split in two parts, a single pixel and objects on
    the image edge: the NumPy backend's distances equal centrosome's."""
    import centrosome.cpmorphology
    import centrosome.propagate
    from skimage.measure import label
    from skimage.segmentation import expand_labels

    rng = np.random.default_rng(seed)
    smooth = scipy.ndimage.gaussian_filter(rng.random((120, 120)), 4)
    labels = expand_labels(label(smooth > 0.5), 3)
    labels[labels == 1] = 0
    labels[0:5, 0:5] = 1
    labels[110:115, 110:115] = 1
    labels[60, 60] = labels.max() + 1
    n = int(labels.max())

    d_to_edge = centrosome.cpmorphology.distance_to_edge(labels)
    # First maximum in C order per object
    first = [np.argmax(np.where(labels == k, d_to_edge, -1)) for k in range(1, n + 1)]
    i, j = np.unravel_index(first, labels.shape)
    centers = np.zeros(labels.shape, int)
    centers[i, j] = labels[i, j]
    colors = centrosome.cpmorphology.color_labels(labels)
    d_from_center = np.zeros(labels.shape)
    cl = np.zeros(labels.shape, int)
    for color in range(1, colors.max() + 1):
        mask = colors == color
        l_, d = centrosome.propagate.propagate(np.zeros(labels.shape), centers, mask, 1)
        d_from_center[mask] = d[mask]
        cl[mask] = l_[mask]

    got_d_to_edge, got_centers, got_d_from_center, got_cl = _center_distances(labels, n)
    np.testing.assert_array_equal(got_d_to_edge, d_to_edge)
    np.testing.assert_array_equal(got_centers, (i, j))
    np.testing.assert_array_equal(got_cl, cl)
    np.testing.assert_array_equal(got_d_from_center[cl > 0], d_from_center[cl > 0])
