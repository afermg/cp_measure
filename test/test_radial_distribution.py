"""Radial distribution: per-object independence, centres, input checks and Numba edge cases."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
import scipy.ndimage
from skimage.graph import MCP_Geometric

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
from cp_measure.core.measureobjectintensitydistribution import (
    _center_distances,
    get_radial_distribution as numpy_radial,
)
from cp_measure.featurizer import featurize
from cp_measure.primitives import parallel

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
def test_numba_hands_exceptional_radius_to_numpy(
    monkeypatch, maximum_radius, raises, batch
):
    """Both NumPy outcomes are passed through, even where the installed NumPy only
    has one of them."""
    from cp_measure.core.numba import measureobjectintensitydistribution as backend

    masks = border_masks()[::2, ::-1]
    pixels = random_pixels(masks.shape).astype(np.float32)
    expected, error, calls = {}, ValueError("reference outcome"), []

    def reference(
        labels, image, *, scaled, bin_count, maximum_radius, include_bin_number
    ):
        calls.append(maximum_radius)
        assert scaled is False and bin_count == 5 and include_bin_number is True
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


def many_objects_masks():
    """Objects of very different sizes, some cut by the border, with absent ids."""
    masks = np.zeros((96, 96), np.int32)
    masks[0:40, 0:50] = 1  # large, in a corner
    for k, (r, c) in enumerate(np.ndindex(5, 5), start=2):
        masks[45 + 10 * r : 49 + 10 * r + r, 4 + 10 * c : 7 + 10 * c + c] = k
    masks[60:96, 60:96] = 40  # ids 27..39 are absent
    masks[10:12, 90:96] = 41
    masks[20, 70] = 43  # single pixel; 42 absent
    return masks


@requires_numba
@pytest.mark.parametrize("masks_fn", [many_objects_masks, border_masks])
def test_object_chunks_match_one_task_per_image(monkeypatch, masks_fn):
    """Splitting an image's objects across pool tasks keeps every value bit-identical."""
    from cp_measure.core.numba import measureobjectintensitydistribution as backend

    set_accelerator("numba")
    masks = masks_fn()
    one = (masks == masks.max()).astype(masks.dtype)  # an image with one object
    pixels = random_pixels((2, *masks.shape))
    objects_per_range = []
    radial_objects = backend.radial_objects

    def record(labels, *args):
        objects_per_range.append(labels.max())
        radial_objects(labels, *args)

    def measure(**kwargs):
        return (
            radial([masks, masks, one], [pixels[0], pixels[1], pixels[0]], **kwargs),
            featurize(
                pixels[None],
                masks[None, None],
                featurizer_config(["a", "b"], "radial_distribution"),
                **kwargs,
            ),
        )

    expected = measure(max_workers=1)
    pool = ThreadPoolExecutor(4, thread_name_prefix=parallel._THREAD_PREFIX)
    monkeypatch.setattr(parallel, "PIXELS_PER_WORKER", 1)
    monkeypatch.setattr(parallel, "_usable_cpus", lambda: 4)
    monkeypatch.setattr(parallel, "_pool", lambda pid: pool)
    monkeypatch.setattr(backend, "radial_objects", record)
    try:
        got = measure()
    finally:
        pool.shutdown()

    # 4 threads: 2 groups (masks twice, one), so 2 ranges of masks in the radial
    # call; 1 group, so 3 or 4 ranges in featurize
    assert sum(n > 1 for n in objects_per_range) >= 5
    for got_dict, want in zip(got[0], expected[0], strict=True):
        assert_results_equal(got_dict, want)
    np.testing.assert_array_equal(got[1][0], expected[1][0])
    assert got[1][1:] == expected[1][1:]


def plain_radial(labels, pixels, scaled, bin_count, maximum_radius):
    """``(FracAtD, MeanFrac, RadialCV)`` per object and bin (the last bin is the
    overflow) of one channel, from the NumPy backend's definition: an object at a
    time on the whole image, every sum in raster order. An absent label keeps the
    zeros the Numba backend gives it (the NumPy backend divides 0 by 0 there)."""
    n, nb = labels.max(), bin_count + 1
    frac_at_d, mean_frac, radial_cv = np.zeros((3, n, nb))
    for k in np.unique(labels[labels > 0]) - 1:
        mask = labels == k + 1
        d_to_edge = scipy.ndimage.distance_transform_edt(mask)
        ci, cj = np.unravel_index(np.argmax(d_to_edge), mask.shape)
        # 8-connected steps of 1 and sqrt(2) within the mask, as the NumPy backend
        steps = MCP_Geometric(np.where(mask, 1.0, np.inf))
        d_from_centre = steps.find_costs([(ci, cj)])[0]
        hist, number = np.zeros((2, nb))
        sums, counts = np.zeros((2, nb, 8))
        for i, j in np.argwhere(mask & np.isfinite(d_from_centre)):
            d = d_from_centre[i, j]
            radius = d / (d + d_to_edge[i, j] + 0.001) if scaled else d / maximum_radius
            b = min(int(radius * bin_count), bin_count)
            wedge = (i > ci) + 2 * (j > cj) + 4 * (abs(i - ci) > abs(j - cj))
            hist[b] += pixels[i, j]
            number[b] += 1
            sums[b, wedge] += pixels[i, j]
            counts[b, wedge] += 1
        with np.errstate(invalid="ignore"):
            frac_at_d[k] = hist / sum(hist)  # built-in sum: left to right
            mean_frac[k] = frac_at_d[k] / (number / number.sum() + np.finfo(float).eps)
            means = np.ma.MaskedArray(sums / counts, counts == 0)
            cv = np.std(means, 1) / np.mean(means, 1)
        cv[(counts > 0).sum(1) == 0] = 0
        radial_cv[k] = np.array(cv)
    return frac_at_d, mean_frac, radial_cv


# Run as Python, the kernel's ``.sum()`` is NumPy's pairwise sum, whose last bits
# differ from the compiled left-to-right sum from 8 bins on.
@requires_jit
@requires_numba
@pytest.mark.parametrize("dtype", [np.float64, np.uint16, np.float32])
@pytest.mark.parametrize("scaled", [True, False])
@pytest.mark.parametrize("bin_count", [1, 4, 16])
def test_numba_equals_plain_reference(scaled, bin_count, dtype):
    """A label in two parts, crops cut by the image border, a single pixel, absent
    labels and an object without intensity, in two channels of one mask. The kernel
    reads uint16 and float32 images as they are and sums their pixels in float64, so
    the reference measures their exact float64 copy."""
    masks = many_objects_masks()
    masks[44:54, 70:80] = 1  # a second part of label 1, out of reach of its centre
    pixels = random_pixels((2, *masks.shape))
    if dtype is np.uint16:
        pixels *= 65535
    pixels = pixels.astype(dtype)
    pixels[1][masks == 3] = 0  # NaN fractions, in the second channel only
    kwargs = dict(scaled=scaled, bin_count=bin_count, maximum_radius=12)
    set_accelerator("numba")
    got = radial([masks, masks], list(pixels), include_bin_number=False, **kwargs)
    bins = bin_count + (not scaled)
    for result, channel in zip(got, pixels, strict=True):
        want = plain_radial(masks, channel.astype(np.float64), **kwargs)
        want = np.stack(want)[..., :bins]
        # result columns are bin-major: (FracAtD, MeanFrac, RadialCV) of bin 1, ...
        np.testing.assert_array_equal(
            np.stack(list(result.values())),
            want.transpose(2, 0, 1).reshape(3 * bins, -1),
        )


@requires_numba
@pytest.mark.parametrize(
    ("scaled", "maximum_radius"),
    [(True, 100), (False, 10)],
    ids=["scaled", "unscaled-with-overflow"],
)
def test_channels_of_one_mask_equal_separate_calls(scaled, maximum_radius):
    """Channels that share a mask are summed in one pass over each object; no
    channel's values may depend on the others."""
    masks = disconnected_masks()
    pixels = random_pixels((3, *masks.shape))
    pixels[1][masks == 2] = 0  # NaN fractions, in the second channel only
    kwargs = dict(scaled=scaled, maximum_radius=maximum_radius)
    set_accelerator("numba")
    together = radial([masks] * 3, list(pixels), **kwargs)
    for got, channel in zip(together, pixels, strict=True):
        assert_results_equal(got, radial(masks, channel, **kwargs))


@requires_numba
def test_object_filling_the_image_matches_numpy():
    """An object with no background in its crop takes the fallback path. Two random
    channels pin its sums to the NumPy backend's, and to one call per channel."""
    masks = np.ones((9, 12), np.int32)
    pixels = random_pixels((2, *masks.shape))
    set_accelerator(None)
    expected = [radial(masks, channel) for channel in pixels]
    set_accelerator("numba")
    together = radial([masks] * 2, list(pixels))
    for got, want, channel in zip(together, expected, pixels, strict=True):
        assert_results_equal(got, want, rtol=1e-6, atol=1e-8)
        assert_results_equal(got, radial(masks, channel))
