"""The NumPy and Numba backends agree, and a batch equals its items on both."""

from concurrent.futures import ThreadPoolExecutor
from inspect import signature, unwrap

import numpy as np
import pytest
from conftest import (
    assert_results_equal,
    featurizer_config,
    requires_jit,
    requires_numba,
)

import cp_measure
import cp_measure._detect
from cp_measure import set_accelerator
from cp_measure.bulk import get_core_measurements, get_correlation_measurements
from cp_measure.core import (
    measuregranularity,
    measureobjectintensity,
    measureobjectintensitydistribution,
    measureobjectsizeshape,
    measuretexture,
)
from cp_measure.featurizer import featurize
from cp_measure.primitives import parallel
from cp_measure.primitives.shapes import batch_dispatch

CORE = [
    "intensity",
    "texture",
    "granularity",
    "sizeshape",
    "feret",
    "zernike",
    "radial_zernikes",
    "radial_distribution",
]
CORRELATION = ["pearson", "manders_fold", "rwc", "costes", "overlap"]
FAMILIES = CORE + CORRELATION
TWO_D_ONLY = {"feret", "zernike", "radial_zernikes", "radial_distribution"}
SHAPE_ONLY = {"feret", "zernike"}

# Small granularity options keep the morphology cheap; texture keeps its defaults.
OPTIONS = {
    "granularity": dict(element_size=2, granular_spectrum_length=3),
}
# Parameter variants compared across backends, on top of each family's defaults.
VARIANTS = {
    "intensity": [{}, dict(edge_measurements=False)],
    "texture": [{}, dict(scale=1, gray_levels=8)],
    "granularity": [
        dict(subsample_size=1, image_sample_size=1),
        dict(subsample_size=0.5, image_sample_size=0.5),
    ],
    "radial_distribution": [{}, dict(scaled=False, maximum_radius=5)],
}

# (rtol, atol) per feature-name prefix; "" is the family default. Keys not listed
# under a family compare with its default, never with a suite-wide one.
TOLERANCE = {
    # Quantiles, MAD and the max location are order statistics: exact.
    "intensity": {
        "": (1e-10, 1e-12),
        "Intensity_LowerQuartile": (0, 0),
        "Intensity_Median": (0, 0),
        "Intensity_UpperQuartile": (0, 0),
        "Intensity_MAD": (0, 0),
        "Location_MaxIntensity": (0, 0),
    },
    # Both backends sum about the mean; InfoMeas2 amplifies round-off near zero.
    "texture": {"": (1e-9, 1e-12), "InfoMeas2": (1e-9, 1e-7)},
    "granularity": {"": (1e-7, 1e-10)},
    "sizeshape": {"": (1e-7, 1e-12)},
    "feret": {"": (0, 0)},
    "zernike": {"": (1e-6, 1e-8)},
    "radial_zernikes": {"": (1e-6, 1e-8)},
    "radial_distribution": {"": (1e-6, 1e-8)},
    "pearson": {"": (1e-6, 1e-8)},
    "manders_fold": {"": (1e-6, 1e-8)},
    "rwc": {"": (1e-6, 1e-8)},
    "costes": {"": (1e-12, 1e-12)},
    "overlap": {"": (1e-6, 1e-8)},
}


def tolerances(family, keys):
    """Per-key ``rtol`` and ``atol`` dicts from the longest matching prefix."""
    table = TOLERANCE[family]
    rtol, atol = {}, {}
    for key in keys:
        prefix = max((p for p in table if key.startswith(p)), key=len)
        rtol[key], atol[key] = table[prefix]
    return rtol, atol


def measurement(family, pixel_kind="float", **options):
    """The selected backend's ``family``, called as ``fn(masks, pixels_1, pixels_2)``."""
    options = {**OPTIONS.get(family, {}), **options}
    if family == "costes":
        options.setdefault("scale_max", 65535 if pixel_kind == "uint16" else 255)
    if family in CORE:
        fn = get_core_measurements()[family]
        return lambda masks, first, second: fn(masks, first, **options)
    fn = get_correlation_measurements()[family]
    return lambda masks, first, second: fn(first, second, masks, **options)


def labels_2d(gapped=True):
    """A rectangle, an L-shape and a one-pixel object on a 32 x 32 frame."""
    ids = (3, 8, 20) if gapped else (1, 2, 3)
    masks = np.zeros((32, 32), np.int32)
    masks[2:12, 3:15] = ids[0]
    masks[16:29, 18:23] = ids[1]
    masks[24:29, 23:30] = ids[1]
    masks[20, 5] = ids[2]
    return masks


def scene(depth, pixel_kind="float", seed=0):
    """Labels and two correlated channels; ``depth`` 0 is 2D, else a Z stack."""
    masks = labels_2d()
    if depth:
        masks = np.repeat(masks[None], depth, axis=0)
        if depth > 1:  # objects of different heights, a single voxel
            masks[0][masks[0] == 8] = 0
            masks[1:][masks[1:] == 20] = 0
    rng = np.random.default_rng(seed)
    first = rng.random(masks.shape)
    second = 0.6 * first + 0.4 * rng.random(masks.shape)
    if pixel_kind == "ties":
        first, second = np.floor(first * 8) / 8, np.floor(second * 8) / 8
    elif pixel_kind == "uint16":
        first, second = (np.round(p * 65535).astype(np.uint16) for p in (first, second))
    return masks, first, second


DEPTHS = {"2d": 0, "singleton_z": 1, "3d": 4}
PARITY = [
    pytest.param(family, options, id=f"{family}-{i}")
    for family in FAMILIES
    for i, options in enumerate(VARIANTS.get(family, [{}]))
]


@requires_numba
@pytest.mark.parametrize("pixel_kind", ["float", "ties", "uint16"])
@pytest.mark.parametrize("depth", DEPTHS.values(), ids=DEPTHS.keys())
@pytest.mark.parametrize("family, options", PARITY)
def test_numba_matches_numpy(family, options, depth, pixel_kind):
    inputs = scene(depth, pixel_kind)
    expected = measurement(family, pixel_kind, **options)(*inputs)
    set_accelerator("numba")
    got = measurement(family, pixel_kind, **options)(*inputs)
    if family in TWO_D_ONLY and depth > 1:
        assert got == expected == {}
        return
    assert expected
    rtol, atol = tolerances(family, expected)
    assert_results_equal(got, expected, rtol=rtol, atol=atol)
    assert [v.dtype for v in got.values()] == [v.dtype for v in expected.values()]


def degenerate_overlap_scene(dtype):
    """One object per undefined-overlap case, beside one ordinary object."""
    masks = np.zeros((12, 12), np.int32)
    for label, rows in enumerate([(0, 3), (3, 6), (6, 9), (9, 12)], start=1):
        masks[slice(*rows), :5] = label  # ordinary, zero first, zero second, zero both
    masks[1, 7] = 5  # one pixel
    masks[4:7, 7:10] = 6  # a NaN pixel in the first channel
    masks[8:11, 7:10] = 7  # an inf pixel in the second channel
    rng = np.random.default_rng(0)
    first, second = (rng.random(masks.shape) + 0.1 for _ in range(2))
    first[np.isin(masks, (2, 4))] = 0
    second[np.isin(masks, (3, 4))] = 0
    if np.issubdtype(dtype, np.integer):
        masks[masks >= 6] = 0  # integers have no NaN or inf
        return masks, *(np.round(p * 1000).astype(dtype) for p in (first, second))
    first[5, 8], second[9, 8] = np.nan, np.inf
    return masks, first.astype(dtype), second.astype(dtype)


@requires_jit
@pytest.mark.parametrize("thr", [0, 15])
@pytest.mark.parametrize("dtype", [np.float64, np.float32, np.float16, np.uint16])
def test_numba_overlap_matches_numpy_on_degenerate_objects(dtype, thr):
    """Zero channels, a one-pixel object and NaN or inf pixels give the NumPy
    reference's overlap and K per object, NaN where it is undefined."""
    inputs = degenerate_overlap_scene(dtype)
    fn = get_correlation_measurements()["overlap"]
    expected = fn(*inputs[1:], inputs[0], thr=thr)
    set_accelerator("numba")
    got = get_correlation_measurements()["overlap"](*inputs[1:], inputs[0], thr=thr)
    rtol, atol = tolerances("overlap", expected)
    assert_results_equal(got, expected, rtol=rtol, atol=atol)


@requires_jit
@pytest.mark.parametrize("swap", [False, True])
@pytest.mark.parametrize("precision", ["input", "float64"])
def test_overlap_tiny_float32_norm(swap, precision):
    first = np.full((2, 2), 1e-24, np.float32)
    second = np.zeros_like(first)
    labels = np.ones(first.shape, np.int32)
    channels = (second, first) if swap else (first, second)
    set_accelerator(None)
    expected = get_correlation_measurements()["overlap"](
        *channels, labels, precision=precision
    )
    set_accelerator("numba")
    got = get_correlation_measurements()["overlap"](
        *channels, labels, precision=precision
    )
    assert_results_equal(got, expected)


def batch_items(depth):
    """Two distinct items: gapped labels in the first, other objects in the second."""
    first = scene(depth, seed=1)
    masks = labels_2d(gapped=False)[::-1].copy()
    if depth:
        masks = np.repeat(masks[None], depth, axis=0)
    rng = np.random.default_rng(2)
    second = (masks, rng.random(masks.shape), rng.random(masks.shape))
    return list(zip(first, second))  # [masks, pixels_1, pixels_2], each of 2 items


def stack(items):
    """A stacked ``(B, Z, Y, X)`` batch; 2D items gain a unit Z axis."""
    return np.stack([a if a.ndim == 3 else a[None] for a in items])


@pytest.mark.parametrize("depth", DEPTHS.values(), ids=DEPTHS.keys())
@pytest.mark.parametrize("family", FAMILIES)
def test_batch_matches_items(accelerator, family, depth):
    """List and stacked batches equal per-item calls and leave the inputs unchanged."""
    call = measurement(family)
    groups = batch_items(depth)
    for container in (list, stack):
        batch = [container(items) for items in groups]
        for array in (
            a for b in batch for a in ([b] if isinstance(b, np.ndarray) else b)
        ):
            array.setflags(write=False)
        before = [np.copy(b) for b in batch]
        got = call(*batch)
        assert isinstance(got, list) and len(got) == 2
        for result, item in zip(got, zip(*batch)):
            expected = call(*item)
            assert_results_equal(result, expected)
            assert [v.dtype for v in result.values()] == [
                v.dtype for v in expected.values()
            ]
        for array, original in zip(batch, before):
            np.testing.assert_array_equal(array, original)


@pytest.fixture
def pool_tasks(monkeypatch):
    """Run every batch on a fresh 4-thread pool, one worker per pixel; yields the
    tasks submitted to it."""
    pool = ThreadPoolExecutor(4, thread_name_prefix=parallel._THREAD_PREFIX)
    tasks, submit = [], pool.submit
    pool.submit = lambda fn, *a, **k: tasks.append(fn) or submit(fn, *a, **k)
    monkeypatch.setattr(parallel, "PIXELS_PER_WORKER", 1)
    monkeypatch.setattr(parallel, "_usable_cpus", lambda: 4)
    monkeypatch.setattr(parallel, "_pool", lambda pid: pool)
    yield tasks
    pool.shutdown()


@requires_numba
@pytest.mark.parametrize("depth", [0, 4], ids=["2d", "3d"])
@pytest.mark.parametrize("family", FAMILIES)
def test_threaded_batch_matches_serial(family, depth, pool_tasks):
    set_accelerator("numba")
    call = measurement(family)
    batch = [list(items) for items in batch_items(depth)]
    expected = [call(*item) for item in zip(*batch)]
    pool_tasks.clear()
    got = call(*batch)
    if not (family in TWO_D_ONLY - {"feret"} and depth):
        assert pool_tasks, "the batch did not use the thread pool"
    for result, want in zip(got, expected, strict=True):
        assert_results_equal(result, want)


def invalid_batches():
    """Structurally invalid ``(masks, pixels_1, pixels_2)`` inputs."""
    masks, first, second = (list(items) for items in batch_items(0))
    yield "count", (masks, first[:1], second[:1])
    yield "mixed", (masks, first[0], second[0])
    yield "ragged", tuple([g[0], g[1][:12]] for g in (masks, first, second))
    for shape in [(32, 31), (1, 32, 32), (3, 32, 32)]:
        pixels = np.ones(shape)
        yield f"list{shape}", ([masks[0]], [pixels], [pixels])
        stacked = pixels.reshape((1, -1, *shape[-2:]))
        if stacked.shape[1] == 1:
            stacked = np.repeat(stacked, 2, axis=1)
        yield f"stacked{shape}", (masks[0][None, None], stacked, stacked)


@pytest.mark.parametrize("family", sorted(set(FAMILIES) - SHAPE_ONLY))
def test_invalid_batches_raise(accelerator, family):
    call = measurement(family)
    for case, inputs in invalid_batches():
        with pytest.raises(ValueError):
            call(*inputs)
            pytest.fail(case)


@pytest.mark.parametrize("family", FAMILIES)
def test_empty_batch_raises(accelerator, family):
    with pytest.raises(ValueError, match="at least one image"):
        measurement(family)([], [], [])


@pytest.mark.parametrize("shape", [(32, 31), (1, 32, 32), (3, 32, 32)])
@pytest.mark.parametrize("family", sorted(set(FAMILIES) - SHAPE_ONLY))
def test_rejects_mismatched_single_image(accelerator, family, shape):
    pixels = np.ones(shape)
    # Granularity's guard must fire, not a later SciPy broadcasting error.
    match = "labels and pixels must have matching" if family == "granularity" else None
    with pytest.raises(ValueError, match=match):
        measurement(family)(labels_2d(), pixels, pixels)


def test_intensity_rejects_rank_mismatch(accelerator):
    """A 2D mask is not broadcast over a volume with the same Y and X."""
    masks, pixels, _ = scene(3)
    with pytest.raises(ValueError, match="matching shapes and rank"):
        get_core_measurements()["intensity"](masks[0], pixels)


@pytest.mark.parametrize(
    "got", [np.array(1.0), np.ones(3, ">f8")], ids=["scalar", "big-endian"]
)
def test_assert_results_equal_checks_shape_and_dtype(got):
    """One value must not stand in for three objects, nor a swapped dtype pass."""
    with pytest.raises(AssertionError):
        assert_results_equal({"x": got}, {"x": np.ones(3)})


@pytest.mark.parametrize("family", FAMILIES)
def test_big_endian_matches_native(accelerator, family):
    """Big-endian labels and pixels (FITS, N5, some zarr) give the native result."""
    inputs = scene(0)
    swapped = [a.astype(a.dtype.newbyteorder(">")) for a in inputs]
    call = measurement(family)
    assert_results_equal(call(*swapped), call(*inputs))


NUMPY_FUNCTIONS = {
    "intensity": measureobjectintensity.get_intensity,
    "texture": measuretexture.get_texture,
    "granularity": measuregranularity.get_granularity,
    "sizeshape": measureobjectsizeshape.get_sizeshape,
    "feret": measureobjectsizeshape.get_feret,
    "zernike": measureobjectsizeshape.get_zernike,
    "radial_zernikes": measureobjectintensitydistribution.get_radial_zernikes,
    "radial_distribution": measureobjectintensitydistribution.get_radial_distribution,
}


@requires_numba
@pytest.mark.parametrize("family", CORE)
def test_numba_accepts_numpy_keyword_names(family):
    """Switching the accelerator must not break callers using NumPy's keywords."""
    mask_name, pixel_name = list(signature(NUMPY_FUNCTIONS[family]).parameters)[:2]
    masks, pixels, _ = scene(0)
    set_accelerator("numba")
    fn = get_core_measurements()[family]
    assert_results_equal(
        fn(**{mask_name: masks, pixel_name: pixels}), fn(masks, pixels)
    )


@requires_numba
@pytest.mark.parametrize("family", CORE)
def test_numba_signature_matches_numpy(family):
    """Both backends take the same parameters, in the same order, kinds and defaults."""

    def params(fn):
        return [(p.name, p.kind, p.default) for p in signature(fn).parameters.values()]

    set_accelerator("numba")
    numba_params = params(get_core_measurements(sanitize=False)[family])
    numpy_params = params(NUMPY_FUNCTIONS[family])
    if family == "granularity":
        # Numba keeps ``masks`` as a deprecated alias of ``mask``. The alias comes
        # last and gives ``mask`` and ``pixels`` a ``None`` default.
        assert numba_params.pop()[0] == "masks"
        for i in (0, 1):
            numba_params[i] = (*numba_params[i][:2], numpy_params[i][2])
    assert numba_params == numpy_params


@pytest.mark.parametrize(
    ("family", "old_name", "value"),
    [
        ("radial_distribution", "accumulation_dtype", "input"),
        ("zernike", "zernike_numbers", 4),
    ],
)
def test_renamed_keyword_is_rejected(accelerator, family, old_name, value):
    """A keyword renamed in 0.5.0 fails like any unknown keyword."""
    masks, pixels, _ = scene(0)
    measure = get_core_measurements()[family]
    with pytest.raises(TypeError, match=old_name):
        measure(masks, pixels, **{old_name: value})


@requires_numba
def test_numba_granularity_masks_keyword_is_deprecated():
    masks, pixels, _ = scene(0)
    set_accelerator("numba")
    granularity = get_core_measurements()["granularity"]
    with pytest.warns(FutureWarning, match="mask="):
        result = granularity(masks=masks, pixels=pixels)
    assert_results_equal(result, granularity(masks, pixels))
    with pytest.raises(TypeError, match="mask"):
        granularity(mask=masks, masks=masks, pixels=pixels)
    with pytest.raises(TypeError, match="mask"):
        granularity(masks, masks=masks, pixels=pixels)


@requires_numba
def test_numba_registry_replaces_every_family():
    numpy_registries = [get_core_measurements(), get_correlation_measurements()]
    set_accelerator("numba")
    for registry, numpy_registry in zip(
        [get_core_measurements(), get_correlation_measurements()], numpy_registries
    ):
        assert list(registry) == list(numpy_registry)
        for fn in registry.values():
            assert unwrap(fn).__module__.startswith("cp_measure.core.numba.")
    set_accelerator(None)
    for fn in [
        *get_core_measurements().values(),
        *get_correlation_measurements().values(),
    ]:
        assert not unwrap(fn).__module__.startswith("cp_measure.core.numba.")


def test_default_backend_is_numba_when_installed():
    """A fresh import picks numba if it is installed and NumPy otherwise."""
    import subprocess
    import sys

    code = "import cp_measure; print(cp_measure._ACCELERATOR)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.stdout.strip() == ("numba" if cp_measure._detect.HAS_NUMBA else "None")


def test_numba_selected_but_absent_raises(monkeypatch):
    monkeypatch.setattr(cp_measure, "HAS_NUMBA", False)
    with pytest.raises(RuntimeError, match="numba is not installed"):
        set_accelerator("numba")


@pytest.mark.parametrize("backend", ["jax", "fastest"])
def test_unimplemented_accelerators_are_rejected(backend):
    with pytest.raises(ValueError, match="unknown accelerator"):
        set_accelerator(backend)


# Objects of 5, 6, 1, 2 and 3 pixels (odd and even counts, ties) and the
# quartiles, median and MAD computed by hand from CellProfiler main (f4f7a371):
# quantile q of n sorted values interpolates at position n * q, clamped to the
# last value; the MAD is the ordinary median of |x - median|.
QUANTILE_OBJECTS = [
    [0, 1, 2, 3, 5],
    [0, 1, 1, 3, 6, 10],
    [7],
    [2, 8],
    [1, 4, 10],
]
QUANTILE_EXPECTED = {
    "Intensity_LowerQuartileIntensity": [1.25, 1.0, 7.0, 5.0, 3.25],
    "Intensity_MedianIntensity": [2.5, 3.0, 7.0, 8.0, 7.0],
    "Intensity_UpperQuartileIntensity": [4.5, 8.0, 7.0, 8.0, 10.0],
    "Intensity_MADIntensity": [1.5, 2.5, 0.0, 3.0, 3.0],
}


@pytest.mark.parametrize("shape", [(3, 6), (2, 3, 3)], ids=["2d", "3d"])
def test_intensity_quantiles_match_cellprofiler(accelerator, shape):
    labels = np.concatenate(
        [[0], *([k + 1] * len(v) for k, v in enumerate(QUANTILE_OBJECTS))]
    )
    values = np.concatenate([[100.0], *map(np.asarray, QUANTILE_OBJECTS)])
    order = np.random.default_rng(0).permutation(labels.size)  # unsorted pixels
    labels = labels[order].astype(np.int32).reshape(shape)
    pixels = values[order].reshape(shape)
    result = get_core_measurements()["intensity"](labels, pixels)
    config = featurizer_config(["P"], "intensity")
    data, names, _ = featurize(
        pixels[None, None], labels[None, None], config, is_3d=len(shape) == 3
    )
    for key, expected in QUANTILE_EXPECTED.items():
        np.testing.assert_array_equal(result[key], expected, err_msg=key)
        np.testing.assert_array_equal(data[:, names.index(key + "__P")], expected)


def test_intensity_max_location_tie_keeps_last_raster_pixel(accelerator):
    pixels = np.zeros((4, 4))
    pixels[1, 1] = pixels[2, 3] = 1.0
    result = get_core_measurements()["intensity"](np.ones((4, 4), np.int32), pixels)
    assert result["Location_MaxIntensity_X"][0] == 3
    assert result["Location_MaxIntensity_Y"][0] == 2


@requires_numba
@pytest.mark.parametrize(
    "shape, container",
    [((2, 6, 7), "stacked"), ((3, 6, 7), "list"), ((2, 6, 7), "tuple")],
)
def test_numba_intensity_batch_passes_views(monkeypatch, shape, container):
    """Each batch volume reaches the per-volume kernel as a view, not a copy.
    (Single planes, including ``Z == 1`` volumes, take the 2D kernel.)"""
    from cp_measure.core.numba import measureobjectintensity as accelerated

    masks = [np.ones(shape, np.int32) for _ in range(2)]
    pixels = [np.full(shape, float(i)) for i in range(2)]
    if container == "stacked":
        masks, pixels = (stack(group) for group in (masks, pixels))
    elif container == "tuple":
        masks, pixels = tuple(masks), tuple(pixels)
    seen = []

    def volume(mask, image, *args, ieee_zero_mass, indexed_maximum):
        assert not (ieee_zero_mass or indexed_maximum)
        i = int(image.flat[0])  # batches run on threads: identify the item by value
        assert np.shares_memory(mask, masks[i])
        assert np.shares_memory(image, pixels[i])
        seen.append(i)
        return {"index": np.array([i])}

    monkeypatch.setattr(accelerated, "_intensity_volume", volume)
    result = accelerated.get_intensity(masks, pixels)
    assert sorted(seen) == [0, 1]
    assert [int(r["index"][0]) for r in result] == [0, 1]


@pytest.mark.parametrize("fn", NUMPY_FUNCTIONS.values(), ids=NUMPY_FUNCTIONS.keys())
def test_batch_dispatch_keeps_metadata_and_signature(fn):
    original = unwrap(fn)
    assert original is fn.__wrapped__
    assert signature(fn) == signature(original)
    for name in (
        "__name__",
        "__qualname__",
        "__module__",
        "__doc__",
        "__annotations__",
    ):
        assert getattr(fn, name) == getattr(original, name)


@pytest.mark.parametrize(
    "args, kwargs",
    [
        ((), {"unknown": True, "required": True}),
        ((1, 2, 3), {"required": True}),
        ((1,), {"scale": 2, "required": True}),
        ((), {}),
    ],
)
def test_batch_dispatch_checks_arguments_before_the_batch(args, kwargs):
    @batch_dispatch
    def measure(masks, pixels, scale=3, *, required):
        pytest.fail("invalid arguments reached the implementation")

    with pytest.raises(TypeError):
        measure([], [], *args, **kwargs)


def test_batch_dispatch_checks_the_batch_before_measuring():
    @batch_dispatch
    def measure(masks, pixels):
        pytest.fail("invalid batch reached the implementation")

    with pytest.raises(ValueError, match="at least one"):
        measure([], [])
    with pytest.raises(ValueError, match="matching shapes and rank"):
        measure([np.ones((4, 5)), np.ones((3, 5))], [np.ones((4, 5))] * 2)
