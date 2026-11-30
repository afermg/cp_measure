"""Backend correctness harness: a numba backend must match its numpy counterpart.

Compares ``intensity`` key-by-key on continuous random pixels (no exact ties, so
``Location_MaxIntensity_*`` is unambiguous), for 2D and 3D input with edge
measurements on and off; per-feature value comparisons for the other backends
live in their own ``test_<feature>_backend`` modules. Also checks the dispatch
wiring for every ported feature: under ``set_accelerator("numba")`` the core
registry composes the numba implementations with the numpy ones for everything
else, and an absent numba backend raises rather than silently falling back.
"""

import numpy as np
import pytest
from conftest import (
    DEPTH_3D,
    SIZE_2D,
    SIZE_3D,
    _stamp_objects_2d,
    _stamp_objects_3d,
    get_rng,
)

import cp_measure
import cp_measure._detect
import cp_measure.bulk
from cp_measure._detect import HAS_NUMBA
from cp_measure.core.measureobjectintensity import get_intensity as intensity_numpy

requires_numba = pytest.mark.skipif(not HAS_NUMBA, reason="numba not installed")


def _mask_pixels_2d():
    mask = np.zeros((SIZE_2D, SIZE_2D), dtype=np.int32)
    _stamp_objects_2d(mask, n_objects=3)
    return mask, get_rng().random((SIZE_2D, SIZE_2D))


def _mask_pixels_3d():
    mask = np.zeros((DEPTH_3D, SIZE_3D, SIZE_3D), dtype=np.int32)
    _stamp_objects_3d(mask, n_objects=2)
    return mask, get_rng().random((DEPTH_3D, SIZE_3D, SIZE_3D))


def _assert_dicts_match(ref, got):
    assert set(got) == set(ref), set(got).symmetric_difference(ref)
    for key in ref:
        np.testing.assert_allclose(
            got[key], ref[key], rtol=1e-6, atol=1e-8, err_msg=f"feature {key!r}"
        )


@requires_numba
@pytest.mark.parametrize("legacy", [False, True], ids=["new", "legacy"])
@pytest.mark.parametrize("edge", [True, False], ids=["edge", "noedge"])
@pytest.mark.parametrize("dim", ["2d", "3d"])
def test_numba_intensity_matches_numpy(dim, edge, legacy):
    from cp_measure.core.numba.measureobjectintensity import (
        get_intensity as intensity_numba,
    )

    mask, pixels = _mask_pixels_2d() if dim == "2d" else _mask_pixels_3d()
    ref = intensity_numpy(mask, pixels, edge_measurements=edge, legacy=legacy)
    got = intensity_numba(mask, pixels, edge_measurements=edge, legacy=legacy)
    _assert_dicts_match(ref, got)


@requires_numba
@pytest.mark.parametrize("legacy", [False, True], ids=["new", "legacy"])
@pytest.mark.parametrize("shape", [(48, 48), (3, 24, 24)], ids=["2d", "3d"])
def test_numba_intensity_quantiles_exact_on_ties(shape, legacy):
    """Quantiles and MAD are order statistics, so numba must equal the numpy
    sort-based reference exactly, including heavily tied values and a 1-px object."""
    from cp_measure.core.numba.measureobjectintensity import (
        get_intensity as intensity_numba,
    )

    rng = get_rng()
    mask = rng.integers(1, 6, shape).astype(np.int32)
    mask.flat[0] = 6  # single-pixel object
    pixels = rng.integers(0, 4, shape) / 4.0  # few distinct levels -> many ties
    ref = intensity_numpy(mask, pixels, edge_measurements=False, legacy=legacy)
    got = intensity_numba(mask, pixels, edge_measurements=False, legacy=legacy)
    for name in ("LowerQuartile", "Median", "UpperQuartile", "MAD"):
        key = f"Intensity_{name}Intensity"
        np.testing.assert_array_equal(got[key], ref[key], err_msg=key)


def test_numpy_intensity_rejects_rank_mismatch():
    """Reject a broadcastable 2D mask whose Y/X dimensions match the volume."""
    mask3d, pixels3d = _mask_pixels_3d()
    mask2d = mask3d[0]
    with pytest.raises(ValueError, match="matching shapes and rank"):
        intensity_numpy(mask2d, pixels3d)


def test_legacy_flag_anchor():
    """Pin both backends to known numerical conventions on a tiny anchor case."""
    mask = np.array([[1, 1, 1, 1]], dtype=np.int32)
    pixels = np.array([[0.0, 1.0, 2.0, 3.0]])
    new = intensity_numpy(mask, pixels, edge_measurements=False, legacy=False)
    legacy = intensity_numpy(mask, pixels, edge_measurements=False, legacy=True)
    # np.percentile defaults
    np.testing.assert_allclose(new["Intensity_LowerQuartileIntensity"], [0.75])
    np.testing.assert_allclose(new["Intensity_MedianIntensity"], [1.5])
    np.testing.assert_allclose(new["Intensity_UpperQuartileIntensity"], [2.25])
    # legacy: pos = n * q on a sorted segment
    np.testing.assert_allclose(legacy["Intensity_LowerQuartileIntensity"], [1.0])
    np.testing.assert_allclose(legacy["Intensity_MedianIntensity"], [2.0])
    np.testing.assert_allclose(legacy["Intensity_UpperQuartileIntensity"], [3.0])


@requires_numba
@pytest.mark.parametrize("sub", [1.0, 0.25], ids=["fullres", "subsampled"])
def test_numba_granularity_matches_numpy(sub):
    from cp_measure.core.measuregranularity import get_granularity as gran_numpy
    from cp_measure.core.numba.measuregranularity import (
        get_granularity as gran_numba,
    )

    mask, pixels = _mask_pixels_2d()
    ref = gran_numpy(mask, pixels, subsample_size=sub, image_sample_size=sub)
    got = gran_numba(mask, pixels, subsample_size=sub, image_sample_size=sub)
    # bit-exact morphology; per-object mean is a float reduction -> small tol, nan-aware
    assert set(got) == set(ref)
    for key in ref:
        np.testing.assert_allclose(
            got[key], ref[key], rtol=1e-6, atol=1e-8, equal_nan=True, err_msg=key
        )


@requires_numba
@pytest.mark.parametrize("ndim", [2, 3])
def test_intensity_matches_nonfinite_and_zero_mass_objects(ndim):
    from cp_measure.core.numba.measureobjectintensity import get_intensity

    masks = np.zeros((9, 14), dtype=np.int32)
    masks[2:5, 2:5] = 1
    masks[2:5, 6:9] = 2
    masks[2:5, 10:13] = 3
    pixels = np.zeros_like(masks, dtype=float)
    pixels[masks == 1] = np.arange(9) + 1
    pixels[2, 2] = np.nan
    pixels[masks == 2] = np.inf
    pixels[2, 10:12] = [1, -1]
    if ndim == 3:
        masks = np.stack([masks, masks])
        pixels = np.stack([pixels, pixels])

    expected = intensity_numpy(masks, pixels)
    actual = get_intensity(masks, pixels)
    _assert_dicts_match(expected, actual)
    assert actual["Intensity_IntegratedIntensityEdge"][0] > 0
    assert actual["Intensity_MinIntensity"][1] == 0
    assert np.isnan(actual["Location_CenterMassIntensity_X"][2])
    assert np.isnan(actual["Intensity_MassDisplacement"][2])


@requires_numba
def test_intensity_max_location_tie_keeps_last_raster_pixel():
    """On tied maxima both backends return the LAST pixel in raster (C) order
    rather than numpy.argmax's first."""
    from cp_measure.core.measureobjectintensity import get_intensity as intensity_numpy
    from cp_measure.core.numba.measureobjectintensity import (
        get_intensity as intensity_numba,
    )

    mask = np.ones((4, 4), dtype=np.int32)
    pixels = np.zeros((4, 4))
    pixels[1, 1] = 1.0  # first max in raster order
    pixels[2, 3] = 1.0  # later in raster order -> the tie-break must pick this one
    ref = intensity_numpy(mask, pixels, edge_measurements=False)
    got = intensity_numba(mask, pixels, edge_measurements=False)
    for key in ("Location_MaxIntensity_X", "Location_MaxIntensity_Y"):
        assert ref[key][0] == got[key][0], key
    assert ref["Location_MaxIntensity_X"][0] == 3  # col of (2, 3)
    assert ref["Location_MaxIntensity_Y"][0] == 2  # row of (2, 3)


@requires_numba
def test_numba_granularity_unsigned_image_matches_numpy():
    """An unsigned-integer image must not wrap on the background subtraction: both
    backends cast to float64 before it, so numpy and numba agree. Before the numpy
    fix the uint path wrapped and diverged ~100%."""
    from cp_measure.core.measuregranularity import get_granularity as gran_numpy
    from cp_measure.core.numba.measuregranularity import (
        get_granularity as gran_numba,
    )

    mask, pixels = _mask_pixels_2d()
    pixels_u16 = (pixels * 65535).astype(np.uint16)
    ref = gran_numpy(mask, pixels_u16)
    got = gran_numba(mask, pixels_u16)
    assert set(got) == set(ref)
    for key in ref:
        np.testing.assert_allclose(
            got[key], ref[key], rtol=1e-6, atol=1e-8, equal_nan=True, err_msg=key
        )


@requires_numba
@pytest.mark.parametrize("shape", [(6, 7), (1, 6, 7), (2, 6, 7)])
@pytest.mark.parametrize("kind", ["list", "tuple", "stacked"])
def test_intensity_batch_normalization_keeps_views(monkeypatch, kind, shape):
    from cp_measure.core.numba import measureobjectintensity as accelerated

    if kind in ("list", "tuple") and len(shape) == 2:
        pytest.skip(
            "2D list/tuple batches run the prange kernel, which stacks the batch; "
            "the no-copy views guarantee applies to the serial path (3D / 4D / "
            "single) — kernel coverage is in test_intensity_prange"
        )

    masks = [np.ones(shape, dtype=np.int32) for _ in range(2)]
    pixels = [np.full(shape, float(i)) for i in range(2)]
    if kind == "stacked":
        masks, pixels = (
            np.stack([a.reshape((-1, *shape[-2:])) for a in group])
            for group in (masks, pixels)
        )
    elif kind == "tuple":
        masks, pixels = tuple(masks), tuple(pixels)
    seen = []

    def volume(mask, image, *args, spatial_ndim):
        i = int(image.flat[0])  # batches run on threads, so identify the item by value
        assert spatial_ndim == pixels[i].ndim
        assert np.shares_memory(mask, masks[i])
        assert np.shares_memory(image, pixels[i])
        seen.append(i)
        return {"index": np.array([i])}

    monkeypatch.setattr(accelerated, "_intensity_volume", volume)
    result = accelerated.get_intensity(masks, pixels)
    assert sorted(seen) == [0, 1]
    assert [int(r["index"][0]) for r in result] == [0, 1]  # results keep batch order


@requires_numba
def test_numba_intensity_singleton_z_retains_3d_legacy_mad():
    from cp_measure.core.numba.measureobjectintensity import (
        get_intensity as intensity_numba,
    )

    mask = np.ones((2, 3), dtype=np.int32)
    pixels = np.arange(6, dtype=float).reshape(mask.shape)
    two_d = intensity_numba(mask, pixels, edge_measurements=False, legacy=True)
    three_d = intensity_numba(
        mask[np.newaxis], pixels[np.newaxis], edge_measurements=False, legacy=True
    )
    reference = intensity_numpy(
        mask[np.newaxis], pixels[np.newaxis], edge_measurements=False, legacy=True
    )
    _assert_dicts_match(reference, three_d)
    assert not np.array_equal(
        two_d["Intensity_MADIntensity"], three_d["Intensity_MADIntensity"]
    )


@requires_numba
def test_set_accelerator_numba_composes_with_numpy():
    cp_measure.set_accelerator("numba")
    try:
        core = cp_measure.bulk.get_core_measurements()
        assert core["intensity"].__module__ == (
            "cp_measure.core.numba.measureobjectintensity"
        )
        assert core["texture"].__module__ == "cp_measure.core.numba.measuretexture"
        assert core["feret"].__module__ == "cp_measure.core.numba._feret"
        assert core["granularity"].__module__ == (
            "cp_measure.core.numba.measuregranularity"
        )
        assert core["zernike"].__module__ == (
            "cp_measure.core.numba.measureobjectsizeshape"
        )
        assert core["radial_zernikes"].__module__ == (
            "cp_measure.core.numba.measureobjectintensitydistribution"
        )
        assert core["sizeshape"].__module__ == "cp_measure.core.numba._sizeshape"
        assert core["radial_distribution"].__module__ == (
            "cp_measure.core.numba.measureobjectintensitydistribution"
        )
        corr = cp_measure.bulk.get_correlation_measurements()
        assert list(corr) == ["costes", "pearson", "manders_fold", "rwc"]
        for feature in ("pearson", "manders_fold", "rwc", "costes"):
            assert corr[feature].__module__ == (
                "cp_measure.core.numba.measurecolocalization"
            )
    finally:
        cp_measure.set_accelerator(None)

    restored = cp_measure.bulk.get_core_measurements()
    assert restored["intensity"].__module__ == "cp_measure.core.measureobjectintensity"
    assert restored["feret"].__module__ == "cp_measure.core.measureobjectsizeshape"
    assert restored["granularity"].__module__ == "cp_measure.core.measuregranularity"


@requires_numba
@pytest.mark.parametrize(
    "feature,mask_name",
    [
        ("zernike", "masks"),
        ("radial_zernikes", "labels"),
        ("radial_distribution", "labels"),
    ],
)
def test_numba_accepts_numpy_keyword_names(feature, mask_name):
    """Switching the accelerator must not break callers using numpy's keywords."""
    masks, pixels = _mask_pixels_2d()
    cp_measure.set_accelerator("numba")
    try:
        numba_fn = cp_measure.bulk.get_core_measurements()[feature]
        assert numba_fn(**{mask_name: masks, "pixels": pixels})
    finally:
        cp_measure.set_accelerator(None)


def test_set_accelerator_numba_absent_raises(monkeypatch):
    """When find_spec reports numba absent, selecting it raises (no silent fallback)."""
    monkeypatch.setattr(cp_measure._detect, "HAS_NUMBA", False)
    cp_measure.set_accelerator("numba")
    try:
        with pytest.raises(RuntimeError, match="numba is not installed"):
            cp_measure.bulk.get_core_measurements()
    finally:
        cp_measure.set_accelerator(None)


@pytest.mark.parametrize(
    "feature",
    ["intensity", "texture", "granularity", "radial_distribution", "radial_zernikes"],
)
@pytest.mark.parametrize("dim", ["2d", "3d"])
def test_numpy_channel_features_accept_batches(feature, dim):
    """A list/tuple or 4D batch returns one result per image, in order, equal to
    calling each image alone. 2D images stay 2D; a 4D batch holds singleton-Z
    volumes and matches those."""
    fn = cp_measure.bulk.get_core_measurements()[feature]
    mask, pixels = _mask_pixels_2d() if dim == "2d" else _mask_pixels_3d()
    # two distinct images, so a misordered batch is caught
    masks = [mask, np.ascontiguousarray(np.flip(mask, -1))]
    images = [pixels, np.ascontiguousarray(np.flip(pixels, -1)) * 0.5]
    stacked = (
        [x if dim == "3d" else x[None] for x in masks],
        [x if dim == "3d" else x[None] for x in images],
    )
    cases = [
        ((masks, images), [fn(m, p) for m, p in zip(masks, images)]),
        ((tuple(masks), tuple(images)), [fn(m, p) for m, p in zip(masks, images)]),
        (tuple(np.stack(x) for x in stacked), [fn(m, p) for m, p in zip(*stacked)]),
    ]
    for batch, expected in cases:
        got = fn(*batch)
        assert isinstance(got, list) and len(got) == 2
        for result, want in zip(got, expected):
            assert list(result) == list(want)
            for key in want:
                np.testing.assert_array_equal(result[key], want[key], err_msg=key)
    with pytest.raises(ValueError, match="same shape"):
        fn([masks[0], masks[0][..., :-1]], [images[0], images[0][..., :-1]])
