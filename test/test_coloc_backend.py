"""Backend correctness: numba colocalization must match the numpy backend.

Compares the numba ``pearson``/``manders_fold``/``rwc``/``overlap`` against the
reference ``cp_measure.core.measurecolocalization`` key-by-key. Two value regimes
run: continuous random floats (generic path) and integer-VALUED floats in a small
range (forces RWC dense-rank ties), in 2D and 3D. Shared batch/container,
ordering and immutability checks live in test_batch_contract.py.

These golden inputs exercise the accelerated float64 path. Dtype-sensitive
reference compatibility (including real integer images) is covered separately
in test_coloc_contracts.py.
"""

import functools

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

import cp_measure.core.measurecolocalization as ref
from cp_measure._detect import HAS_NUMBA

requires_numba = pytest.mark.skipif(not HAS_NUMBA, reason="numba not installed")

FUNCS = ["pearson", "manders_fold", "rwc", "overlap"]


def _numba_fn(name):
    import cp_measure.core.numba.measurecolocalization as nb

    return getattr(nb, f"get_correlation_{name}")


def _pixels(shape, regime):
    rng = get_rng()
    if regime == "cont":
        return rng.random(shape), rng.random(shape)
    # Integer-valued floats in a small range -> many RWC rank ties, no dtype artifact.
    return (
        rng.integers(0, 8, shape).astype(np.float64),
        rng.integers(0, 8, shape).astype(np.float64),
    )


def _data_2d(regime="cont"):
    masks = np.zeros((SIZE_2D, SIZE_2D), np.int32)
    _stamp_objects_2d(masks, n_objects=3)
    p1, p2 = _pixels((SIZE_2D, SIZE_2D), regime)
    return masks, p1, p2


def _data_3d(regime="cont"):
    masks = np.zeros((DEPTH_3D, SIZE_3D, SIZE_3D), np.int32)
    _stamp_objects_3d(masks, n_objects=2)
    p1, p2 = _pixels((DEPTH_3D, SIZE_3D, SIZE_3D), regime)
    return masks, p1, p2


def _assert_match(got, expected):
    assert set(got) == set(expected), set(got).symmetric_difference(expected)
    for key in expected:
        np.testing.assert_allclose(
            got[key], expected[key], rtol=1e-6, atol=1e-8, err_msg=f"feature {key!r}"
        )


@requires_numba
@pytest.mark.parametrize("name", FUNCS)
@pytest.mark.parametrize("regime", ["cont", "ties"])
def test_matches_numpy_2d(name, regime):
    masks, p1, p2 = _data_2d(regime)
    expected = getattr(ref, f"get_correlation_{name}")(p1, p2, masks)
    got = _numba_fn(name)(p1, p2, masks)
    _assert_match(got, expected)


@requires_numba
@pytest.mark.parametrize("name", FUNCS)
def test_degenerate_object_matches_reference(name):
    """A constant (degenerate) object among valid ones still matches the reference
    key by key, NaN included: the kernel reproduces the reference's undefined
    results, so no object is wrong."""
    masks = np.zeros((SIZE_2D, SIZE_2D), np.int32)
    _stamp_objects_2d(masks, n_objects=3)
    rng = get_rng()
    p1, p2 = rng.random((SIZE_2D, SIZE_2D)), rng.random((SIZE_2D, SIZE_2D))
    p1[masks == 2] = 0.3  # constant in both channels -> undefined correlation
    p2[masks == 2] = 0.7
    expected = getattr(ref, f"get_correlation_{name}")(p1, p2, masks)
    got = _numba_fn(name)(p1, p2, masks)
    assert set(got) == set(expected)
    for key in expected:
        np.testing.assert_allclose(
            got[key], expected[key], rtol=1e-6, atol=1e-8, equal_nan=True, err_msg=key
        )


@requires_numba
@pytest.mark.parametrize("name", ["pearson", "manders_fold", "rwc"])
def test_degenerate_object_does_not_fall_back_to_reference(name, monkeypatch):
    """Pearson/Manders/RWC produce the reference's NaN for a signal-less object in
    the kernel, so the backend never calls the reference for it. Real FOVs are full
    of such objects; a reference fall-back there serialised the whole batch."""
    masks = np.zeros((SIZE_2D, SIZE_2D), np.int32)
    _stamp_objects_2d(masks, n_objects=3)
    rng = get_rng()
    p1, p2 = rng.random((SIZE_2D, SIZE_2D)), rng.random((SIZE_2D, SIZE_2D))
    p1[masks == 2] = 0.0  # no signal in channel 1 -> undefined correlation -> NaN

    def forbidden(*args, **kwargs):
        raise AssertionError(f"reference get_correlation_{name} must not be called")

    monkeypatch.setattr(ref, f"get_correlation_{name}", forbidden)
    monkeypatch.setattr(ref, f"get_correlation_{name}_ind", forbidden)
    got = _numba_fn(name)(p1, p2, masks)
    # object 2 (index 1) is undefined; the kernel returned it without the reference.
    first_key = next(iter(got))
    assert np.isnan(got[first_key][1])


@requires_numba
@pytest.mark.parametrize("name", FUNCS)
def test_matches_numpy_3d(name):
    masks, p1, p2 = _data_3d(float)
    expected = getattr(ref, f"get_correlation_{name}")(p1, p2, masks)
    got = _numba_fn(name)(p1, p2, masks)
    _assert_match(got, expected)


@requires_numba
@pytest.mark.parametrize("name", FUNCS)
@pytest.mark.parametrize(
    "dtype,precision",
    [
        (np.float64, "input"),
        (np.float32, "input"),
        (np.float32, "float64"),
        (np.uint16, "input"),
    ],
)
def test_channel_pairs_sharing_masks_match_per_pair_calls(name, dtype, precision):
    """The featurizer passes every ordered channel pair of every image as views into
    one array, so channels and masks repeat across batch items. Each item must equal
    its own call, bit for bit (work shared between items must not leak across)."""
    masks, image = [], []
    for regime in ("cont", "ties"):
        m, a, b = _data_2d(regime)
        masks.append(m)
        image.append(np.stack([a, b, 0.5 * a + 0.25 * b]))
    image = np.stack(image)  # (B, C, Y, X)
    if np.issubdtype(dtype, np.integer):
        # Scale before truncating: [0, 1) floats would all become 0.
        image = image * 1000
    image = image.astype(dtype)
    pairs = [(i, j) for i in range(3) for j in range(3) if i != j]
    items = [(b, i, j) for b in range(2) for i, j in pairs]
    if name == "pearson" and precision == "float64":
        pytest.skip("Pearson has no precision option")
    options = {} if name == "pearson" else {"precision": precision}
    fn = functools.partial(_numba_fn(name), **options)
    got = fn(
        [image[b, i] for b, i, _ in items],
        [image[b, j] for b, _, j in items],
        [masks[b] for b, _, _ in items],
    )
    for (b, i, j), result in zip(items, got):
        expected = fn(image[b, i].copy(), image[b, j].copy(), masks[b].copy())
        assert result.keys() == expected.keys()
        for key in expected:
            np.testing.assert_array_equal(result[key], expected[key], err_msg=key)
