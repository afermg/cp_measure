"""
Test functions that operate multiple pixel arrays (e.g., correlations).
"""

import numpy
import pytest
from skimage.draw import disk, ellipse, line

from cp_measure.bulk import get_multimask_measurements
from cp_measure.multimask.measureobjectneighbors import (
    D_ADJACENT,
    D_ALL,
    D_EXPAND,
    D_WITHIN,
    M_ALL,
    measureobjectneighbors,
)
from cp_measure.multimask import measureobjectoverlap as overlap
from cp_measure.multimask.measureobjectoverlap import compute_emd, measureobjectoverlap


def get_sample_label_masks(size: int = 789):
    masks = numpy.zeros((size, size), dtype=int)
    masks[:100, 100] = 1
    masks[300:400, 300:400] = 2
    masks[-100:, -100:] = 3
    return masks


@pytest.mark.parametrize(
    ("method", "suffix", "expected_counts"),
    [
        (D_ADJACENT, "Adjacent", [0, 0]),
        (D_EXPAND, "Expanded", [1, 1]),
        (D_WITHIN, "5", [1, 1]),
    ],
)
def test_neighbors_two_objects(method, suffix, expected_counts):
    masks = numpy.zeros((12, 12), dtype=int)
    masks[6, 3] = 1
    masks[6, 7] = 2
    result = measureobjectneighbors(masks, masks.copy(), distance_method=method)

    numpy.testing.assert_array_equal(
        result[f"Neighbors_NumberOfNeighbors_{suffix}"], expected_counts
    )
    numpy.testing.assert_array_equal(
        result[f"Neighbors_FirstClosestObjectNumber_{suffix}"], [2, 1]
    )
    numpy.testing.assert_array_equal(
        result[f"Neighbors_FirstClosestDistance_{suffix}"], [4, 4]
    )
    numpy.testing.assert_array_equal(
        result[f"Neighbors_SecondClosestObjectNumber_{suffix}"], [0, 0]
    )
    assert numpy.isnan(result[f"Neighbors_SecondClosestDistance_{suffix}"]).all()
    assert numpy.isnan(result[f"Neighbors_AngleBetweenNeighbors_{suffix}"]).all()


def test_expanded_neighbors_match_original_centroids():
    masks = numpy.zeros((200, 300), dtype=numpy.int32)
    for label, center in enumerate([(100, 60), (100, 105), (100, 250), (30, 60)], 1):
        masks[disk(center, 20, shape=masks.shape)] = label
    result = get_multimask_measurements()["neighbors"](masks, masks)

    numpy.testing.assert_array_equal(
        result["Neighbors_NumberOfNeighbors_Expanded"], [2, 3, 2, 3]
    )
    numpy.testing.assert_array_equal(
        result["Neighbors_FirstClosestObjectNumber_Expanded"], [2, 1, 2, 1]
    )
    numpy.testing.assert_array_equal(
        result["Neighbors_FirstClosestDistance_Expanded"], [45, 45, 145, 70]
    )
    numpy.testing.assert_array_equal(
        result["Neighbors_SecondClosestObjectNumber_Expanded"], [4, 4, 1, 2]
    )
    numpy.testing.assert_allclose(
        result["Neighbors_SecondClosestDistance_Expanded"],
        [70, numpy.hypot(45, 70), 190, numpy.hypot(45, 70)],
    )
    assert result["Neighbors_AngleBetweenNeighbors_Expanded"][0] == 90


@pytest.mark.parametrize(
    ("method", "suffix"), tuple(zip(D_ALL, ["Adjacent", "Expanded", "5"], strict=True))
)
@pytest.mark.parametrize("nobjects", [0, 1])
def test_neighbors_empty_or_single_object(method, suffix, nobjects):
    masks = numpy.zeros((16, 16), dtype=int)
    if nobjects:
        masks[3:6, 3:6] = 1
    result = get_multimask_measurements()["neighbors"](
        masks, masks, distance_method=method
    )

    assert set(result) == {f"Neighbors_{feature}_{suffix}" for feature in M_ALL}
    for key, values in result.items():
        assert values.shape == (nobjects,)
        if "Distance_" in key or "AngleBetweenNeighbors_" in key:
            assert numpy.isnan(values).all()
        else:
            assert (values == 0).all()


def test_neighbors_distinct_masks_can_share_a_label_id():
    reference = numpy.zeros((12, 12), dtype=int)
    candidates = numpy.zeros_like(reference)
    reference[5, 5] = 20
    candidates[5, 6] = 20
    reference.flags.writeable = False
    candidates.flags.writeable = False
    result = measureobjectneighbors(reference, candidates, distance_method=D_ADJACENT)

    numpy.testing.assert_array_equal(
        result["Neighbors_NumberOfNeighbors_Adjacent"], [1]
    )
    numpy.testing.assert_array_equal(
        result["Neighbors_PercentTouching_Adjacent"], [100]
    )
    numpy.testing.assert_array_equal(
        result["Neighbors_FirstClosestObjectNumber_Adjacent"], [20]
    )
    numpy.testing.assert_array_equal(
        result["Neighbors_FirstClosestDistance_Adjacent"], [1]
    )


def test_neighbors_3d_centroids_and_ties():
    masks = numpy.zeros((14, 14, 14), dtype=int)
    masks[4, 4, 4] = 30
    masks[4, 4, 10] = 50
    masks[10, 4, 4] = 40
    result = measureobjectneighbors(masks, masks, distance_method=D_ADJACENT)

    numpy.testing.assert_array_equal(
        result["Neighbors_FirstClosestObjectNumber_Adjacent"], [40, 30, 30]
    )
    numpy.testing.assert_array_equal(
        result["Neighbors_FirstClosestDistance_Adjacent"], [6, 6, 6]
    )
    assert result["Neighbors_AngleBetweenNeighbors_Adjacent"][0] == 90


@pytest.mark.parametrize("axis", range(3))
def test_neighbors_3d_touching_is_reciprocal(axis):
    masks = numpy.zeros((8, 8, 8), dtype=int)
    point = [3, 3, 3]
    masks[tuple(point)] = 1
    point[axis] += 1
    masks[tuple(point)] = 2
    result = measureobjectneighbors(masks, masks, distance_method=D_ADJACENT)

    numpy.testing.assert_array_equal(
        result["Neighbors_NumberOfNeighbors_Adjacent"], [1, 1]
    )
    numpy.testing.assert_array_equal(
        result["Neighbors_PercentTouching_Adjacent"], [100, 100]
    )


def get_overlap_scene(shift: int = 0, size: int = 120):
    """Touching, branched, ring-shaped, edge and single-pixel objects."""
    masks = numpy.zeros((size, size), dtype=int)
    masks[disk((25, 25 + shift), 12, shape=masks.shape)] = 1
    masks[disk((25, 48 + shift), 12, shape=masks.shape)] = 2  # touches 1
    masks[ellipse(70, 30 + shift, 8, 25, shape=masks.shape, rotation=0.6)] = 3
    for d in range(-2, 3):  # thick worm with a branch
        masks[line(95 + d, 5, 110 + d, 60 + shift)] = 4
        masks[line(80, 50 + d + shift, 103, 40 + d + shift)] = 4
    ring = numpy.zeros_like(masks, bool)
    ring[disk((40, 95), 16, shape=masks.shape)] = True
    ring[disk((40, 95), 9, shape=masks.shape)] = False
    masks[ring & (masks == 0)] = 5
    masks[:8, 70:120] = 6  # touches the image edge
    masks[118, 118] = 7
    return masks


# Recorded with the centrosome implementation (cp_measure 0.4.2, centrosome 1.3.4)
SCENE_OVERLAP = {
    "Overlap_Ffactor": 0.9117314221048661,
    "Overlap_Precision": 0.9821210889882162,
    "Overlap_Recall": 0.850756775783175,
    "Overlap_RandIndex": 0.9117295278993139,
    "Overlap_TruePosRate": 0.850756775783175,
    "Overlap_FalsePosRate": 0.0038065576606972924,
    "Overlap_TrueNegRate": 0.9961934423393027,
    "Overlap_FalseNegRate": 0.14924322421682507,
    "Overlap_AdjustedRandIndex": 0.8060304316744866,
}


@pytest.mark.parametrize(
    ("masks1", "masks2", "kwargs", "expected"),
    [
        (
            get_sample_label_masks(),
            get_sample_label_masks().T,
            {},
            {
                "Overlap_Ffactor": 0.9975062344139651,
                "Overlap_Precision": 1.0,
                "Overlap_Recall": 0.9950248756218906,
                "Overlap_RandIndex": 0.9993783002663637,
                "Overlap_TruePosRate": 0.9950248756218906,
                "Overlap_FalsePosRate": 0.0,
                "Overlap_TrueNegRate": 1.0,
                "Overlap_FalseNegRate": 0.004975124378109453,
                "Overlap_AdjustedRandIndex": 0.9947354972023655,
                "Overlap_EarthMoversDistance": 7057,
            },
        ),
        (
            get_overlap_scene(),
            get_overlap_scene(shift=4),
            {},
            SCENE_OVERLAP | {"Overlap_EarthMoversDistance": 6679},
        ),
        (
            get_overlap_scene(),
            get_overlap_scene(shift=4),
            {"max_points": 40},
            SCENE_OVERLAP | {"Overlap_EarthMoversDistance": 44135},
        ),
        (
            get_overlap_scene(),
            get_overlap_scene(shift=4),
            {"max_points": 40, "penalize_missing": True, "max_distance": 30},
            SCENE_OVERLAP | {"Overlap_EarthMoversDistance": 31579},
        ),
        (
            get_overlap_scene(),
            get_overlap_scene(shift=4)[:110, :100],
            {},
            {
                "Overlap_Ffactor": 0.8281884646628758,
                "Overlap_Precision": 0.9788766202592415,
                "Overlap_Recall": 0.71770503343893,
                "Overlap_RandIndex": 0.8692851451875516,
                "Overlap_TruePosRate": 0.7179577464788732,
                "Overlap_FalsePosRate": 0.0038062283737024223,
                "Overlap_TrueNegRate": 0.9961937716262976,
                "Overlap_FalseNegRate": 0.2820422535211268,
                "Overlap_AdjustedRandIndex": 0.7044327866129881,
                "Overlap_EarthMoversDistance": 7065,
            },
        ),
        (
            get_overlap_scene(),
            numpy.zeros((120, 120), int),
            {"penalize_missing": True},
            {
                "Overlap_Ffactor": numpy.nan,
                "Overlap_Precision": numpy.nan,
                "Overlap_Recall": 0.0,
                "Overlap_RandIndex": 0.6510099370326643,
                "Overlap_TruePosRate": numpy.nan,
                "Overlap_FalsePosRate": 0.0,
                "Overlap_TrueNegRate": 1.0,
                "Overlap_FalseNegRate": numpy.nan,
                "Overlap_AdjustedRandIndex": 0.0,
                "Overlap_EarthMoversDistance": 710250,
            },
        ),
    ],
    ids=[
        "sample",
        "scene",
        "scene-decimated",
        "scene-penalized",
        "unequal-shapes",
        "scene-vs-empty",
    ],
)
def test_overlap_matches_centrosome_implementation(masks1, masks2, kwargs, expected):
    """Overlap features and EMD equal the centrosome-based implementation."""
    result = measureobjectoverlap(masks1, masks2, wants_emd=True, **kwargs)
    assert result.keys() == expected.keys()
    for name, value in expected.items():
        numpy.testing.assert_equal(result[name], value, err_msg=name)


@pytest.mark.parametrize("dtype", [numpy.uint8, numpy.uint64])
def test_overlap_emd_label_dtypes(dtype):
    """Touching objects up to the dtype's largest label give the int64 EMD."""
    masks = numpy.zeros((64, 64), int)
    for n, (i, j) in enumerate(numpy.ndindex(16, 16)):
        if n < 255:
            masks[4 * i : 4 * i + 2, 4 * j : 4 * j + 2] = n + 1
    masks[0:2, 2:4] = 1  # objects 1 and 2 touch
    moved = numpy.roll(masks, 1, axis=1)
    expected = measureobjectoverlap(masks, moved, wants_emd=True)
    result = measureobjectoverlap(
        masks.astype(dtype), moved.astype(dtype), wants_emd=True
    )
    assert result == pytest.approx(expected)


@pytest.mark.parametrize("shape", [(40, 40), (1, 1), (0, 0), (0, 5), (5, 0)])
@pytest.mark.parametrize("wants_emd", [False, True])
@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_overlap_both_masks_empty(shape, wants_emd, monkeypatch):
    # The result follows from the shapes, so the full-image pixel work must not run.
    monkeypatch.delattr(overlap, "compute_rand_index_ijv")
    monkeypatch.delattr(overlap, "compute_emd")
    empty = numpy.zeros(shape, int)
    empty.setflags(write=False)
    expected = dict.fromkeys(SCENE_OVERLAP, numpy.nan)
    if empty.size:
        expected["Overlap_TrueNegRate"] = 1.0
        expected["Overlap_FalsePosRate"] = 0.0
    if empty.size > 1:
        expected["Overlap_RandIndex"] = 1.0
    if wants_emd:
        expected["Overlap_EarthMoversDistance"] = 0
    with numpy.errstate(all="raise"):
        result = measureobjectoverlap(
            empty, empty, wants_emd=wants_emd, penalize_missing=True
        )
    assert result.keys() == expected.keys()
    for key, value in expected.items():
        numpy.testing.assert_equal(result[key], value)


@pytest.mark.parametrize("shape", [(1, 1), (5, 5)])
@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_overlap_uniform_foreground_undefined_rand(shape):
    foreground = numpy.ones(shape, int)
    with numpy.errstate(all="raise"):
        result = measureobjectoverlap(foreground, foreground)
    assert result["Overlap_Recall"] == 1.0
    assert result["Overlap_Precision"] == 1.0
    assert numpy.isnan(result["Overlap_AdjustedRandIndex"])
    numpy.testing.assert_equal(
        result["Overlap_RandIndex"], 1.0 if foreground.size > 1 else numpy.nan
    )


@pytest.mark.parametrize("max_distance", [100, 250])
@pytest.mark.parametrize("penalize_missing", [False, True])
@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_overlap_one_empty_mask_emd(max_distance, penalize_missing):
    empty = numpy.zeros((16, 16), int)
    foreground = empty.copy()
    foreground[2:4, 3:6] = 1
    expected = 6 * max_distance if penalize_missing else 0
    with numpy.errstate(all="raise"):
        for first, second in ((empty, foreground), (foreground, empty)):
            result = measureobjectoverlap(
                first,
                second,
                wants_emd=True,
                max_distance=max_distance,
                penalize_missing=penalize_missing,
            )
            assert result["Overlap_EarthMoversDistance"] == expected


@pytest.mark.parametrize("shape", [(0, 0), (0, 5), (5, 0)])
@pytest.mark.parametrize("penalize_missing", [False, True])
def test_compute_emd_zero_sized_mask(shape, penalize_missing):
    empty = numpy.zeros(shape, int)
    foreground = numpy.ones((2, 3), int)
    expected = 600 if penalize_missing else 0
    with numpy.errstate(all="raise"):
        for first, second in ((empty, foreground), (foreground, empty)):
            assert compute_emd(first, second, 10, 100, penalize_missing) == expected


def test_neighbor_helpers_match_centrosome():
    """Outlines (2D and 3D), disks and centroids equal centrosome's."""
    import centrosome.cpmorphology
    from centrosome.outline import outline
    from scipy.ndimage import gaussian_filter
    from skimage.measure import label

    from cp_measure.multimask.measureobjectneighbors import _centers, _disk, _outline

    rng = numpy.random.default_rng(0)
    for shape in [(60, 70), (8, 30, 40)]:
        masks = label(gaussian_filter(rng.random(shape), 2) > 0.5).astype(numpy.uint16)
        numpy.testing.assert_array_equal(_outline(masks), outline(masks))
        numpy.testing.assert_array_equal(
            _centers(masks), centrosome.cpmorphology.centers_of_labels(masks).T
        )
    for radius in [0, 1, 2.5, 5, 10.5]:
        numpy.testing.assert_array_equal(
            _disk(radius), centrosome.cpmorphology.strel_disk(radius)
        )
