"""
Test functions that operate multiple pixel arrays (e.g., correlations).
"""

import numpy
import pytest
from skimage.draw import disk

from cp_measure.bulk import get_multimask_measurements
from cp_measure.multimask.measureobjectneighbors import (
    D_ADJACENT,
    D_ALL,
    D_EXPAND,
    D_WITHIN,
    M_ALL,
    measureobjectneighbors,
)
from cp_measure.multimask.measureobjectoverlap import measureobjectoverlap


def get_sample_label_masks(size: int = 789):
    masks = numpy.zeros((size, size), dtype=int)
    masks[:100, 100] = 1
    masks[300:400, 300:400] = 2
    masks[-100:, -100:] = 3
    return masks


def get_transposed_mask(size: int = 789):
    masks = get_sample_label_masks(size=size)
    return [masks, masks.T]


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


@pytest.mark.parametrize("masks1", get_transposed_mask())
@pytest.mark.parametrize("masks2", get_transposed_mask())
@pytest.mark.parametrize("decimation_method", ("K means", "Skeleton"))
@pytest.mark.parametrize("wants_emd", (True, False))
def test_overlap(
    masks1: numpy.ndarray,
    masks2: numpy.ndarray,
    decimation_method: str,
    wants_emd: bool,
):
    return measureobjectoverlap(
        masks1, masks2, decimation_method=decimation_method, wants_emd=wants_emd
    )
