"""
Test functions that operate multiple pixel arrays (e.g., correlations).
"""

import numpy
import pytest

from cp_measure.multimask.measureobjectneighbors import measureobjectneighbors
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


@pytest.mark.parametrize("masks", (get_sample_label_masks(),))
@pytest.mark.parametrize(
    "distance_method",
    ("Adjacent", "Expand until adjacent", "Within a specified distance"),
)
def test_neighbors(masks: numpy.ndarray, distance_method: str):
    return measureobjectneighbors(masks, masks, distance_method=distance_method)


def test_neighbors_expand_until_adjacent():
    # Four disks of radius 20; their centers are 45 px (1-2), 70 px (1-4)
    # and 145 px (2-3) apart. After expansion 1 touches 2 and 4,
    # 2 touches 1, 3 and 4, 3 touches 2 and 4, and 4 touches 1, 2 and 3.
    masks = numpy.zeros((200, 300), dtype=numpy.int32)
    yy, xx = numpy.mgrid[:200, :300]
    for label, (cy, cx) in {
        1: (100, 60),
        2: (100, 105),
        3: (100, 250),
        4: (30, 60),
    }.items():
        masks[(yy - cy) ** 2 + (xx - cx) ** 2 < 20**2] = label

    result = measureobjectneighbors(
        masks, masks, distance_method="Expand until adjacent"
    )

    # Distances between the centers of the original (unexpanded) objects
    numpy.testing.assert_allclose(
        result["Neighbors_FirstClosestDistance_Expanded"], [45, 45, 145, 70]
    )
    numpy.testing.assert_array_equal(
        result["Neighbors_NumberOfNeighbors_Expanded"], [2, 3, 2, 3]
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
