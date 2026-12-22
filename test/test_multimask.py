"""Measurements between two label images: neighbors, as CellProfiler computes them."""

import centrosome.cpmorphology
import centrosome.fastemd
import centrosome.filter
import centrosome.propagate
import numpy
import pytest
import scipy.ndimage
import scipy.optimize
import skimage.measure
from skimage.draw import disk
from skimage.segmentation import expand_labels

from cp_measure._hull import _color_labels
from cp_measure.bulk import get_multimask_measurements
from cp_measure.multimask.measureobjectneighbors import (
    D_ADJACENT,
    D_ALL,
    D_EXPAND,
    D_WITHIN,
    M_ALL,
    measureobjectneighbors,
)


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


@pytest.mark.parametrize("count", [0, 1, 2, 3])
def test_missing_neighbor_policy(count):
    masks = numpy.zeros((12, 12), dtype=int)
    for label, position in enumerate([(3, 2), (3, 6), (8, 6)][:count], 1):
        masks[position] = label
    neighbors = get_multimask_measurements()["neighbors"]
    default = neighbors(masks, masks)
    compat = neighbors(masks, masks, missing_neighbor_policy="zero")
    assert default.keys() == compat.keys()
    for key, values in default.items():
        absent = (count < 2 and "FirstClosestDistance" in key) or (
            count < 3 and ("SecondClosestDistance" in key or "AngleBetween" in key)
        )
        if absent:
            assert numpy.isnan(values).all()
        numpy.testing.assert_array_equal(
            compat[key], numpy.zeros_like(values) if absent else values
        )


def test_missing_neighbor_policy_preserves_degenerate_angle():
    reference = numpy.zeros((12, 12), dtype=int)
    reference[3, 3] = 1
    candidates = reference.copy()
    candidates[7, 3] = 2
    values = measureobjectneighbors(
        reference, candidates, missing_neighbor_policy="zero"
    )
    assert values["Neighbors_FirstClosestDistance_Expanded"][0] == 0
    assert numpy.isnan(values["Neighbors_AngleBetweenNeighbors_Expanded"][0])
    with pytest.raises(ValueError, match="missing_neighbor_policy"):
        measureobjectneighbors(reference, candidates, missing_neighbor_policy="fill")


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


@pytest.mark.parametrize("axis", range(3))
def test_neighbors_3d_percent_touching_is_the_same_along_every_axis(axis):
    # Two 8x8x8 cubes fill the volume and meet along ``axis``. Each has an outline
    # of 8**3 - 6**3 voxels, of which the 8 * 8 that face the other cube touch it.
    shape = [8, 8, 8]
    shape[axis] = 16
    masks = numpy.ones(shape, dtype=int)
    numpy.moveaxis(masks, axis, 0)[8:] = 2
    result = measureobjectneighbors(masks, masks, distance_method=D_ADJACENT)

    numpy.testing.assert_allclose(
        result["Neighbors_PercentTouching_Adjacent"], [100 * 64 / (8**3 - 6**3)] * 2
    )


SEEDS = range(2)


def random_labels(seed, size=150):
    """Irregular objects, many of them touching."""
    rng = numpy.random.default_rng(seed)
    smooth = scipy.ndimage.gaussian_filter(rng.random((size, size)), 4)
    return expand_labels(
        skimage.measure.label(smooth > numpy.percentile(smooth, 70)), 5
    )


@pytest.mark.parametrize("seed", SEEDS)
def test_color_labels_matches_centrosome(seed):
    labels = random_labels(seed)
    numpy.testing.assert_array_equal(
        _color_labels(labels), centrosome.cpmorphology.color_labels(labels)
    )


def test_neighbor_helpers_match_centrosome():
    """2D outlines, disks and centroids equal centrosome's."""
    import centrosome.cpmorphology
    from centrosome.outline import outline
    from scipy.ndimage import gaussian_filter
    from skimage.measure import label

    from cp_measure.multimask.measureobjectneighbors import _centers, _disk, _outline

    rng = numpy.random.default_rng(0)
    for shape in [(60, 70), (8, 30, 40)]:
        masks = label(gaussian_filter(rng.random(shape), 2) > 0.5).astype(numpy.uint16)
        if masks.ndim == 2:  # centrosome's 3D outline skips the last axis
            numpy.testing.assert_array_equal(_outline(masks), outline(masks))
        numpy.testing.assert_array_equal(
            _centers(masks), centrosome.cpmorphology.centers_of_labels(masks).T
        )
    for radius in [0, 1, 2.5, 5, 10.5]:
        numpy.testing.assert_array_equal(
            _disk(radius), centrosome.cpmorphology.strel_disk(radius)
        )
