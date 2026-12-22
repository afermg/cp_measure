"""Measure adjacency and centroid distances for labeled objects."""

import itertools
from typing import Literal

import numpy
from numpy.typing import NDArray
from scipy import ndimage, signal, sparse
from skimage.morphology import ball

from cp_measure._sanitize import sanitize_masks

D_ADJACENT = "Adjacent"
D_EXPAND = "Expand until adjacent"
D_WITHIN = "Within a specified distance"
D_ALL = [D_ADJACENT, D_EXPAND, D_WITHIN]

M_NUMBER_OF_NEIGHBORS = "NumberOfNeighbors"
M_PERCENT_TOUCHING = "PercentTouching"
M_FIRST_CLOSEST_OBJECT_NUMBER = "FirstClosestObjectNumber"
M_FIRST_CLOSEST_DISTANCE = "FirstClosestDistance"
M_SECOND_CLOSEST_OBJECT_NUMBER = "SecondClosestObjectNumber"
M_SECOND_CLOSEST_DISTANCE = "SecondClosestDistance"
M_ANGLE_BETWEEN_NEIGHBORS = "AngleBetweenNeighbors"
M_ALL = [
    M_NUMBER_OF_NEIGHBORS,
    M_PERCENT_TOUCHING,
    M_FIRST_CLOSEST_OBJECT_NUMBER,
    M_FIRST_CLOSEST_DISTANCE,
    M_SECOND_CLOSEST_OBJECT_NUMBER,
    M_SECOND_CLOSEST_DISTANCE,
    M_ANGLE_BETWEEN_NEIGHBORS,
]

C_NEIGHBORS = "Neighbors"
S_EXPANDED = "Expanded"
S_ADJACENT = "Adjacent"


def measureobjectneighbors(
    masks1: NDArray,
    masks2: NDArray,
    distance_method: str = D_EXPAND,
    distance: int = 5,
    *,
    missing_neighbor_policy: Literal["nan", "zero"] = "nan",
) -> dict[str, NDArray]:
    """Measure neighbors between two equal-shaped 2D masks or 3D volumes.

    Positive integers identify objects and zero is background. Returned arrays
    have one entry per distinct label in ``masks1``, in ascending label order.
    Closest-object numbers are original IDs from ``masks2``; zero means no
    such neighbor. Missing centroid distances and undefined angles are NaN.
    With ``missing_neighbor_policy="zero"``, a missing first or second neighbor
    gives zero for its distance, and a missing second neighbor gives zero for
    the angle, as in CellProfiler. An undefined angle between two present
    neighbors (coincident centroids) remains NaN.
    Angles are in degrees and distances are in pixels (voxels in 3D).

    The closest objects are ranked by original centroid distance regardless of
    contact or distance method. Ties go to the smaller label. Identical masks
    represent the same object set, so an object is not its own neighbor.

    ``Adjacent`` tests contact at one pixel. ``Expand until adjacent`` fills
    the reference background with the nearest object before testing contact;
    for the same object set, both sides use that expanded mask. ``Within a
    specified distance`` tests contact after dilating the reference object by
    ``distance`` pixels. ``PercentTouching`` uses the fraction of the reference
    perimeter covered by dilated neighbor objects.
    """
    if masks1.shape != masks2.shape or masks1.ndim not in (2, 3):
        raise ValueError("neighbor masks must have the same 2D or 3D shape")
    if distance_method not in D_ALL:
        raise ValueError(f"Unknown distance method: {distance_method}")
    if missing_neighbor_policy not in ("nan", "zero"):
        raise ValueError("missing_neighbor_policy must be 'nan' or 'zero'")
    if distance_method == D_WITHIN:
        if not isinstance(distance, (int, numpy.integer)) or distance < 0:
            raise ValueError("neighbor distance must be a non-negative integer")
        distance = int(distance)
    else:
        distance = 1

    same_objects = masks1 is masks2 or numpy.array_equal(masks1, masks2)
    labels, object_ids = sanitize_masks(masks1)
    neighbor_labels, neighbor_ids = (
        (labels, object_ids) if masks1 is masks2 else sanitize_masks(masks2)
    )
    nobjects = object_ids.size
    missing = 0.0 if missing_neighbor_policy == "zero" else numpy.nan
    available = neighbor_ids.size - int(same_objects)
    measurements = {
        M_NUMBER_OF_NEIGHBORS: numpy.zeros(nobjects),
        M_FIRST_CLOSEST_OBJECT_NUMBER: numpy.zeros(nobjects, dtype=numpy.int64),
        M_FIRST_CLOSEST_DISTANCE: numpy.full(nobjects, missing),
        M_SECOND_CLOSEST_OBJECT_NUMBER: numpy.zeros(nobjects, dtype=numpy.int64),
        M_SECOND_CLOSEST_DISTANCE: numpy.full(nobjects, missing),
        M_ANGLE_BETWEEN_NEIGHBORS: numpy.full(
            nobjects, missing if available < 2 else numpy.nan
        ),
        M_PERCENT_TOUCHING: numpy.zeros(nobjects),
    }
    if nobjects and available > 0:
        object_centers = _centers(labels)
        neighbor_centers = object_centers if same_objects else _centers(neighbor_labels)
        _measure_centroid_neighbors(
            object_centers, neighbor_centers, neighbor_ids, same_objects, measurements
        )
        if distance_method == D_EXPAND:
            nearest = ndimage.distance_transform_edt(
                labels == 0, return_distances=False, return_indices=True
            )
            labels = labels[tuple(nearest)]
            if same_objects:
                neighbor_labels = labels
        _measure_neighbor_contact(
            labels, neighbor_labels, same_objects, distance, measurements
        )

    return {
        get_measurement_name(feature, distance_method, distance): values
        for feature, values in measurements.items()
    }


def _measure_centroid_neighbors(
    object_centers: NDArray,
    neighbor_centers: NDArray,
    neighbor_ids: NDArray,
    same_objects: bool,
    measurements: dict[str, NDArray],
) -> None:
    has_second = neighbor_ids.size - int(same_objects) >= 2
    for index, center in enumerate(object_centers):
        offsets = neighbor_centers - center
        distances = numpy.linalg.norm(offsets, axis=1)
        if same_objects:
            distances[index] = numpy.inf
        order = numpy.argsort(distances, kind="stable")
        first = order[0]
        measurements[M_FIRST_CLOSEST_OBJECT_NUMBER][index] = neighbor_ids[first]
        measurements[M_FIRST_CLOSEST_DISTANCE][index] = distances[first]
        if not has_second:
            continue
        second = order[1]
        measurements[M_SECOND_CLOSEST_OBJECT_NUMBER][index] = neighbor_ids[second]
        measurements[M_SECOND_CLOSEST_DISTANCE][index] = distances[second]
        if distances[first] > 0 and distances[second] > 0:
            cosine = numpy.dot(
                offsets[first] / distances[first], offsets[second] / distances[second]
            )
            measurements[M_ANGLE_BETWEEN_NEIGHBORS][index] = numpy.degrees(
                numpy.arccos(numpy.clip(cosine, -1, 1))
            )


def _centers(labels: NDArray) -> NDArray:
    """Centroid of each label ``1..max``, one row per object."""
    centers = ndimage.center_of_mass(
        numpy.ones(labels.shape), labels, numpy.arange(1, int(labels.max()) + 1)
    )
    return numpy.array(centers).reshape(-1, labels.ndim)


def _disk(radius: float) -> NDArray:
    """Pixels within ``radius`` of the centre pixel, in a ``2 * int(radius) + 1`` square."""
    i, j = numpy.ogrid[-int(radius) : int(radius) + 1, -int(radius) : int(radius) + 1]
    return (i * i + j * j <= radius * radius).astype(float)


def _outline(labels: NDArray) -> NDArray:
    """Labels on object outlines, i.e. pixels with a neighbor of another value (8
    neighbors in 2D, 26 in 3D) and every pixel on a face of the array. Other pixels
    are 0. In 2D this is ``centrosome.outline.outline``, which in 3D compares
    along the first two axes only."""
    different = numpy.zeros(labels.shape, bool)
    offsets = list(itertools.product((-1, 0, 1), repeat=labels.ndim))
    # The second half of the offsets mirrors the first, so it covers every pair.
    for offset in offsets[len(offsets) // 2 + 1 :]:
        a = tuple(slice(max(step, 0), min(step, 0) or None) for step in offset)
        b = tuple(slice(max(-step, 0), min(-step, 0) or None) for step in offset)
        changed = labels[a] != labels[b]
        different[a] |= changed
        different[b] |= changed
    for axis in range(labels.ndim):
        faces = numpy.moveaxis(different, axis, 0)
        faces[0] = faces[-1] = True
    return numpy.where(different, labels, 0).astype(labels.dtype)


def _measure_neighbor_contact(
    labels: NDArray,
    neighbor_labels: NDArray,
    same_objects: bool,
    distance: int,
    measurements: dict[str, NDArray],
) -> None:
    if labels.ndim == 2:
        neighbor_footprint = _disk(distance)
        touching_footprint = _disk(distance + 0.5)
    else:
        neighbor_footprint = ball(distance)
        squared = numpy.arange(-distance, distance + 1) ** 2
        touching_footprint = (
            squared[:, None, None] + squared[None, :, None] + squared[None, None, :]
            <= (distance + 0.5) ** 2
        )
    outlines = _outline(labels)
    for index, bounds in enumerate(ndimage.find_objects(labels)):
        number = index + 1
        region = tuple(
            slice(max(bound.start - distance, 0), min(bound.stop + distance, size))
            for bound, size in zip(bounds, labels.shape, strict=True)
        )
        neighbors = neighbor_labels[region]
        contact = _dilate(labels[region] == number, neighbor_footprint, distance)
        touching_ids = numpy.unique(neighbors[contact])
        other_ids = touching_ids > 0
        neighbor_pixels = neighbors > 0
        if same_objects:
            other_ids &= touching_ids != number
            neighbor_pixels &= neighbors != number
        measurements[M_NUMBER_OF_NEIGHBORS][index] = numpy.count_nonzero(other_ids)
        perimeter = outlines[region] == number
        perimeter_size = numpy.count_nonzero(perimeter)
        if perimeter_size:
            touching = _dilate(neighbor_pixels, touching_footprint, distance)
            measurements[M_PERCENT_TOUCHING][index] = (
                100 * numpy.count_nonzero(perimeter & touching) / perimeter_size
            )


def _dilate(mask: NDArray, footprint: NDArray, distance: int) -> NDArray:
    if distance <= 5:
        return ndimage.binary_dilation(mask, footprint)
    return signal.fftconvolve(mask, footprint, mode="same") > 0.5


def get_measurement_name(feature: str, distance_method: str, distance: int = 5):
    if distance_method == D_EXPAND:
        scale = S_EXPANDED
    elif distance_method == D_WITHIN:
        scale = str(distance)
    elif distance_method == D_ADJACENT:
        scale = S_ADJACENT
    return "_".join((C_NEIGHBORS, feature, scale))


def find_label_overlaps(parent_labels: numpy.ndarray, child_labels: numpy.ndarray):
    """
    Produces a matrix in which each row is a parent and each column is a child.


    Ported and modified from https://github.com/cellprofiler/CellProfiler/blob/main/src/subpackages/library/cellprofiler_library/functions/segmentation.py#L654
    """

    parent_count = numpy.max(parent_labels)
    child_count = numpy.max(child_labels)

    #
    # Only look at points that are labeled in parent and child
    #
    not_zero = (parent_labels > 0) & (child_labels > 0)
    not_zero_count = numpy.sum(not_zero)

    #
    # each row (axis = 0) is a parent
    # each column (axis = 1) is a child
    #
    return sparse.coo_matrix(
        (
            numpy.ones((not_zero_count,)),
            (parent_labels[not_zero], child_labels[not_zero]),
        ),
        shape=(parent_count + 1, child_count + 1),
    )


def relate_histogram(histogram: numpy.ndarray) -> tuple[numpy.ndarray, numpy.ndarray]:
    """Return child counts and parents of children given a histogram

    histogram - histogram from histogram_from_ijv or histogram_from_labels
    """
    parent_count = histogram.shape[0] - 1

    parents_of_children = numpy.asarray(histogram.argmax(axis=0))
    if len(parents_of_children.shape) == 2:
        parents_of_children = numpy.squeeze(parents_of_children, axis=0)
    #
    # Create a histogram of # of children per parent
    children_per_parent = numpy.histogram(
        parents_of_children[1:], numpy.arange(parent_count + 2)
    )[0][1:]

    #
    # Make sure to remove the background elements at index 0
    #
    return children_per_parent, parents_of_children[1:]


def relate_labels(
    parent_labels: numpy.ndarray, child_labels: numpy.ndarray
) -> tuple[numpy.ndarray, numpy.ndarray]:
    """
    relate the object numbers in one label to those in another

    parent_labels - 2d label matrix of parent labels

    child_labels - 2d label matrix of child labels

    Returns two 1-d arrays. The first gives the number of children within
    each parent. The second gives the mapping of each child to its parent's
    object number.

    Ported from https://github.com/cellprofiler/CellProfiler/blob/main/src/subpackages/core/cellprofiler_core/object/_objects.py#L283
    """
    return relate_histogram(find_label_overlaps(parent_labels, child_labels))
