"""Haralick features of quantized object crops, using nonzero co-occurrences."""

from operator import index

import numpy as np


DELTAS_2D = np.array([[0, 0, 1], [0, 1, 1], [0, 1, 0], [0, 1, -1]], np.int64)
DELTAS_3D = np.array(
    [
        (1, 0, 0),
        (1, 1, 0),
        (0, 1, 0),
        (1, -1, 0),
        (0, 0, 1),
        (1, 0, 1),
        (0, 1, 1),
        (1, 1, 1),
        (1, -1, 1),
        (1, 0, -1),
        (0, 1, -1),
        (1, 1, -1),
        (1, -1, -1),
    ],
    dtype=np.int64,
)


def _entropy(weights):
    positive = weights[weights > 0]
    return -np.dot(positive, np.log2(positive))


class NoPairsError(ValueError):
    """A direction has no nonzero co-occurrences at the requested distance."""


def _direction(image, offset, levels):
    """Count symmetric pairs, using only occupied bins for sparse object crops."""
    if any(abs(step) >= size for step, size in zip(offset, image.shape)):
        raise NoPairsError("no pairs at this distance")
    source = tuple(
        slice(max(0, -step), min(size, size - step))
        for size, step in zip(image.shape, offset)
    )
    target = tuple(
        slice(max(0, step), min(size, size + step))
        for size, step in zip(image.shape, offset)
    )
    left, right = image[source], image[target]
    valid = (left != 0) & (right != 0)
    if not valid.any():
        raise NoPairsError("no nonzero pairs in this direction")
    left, right = left[valid].astype(np.intp), right[valid].astype(np.intp)
    pairs = np.concatenate((left * levels + right, right * levels + left))
    if pairs.size < levels * levels // 8:
        occupied, counts = np.unique(pairs, return_counts=True)
    else:
        histogram = np.bincount(pairs)
        occupied = np.flatnonzero(histogram)
        counts = histogram[occupied]
    row, col = np.divmod(occupied, levels)
    prob = counts / pairs.size
    marginal = np.bincount(row, prob, minlength=levels)
    sums = np.bincount(row + col, prob)
    differences = np.bincount(abs(row - col), prob, minlength=levels)
    values = np.arange(levels)
    sum_values = np.arange(sums.size)
    centered = values - np.dot(values, marginal)
    variance = np.dot(centered**2, marginal)
    mean_sum = np.dot(sum_values, sums)
    entropy = _entropy(prob)
    marginal_entropy = _entropy(marginal)
    mutual_info = max(0.0, 2 * marginal_entropy - entropy)
    return (
        np.dot(prob, prob),
        np.dot(values**2, differences),
        np.dot(centered[row] * centered[col], prob) / variance if variance else 1.0,
        variance,
        np.dot(1 / (1 + values**2), differences),
        mean_sum,
        np.dot((sum_values - mean_sum) ** 2, sums),
        _entropy(sums),
        entropy,
        differences.var(),
        _entropy(differences),
        -mutual_info / marginal_entropy if marginal_entropy else 0.0,
        np.sqrt(-np.expm1(-2 * mutual_info)),
    )


def haralick(crop, distance):
    """Return direction-major features; a direction without valid pairs is undefined."""
    offsets = DELTAS_2D[:, 1:] if crop.ndim == 2 else DELTAS_3D
    levels = int(crop.max()) + 1
    return np.array(
        [_direction(crop, offset * index(distance), levels) for offset in offsets]
    )
