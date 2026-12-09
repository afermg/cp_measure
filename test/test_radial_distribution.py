"""Regression tests for per-label radial-distribution independence."""

import numpy
import pytest

from cp_measure.core.measureobjectintensitydistribution import (
    _center_distances,
    get_radial_distribution,
)


def test_radial_center_uses_first_c_order_maximum_per_label():
    """Tied distances to the edge pick the first position in C order."""
    labels = numpy.zeros((6, 9), int)
    labels[1:3, 1:5] = 1  # 2 pixels thick: every pixel ties
    labels[3:5, 3:8] = 2  # touches object 1
    _, (rows, columns), _, _ = _center_distances(labels, 2)
    numpy.testing.assert_array_equal(rows, [1, 3])
    numpy.testing.assert_array_equal(columns, [1, 3])


@pytest.mark.parametrize(
    ("scaled", "maximum_radius"),
    [(True, 100), (False, 10)],
    ids=["scaled", "unscaled-with-overflow"],
)
def test_radial_distribution_is_independent_of_other_labels(scaled, maximum_radius):
    """Issue #22: measuring objects together must equal measuring each alone."""
    size = 240
    pixels = numpy.random.default_rng(42).integers(1, 255, size=(size, size))

    labels = numpy.zeros_like(pixels)
    labels[50:100, 50:100] = 1
    labels[80:120, 90:120] = 1
    labels[150:200, 150:200] = 2
    labels[175:180, 180:210] = 2

    # Empty angular wedges in unscaled outer bins are masked downstream.
    with numpy.errstate(divide="ignore", invalid="ignore"):
        together = get_radial_distribution(
            labels, pixels, scaled=scaled, maximum_radius=maximum_radius
        )
        separate = [
            get_radial_distribution(
                labels == label,
                pixels,
                scaled=scaled,
                maximum_radius=maximum_radius,
            )
            for label in (1, 2)
        ]

    for key, actual in together.items():
        expected = numpy.concatenate([result[key] for result in separate])
        numpy.testing.assert_array_equal(actual, expected, err_msg=key)


@pytest.mark.parametrize("dtype", [numpy.uint8, numpy.uint16, numpy.float32])
def test_radial_distribution_sums_in_float64(dtype):
    """Integer images must not wrap around in the per-bin sums."""
    labels = numpy.zeros((40, 40), numpy.int32)
    labels[2:38, 2:38] = 1
    pixels = numpy.full(labels.shape, 200, dtype)
    pixels[::3] = 7
    got = get_radial_distribution(labels, pixels)
    expected = get_radial_distribution(labels, pixels.astype(numpy.float64))
    for key in expected:
        numpy.testing.assert_allclose(got[key], expected[key], rtol=1e-12, err_msg=key)
