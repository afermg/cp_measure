"""Self-centered radial bins; keep geometry, schema and zero totals independent."""

import numpy as np
import pytest
from scipy import ndimage

from cp_measure import set_accelerator
from cp_measure.bulk import get_core_measurements
from cp_measure.featurizer import featurize, make_featurizer_config
from conftest import ALL_OFF, forbid, requires_numba


def radial(labels, pixels, **options):
    with np.errstate(divide="ignore", invalid="ignore"):
        return get_core_measurements(sanitize=False)["radial_distribution"](
            labels, pixels, **options
        )


def test_tied_centers_use_whole_field_list_index(accelerator):
    labels = np.zeros((16, 24), np.int32)
    labels[1:7, 2:8] = 1
    labels[8:13, 12:17] = 2
    pixels = np.arange(labels.size, dtype=np.float32).reshape(labels.shape)
    centers = ndimage.maximum_position(
        ndimage.distance_transform_edt(labels > 0), labels, [1, 2]
    )
    actual = radial(
        labels,
        pixels,
        scaled=False,
        maximum_radius=1,
        center_tie_break="scipy",
        accumulation_dtype="input",
        include_bin_number=False,
    )
    expected = [
        pixels[center] / pixels[labels == label].sum()
        for label, center in enumerate(centers, 1)
    ]
    np.testing.assert_array_equal(actual["RadialDistribution_FracAtD_1of4"], expected)
    assert not any("BinNumber" in key for key in actual)


@pytest.mark.parametrize("scaled", [True, False])
@pytest.mark.parametrize("count", [0, 1])
def test_bin_number_schema(accelerator, scaled, count):
    labels = np.zeros((7, 7), np.int32)
    labels[3, 3] = count
    actual = radial(labels, np.ones(labels.shape), bin_count=2, scaled=scaled)
    suffixes = ["1of2", "2of2"] + ([] if scaled else ["Overflow"])
    keys = [key for key in actual if "BinNumber" in key]
    assert keys == [f"RadialDistribution_BinNumber_{suffix}" for suffix in suffixes]
    for number, key in enumerate(keys, 1):
        np.testing.assert_array_equal(
            actual[key],
            np.full(count, number, dtype=float),
            strict=True,
        )


def test_signed_zero_total_preserves_pinned_values(accelerator):
    labels = np.zeros((7, 7), np.int32)
    labels[1:6, 1:6] = 1
    pixels = np.zeros(labels.shape, np.float32)
    pixels[3, 3], pixels[1, 1] = 1, -1
    actual = radial(labels, pixels, bin_count=2, scaled=False, maximum_radius=1)
    for statistic in ("FracAtD", "MeanFrac"):
        for suffix, value in zip(
            ("1of2", "2of2", "Overflow"), (np.inf, np.nan, -np.inf)
        ):
            np.testing.assert_array_equal(
                actual[f"RadialDistribution_{statistic}_{suffix}"], [value]
            )


def test_featurizer_exports_only_present_rows(accelerator):
    labels = np.zeros((1, 1, 8, 8), np.int32)
    labels[:, :, 1:5, 1:5] = 3
    config = make_featurizer_config(
        ["DNA"],
        **{**ALL_OFF, "radial_distribution": True},
        radial_distribution_params=dict(
            center_tie_break="scipy",
            accumulation_dtype="input",
            include_bin_number=True,
        ),
    )
    data, columns, rows = featurize(np.ones(labels.shape, np.float32), labels, config)
    assert rows == [(0, "object", 3)]
    assert len(columns) == 16
    for number in range(1, 5):
        column = columns.index(f"RadialDistribution_BinNumber_{number}of4__DNA")
        np.testing.assert_array_equal(data[:, column], [number])


@requires_numba
def test_default_featurizer_bin_numbers_match_across_backends(monkeypatch):
    from cp_measure.core.numba import measureobjectintensitydistribution as backend

    labels = np.zeros((1, 1, 32, 32), np.int32)
    labels[..., 2:12, 3:15] = 1
    labels[..., 16:30, 18:29] = 2
    pixels = np.random.default_rng(0).random(labels.shape, np.float32)
    config = make_featurizer_config(["DNA"], **{**ALL_OFF, "radial_distribution": True})
    expected, columns, rows = featurize(pixels, labels, config)
    forbid(monkeypatch, backend, "_numpy_radial_distribution")
    set_accelerator("numba")
    actual, numba_columns, numba_rows = featurize(pixels, labels, config)
    assert (numba_columns, numba_rows) == (columns, rows)
    for number in range(1, 5):
        column = columns.index(f"RadialDistribution_BinNumber_{number}of4__DNA")
        np.testing.assert_array_equal(actual[:, column], [number, number])
    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-8)
