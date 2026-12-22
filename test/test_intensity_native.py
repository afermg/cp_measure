"""Synthetic intensity controls also measured by benchmarks/shata_intensity_native.py."""

from pathlib import Path
from runpy import run_path

import numpy as np
import pytest
from conftest import JIT_DISABLED, featurizer_config

from cp_measure.bulk import get_core_measurements
from cp_measure.featurizer import featurize


@pytest.mark.parametrize("shape", [(3, 3), (3, 3, 3)])
def test_zero_mass_policy(accelerator, shape):
    intensity = get_core_measurements(sanitize=False)["intensity"]
    labels = np.ones(shape, np.int32)
    zero = np.zeros(shape, np.float32)
    cancel = zero.copy()
    cancel.flat[2], cancel.flat[-3] = 1, -1
    finite = cancel + 1
    images = [zero, cancel, finite]
    stock = intensity([labels] * 3, images)
    native = intensity([labels] * 3, images, ieee_zero_mass=True)
    keys = [f"Location_CenterMassIntensity_{axis}" for axis in "XYZ"] + [
        "Intensity_MassDisplacement"
    ]
    for index, (before, after) in enumerate(zip(stock, native, strict=True)):
        for key in before:
            if key not in keys or index != 1:
                np.testing.assert_array_equal(after[key], before[key])
            if key in keys and index < 2:
                assert np.isnan(before[key][0])
    expected = (
        [np.inf, -np.inf, np.nan, np.nan]
        if len(shape) == 2
        else [np.inf, -np.inf, -np.inf, np.inf]
    )
    np.testing.assert_array_equal([native[1][key][0] for key in keys], expected)


def test_zero_mass_featurizer_opt_in(accelerator):
    pixels = np.zeros((1, 1, 3, 3), np.float32)
    pixels.flat[2], pixels.flat[6] = 1, -1
    config = featurizer_config(
        ["P"], "intensity", intensity_params={"ieee_zero_mass": True}
    )
    data, names, _ = featurize(pixels, np.ones_like(pixels, dtype=np.int32), config)
    assert data[0, names.index("Location_CenterMassIntensity_X__P")] == np.inf
    assert data[0, names.index("Location_CenterMassIntensity_Y__P")] == -np.inf


def test_mad_and_ties_are_independent(accelerator):
    native_columns = run_path(
        Path(__file__).resolve().parents[1] / "benchmarks/shata_intensity.py"
    )["native_columns"]

    intensity = get_core_measurements()["intensity"]
    pixels = np.array([[0, 1, 2, 3, 5]], np.float32)
    labels = np.ones_like(pixels, dtype=np.int32)
    stock = intensity(labels, pixels, edge_measurements=False)
    np.testing.assert_equal(stock["Intensity_MADIntensity"], [1.5])
    mad, cols, rows = native_columns(labels, pixels, stock["Intensity_MedianIntensity"])
    np.testing.assert_equal([mad, cols, rows], [[1.5], [4], [0]])

    pixels = np.random.default_rng(14).integers(1, 5, (4, 8)).astype(np.float32)
    labels = np.tile(np.array([1, 2], np.int32), (4, 4))
    tied = intensity(labels, pixels)
    np.testing.assert_equal(tied["Location_MaxIntensity_X"], [6, 5])
    np.testing.assert_equal(tied["Location_MaxIntensity_Y"], [3, 1])
    _, cols, rows = native_columns(labels, pixels, tied["Intensity_MedianIntensity"])
    np.testing.assert_equal(labels[rows, cols], [1, 2])
    np.testing.assert_equal(pixels[rows, cols], [4, 4])


def test_indexed_maximum_with_a_full_uint8_label_range(accelerator):
    """255 uint8 labels: SciPy's labelled reduction must not index in uint8."""
    if accelerator and JIT_DISABLED:
        pytest.skip("as Python, the numba layout kernel does uint8 arithmetic")
    labels = np.arange(1, 256, dtype=np.uint8).repeat(2)[None].repeat(2, 0)
    pixels = np.random.default_rng(0).random(labels.shape)
    intensity = get_core_measurements(sanitize=False)["intensity"]
    got = intensity(labels, pixels, indexed_maximum=True)
    expected = intensity(labels.astype(np.int32), pixels, indexed_maximum=True)
    for key in expected:
        np.testing.assert_array_equal(got[key], expected[key], err_msg=key)


@pytest.mark.parametrize("volume", [False, True])
@pytest.mark.parametrize("indexed_maximum", [False, True])
def test_indexed_maximum_featurizer_control(accelerator, volume, indexed_maximum):
    from scipy import ndimage

    pixels = np.random.default_rng(14).integers(1, 5, (4, 8)).astype(np.float32)
    labels = np.tile(np.array([1, 2], np.int32), (4, 4))
    pixels[0, :5] = [0, 1, 2, 3, 5]
    labels[0, :5] = 3
    labels[2, 1:3] = [0, 4]
    pixels[2, 2] = np.nan
    if volume:
        pixels, labels = pixels.reshape(2, 2, 8), labels.reshape(2, 2, 8)
    params = dict(indexed_maximum=indexed_maximum)
    config = featurizer_config(["P"], "intensity", intensity_params=params)
    data, names, rows = featurize(
        pixels[None, None], labels[None, None], config, is_3d=volume
    )
    stock = get_core_measurements()["intensity"](labels, pixels)
    finite = (labels > 0) & np.isfinite(pixels)
    positions = ndimage.maximum_position(pixels[finite], labels[finite], [1, 2, 3])
    coords = np.unravel_index(np.flatnonzero(finite)[np.ravel(positions)], pixels.shape)
    expected = dict(stock)
    if indexed_maximum:
        for axis, values in zip("XYZ", reversed(coords)):
            expected[f"Location_MaxIntensity_{axis}"] = np.r_[values, 0]
    assert [row[2] for row in rows] == [1, 2, 3, 4]
    for key, values in expected.items():
        np.testing.assert_array_equal(data[:, names.index(key + "__P")], values)
