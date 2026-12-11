from itertools import product

import numpy
import pytest

import cp_measure
from cp_measure._detect import HAS_NUMBA
from cp_measure.bulk import get_core_measurements, get_core_measurements_3d
from cp_measure.core.measurecolocalization import get_correlation_overlap
from cp_measure.core.measureobjectintensity import (
    INTEGRATED_INTENSITY_EDGE,
    INTENSITY,
    MAX_INTENSITY_EDGE,
    MEAN_INTENSITY_EDGE,
    MIN_INTENSITY_EDGE,
    STD_INTENSITY_EDGE,
    get_intensity,
)
from cp_measure.examples import get_masks, get_pixels


@pytest.fixture(params=[None, "numba"], ids=["numpy", "numba"])
def accelerator(request):
    """Run a contract test against each installed backend.

    The contracts below (output length, 2D-only features) hold for every
    accelerator, so an accelerated implementation that changes the shape or the
    dimensionality rule of a result fails here rather than in a backend-specific
    test that only compares values.
    """
    if request.param == "numba" and not HAS_NUMBA:
        pytest.skip("numba not installed")
    previous = cp_measure._ACCELERATOR
    cp_measure.set_accelerator(request.param)
    yield request.param
    cp_measure.set_accelerator(previous)


@pytest.mark.parametrize("named_mask", get_masks().items())
@pytest.mark.parametrize("pixels", [get_pixels()])
def test_measurements(
    named_mask: tuple[str, numpy.ndarray], pixels: numpy.ndarray, accelerator
):
    exceptions = (
        ("one", "feret"),
        ("one", "zernike"),
        *list(  # Downsampling means trouble for the 'thin' masks
            product(
                ("one", "two", "edges", *[f"corner_{i}" for i in range(4)]),
                ("radial_distribution", "radial_zernikes", "texture", "granularity"),
            )
        ),
    )
    mask_name, mask = named_mask
    for name, v in get_core_measurements().items():
        result = v(mask, pixels.copy())
        if (mask_name, name) not in exceptions:
            text = f"Feature {name} returned zero/null on mask {mask_name}"
            if isinstance(result, dict):
                # Test that at least one item contains a valid value
                assert any(
                    [any(~((x == 0) | numpy.isnan(x))) for x in result.values()]
                ), text
                # Test that the output and number of masks match
                assert all([len(x) == mask.max() for x in result.values()]), (
                    f"Input-Output size does not match: Feature {name}, mask {mask_name}"
                )
            else:
                assert result != 0 and not numpy.isnan(result), text


def test_3d_measurements(accelerator):
    """Test 3D support: 2D-only measurements return empty, 3D ones produce valid output."""
    size = 240
    rng = numpy.random.default_rng(42)
    pixels = rng.integers(low=1, high=255, size=(32, size, size))

    masks = numpy.zeros_like(pixels)
    masks[:, 50:100, 50:100] = 1
    masks[:, 80:120, 90:120] = 1
    masks[:, 150:200, 150:200] = 2
    masks[:, 175:180, 180:210] = 2

    # 2D-only measurements should return empty dict for 3D input
    only_2d = {"radial_distribution", "radial_zernikes", "zernike", "feret"}
    for name, v in get_core_measurements().items():
        result = v(masks, pixels)
        assert isinstance(result, dict), f"{name} did not return a dict"
        if name in only_2d:
            assert result == {}, f"{name} should return empty dict for 3D input"
        else:
            assert any(any(~((x == 0) | numpy.isnan(x))) for x in result.values()), (
                f"{name} returned zero/null on 3D input"
            )
            assert all(len(x) == masks.max() for x in result.values()), (
                f"{name}: output length doesn't match number of objects"
            )

    # get_core_measurements_3d should return only 3D-compatible measurements
    measurements_3d = get_core_measurements_3d()
    assert set(measurements_3d.keys()) == set(get_core_measurements().keys()) - only_2d
    for name, v in measurements_3d.items():
        result = v(masks, pixels)
        assert len(result) > 0, f"{name} returned empty dict"


def test_correlation_overlap():
    size = 240
    rng = numpy.random.default_rng(42)
    pixels = rng.integers(low=1, high=255, size=(size, size, 2))

    # Create two similar-sized objects
    masks = numpy.zeros((size, size), dtype=int)
    masks[50:100, 50:100] = 1  # First square 50x50
    masks[80:120, 90:120] = 1  # Major asymmetries on bottom right edge
    masks[150:200, 150:200] = 2  # Second square 50x50
    masks[175:180, 180:210] = 2  # Minor asymmetries on bottom right edge
    get_correlation_overlap(
        pixels_1=pixels[..., 0], pixels_2=pixels[..., 0], masks=masks
    )


@pytest.fixture
def overlap_function(accelerator):
    if accelerator == "numba":
        from cp_measure.core.numba.measurecolocalization import (
            get_correlation_overlap as numba_overlap,
        )

        return numba_overlap
    return get_correlation_overlap


@pytest.mark.parametrize("zero_channel", [0, 1, None], ids=["first", "second", "both"])
def test_correlation_overlap_zero_channel(zero_channel, overlap_function):
    # A channel that is zero within an object must give NaN, not raise
    rng = numpy.random.default_rng(0)
    pixels = rng.random((40, 40, 2))
    masks = numpy.zeros((40, 40), dtype=int)
    masks[5:15, 5:15] = 1
    masks[20:32, 20:30] = 2
    if zero_channel is None:
        pixels[masks == 2] = 0
    else:
        pixels[masks == 2, zero_channel] = 0
    with numpy.errstate(all="raise"):
        result = overlap_function(
            pixels_1=pixels[..., 0], pixels_2=pixels[..., 1], masks=masks
        )
    assert numpy.isfinite(result["Correlation_Overlap"][0])
    assert numpy.isnan(result["Correlation_Overlap"][1])
    if zero_channel is None:
        assert all(numpy.isnan(values[1]) for values in result.values())
    else:
        zero_k = f"Correlation_K_{zero_channel + 1}"
        other_k = f"Correlation_K_{2 - zero_channel}"
        assert numpy.isnan(result[zero_k][1])
        assert result[other_k][1] == 0


@pytest.mark.parametrize(
    "first_scale, second_scale",
    [(1e100, 1e100), (1e-100, 1e-100), (1e100, 1e-100), (1e-100, 1e100)],
    ids=["large", "tiny", "large-small", "small-large"],
)
@pytest.mark.parametrize("reverse", [False, True], ids=["identical", "different"])
@pytest.mark.parametrize("precision", ["input", "float64"])
def test_correlation_overlap_stable_normalization(
    overlap_function, first_scale, second_scale, reverse, precision
):
    first_pattern = numpy.arange(1.0, 5.0).reshape(2, 2)
    second_pattern = first_pattern[::-1, ::-1] if reverse else first_pattern
    first = first_pattern * first_scale
    second = second_pattern * second_scale
    masks = numpy.ones((2, 2), dtype=numpy.int32)
    # Analytic scale-independent oracle: sums of squares are 30, cross-product
    # is 20 for the reversed pattern and 30 otherwise. All input products/sums
    # remain representable; multiplying the squared sums need not be.
    expected = 2 / 3 if reverse else 1.0
    with numpy.errstate(all="raise"):
        result = overlap_function(first, second, masks, thr=0, precision=precision)
    numpy.testing.assert_allclose(
        result["Correlation_Overlap"], [expected], rtol=1e-12, atol=0
    )
    numpy.testing.assert_allclose(
        result["Correlation_K_1"],
        [expected * (second_scale / first_scale)],
        rtol=1e-12,
        atol=0,
    )
    numpy.testing.assert_allclose(
        result["Correlation_K_2"],
        [expected * (first_scale / second_scale)],
        rtol=1e-12,
        atol=0,
    )


@pytest.mark.parametrize(
    "dtype, high",
    [
        (numpy.uint8, 256),
        (numpy.uint16, 65536),
        (numpy.int16, 32768),
        (numpy.uint32, 2**32),
        (numpy.int32, 2**31),
    ],
)
def test_correlation_overlap_integer_products_do_not_wrap(
    overlap_function, dtype, high
):
    # Products of integer pixels must not wrap in the input dtype: the result
    # equals the overlap of the same values in float64 (and overlap <= 1).
    rng = numpy.random.default_rng(1)
    first = rng.integers(high // 64, high, size=(30, 30)).astype(dtype)
    second = rng.integers(high // 64, high, size=(30, 30)).astype(dtype)
    masks = numpy.zeros((30, 30), dtype=numpy.int32)
    masks[:15] = 1
    masks[15:] = 2
    with numpy.errstate(over="raise"):
        result = overlap_function(first, second, masks)
    expected = get_correlation_overlap(
        first.astype(numpy.float64), second.astype(numpy.float64), masks
    )
    for key in expected:
        numpy.testing.assert_allclose(result[key], expected[key], rtol=1e-12)
    assert numpy.all(result["Correlation_Overlap"] <= 1 + 1e-12)


def test_get_intensity_edge_measurements_flag():
    """With edge_measurements=True (default) edge keys are present; with False they are omitted."""
    masks = get_masks()["one"]
    pixels = get_pixels()
    n_objects = int(masks.max())

    edge_keys = [
        f"{INTENSITY}_{INTEGRATED_INTENSITY_EDGE}",
        f"{INTENSITY}_{MEAN_INTENSITY_EDGE}",
        f"{INTENSITY}_{STD_INTENSITY_EDGE}",
        f"{INTENSITY}_{MIN_INTENSITY_EDGE}",
        f"{INTENSITY}_{MAX_INTENSITY_EDGE}",
    ]

    result_with_edge = get_intensity(masks, pixels.copy(), edge_measurements=True)
    for key in edge_keys:
        assert key in result_with_edge, f"edge_measurements=True should include {key}"
        assert len(result_with_edge[key]) == n_objects

    result_without_edge = get_intensity(masks, pixels.copy(), edge_measurements=False)
    for key in edge_keys:
        assert key not in result_without_edge, (
            f"edge_measurements=False should omit {key}"
        )
    assert "Intensity_IntegratedIntensity" in result_without_edge
    assert "Intensity_MeanIntensity" in result_without_edge
    assert all(len(v) == n_objects for v in result_without_edge.values())
