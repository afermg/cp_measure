"""
Test functions that operate multiple pixel arrays (e.g., correlations).
"""

import numpy
import pytest

from cp_measure.bulk import get_correlation_measurements
from cp_measure.examples import get_masks, get_pixels


@pytest.mark.parametrize("named_mask", get_masks().items())
@pytest.mark.parametrize("pixels", [get_pixels()])
def test_measurements(named_mask: tuple[str, numpy.ndarray], pixels: numpy.ndarray):
    # Mask "one" is a single pixel of value 0: Manders and RWC are 0/0 there, NaN as
    # in CellProfiler, on both backends.
    exceptions = (
        ("one", "costes"),
        ("one", "pearson"),
        ("one", "manders_fold"),
        ("one", "rwc"),
        ("two", "costes"),
    )
    mask_name, mask = named_mask
    for name, v in get_correlation_measurements().items():
        if (mask_name, name) not in exceptions:
            kwargs = {"scale_max": 255} if name == "costes" else {}
            result = v(pixels.copy(), pixels.copy(), mask, **kwargs)
            text = f"Feature {name} returned zero/null on mask {mask_name}"

            # Identical quantized channels may have no defined Costes background
            # threshold. Finite coefficients and reference parity have dedicated
            # coverage in test_costes.py; undefined is NaN, never infinity.
            if name == "costes":
                assert all(not numpy.isinf(x).any() for x in result.values())
            elif (mask_name, name) == ("one", "overlap"):
                assert all(numpy.isnan(x).all() for x in result.values())
            else:
                assert all(
                    (numpy.isfinite(x) & (x != 0)).any() for x in result.values()
                ), text
            # Test that the output and number of masks match
            assert all([len(x) == mask.max() for x in result.values()]), (
                f"Input-Output size does not match: Feature {name}, mask {mask_name}"
            )
