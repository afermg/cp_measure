"""Compare both object Costes coefficients with packed Shata CP 4.2.8 outputs."""

import sys
from pathlib import Path

import numpy as np

from cp_measure.core.measurecolocalization import get_correlation_costes


def compare(root, field):
    with np.load(root / "fields" / f"{field}.npz") as data:
        dna, er = data["raw"][1:3].astype(np.float32) / np.float32(65535)
        cells = data["labels"][0]
    ids = np.unique(cells[cells > 0])
    dense = np.searchsorted(np.r_[0, ids], cells)
    actual = get_correlation_costes(
        dna,
        er,
        dense,
        scope="image",
        precision="input",
        scale_max=65535,
        fast_costes="Faster",
    )
    with np.load(root / "4.2.8" / f"{field}.npz") as reference:
        np.testing.assert_array_equal(ids, reference["Cells::ObjectNumber"])
        for suffix, channels in [(1, "OrigDNA_OrigER"), (2, "OrigER_OrigDNA")]:
            expected = reference[f"Cells::Correlation_Costes_{channels}"]
            observed = actual[f"Correlation_Costes_{suffix}"]
            assert expected.shape == observed.shape == ids.shape
            np.testing.assert_array_equal(np.isfinite(expected), np.isfinite(observed))
            print(field, channels, len(ids), np.nanmax(np.abs(expected - observed)))


if __name__ == "__main__":
    for field_name in ("AASDHPPT_01", "AASDHPPT_02"):
        compare(Path(sys.argv[1]), field_name)
