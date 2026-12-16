"""Compare real-field Cells measurements against packed Shata CP 4.2.8 outputs."""

import sys
from pathlib import Path

import numpy as np

from cp_measure.core.measurecolocalization import get_correlation_pearson
from cp_measure.core.measureobjectintensitydistribution import get_radial_zernikes
from cp_measure.multimask.measureobjectneighbors import measureobjectneighbors


def compare(root, field):
    with np.load(root / "fields" / f"{field}.npz") as data:
        dna, er = data["raw"][1:3].astype(np.float32) / np.float32(65535)
        cells = data["labels"][0]
    ids = np.unique(cells[cells > 0])
    dense = np.searchsorted(np.r_[0, ids], cells)
    values = {
        "Correlation_Correlation_OrigDNA_OrigER": get_correlation_pearson(
            dna, er, dense
        )["Correlation_Pearson"]
    }
    for name, result in get_radial_zernikes(dense, dna, legacy_boundary=True).items():
        prefix, order, repetition = name.rsplit("_", 2)
        values[f"{prefix}_OrigDNA_{order}_{repetition}"] = result
    values.update(measureobjectneighbors(cells, cells))
    with np.load(root / "4.2.8" / f"{field}.npz") as reference:
        np.testing.assert_array_equal(ids, reference["Cells::ObjectNumber"])
        for name, observed in values.items():
            expected = reference[f"Cells::{name}"]
            assert expected.shape == observed.shape == ids.shape
            error = observed - expected
            if "ZernikePhase" in name:
                error = np.arctan2(np.sin(error), np.cos(error))
            print(
                field,
                name,
                len(ids),
                np.nanmax(np.abs(error)),
                np.count_nonzero(
                    ~np.isclose(error, 0, atol=1e-6, rtol=0)
                    & ~(np.isnan(observed) & np.isnan(expected))
                ),
            )


if __name__ == "__main__":
    for field_name in ("AASDHPPT_01", "AASDHPPT_02"):
        compare(Path(sys.argv[1]), field_name)
