"""Compare raw intensity-only featurizer output with fixed-mask native profiles."""

import argparse
from pathlib import Path

import numpy as np
import scipy

from cp_measure import set_accelerator
from cp_measure.featurizer import featurize, make_featurizer_config


def audit(root, backend, fields):
    set_accelerator(None if backend == "numpy" else backend)
    channels = ["AGP", "DNA", "ER", "Mito", "RNA"]
    objects = ["Cells", "Cytoplasm", "Nuclei"]
    config = make_featurizer_config(
        channels,
        objects=objects,
        legacy=True,
        intensity_params=dict(
            ordinary_mad=True, indexed_maximum=True, ieee_zero_mass=True
        ),
        texture=False,
        granularity=False,
        radial_distribution=False,
        radial_zernikes=False,
        sizeshape=False,
        zernike=False,
        feret=False,
        correlation_pearson=False,
        correlation_costes=False,
        correlation_manders_fold=False,
        correlation_rwc=False,
    )
    print(backend, np.__version__, scipy.__version__, config, flush=True)
    for field in fields:
        with np.load(root / "repacked" / f"{field}.npz") as inputs:
            pixels = inputs["raw"].astype(np.float32) / np.float32(65535)
            masks = inputs["labels"]
        values, columns, rows = featurize(pixels[None], masks[None], config)
        targeted = outside = nonexact = 0
        with np.load(root / "mask-main" / f"{field}.npz") as native:
            assert len(columns) == len(set(columns)) == 21 * len(channels)
            for obj in objects:
                target = native[f"{obj}::ObjectNumber"]
                assert len(rows) == sum(
                    native[f"{name}::ObjectNumber"].size for name in objects
                )
                indices = {
                    label: pos
                    for pos, (_, name, label) in enumerate(rows)
                    if name == obj
                }
                np.testing.assert_array_equal(sorted(indices), np.sort(target))
                order = [indices[label] for label in target]
                for column, name in enumerate(columns):
                    feature, channel = name.split("__")
                    ref = native[f"{obj}::{feature}_Orig{channel}"]
                    actual = values[order, column]
                    assert ref.shape == actual.shape
                    outside += np.count_nonzero(
                        ~np.isclose(actual, ref, atol=1e-7, rtol=1e-5, equal_nan=True)
                    )
                    if feature in {
                        "Intensity_MADIntensity",
                        "Location_MaxIntensity_X",
                        "Location_MaxIntensity_Y",
                    }:
                        targeted += ref.size
                        nonexact += np.count_nonzero(actual != ref)
        print(
            field,
            "all values",
            values.size,
            "outside tolerance",
            outside,
            "MAD/XY values",
            targeted,
            "not exact",
            nonexact,
            flush=True,
        )
        assert targeted == len(rows) * len(channels) * 3 and outside == nonexact == 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("backend", choices=("numpy", "numba"))
    parser.add_argument("fields", nargs="+")
    args = parser.parse_args()
    audit(args.root, args.backend, args.fields)
