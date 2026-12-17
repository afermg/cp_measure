"""Read-only intensity parity recipe and audit for the fixed Shata inputs."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy import ndimage


def native_columns(labels, pixels, legacy_medians):
    """Return pinned MAD and XY for a finite unmasked 2D field, in present-ID order.

    Use the legacy median vector from either backend. For exact tie replay,
    use the native NumPy/SciPy environment and preserve the input pixel dtype.
    """
    foreground = labels > 0
    objects = labels[foreground]
    ids, inverse = np.unique(objects, return_inverse=True)
    values = pixels[foreground]
    deviations = np.abs(values - legacy_medians[inverse])
    mad = ndimage.median(deviations, objects, ids)
    positions = np.asarray(ndimage.maximum_position(values, objects, ids)).ravel()
    rows, cols = np.nonzero(foreground)
    return mad, cols[positions], rows[positions]


def audit(root, fields, measure):
    config = json.loads((root / "cpm-pilot/manifest.json").read_text())["config"]
    counts = Counter()
    features = (
        "Intensity_MADIntensity",
        "Location_MaxIntensity_X",
        "Location_MaxIntensity_Y",
    )
    median = "Intensity_MedianIntensity"
    for field in fields:
        with (
            np.load(root / "repacked" / f"{field}.npz") as pack,
            np.load(root / "mask-main" / f"{field}.npz") as native,
        ):
            images = pack["raw"].astype(np.float32) / np.float32(65535)
            for obj, mask in zip(config["objects"], pack["labels"], strict=True):
                ids = np.unique(mask[mask > 0])
                np.testing.assert_array_equal(native[obj + "::ObjectNumber"], ids)
                for channel, pixels in zip(config["channels"], images, strict=True):

                    def ref(key):
                        return native[f"{obj}::{key}_Orig{channel}"]

                    stock = (
                        measure(mask, pixels, legacy=True, edge_measurements=False)
                        if measure
                        else {}
                    )
                    medians = stock[median] if measure else ref(median)
                    np.testing.assert_array_equal(medians, ref(median))
                    if measure:
                        for source in (stock, {key: ref(key) for key in features[1:]}):
                            cols, rows = (
                                source[key].astype(int) for key in features[1:]
                            )
                            np.testing.assert_array_equal(mask[rows, cols], ids)
                            np.testing.assert_array_equal(
                                pixels[rows, cols], stock["Intensity_MaxIntensity"]
                            )
                    recipe = dict(
                        zip(
                            features, native_columns(mask, pixels, medians), strict=True
                        )
                    )
                    counts["object/channel rows"] += ids.size
                    for mode, result in [("stock", stock), ("recipe", recipe)]:
                        for key in (
                            *features,
                            median,
                            "Intensity_MassDisplacement",
                            "Location_MaxIntensity_Z",
                        ):
                            if key not in result:
                                continue
                            bad = ~np.isclose(
                                result[key],
                                ref(key),
                                atol=1e-8,
                                rtol=1e-6,
                                equal_nan=True,
                            )
                            name = f"{mode} {key}"
                            if bad.any() and not counts[name]:
                                index = np.flatnonzero(bad)[0]
                                print(
                                    name,
                                    field,
                                    obj,
                                    channel,
                                    ids[index],
                                    result[key][index],
                                    ref(key)[index],
                                    flush=True,
                                )
                            counts[name] += int(bad.sum())
    print(dict(counts))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("backend", choices=("numpy", "numba", "native-median"))
    parser.add_argument("fields", nargs="+")
    args = parser.parse_args()
    if args.backend == "numpy":
        from cp_measure.core.measureobjectintensity import get_intensity
    elif args.backend == "numba":
        from cp_measure.core.numba.measureobjectintensity import get_intensity
    else:
        get_intensity = None
    audit(args.root, args.fields, get_intensity)
