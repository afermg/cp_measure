"""Freeze the NumPy granularity outputs into test/data/granularity_reference.json.

Not run by pytest. Run from a clean checkout of the commit to freeze:

    python test/make_granularity_reference.py --out test/data/granularity_reference.json

The inputs are integer patterns, so they are identical on every platform; the
tests rebuild them with ``case_inputs`` and check them against the stored hashes.
"""

import argparse
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import subprocess

import numpy as np

# (name, shape, objects, options). An object is (label, center, radius) for a
# disk/ball or (label, slices) for a box.
CASES = [
    (
        "2d_defaults",
        (160, 160),
        [
            (1, (45, 45), 25),
            (2, (45, 115), 25),
            (3, (115, 45), 25),
            (4, (115, 115), 25),
        ],
        {},
    ),
    (
        "2d_options",
        (160, 160),
        [
            (1, (45, 45), 25),
            (2, (45, 115), 25),
            (3, (115, 45), 25),
            (4, (115, 115), 25),
        ],
        dict(
            subsample_size=0.5,
            image_sample_size=0.5,
            element_size=6,
            granular_spectrum_length=8,
        ),
    ),
    # 160 * 0.4 puts the last subsampled coordinate just past the grid edge.
    (
        "2d_last_rows",
        (160, 160),
        [(1, (slice(153, 160), slice(30, 90))), (2, (slice(10, 40), slice(10, 40)))],
        dict(subsample_size=0.4),
    ),
    (
        "2d_last_columns",
        (160, 160),
        [(1, (slice(30, 90), slice(153, 160))), (2, (slice(10, 40), slice(10, 40)))],
        dict(subsample_size=0.4),
    ),
    ("2d_empty", (64, 64), [], {}),
    (
        "3d_ball",
        (24, 48, 48),
        [(1, (12, 24, 24), 10)],
        dict(element_size=4, granular_spectrum_length=6),
    ),
    (
        "3d_options",
        (12, 32, 32),
        [(1, (6, 10, 10), 5), (2, (slice(2, 12), slice(18, 32), slice(14, 30)))],
        dict(
            subsample_size=0.5,
            image_sample_size=0.5,
            element_size=2,
            granular_spectrum_length=4,
        ),
    ),
    # Shapes whose subsampled and background grids are not whole.
    (
        "2d_uneven",
        (130, 133),
        [(1, (40, 45), 20), (2, (slice(100, 130), slice(90, 133)))],
        dict(element_size=4),
    ),
    (
        "3d_uneven",
        (13, 47, 39),
        [(1, (6, 20, 18), 8), (2, (slice(9, 13), slice(35, 47), slice(25, 39)))],
        dict(element_size=2, granular_spectrum_length=6),
    ),
]
# Every case is frozen under each resampling.
RESAMPLINGS = ("exact", "cellprofiler")


def _ball(index, center, radius):
    return sum((i - c) ** 2 for i, c in zip(index, center)) < radius**2


def case_inputs(shape, objects):
    """Labels and an image of bright spots (radius 1-16) on a ramp, from integers only."""
    index = np.indices(shape)
    labels = np.zeros(shape, np.int32)
    for label, *geometry in objects:
        if len(geometry) == 1:
            labels[geometry[0]] = label
        else:
            labels[_ball(index, *geometry)] = label
    raw = 1000 + 7 * sum(index)
    state = 12345
    for _ in range(int(np.prod(shape)) // 400):
        center = []
        for size in shape:
            state = (1103515245 * state + 12345) % 2**31
            center.append(state % size)
        state = (1103515245 * state + 12345) % 2**31
        radius, intensity = 1 + state % 16, 2000 + state // 16 % 9000
        raw[_ball(index, center, radius)] += intensity
    return labels, np.minimum(raw, 65535) / 65535.0


def sha256(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def to_json(values):
    return [None if math.isnan(v) else float(v) for v in values.tolist()]


def generate(output):
    from cp_measure.core.measuregranularity import get_granularity

    root = Path(__file__).resolve().parents[1]
    # The last commit that changed src/, i.e. the code these outputs come from.
    commit = subprocess.run(
        ["git", "log", "-1", "--format=%H", "--", "src"],
        cwd=root,
        capture_output=True,
        text=True,
    ).stdout.strip()
    dirty = subprocess.run(
        ["git", "status", "--porcelain", "src"],
        cwd=root,
        capture_output=True,
        text=True,
    ).stdout
    if dirty:
        raise RuntimeError("src/ has local changes; freeze from a clean checkout")
    cases = []
    for name, shape, objects, options in CASES:
        labels, pixels = case_inputs(shape, objects)
        cases.append(
            {
                "name": name,
                "options": options,
                "labels_sha256": sha256(labels),
                "pixels_sha256": sha256(pixels),
                "expected": {
                    resampling: {
                        key: to_json(values)
                        for key, values in get_granularity(
                            labels, pixels, **options, resampling=resampling
                        ).items()
                    }
                    for resampling in RESAMPLINGS
                },
            }
        )
    reference = {
        "cp_measure_commit": commit,
        "versions": {
            package: importlib.metadata.version(package)
            for package in ("cp_measure", "numpy", "scipy", "scikit-image")
        },
        "scope": "NumPy get_granularity outputs per resampling at the commit above; null is NaN",
        "cases": cases,
    }
    with output.open("x") as stream:
        json.dump(reference, stream, indent=1)
        stream.write("\n")
    print(f"{len(cases)} cases -> {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    generate(parser.parse_args().out)
