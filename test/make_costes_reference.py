"""Regenerate the Costes fixtures from pinned, unmodified CellProfiler threshold methods.

Not run by pytest. Download the documented upstream file, then pass --source:

    python test/make_costes_reference.py --source UPSTREAM.py --out NEW.json
    python test/make_costes_reference.py --boundaries --source UPSTREAM.py --out NEW.json

Only the two inspected, hash-verified method ASTs are executed; no CellProfiler
application imports. This validates threshold-routine parity, not full CellProfiler
pipeline parity.
"""

import argparse
import ast
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import warnings

import numpy as np
import scipy.stats

COMMIT = "450abdc2eaa0332cb6d1d4aaed4bf0a4b843368d"
SOURCE_SHA256 = "4dedd8faf2ff1fc78f1777be517c7318420293f691e13de81888dd92b2e677f7"
URL = f"https://raw.githubusercontent.com/CellProfiler/CellProfiler/{COMMIT}/src/frontend/cellprofiler/modules/measurecolocalization.py"
MODES = ("Faster", "Fast", "Accurate")

BOUNDARY_SAMPLES = {
    "two_pixel_background": (
        [2, 3, 10, 12, 20, 30, 31, 34],
        [4, 7, 9, 16, 17, 33, 28, 39],
    ),
    "one_pixel_background": (
        [9, 23, 12, 18, 14, 21, 10, 3],
        [9, 19, 19, 29, 8, 13, 28, 4],
    ),
    "constant_background": (
        [0] * 12 + [1, 2, 3, 4, 5, 6],
        [0] * 12 + [1, 3, 2, 5, 4, 6],
    ),
    "no_nonnegative_candidate": (
        [25, 19, 15, 8, 9, 2, 3, 1],
        [6, 24, 19, 27, 15, 18, 29, 22],
    ),
    "anticorrelated_endpoints": ([0, 255, 0, 255, 0, 255], [255, 0, 255, 0, 255, 0]),
}


def load_searches(source):
    """CellProfiler's ``linear_costes`` and ``bisection_costes``, by mode."""
    assert hashlib.sha256(source.read_bytes()).hexdigest() == SOURCE_SHA256
    cls = next(
        n
        for n in ast.parse(source.read_text()).body
        if isinstance(n, ast.ClassDef) and n.name == "MeasureColocalization"
    )
    methods = [
        n
        for n in cls.body
        if isinstance(n, ast.FunctionDef)
        and n.name in ("linear_costes", "bisection_costes")
    ]
    assert len(methods) == 2
    namespace = {"numpy": np, "scipy": scipy, "M_ACCURATE": "Accurate"}
    exec(
        compile(ast.Module(body=methods, type_ignores=[]), str(source), "exec"),
        namespace,
    )

    def search(mode, first, second, scale):
        owner = SimpleNamespace(fast_costes=SimpleNamespace(value=mode))
        method = "bisection_costes" if mode == "Faster" else "linear_costes"
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            thresholds = namespace[method](owner, first, second, scale)
        return thresholds, caught

    return search


def reference_cases(search):
    cases = []
    for seed in [3, 8, 17]:
        rng = np.random.default_rng(seed)
        first = rng.integers(0, 12, 128)
        second = rng.integers(0, 12, 128)
        first[64:] = rng.integers(50, 180, 64)
        second[64:] = (first[64:] * 0.7 + rng.integers(0, 20, 64)).astype(int)
        for scale in [255, 65535]:
            multiplier = scale // 255
            raw_a, raw_b = first * multiplier, second * multiplier
            a, b = raw_a / scale, raw_b / scale
            for mode in MODES:
                (t1, t2), caught = search(mode, a, b, scale)
                below = (a < t1) | (b < t2)
                if (
                    caught
                    or below.sum() < 3
                    or np.ptp(a[below]) == 0
                    or np.ptp(b[below]) == 0
                ):
                    raise RuntimeError(
                        f"Reference fixture is degenerate: {seed}, {scale}, {mode}"
                    )
                joint = (a >= t1) & (b >= t2)
                c1, c2 = (
                    a[joint].sum() / a[a >= t1].sum(),
                    b[joint].sum() / b[b >= t2].sum(),
                )
                cases.append(
                    {
                        "seed": seed,
                        "scale_max": scale,
                        "mode": mode,
                        "raw_first": raw_a.tolist(),
                        "raw_second": raw_b.tolist(),
                        "thresholds": [float(t1), float(t2)],
                        "fractions": [float(c1), float(c2)],
                    }
                )
    return {
        "scope": "unmodified threshold methods; fractions follow the inclusive numerator/denominator formula of CP f4f7a371; not the full application",
        "cases": cases,
    }


def boundary_cases(search):
    inputs = [
        (name, np.asarray(x) / 255, np.asarray(y) / 255, scale)
        for name, (x, y) in BOUNDARY_SAMPLES.items()
        for scale in (255, 65535)
    ]
    inputs.append(
        ("empty_background_coarse_grid", np.arange(1, 7) / 10, np.arange(1, 7) / 10, 2)
    )
    cases = []
    for name, first, second, scale in inputs:
        for mode in MODES:
            (t1, t2), _ = search(mode, first, second, scale)
            selected = (first < t1) | (second < t2)
            joint = (first >= t1) & (second >= t2)
            d1, d2 = first[first >= t1].sum(), second[second >= t2].sum()
            # Preserve CPM's independent zero-denominator contract (both NaN).
            fractions = (
                [None, None]
                if d1 <= 0 or d2 <= 0
                else [float(first[joint].sum() / d1), float(second[joint].sum() / d2)]
            )
            cases.append(
                {
                    "name": name,
                    "mode": mode,
                    "scale_max": scale,
                    "first": first.tolist(),
                    "second": second.tolist(),
                    "thresholds": [float(t1), float(t2)],
                    "fractions": fractions,
                    "background_count": int(selected.sum()),
                    "background_constant": bool(
                        selected.any()
                        and (
                            np.ptp(first[selected]) == 0
                            or np.ptp(second[selected]) == 0
                        )
                    ),
                }
            )
    return {
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "scope": "Unmodified CP threshold methods; fractions use CP f4f7a371's inclusive numerator/denominator and retained zero-denominator policy. Not full pipeline equivalence. Sample names describe Faster-mode cases; linear outcomes can differ.",
        "cases": cases,
    }


def generate(source, output, boundaries=False):
    search = load_searches(source)
    fixture = boundary_cases(search) if boundaries else reference_cases(search)
    result = {
        "upstream_commit": COMMIT,
        "source_url": URL,
        "source_sha256": SOURCE_SHA256,
        **fixture,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"{len(result['cases'])} cases -> {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--boundaries", action="store_true", help="generate the boundary fixtures"
    )
    args = parser.parse_args()
    generate(args.source, args.out, args.boundaries)
