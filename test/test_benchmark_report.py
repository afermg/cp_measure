"""The PR benchmark report, which CI posts on every pull request."""

import importlib.util
import os
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / ".github/scripts/benchmark.py"


@pytest.fixture
def benchmark(monkeypatch):
    # The script pins NUMBA_* thread variables for its own runs; keep them out of
    # the suite, or a later numba config reload clashes with a running threadpool.
    monkeypatch.setattr(os, "environ", os.environ.copy())
    spec = importlib.util.spec_from_file_location("pr_benchmark", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    "base_scale,head_scale,filter_scale,omit_costes",
    [
        (None, 65535, None, True),
        (65535, 65535, None, False),
        (65535, 65535, 1, True),
    ],
)
def test_costes_timing_only_compares_matching_grids(
    benchmark, base_scale, head_scale, filter_scale, omit_costes
):
    """Costes timings on different threshold grids are not comparable (#110)."""

    def result(scale, duration):
        record = {
            "cells": [{"key": "a", "size": 32, "n_objects": 1}],
            "results": {
                name: {"a": {"status": "ok", "reps": [duration]}}
                for name in ["costes", "pearson"]
            },
        }
        if scale is not None:
            record["costes_scale_max"] = scale
        return record

    base, head = result(base_scale, 0.1), result(head_scale, 0.2)
    filtering = result(filter_scale, 0.1) if filter_scale is not None else None
    report = benchmark.compare(base, head, filter_base=filtering)
    assert ("#### `costes`" not in report) == omit_costes
    assert ("Costes timing comparison omitted" in report) == omit_costes
    assert "#### `pearson`" in report
