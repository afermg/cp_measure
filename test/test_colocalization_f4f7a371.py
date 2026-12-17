"""Directional coefficients, fixed-label native reference: CP f4f7a371."""

import os
from pathlib import Path

import numpy as np
import pytest
from conftest import featurizer_config, requires_numba

import cp_measure
from cp_measure.core import measurecolocalization as reference
from cp_measure.core import _costes_compat
from cp_measure.featurizer import featurize


@pytest.fixture
def coloc(accelerator):
    if accelerator:
        from cp_measure.core.numba import measurecolocalization

        return measurecolocalization
    return reference


def test_costes_joint_equality(coloc):
    first = np.array([[11, 15, 14, 8], [15, 15, 15, 1], [7, 9, 4, 6]], np.float32) / 15
    second = np.array([[10, 12, 9, 2], [10, 13, 3, 8], [5, 14, 0, 7]], np.float32) / 15
    labels = np.tile([1, 1, 2, 2], (3, 1))
    params = dict(scope="image", precision="input", scale_max=15)
    for options, expected in [
        ({}, [[0.8035714251502436, 0.48275862175275824], [0.5932203394967364, 1.0]]),
        (
            {"joint_cutoff": "inclusive"},
            [[1.0, 0.48275862175275824], [0.7627118672320501, 1.0]],
        ),
    ]:
        result = coloc.get_correlation_costes(
            first, second, labels, **params, **options
        )
        np.testing.assert_array_equal(list(result.values()), expected)
    with pytest.raises(ValueError, match="joint_cutoff"):
        coloc.get_correlation_costes(
            first, second, labels, scale_max=15, joint_cutoff="inclusive"
        )


def test_overlap_empty_intersection_is_not_a_value_replacement(coloc):
    first = np.array([[1, 0, 1, 0, 1e-180, 1e-180, np.nan]], np.float64)
    second = np.array([[0, 1, 0, 1, 1, -1, 1]], np.float64)
    labels = np.array([[1, 1, 2, 3, 4, 5, 7]])
    opt = dict(empty_intersection="object_set", thr=100)
    overlap, k1, k2 = coloc.get_correlation_overlap(
        first, second, labels, **opt
    ).values()
    np.testing.assert_array_equal(
        overlap, [np.nan, np.nan, np.nan, np.inf, -np.inf, np.nan, np.nan]
    )
    np.testing.assert_array_equal(
        k1, [np.nan, 0, np.nan, np.inf, -np.inf, np.nan, np.nan]
    )
    np.testing.assert_array_equal(
        k2, [np.nan, np.nan, 0, first[0, 4], -first[0, 5], np.nan, np.nan]
    )
    default = coloc.get_correlation_overlap(first, second, labels, thr=100)
    for values in default.values():
        assert values[0] == 0
    for original, selected in zip(default.values(), (overlap, k1, k2), strict=True):
        np.testing.assert_array_equal(original[1:5], selected[1:5])
    for values in coloc.get_correlation_overlap(
        first[:, :2], second[:, :2], labels[:, :2], **opt
    ).values():
        np.testing.assert_array_equal(values, [0])
    with pytest.raises(ValueError, match="empty_intersection"):
        coloc.get_correlation_overlap(
            first, second, labels, empty_intersection="unknown"
        )


def test_costes_neighboring_floats(monkeypatch):
    threshold = np.float32(0.5)
    below = np.nextafter(threshold, np.float32(0))
    above = np.nextafter(threshold, np.float32(1))
    first = np.array([[below, threshold, above, above, above]])
    second = np.array([[above, above, above, threshold, below]])
    labels = np.ones_like(first, dtype=np.int32)
    monkeypatch.setattr(
        _costes_compat, "_thresholds", lambda *_: (threshold, threshold)
    )
    denominator = float(threshold) + 3 * float(above)
    for policy, numerator in [
        ("strict", float(above)),
        ("inclusive", 2 * float(above) + float(threshold)),
    ]:
        result = reference.get_correlation_costes(
            first,
            second,
            labels,
            scale_max=255,
            scope="image",
            precision="input",
            joint_cutoff=policy,
        )
        np.testing.assert_array_equal(
            list(result.values()), [[numerator / denominator]] * 2
        )


def test_overlap_policy_preserves_backend_product_precision(coloc):
    first = np.array([[1e-24, 1e-24]], np.float32)
    second = np.array([[1, -1]], np.float32)
    labels = np.array([[1, 2]])
    default = coloc.get_correlation_overlap(first, second, labels, thr=100)
    selected = coloc.get_correlation_overlap(
        first, second, labels, thr=100, empty_intersection="object_set"
    )
    for name, values in default.items():
        np.testing.assert_array_equal(selected[name], values)


@pytest.mark.parametrize(
    "field,first,second,compartment",
    [
        ("AASDHPPT_02", "DNA", "ER", "Cells"),
        ("ADAM12_01", "AGP", "DNA", "Nuclei"),
        ("CHSY1_01", "DNA", "Mito", "Cells"),
        ("CHSY1_01", "DNA", "Mito", "Cytoplasm"),
        ("CAPN15_02", "ER", "Mito", "Cytoplasm"),
    ],
)
def test_fixed_mask_native(coloc, field, first, second, compartment):
    if "CP_MEASURE_SHATA_F4F7A371" not in os.environ:
        pytest.skip("requires Shata fixed masks and f4f7a371 native profiles")
    root = Path(os.environ["CP_MEASURE_SHATA_F4F7A371"])
    channels = ["AGP", "DNA", "ER", "Mito", "RNA"]
    with np.load(root / "repacked" / f"{field}.npz") as data:
        images = data["raw"][[channels.index(first), channels.index(second)]].astype(
            np.float32
        ) / np.float32(65535)
        labels = data["labels"][["Cells", "Cytoplasm", "Nuclei"].index(compartment)]
    with np.load(root / "mask-main" / f"{field}.npz") as native:
        ids = native[f"{compartment}::ObjectNumber"].astype(int)
        np.testing.assert_array_equal(ids, np.unique(labels[labels > 0]))
        for feature, result, src, dst in zip(
            ["Costes", "Costes", "Overlap", "K", "K"],
            [
                *coloc.get_correlation_costes(
                    *images,
                    labels,
                    scope="image",
                    precision="input",
                    scale_max=65535,
                    joint_cutoff="inclusive",
                ).values(),
                *coloc.get_correlation_overlap(
                    *images, labels, empty_intersection="object_set"
                ).values(),
            ],
            [first, second, first, first, second],
            [second, first, second, second, first],
            strict=True,
        ):
            truth = native[f"{compartment}::Correlation_{feature}_Orig{src}_Orig{dst}"]
            if feature == "Costes":
                np.testing.assert_array_equal(result[ids - 1], truth)
            else:
                np.testing.assert_allclose(
                    result[ids - 1], truth, rtol=1e-5, atol=1e-7, equal_nan=True
                )


@requires_numba
def test_fused_fixed_mask_native():
    if "CP_MEASURE_SHATA_F4F7A371" not in os.environ:
        pytest.skip("requires Shata fixed masks and f4f7a371 native profiles")
    root = Path(os.environ["CP_MEASURE_SHATA_F4F7A371"])
    field = "CHSY1_01.npz"
    cp_measure.set_accelerator("numba")
    objects = ["Cells", "Cytoplasm", "Nuclei"]
    cfg = featurizer_config(
        ["DNA", "Mito"],
        "correlation_costes",
        objects=objects,
        correlation_costes_params=dict(
            scale_max=65535, scope="image", precision="input", joint_cutoff="inclusive"
        ),
    )
    with np.load(root / "repacked" / field) as data:
        images = data["raw"][[1, 3]].astype(np.float32) / np.float32(65535)
        result, columns, rows = featurize(images[None], data["labels"][None], cfg)
    with np.load(root / "mask-main" / field) as native:
        for obj in objects:
            indices = [
                index
                for index, (_, compartment, _) in enumerate(rows)
                if compartment == obj
            ]
            np.testing.assert_array_equal(
                [rows[index][2] for index in indices], native[f"{obj}::ObjectNumber"]
            )
            for direction, pair in [(1, "OrigDNA_OrigMito"), (2, "OrigMito_OrigDNA")]:
                column = columns.index(f"Correlation_Costes_{direction}__DNA__Mito")
                np.testing.assert_array_equal(
                    result[indices, column], native[f"{obj}::Correlation_Costes_{pair}"]
                )
