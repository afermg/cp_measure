"""Tests for the featurizer wrapper.

All inputs include explicit batch and channel/mask-type axes: ``(B, C, *spatial)`` / ``(B, M, *spatial)``.
These single-image cases use ``B == 1``; batch-specific behaviour (stacking, empty-image
skipping, ``is_3d`` rank validation) lives in ``test_featurizer_batch.py``.
"""

import numpy as np
import pytest

import cp_measure
from cp_measure import bulk
from cp_measure._detect import HAS_NUMBA
from cp_measure.featurizer import featurize, make_featurizer_config

from conftest import ALL_OFF, CELL_PAINTING_CHANNELS, SIZE_2D, get_rng


def _as_single_image_batch(*arrays):
    """Add a unit batch axis to each array (single-image -> B=1 batch)."""
    return tuple(a[None] for a in arrays)


def _assert_finite_and_nontrivial(data):
    """Most columns must contain a finite nonzero value; NaNs do not count."""
    finite_nonzero = np.isfinite(data) & (data != 0)
    assert np.mean(np.any(finite_nonzero, axis=0)) > 0.5
    assert not np.any(np.isinf(data))


def test_nontrivial_check_rejects_all_nan():
    with pytest.raises(AssertionError):
        _assert_finite_and_nontrivial(np.full((2, 10), np.nan))


# ---------------------------------------------------------------------------
# Smoke tests
# ---------------------------------------------------------------------------


class TestSmoke:
    """High-level test to capture general misbehaviour."""

    def test_default_config(self, image_2d_2ch, mask_2d):
        # Unsigned input carries a default Costes storage scale.
        image = np.rint(image_2d_2ch * 255).astype(np.uint8)
        with pytest.warns(UserWarning, match="No channel names"):
            data, columns, rows = featurize(*_as_single_image_batch(image, mask_2d))

        assert isinstance(data, np.ndarray)
        assert data.ndim == 2
        assert data.shape[0] == 2
        assert data.shape[1] == len(columns)
        assert len(rows) == 2
        assert rows[0] == (0, "object", 1)
        assert rows[1] == (0, "object", 2)

    def test_custom_config(self, image_2d_2ch, mask_2d):
        config = make_featurizer_config(
            ["DNA", "ER"], **{**ALL_OFF, "intensity": True, "sizeshape": True}
        )
        data, columns, rows = featurize(
            *_as_single_image_batch(image_2d_2ch, mask_2d), config
        )

        assert data.shape[0] == 2
        assert data.shape[1] == len(columns)
        assert any("__DNA" in c for c in columns)
        assert any("__ER" in c for c in columns)

    def test_image_id_propagated(self, image_2d_1ch, mask_2d):
        config = make_featurizer_config(["DNA"], **{**ALL_OFF, "intensity": True})
        _, _, rows = featurize(
            *_as_single_image_batch(image_2d_1ch, mask_2d),
            config,
            image_ids=["plate1_A01"],
        )
        assert all(r[0] == "plate1_A01" for r in rows)

    def test_float_default_requires_scale(self, image_2d_2ch, mask_2d):
        config = make_featurizer_config(["DNA", "ER"])
        with pytest.raises(ValueError, match="explicit scale_max"):
            featurize(*_as_single_image_batch(image_2d_2ch, mask_2d), config)

    def test_values_finite_and_nontrivial(self, image_2d_2ch, mask_2d):
        config = make_featurizer_config(correlation_costes_params={"scale_max": 255})
        with pytest.warns(UserWarning, match="No channel names"):
            data, columns, _ = featurize(
                *_as_single_image_batch(image_2d_2ch, mask_2d), config
            )

        _assert_finite_and_nontrivial(data)

    def test_correlation_features(self, image_2d_2ch, mask_2d):
        config = make_featurizer_config(
            ["DNA", "ER"],
            **{**ALL_OFF, "intensity": True, "correlation_pearson": True},
        )
        data, columns, rows = featurize(
            *_as_single_image_batch(image_2d_2ch, mask_2d), config
        )
        corr_cols = [c for c in columns if "Correlation" in c or "Slope" in c]
        assert len(corr_cols) > 0, "Expected correlation columns"
        assert data.shape[0] == 2

    def test_3d_single_channel(self, image_3d_1ch, mask_3d):
        config = make_featurizer_config(
            ["DNA"], **{**ALL_OFF, "intensity": True, "sizeshape": True}
        )
        data, columns, rows = featurize(
            *_as_single_image_batch(image_3d_1ch, mask_3d), config, is_3d=True
        )
        assert data.shape[0] == 2
        assert any("Intensity" in c for c in columns)
        assert any("Area" in c for c in columns)

    def test_3d_two_channels(self, image_3d_2ch, mask_3d):
        config = make_featurizer_config(
            CELL_PAINTING_CHANNELS[:2],
            **{
                **ALL_OFF,
                "intensity": True,
                "sizeshape": True,
                "correlation_pearson": True,
            },
        )
        data, columns, rows = featurize(
            *_as_single_image_batch(image_3d_2ch, mask_3d), config, is_3d=True
        )
        assert data.shape[0] == 2
        assert data.shape[1] == len(columns)
        assert any("__DNA" in c for c in columns)
        assert any("__ER" in c for c in columns)
        assert any("Correlation" in c or "Slope" in c for c in columns)

    def test_3d_skips_2d_only_features(self, image_3d_2ch, mask_3d):
        config = make_featurizer_config(
            ["DNA", "ER"],
            **{**ALL_OFF, "intensity": True, "sizeshape": True, "zernike": True},
        )
        data, columns, rows = featurize(
            *_as_single_image_batch(image_3d_2ch, mask_3d), config, is_3d=True
        )

        assert data.shape[0] == 2
        assert not any("Zernike" in c for c in columns)
        assert any("Intensity" in c for c in columns)
        assert any("Area" in c for c in columns)


# ---------------------------------------------------------------------------
# Channel auto-naming
# ---------------------------------------------------------------------------


class TestChannelAutoNaming:
    def test_warns_when_no_channels(self, image_2d_2ch, mask_2d):
        config = make_featurizer_config(**{**ALL_OFF, "intensity": True})
        with pytest.warns(UserWarning, match="No channel names"):
            data, columns, rows = featurize(
                *_as_single_image_batch(image_2d_2ch, mask_2d), config
            )
        assert any("__ch0" in c for c in columns)
        assert any("__ch1" in c for c in columns)

    def test_zero_padded_when_many_channels(self, mask_2d):
        image = get_rng().random((12, SIZE_2D, SIZE_2D))
        config = make_featurizer_config(**{**ALL_OFF, "intensity": True})
        with pytest.warns(UserWarning, match="No channel names"):
            _, columns, _ = featurize(*_as_single_image_batch(image, mask_2d), config)
        assert any("__ch00" in c for c in columns)
        assert any("__ch11" in c for c in columns)


# ---------------------------------------------------------------------------
# Parameter forwarding
# ---------------------------------------------------------------------------


class TestParamsForwarding:
    def test_granularity_spectrum_length(self, image_2d_1ch, mask_2d):
        c4 = make_featurizer_config(
            ["DNA"],
            **{**ALL_OFF, "granularity": True},
            granularity_params={"granular_spectrum_length": 4},
        )
        c8 = make_featurizer_config(
            ["DNA"],
            **{**ALL_OFF, "granularity": True},
            granularity_params={"granular_spectrum_length": 8},
        )
        _, cols4, _ = featurize(*_as_single_image_batch(image_2d_1ch, mask_2d), c4)
        _, cols8, _ = featurize(*_as_single_image_batch(image_2d_1ch, mask_2d), c8)

        assert len(cols8) > len(cols4)


# ---------------------------------------------------------------------------
# Per-image validation (routed through the per-item worker)
# ---------------------------------------------------------------------------


class TestValidation:
    def test_correlation_only_with_one_channel_retains_object_rows(
        self, image_2d_1ch, mask_2d
    ):
        config = make_featurizer_config(
            ["DNA"], **{**ALL_OFF, "correlation_pearson": True}
        )
        with pytest.warns(UserWarning, match="at least 2 channels") as caught:
            data, columns, rows = featurize(
                np.stack([image_2d_1ch] * 3),
                np.stack([mask_2d, np.zeros_like(mask_2d), mask_2d]),
                config,
            )
        assert not any("had no labelled objects" in str(w.message) for w in caught)
        assert columns == []
        assert data.shape == (4, 0)
        assert rows == [
            (0, "object", 1),
            (0, "object", 2),
            (2, "object", 1),
            (2, "object", 2),
        ]

    def test_all_features_disabled_in_supplied_config(self, image_2d_1ch, mask_2d):
        config = {**make_featurizer_config(["DNA"]), **ALL_OFF}
        with pytest.raises(ValueError, match="at least one feature"):
            featurize(*_as_single_image_batch(image_2d_1ch, mask_2d), config)

    @pytest.mark.parametrize(
        "config, image, masks, match",
        [
            (
                make_featurizer_config(["DNA", "ER"], **{**ALL_OFF, "intensity": True}),
                np.ones((1, 3, 10, 10)),
                np.ones((1, 1, 10, 10), dtype=np.int32),
                "channels",
            ),
            (
                make_featurizer_config(
                    ["DNA"], objects=["nuclei"], **{**ALL_OFF, "intensity": True}
                ),
                np.ones((1, 1, 10, 10)),
                np.ones((1, 2, 10, 10), dtype=np.int32),
                "object names",
            ),
        ],
    )
    def test_name_count_mismatch(self, config, image, masks, match):
        with pytest.raises(ValueError, match=match):
            featurize(image, masks, config)


# ---------------------------------------------------------------------------
# Factory validation
# ---------------------------------------------------------------------------


class TestMakeFeaturizer:
    def test_no_features_raises(self):
        with pytest.raises(ValueError, match="at least one feature"):
            make_featurizer_config(["DNA"], **ALL_OFF)

    def test_empty_channels_with_shape_only(self):
        config = make_featurizer_config(
            [], **{**ALL_OFF, "sizeshape": True, "zernike": True, "feret": True}
        )
        assert config["channels"] == []
        assert config["sizeshape"] is True

    @pytest.mark.parametrize("feature", ["intensity", "correlation_pearson"])
    def test_empty_channels_rejects_channel_dependent_features(
        self, feature, image_2d_2ch, mask_2d
    ):
        config = make_featurizer_config(
            [], **{**ALL_OFF, "sizeshape": True, feature: True}
        )
        with pytest.raises(ValueError, match="only valid for shape-only"):
            featurize(*_as_single_image_batch(image_2d_2ch, mask_2d), config)

    def test_empty_objects_raises(self):
        with pytest.raises(ValueError, match="non-empty"):
            make_featurizer_config(
                ["DNA"], objects=[], **{**ALL_OFF, "intensity": True}
            )

    def test_duplicate_channels_raises(self):
        with pytest.raises(ValueError, match="unique"):
            make_featurizer_config(["DNA", "DNA"], **{**ALL_OFF, "intensity": True})

    def test_duplicate_objects_raises(self):
        with pytest.raises(ValueError, match="unique"):
            make_featurizer_config(
                ["DNA"],
                objects=["cells", "cells"],
                **{**ALL_OFF, "intensity": True},
            )

    def test_single_channel_correlation_warns(self, image_2d_1ch, mask_2d):
        config = make_featurizer_config(
            ["DNA"], **{**ALL_OFF, "intensity": True, "correlation_pearson": True}
        )
        with pytest.warns(UserWarning, match="at least 2 channels"):
            data, columns, _ = featurize(
                *_as_single_image_batch(image_2d_1ch, mask_2d), config
            )
        assert not any("Correlation" in c for c in columns)


# ---------------------------------------------------------------------------
# Multi-mask
# ---------------------------------------------------------------------------


class TestMultiMask:
    def test_multi_mask_stacks_rows(self, image_2d_2ch, masks_2d_multi):
        config = make_featurizer_config(
            CELL_PAINTING_CHANNELS[:2],
            objects=["nuclei", "cells"],
            **{**ALL_OFF, "intensity": True, "sizeshape": True},
        )
        data, columns, rows = featurize(
            *_as_single_image_batch(image_2d_2ch, masks_2d_multi), config
        )

        assert data.shape[0] == 5
        assert len(rows) == 5
        assert rows[0] == (0, "nuclei", 1)
        assert rows[1] == (0, "nuclei", 2)
        assert rows[2] == (0, "cells", 1)
        assert rows[3] == (0, "cells", 2)
        assert rows[4] == (0, "cells", 3)
        assert data.shape[1] == len(columns)

    @pytest.mark.parametrize(
        "image_fixture,channels",
        [
            ("image_3d_2ch", CELL_PAINTING_CHANNELS[:2]),
            ("image_3d_1ch", ["DNA"]),
        ],
    )
    def test_3d_multi_mask(self, request, image_fixture, channels, masks_3d_multi):
        image = request.getfixturevalue(image_fixture)
        config = make_featurizer_config(
            channels,
            objects=["nuclei", "cells"],
            **{**ALL_OFF, "intensity": True, "sizeshape": True},
        )
        data, columns, rows = featurize(
            *_as_single_image_batch(image, masks_3d_multi), config, is_3d=True
        )

        assert data.shape[0] == 3
        assert len(rows) == 3
        assert rows[0] == (0, "nuclei", 1)
        assert rows[1] == (0, "cells", 1)
        assert rows[2] == (0, "cells", 2)
        assert data.shape[1] == len(columns)

    def test_empty_object_mask_skipped(self, image_2d_1ch):
        """One empty object-mask among several is skipped (within a non-empty image)."""
        mask1 = np.zeros((SIZE_2D, SIZE_2D), dtype=np.int32)
        mask1[5:15, 5:15] = 1
        mask2 = np.zeros((SIZE_2D, SIZE_2D), dtype=np.int32)

        masks = np.stack([mask1, mask2], axis=0)
        config = make_featurizer_config(
            ["DNA"],
            objects=["nuclei", "cells"],
            **{**ALL_OFF, "intensity": True},
        )
        data, columns, rows = featurize(
            *_as_single_image_batch(image_2d_1ch, masks), config
        )

        assert data.shape[0] == 1
        assert rows == [(0, "nuclei", 1)]


@pytest.mark.parametrize("accelerator", [None, "numba"])
def test_no_channels_measures_shape_features(monkeypatch, accelerator):
    """A shape-only run (an image with zero channels) still returns the shape
    features; channel features are skipped rather than called with an empty batch."""
    import cp_measure

    if accelerator == "numba":
        pytest.importorskip("numba")
    monkeypatch.setattr(cp_measure, "_ACCELERATOR", accelerator)
    masks = np.zeros((1, 1, 32, 32), np.int32)
    masks[0, 0, 4:12, 4:12] = 1
    masks[0, 0, 18:28, 16:30] = 2
    image = np.zeros((1, 0, 32, 32), np.float32)
    data, columns, rows = featurize(image, masks, make_featurizer_config([]))
    assert data.shape == (2, len(columns)) and len(rows) == 2
    assert any(c.startswith("Area") for c in columns)


def test_batch_matrix_is_c_ordered_rows_in_image_order():
    """A multi-image batch returns one C-ordered float64 matrix whose rows follow
    the images, then the labels, matching the per-row metadata."""
    masks = np.zeros((2, 1, 32, 32), np.int32)
    masks[0, 0, 4:12, 4:12] = 1
    masks[1, 0, 18:28, 16:30] = 1
    masks[1, 0, 2:6, 2:6] = 2
    image = get_rng(0).random((2, 1, 32, 32)).astype(np.float32)
    config = make_featurizer_config(["DNA"], **{**ALL_OFF, "intensity": True})
    data, columns, rows = featurize(image, masks, config)
    assert data.dtype == np.float64 and data.flags["C_CONTIGUOUS"]
    assert rows == [(0, "object", 1), (1, "object", 1), (1, "object", 2)]
    total = data[:, columns.index("Intensity_IntegratedIntensity__DNA")]
    expected = [image[b, 0][masks[b, 0] == label].sum() for b, _, label in rows]
    np.testing.assert_allclose(total, expected, rtol=1e-6)


def test_default_backend_works_when_numba_cannot_import(monkeypatch):
    # numba installed but unimportable (e.g. a NumPy it does not support yet): the
    # default NumPy backend must not import it.
    import sys

    for name in list(sys.modules):
        if name == "numba" or name.startswith(("numba.", "cp_measure.core.numba")):
            monkeypatch.delitem(sys.modules, name)
    monkeypatch.setitem(sys.modules, "numba", None)
    monkeypatch.setattr(cp_measure, "_ACCELERATOR", None)
    image = get_rng(0).random((1, 1, 32, 32))
    masks = np.zeros((1, 1, 32, 32), dtype=np.int32)
    masks[0, 0, 4:20, 6:24] = 1
    featurize(image, masks, make_featurizer_config(["DNA"]))


MISMATCHED_ZERNIKES = [
    {"zernike_params": {"zernike_numbers": 5}},
    {"zernike_params": {"legacy_boundary": True}},
]


@pytest.mark.skipif(not HAS_NUMBA, reason="needs numba")
@pytest.mark.parametrize(
    "options",
    [
        {},
        {
            "zernike_params": {"legacy_boundary": True},
            "radial_zernikes_params": {"legacy_boundary": True},
        },
        *MISMATCHED_ZERNIKES,
    ],
)
@pytest.mark.parametrize("layout", ["contiguous", "read-only", "channel-last"])
def test_fused_numba_zernikes_equal_separate_calls(monkeypatch, options, layout):
    # Shape Zernike rides in the radial pass as a weight row of ones; each row's sums
    # do not depend on the others, so the output equals each family measured alone.
    # Read-only and strided images must keep working in the fused pass.
    from cp_measure.bulk import get_core_measurements
    from cp_measure.featurizer import _fused_zernike

    monkeypatch.setattr(cp_measure, "_ACCELERATOR", "numba")
    rng = np.random.default_rng(3)
    image = rng.random((2, 3, 40, 44))
    if layout == "read-only":
        image.setflags(write=False)
    elif layout == "channel-last":
        image = np.moveaxis(np.ascontiguousarray(np.moveaxis(image, 1, -1)), -1, 1)
    masks = np.zeros((2, 2, 40, 44), dtype=np.int32)
    masks[:, 0, 3:15, 4:20] = 1
    masks[:, 0, 20:36, 10:30] = 2
    masks[:, 1, 5:12, 25:40] = 3
    masks[:, 1, 30, 2] = 4  # single pixel: zero radius
    masks[1, 0, 22:30, 2:9] = 3  # images differ: a wrong per-image slice fails

    def run(**flags):
        cfg = make_featurizer_config(
            ["a", "b", "c"], objects=["x", "y"], **{**ALL_OFF, **flags}, **options
        )
        return cfg, featurize(image, masks, cfg)

    cfg, (data, columns, rows) = run(zernike=True, radial_zernikes=True)
    funcs = get_core_measurements(sanitize=False)
    fused = _fused_zernike(cfg, funcs)
    # Differing degrees or boundary modes are measured separately.
    assert (fused is None) == (options in MISMATCHED_ZERNIKES)
    # A float degree too, so shape Zernike raises as it does alone.
    float_degree = {**cfg, "zernike_params": {"zernike_numbers": 9.0}}
    assert _fused_zernike(float_degree, funcs) is None
    for family in ("zernike", "radial_zernikes"):
        _, (alone, alone_columns, alone_rows) = run(**{family: True})
        assert alone_rows == rows
        np.testing.assert_array_equal(
            alone, data[:, [columns.index(c) for c in alone_columns]]
        )


@pytest.mark.skipif(not HAS_NUMBA, reason="needs numba")
@pytest.mark.parametrize(
    "params",
    [
        {},
        {"subsample_size": 1.0, "image_sample_size": 0.5},
        {"precision": "float64", "zero_signal_policy": "epsilon_floor"},
    ],
)
def test_fused_numba_granularity_equals_separate_calls(monkeypatch, params):
    # Every mask type's granularity comes from one spectrum per image and channel;
    # each mask type's values equal measuring it on its own. The second image has
    # no objects in its second mask type.
    from cp_measure import featurizer

    monkeypatch.setattr(cp_measure, "_ACCELERATOR", "numba")
    assert featurizer._fused_granularity(
        make_featurizer_config(["a"]), bulk.get_core_measurements(sanitize=False)
    )
    rng = np.random.default_rng(5)
    image = rng.random((2, 3, 48, 52)).astype(np.float32)
    masks = np.zeros((2, 3, 48, 52), dtype=np.int32)
    masks[:, 0, 4:20, 5:24] = 3
    masks[:, 0, 26:44, 10:40] = 9
    masks[:, 1, 6:16, 30:46] = 1
    masks[1, 1] = 0
    masks[:, 2, 2:46, 2:50] = 2
    # Read-only: kernels must never write the masks, and the 1..N type (kept as
    # the caller's array) must mix with the relabelled ones.
    masks.setflags(write=False)
    options = {**ALL_OFF, "granularity": True, "granularity_params": params}
    cfg = make_featurizer_config(["a", "b", "c"], objects=["x", "y", "z"], **options)
    batch_image = image[[0, 1, 1]]
    batch_masks = masks[[0, 1, 1]]
    batch_masks[1] = 0
    batch_masks.setflags(write=False)
    with pytest.warns(UserWarning, match=r"1 of 3.*batch indices \[1\]"):
        fused = featurize(batch_image, batch_masks, cfg)
    # The reference is the plain per-mask-type call (get_granularity), unfused.
    monkeypatch.setattr(featurizer, "_fused_granularity", lambda *_: None)
    alone = [
        featurize(
            image,
            masks[:, [j]],
            make_featurizer_config(["a", "b", "c"], objects=[name], **options),
            image_ids=[0, 2],
        )
        for j, name in enumerate(["x", "y", "z"])
    ]
    for j, (data, cols, rows) in enumerate(alone):
        picked = [i for i, row in enumerate(fused[2]) if row[1] == ["x", "y", "z"][j]]
        assert [fused[2][i] for i in picked] == rows
        assert fused[1] == cols
        np.testing.assert_array_equal(fused[0][picked], data)
