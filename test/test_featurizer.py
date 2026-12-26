"""The featurizer: configuration, validation, naming, batching and values."""

import sys
import threading
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from itertools import permutations

import numpy as np
import pytest
from conftest import ALL_OFF, featurizer_config, requires_numba

import cp_measure
from cp_measure import bulk, featurizer
from cp_measure.bulk import get_core_measurements, get_correlation_measurements
from cp_measure.featurizer import featurize, make_featurizer_config
from cp_measure.primitives import parallel


@pytest.fixture
def image():
    """One random two-channel image, ``(B=1, C=2, 64, 64)``."""
    return np.random.default_rng(42).random((1, 2, 64, 64))


@pytest.fixture
def masks():
    """One mask type with two square objects, ``(B=1, M=1, 64, 64)``."""
    masks = np.zeros((1, 1, 64, 64), np.int32)
    masks[0, 0, 13:29, 13:29] = 1
    masks[0, 0, 34:50, 34:50] = 2
    return masks


def reference_case(is_3d):
    """Two distinct images, two channels, and gapped IDs in two mask types; the
    second image has no nuclei."""
    spatial = (6, 32, 32) if is_3d else (32, 32)
    image = np.random.default_rng(106).random((2, 2, *spatial))
    masks_2d = np.zeros((2, 2, 32, 32), np.int32)
    masks_2d[0, 0, 3:10, 4:13] = 3
    masks_2d[0, 0, 18:26, 20:29] = 17
    masks_2d[0, 1, 2:15, 3:18] = 5
    masks_2d[1, 1, 2:9, 3:13] = 9
    masks_2d[1, 1, 12:21, 17:28] = 42
    masks_2d[1, 1, 24:30, 2:10] = 100
    if is_3d:
        masks = np.zeros((2, 2, *spatial), np.int32)
        masks[:, :, 1:5] = masks_2d[:, :, None]
    else:
        masks = masks_2d
    config = featurizer_config(
        ["DNA", "ER"],
        "intensity",
        "sizeshape",
        "correlation_pearson",
        objects=["nuclei", "cells"],
    )
    return image, masks, config


def direct_calls(image, masks):
    """The reference case's columns, measured by calling each family directly."""
    core = get_core_measurements()
    pearson = get_correlation_measurements()["pearson"]
    channels = ["DNA", "ER"]
    columns = {}
    for b, m in [(0, 0), (0, 1), (1, 1)]:  # the second image has no nuclei
        values = dict(core["sizeshape"](masks[b, m], None))
        for c, name in enumerate(channels):
            for key, v in core["intensity"](masks[b, m], image[b, c]).items():
                values[f"{key}__{name}"] = v
        for i, j in permutations(range(2)):
            for key, v in pearson(image[b, i], image[b, j], masks[b, m]).items():
                values[f"{key}__{channels[i]}__{channels[j]}"] = v
        for key, v in values.items():
            columns.setdefault(key, []).append(v)
    return {key: np.concatenate(v) for key, v in columns.items()}


@pytest.mark.parametrize("is_3d", [False, True], ids=["2d", "3d"])
def test_batch_matches_singletons_and_direct_calls(accelerator, is_3d):
    image, masks, config = reference_case(is_3d)
    image_before, masks_before = image.copy(), masks.copy()
    image_ids = ["A01", "A02"]
    data, columns, rows = featurize(
        image, masks, config, is_3d=is_3d, image_ids=image_ids
    )
    singletons = [
        featurize(
            image[b : b + 1], masks[b : b + 1], config, is_3d=is_3d, image_ids=[i]
        )
        for b, i in enumerate(image_ids)
    ]
    assert all(single_columns == columns for _, single_columns, _ in singletons)
    assert rows == [row for _, _, single_rows in singletons for row in single_rows]
    assert all(type(label) is int for _, _, label in rows)  # plain ints, e.g. for JSON
    assert rows == [
        ("A01", "nuclei", 3),
        ("A01", "nuclei", 17),
        ("A01", "cells", 5),
        ("A02", "cells", 9),
        ("A02", "cells", 42),
        ("A02", "cells", 100),
    ]
    np.testing.assert_array_equal(data, np.vstack([part[0] for part in singletons]))

    expected = direct_calls(image, masks)
    assert columns == list(expected)
    for i, column in enumerate(columns):
        np.testing.assert_array_equal(data[:, i], expected[column], err_msg=column)
    np.testing.assert_array_equal(image, image_before)
    np.testing.assert_array_equal(masks, masks_before)


def test_default_config_on_unsigned_image(masks):
    # Unsigned input carries a default Costes storage scale.
    image = np.random.default_rng(42).integers(0, 256, (1, 2, 64, 64), np.uint8)
    with pytest.warns(UserWarning, match="No channel names"):
        data, columns, rows = featurize(image, masks)
    assert data.shape == (2, len(columns))
    assert rows == [(0, "object", 1), (0, "object", 2)]
    # Most columns hold a finite nonzero value; none is infinite.
    assert np.mean(np.any(np.isfinite(data) & (data != 0), axis=0)) > 0.5
    assert not np.any(np.isinf(data))


CELLPROFILER_OFF_BY_DEFAULT = (
    "SpatialMoment",
    "CentralMoment",
    "NormalizedMoment",
    "HuMoment",
    "InertiaTensor",
    "RadialDistribution_Zernike",
)


@pytest.mark.parametrize("is_3d", [False, True])
def test_default_columns_follow_cellprofiler_defaults(accelerator, masks, is_3d):
    # As in CellProfiler: no advanced size and shape, no radial Zernikes.
    if is_3d:
        masks = np.repeat(masks[:, :, None], 4, axis=2)
    image = np.random.default_rng(42).integers(0, 256, masks.shape, np.uint8)
    config = make_featurizer_config(["DNA"])
    _, columns, _ = featurize(image, masks, config, is_3d=is_3d)
    assert not [c for c in columns if c.startswith(CELLPROFILER_OFF_BY_DEFAULT)]
    if is_3d:
        assert "Volume" in columns
        assert "Solidity" not in columns
    else:
        assert {"Solidity", "Zernike_0_0"} <= set(columns)


def test_float_default_requires_scale(image, masks):
    """Raised by the featurizer before it measures, naming the config key."""
    with pytest.raises(ValueError, match="correlation_costes_params"):
        featurize(image, masks, make_featurizer_config(["DNA", "ER"]))


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.int16])
def test_integer_image_scaled_like_cellprofiler(masks, dtype, monkeypatch):
    # CellProfiler 5 maps an integer range to [0, 1]: (x - min) / (max - min).
    # Two images on the thread pool: each is scaled and placed by its own task.
    monkeypatch.setattr(parallel, "PIXELS_PER_WORKER", 1)
    info = np.iinfo(dtype)
    scale = int(info.max) - int(info.min)
    rng = np.random.default_rng(0)
    image = rng.integers(info.min, info.max, (2, 2, 64, 64), dtype, endpoint=True)
    masks = np.concatenate([masks, masks])
    before = image.copy()
    data, columns, _ = featurize(image, masks, make_featurizer_config(["DNA", "ER"]))
    config = make_featurizer_config(
        ["DNA", "ER"], correlation_costes_params={"scale_max": scale}
    )
    float32 = np.subtract(image, info.min, dtype=np.float32) / np.float32(scale)
    expected, expected_columns, _ = featurize(float32, masks, config)
    assert columns == expected_columns
    np.testing.assert_array_equal(data, expected)
    np.testing.assert_array_equal(image, before)
    # Costes thresholds sit on the integer grid, as for float64 input.
    costes = [
        i for i, name in enumerate(columns) if name.startswith("Correlation_Costes")
    ]
    float64, *_ = featurize((image - float(info.min)) / scale, masks, config)
    np.testing.assert_array_equal(data[:, costes], float64[:, costes])


def test_int32_image_shift_is_exact(masks):
    # INT32_MIN + 1 is one step above the minimum: (x - min) / (max - min) is
    # float32(1 / 4294967295), not the 0 a float32 subtraction would give.
    image = np.full((1, 1, 64, 64), np.iinfo(np.int32).min + 1, np.int32)
    config = make_featurizer_config(["DNA"], **{**ALL_OFF, "intensity": True})
    data, columns, _ = featurize(image, masks, config)
    mean = data[:, columns.index("Intensity_MeanIntensity__DNA")]
    np.testing.assert_array_equal(mean, np.float32(1) / np.float32(2**32 - 1))


def test_integer_image_rejects_other_scale(masks):
    image = np.zeros((1, 2, 64, 64), np.uint16)
    config = make_featurizer_config(
        ["DNA", "ER"], correlation_costes_params={"scale_max": 4095}
    )
    with pytest.raises(ValueError, match="divided by 65535"):
        featurize(image, masks, config)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"correlation_costes_params": {"scale_max": None}},
        {"correlation_costes": False, "correlation_costes_params": {"scale_max": 4095}},
    ],
    ids=["default-scale", "costes-off"],
)
def test_integer_image_accepts_unused_or_default_scale(masks, kwargs):
    image = np.zeros((1, 2, 64, 64), np.uint16)
    featurize(image, masks, make_featurizer_config(["DNA", "ER"], **kwargs))


@pytest.mark.parametrize(
    "n_channels, names", [(2, ["ch0", "ch1"]), (12, ["ch00", "ch11"])]
)
def test_unnamed_channels_are_numbered(masks, n_channels, names):
    image = np.random.default_rng(0).random((1, n_channels, 64, 64))
    with pytest.warns(UserWarning, match="No channel names"):
        _, columns, _ = featurize(image, masks, featurizer_config(None, "intensity"))
    for name in names:
        assert f"Intensity_MeanIntensity__{name}" in columns


@pytest.mark.parametrize(
    "kwargs, match",
    [
        (ALL_OFF, "at least one feature"),
        ({"objects": [], "intensity": True}, "non-empty"),
        ({"channels": ["DNA", "DNA"], "intensity": True}, "unique"),
        ({"objects": ["cells", "cells"], "intensity": True}, "unique"),
    ],
)
def test_invalid_config_raises(kwargs, match):
    kwargs = {"channels": ["DNA"], **ALL_OFF, **kwargs}
    with pytest.raises(ValueError, match=match):
        make_featurizer_config(**kwargs)


@pytest.mark.parametrize("kwargs", [{"channels": "DNA"}, {"objects": "nuclei"}])
def test_string_names_raise(kwargs):
    """A string is a sequence of names: ``"DNA"`` would be three channels."""
    with pytest.raises(TypeError, match="must be a list of names"):
        make_featurizer_config(**kwargs)


def test_config_does_not_alias_caller_params():
    params = {"edge_measurements": False}
    config = make_featurizer_config(["DNA"], intensity_params=params)
    params["edge_measurements"] = True
    assert config["intensity_params"] == {"edge_measurements": False}


def test_disabled_features_in_supplied_config_raise(image, masks):
    with pytest.raises(ValueError, match="at least one feature"):
        featurize(image, masks, {**CONFIG_2CH, **ALL_OFF})


@pytest.mark.parametrize(
    "is_3d, feature",
    [(False, "correlation_pearson"), (True, "zernike")],
    ids=["correlation-on-1ch", "2d-only-on-3d"],
)
def test_no_applicable_feature_keeps_rows(image, masks, is_3d, feature):
    image = image[:, :1]
    if is_3d:
        image, masks = (np.repeat(a[:, :, None], 3, axis=2) for a in (image, masks))
    config = make_featurizer_config(["DNA"], **{**ALL_OFF, feature: True})
    image = np.concatenate([image] * 3)
    masks = np.concatenate([masks, np.zeros_like(masks), masks])
    with pytest.warns(
        UserWarning, match="returning 4 rows with 0 feature columns"
    ) as caught:
        data, columns, rows = featurize(image, masks, config, is_3d=is_3d)
    assert any("batch indices [1]" in str(w.message) for w in caught)
    assert data.shape == (4, 0) and columns == []
    assert rows == [(index, "object", label) for index in (0, 2) for label in (1, 2)]


def ones(*shape, dtype=np.int32):
    return np.ones(shape, dtype)


CONFIG_1CH = featurizer_config(["DNA"], "intensity")
CONFIG_2CH = featurizer_config(["DNA", "ER"], "intensity")


@pytest.mark.parametrize(
    "bad_image, bad_masks, is_3d, config, error, match",
    [
        # Names must match the axes.
        (
            ones(1, 3, 10, 10),
            ones(1, 1, 10, 10),
            False,
            CONFIG_2CH,
            ValueError,
            "channels",
        ),
        (
            ones(1, 1, 10, 10),
            ones(1, 2, 10, 10),
            False,
            featurizer_config(["DNA"], "intensity", objects=["nuclei"]),
            ValueError,
            "object names",
        ),
        # Batch and channel axes are required, even when B or C is 1.
        (ones(10, 10), ones(1, 10, 10), False, None, ValueError, "image must be"),
        (ones(1, 10, 10), ones(1, 10, 10), False, None, ValueError, "image must be"),
        (
            ones(1, 2, 10, 10),
            ones(1, 1, 4, 10, 10),
            False,
            None,
            ValueError,
            "masks must be",
        ),
        (ones(2, 1, 3, 8, 8), ones(2, 8, 8), True, None, ValueError, "masks must be"),
        # 3D images need 3D masks, even for Z=1; callers repeat 2D masks themselves.
        (
            ones(1, 2, 4, 10, 10),
            ones(1, 1, 10, 10),
            True,
            None,
            ValueError,
            "masks must be",
        ),
        (
            ones(1, 1, 1, 8, 8),
            ones(1, 1, 8, 8),
            True,
            CONFIG_1CH,
            ValueError,
            r"masks must be.*is_3d=True",
        ),
        # is_3d declares the rank; it is not inferred.
        (ones(1, 2, 10, 10), ones(1, 1, 10, 10), True, None, ValueError, "is_3d=True"),
        (
            ones(1, 1, 4, 10, 10),
            ones(1, 1, 4, 10, 10),
            False,
            None,
            ValueError,
            "is_3d=False",
        ),
        # Masks must match the image and hold non-negative integer labels.
        (
            ones(2, 2, 16, 16),
            ones(1, 1, 16, 16),
            False,
            CONFIG_2CH,
            ValueError,
            "batch size mismatch",
        ),
        (
            ones(1, 2, 16, 16),
            ones(1, 1, 8, 8),
            False,
            CONFIG_2CH,
            ValueError,
            "spatial dims mismatch",
        ),
        (
            ones(2, 1, 3, 8, 8),
            ones(2, 1, 1, 8, 8),
            True,
            CONFIG_1CH,
            ValueError,
            "spatial dims mismatch",
        ),
        (
            ones(2, 1, 3, 8, 8),
            ones(2, 1, 3, 8, 1),
            True,
            CONFIG_1CH,
            ValueError,
            "spatial dims mismatch",
        ),
        (
            ones(1, 2, 16, 16),
            ones(1, 1, 16, 16, dtype=float),
            False,
            CONFIG_2CH,
            TypeError,
            "integer dtype",
        ),
        (
            ones(1, 2, 16, 16),
            -ones(1, 1, 16, 16),
            False,
            CONFIG_2CH,
            ValueError,
            "non-negative",
        ),
        (
            ones(2, 1, 3, 8, 8),
            -ones(2, 1, 3, 8, 8),
            True,
            CONFIG_1CH,
            ValueError,
            "non-negative",
        ),
        # Pairs (A, B__C) and (A__B, C) would share one column name.
        (
            ones(1, 4, 16, 16),
            ones(1, 1, 16, 16),
            False,
            featurizer_config(["A", "B__C", "A__B", "C"], "correlation_pearson"),
            ValueError,
            "more than once",
        ),
        # Channel features need channels.
        (
            ones(1, 2, 16, 16),
            ones(1, 1, 16, 16),
            False,
            featurizer_config([], "sizeshape", "intensity"),
            ValueError,
            "only valid for shape-only",
        ),
        (
            ones(1, 2, 16, 16),
            ones(1, 1, 16, 16),
            False,
            featurizer_config([], "sizeshape", "correlation_pearson"),
            ValueError,
            "only valid for shape-only",
        ),
    ],
)
def test_invalid_inputs_raise(bad_image, bad_masks, is_3d, config, error, match):
    with pytest.raises(error, match=match):
        featurize(bad_image, bad_masks, config, is_3d=is_3d)


@pytest.mark.parametrize("depth", [1, 3])
def test_caller_repeated_3d_masks_span_the_volume(accelerator, depth):
    image = np.broadcast_to(
        np.arange(1.0, depth + 1)[None, None, :, None, None], (1, 1, depth, 8, 8)
    )
    masks = np.zeros((1, 1, depth, 8, 8), np.int32)
    masks[..., 2:6, 2:6] = 7
    data, columns, rows = featurize(image, masks, CONFIG_1CH, is_3d=True)
    assert rows == [(0, "object", 7)]
    mean = data[0, columns.index("Intensity_MeanIntensity__DNA")]
    total = data[0, columns.index("Intensity_IntegratedIntensity__DNA")]
    assert mean == pytest.approx((depth + 1) / 2)
    assert total == pytest.approx(16 * sum(range(1, depth + 1)))


def test_single_channel_skips_correlation_with_warning(image, masks):
    config = featurizer_config(["DNA"], "intensity", "correlation_pearson")
    with pytest.warns(UserWarning, match="at least 2 channels"):
        _, columns, _ = featurize(image[:, :1], masks, config)
    assert not any("Correlation" in c for c in columns)


def test_no_channels_measures_shape_features(accelerator):
    """With zero channels, shape features run and channel features are skipped."""
    masks = np.zeros((1, 1, 32, 32), np.int32)
    masks[0, 0, 4:12, 4:12] = 1
    masks[0, 0, 18:28, 16:30] = 2
    image = np.zeros((1, 0, 32, 32), np.float32)
    data, columns, rows = featurize(image, masks, make_featurizer_config([]))
    assert data.shape == (2, len(columns)) and len(rows) == 2
    assert any(c.startswith("Area") for c in columns)


@pytest.mark.parametrize("image_ids", [None, ["A", "B", "C", "D"]])
def test_empty_image_skipped_and_reported(image, masks, image_ids):
    image = np.concatenate([image + index for index in range(4)])
    masks = np.concatenate(
        [masks, np.zeros_like(masks), masks * 7, np.zeros_like(masks)]
    )
    with pytest.warns(UserWarning, match=r"2 of 4.*batch indices \[1, 3\]") as caught:
        data, columns, rows = featurize(image, masks, CONFIG_2CH, image_ids=image_ids)
    assert sum("had no labelled objects" in str(w.message) for w in caught) == 1
    kept = [0, 2] if image_ids is None else [image_ids[0], image_ids[2]]
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*had no labelled objects")
        reference, names, keys = featurize(
            image[[0, 2]], masks[[0, 2]], CONFIG_2CH, image_ids=kept
        )
    assert (
        rows
        == keys
        == [
            (kept[0], "object", 1),
            (kept[0], "object", 2),
            (kept[1], "object", 7),
            (kept[1], "object", 14),
        ]
    )
    assert columns == names
    np.testing.assert_array_equal(data, reference)
    # Each surviving row reads the pixels of its own tile, not a compacted one.
    mean = get_core_measurements()["intensity"]
    expected = [
        mean(masks[b, 0], image[b, 0])["Intensity_MeanIntensity"] for b in (0, 2)
    ]
    np.testing.assert_array_equal(
        data[:, columns.index("Intensity_MeanIntensity__DNA")], np.concatenate(expected)
    )


def test_skip_warning_bounds_index_list(image, masks):
    batch_masks = np.zeros((13, *masks.shape[1:]), dtype=masks.dtype)
    batch_masks[12] = masks[0]
    with pytest.warns(
        UserWarning,
        match=r"12 of 13.*indices \[0, 1, 2, 3, 4, 5, 6, 7, 8, 9\] \(first 10 shown\)",
    ):
        _, _, rows = featurize(np.repeat(image, 13, axis=0), batch_masks, CONFIG_2CH)
    assert rows == [(12, "object", 1), (12, "object", 2)]


@pytest.mark.parametrize("dtype", [np.uint64, np.int32])
def test_empty_tiles_do_not_retain_label_buffers(dtype, monkeypatch, image, masks):
    sanitize = featurizer.sanitize_masks
    empty_sizes = []

    def record(mask, **kwargs):
        clean, labels = sanitize(mask, **kwargs)
        if not labels.size:
            empty_sizes.append(clean.nbytes)
        return clean, labels

    monkeypatch.setattr(featurizer, "sanitize_masks", record)
    batch = np.concatenate([np.zeros_like(masks), masks]).astype(dtype)
    with pytest.warns(UserWarning, match=r"batch indices \[0\]"):
        _, _, rows = featurize(np.repeat(image, 2, axis=0), batch, CONFIG_2CH)
    assert {row[0] for row in rows} == {1}
    assert empty_sizes == [0]


def test_negative_labels_after_empty_tile_raise(image, masks):
    with pytest.raises(ValueError, match="non-negative"):
        featurize(
            np.repeat(image, 3, axis=0),
            np.concatenate([masks, np.zeros_like(masks), -masks]),
            CONFIG_2CH,
        )


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize("batch_size", [0, 1])
def test_no_labelled_objects_raises_without_warning(batch_size):
    """Raises even under -W error: the skip warning must not pre-empt it."""
    image = np.ones((batch_size, 2, 8, 8))
    masks = np.zeros((batch_size, 1, 8, 8), np.int32)
    with pytest.raises(ValueError, match="no images had labelled objects"):
        featurize(image, masks, CONFIG_2CH)


def test_image_ids_propagate_and_validate(image, masks):
    image, masks = np.concatenate([image, image]), np.concatenate([masks, masks])
    _, _, rows = featurize(image, masks, CONFIG_2CH, image_ids=["A01", "A02"])
    assert [r[0] for r in rows] == ["A01", "A01", "A02", "A02"]
    with pytest.raises(ValueError, match="image_ids has"):
        featurize(image, masks, CONFIG_2CH, image_ids=["only_one"])


def test_batch_matrix_is_c_ordered_rows_in_image_order():
    masks = np.zeros((2, 1, 32, 32), np.int32)
    masks[0, 0, 4:12, 4:12] = 1
    masks[1, 0, 18:28, 16:30] = 1
    masks[1, 0, 2:6, 2:6] = 2
    image = np.random.default_rng(0).random((2, 1, 32, 32)).astype(np.float32)
    data, columns, rows = featurize(image, masks, CONFIG_1CH)
    assert data.dtype == np.float64 and data.flags["C_CONTIGUOUS"]
    assert rows == [(0, "object", 1), (1, "object", 1), (1, "object", 2)]
    total = data[:, columns.index("Intensity_IntegratedIntensity__DNA")]
    expected = [image[b, 0][masks[b, 0] == label].sum() for b, _, label in rows]
    np.testing.assert_allclose(total, expected, rtol=1e-6)


@pytest.fixture
def peak_tasks(monkeypatch):
    """Run every batch on a fresh 4-thread pool, one worker per pixel; yields a
    function returning the most pool tasks that ran at once since its last call."""
    pool = ThreadPoolExecutor(4, thread_name_prefix=parallel._THREAD_PREFIX)
    lock, running, peak = threading.Lock(), [0], [0]
    submit = pool.submit

    def tracked(fn):
        with lock:
            running[0] += 1
            peak[0] = max(peak[0], running[0])
        # Held 5 ms, all tasks of one map_images call overlap: peak = its threads.
        time.sleep(0.005)
        try:
            fn()
        finally:
            with lock:
                running[0] -= 1

    def read():
        value, peak[0] = peak[0], 0
        return value

    pool.submit = lambda fn: submit(tracked, fn)
    monkeypatch.setattr(parallel, "PIXELS_PER_WORKER", 1)
    monkeypatch.setattr(parallel, "_usable_cpus", lambda: 4)
    monkeypatch.setattr(parallel, "_pool", lambda pid: pool)
    yield read
    pool.shutdown()


@pytest.mark.parametrize(
    "options",
    [
        {"radial_zernikes": True},
        {
            "correlation_costes_params": {"scope": "image", "precision": "input"},
            "correlation_manders_fold_params": {"precision": "float64"},
            "correlation_rwc_params": {"precision": "float64"},
        },
        {"costes_pair_mode": "ordered"},
    ],
    ids=["fused", "shared-costes", "separate-costes"],
)
def test_max_workers_bounds_threads_and_keeps_values(accelerator, peak_tasks, options):
    # Each config reaches different fused or separate numba paths. uint16 images
    # are scaled on the pool too.
    image = np.random.default_rng(7).integers(0, 2**16, (4, 2, 40, 40), np.uint16)
    masks = np.zeros((4, 2, 40, 40), np.int32)
    masks[:, 0, 4:16, 5:18] = 1
    masks[:, 0, 22:36, 8:30] = 2
    masks[:, 1, 2:38, 2:38] = 7
    config = make_featurizer_config(
        ["DNA", "ER"], objects=["nuclei", "cells"], **options
    )
    results, peaks = {}, {}
    for k in (None, 1, 2):
        results[k] = featurize(image, masks, config, max_workers=k)
        peaks[k] = peak_tasks()
    assert peaks[None] > 2  # unbounded, the batch fills the 4-thread pool
    for k in (1, 2):
        assert peaks[k] <= k
        np.testing.assert_array_equal(results[k][0], results[None][0])
        assert results[k][1:] == results[None][1:]


@pytest.mark.parametrize(
    "max_workers, error",
    [(0, ValueError), (-2, ValueError), (True, TypeError), (2.0, TypeError)],
)
def test_invalid_max_workers_raise(image, masks, max_workers, error):
    with pytest.raises(error, match="max_workers"):
        featurize(image, masks, CONFIG_2CH, max_workers=max_workers)


@pytest.mark.parametrize("extra", [-1, 1])
def test_wrong_result_count_from_a_measurement_raises(monkeypatch, image, masks, extra):
    intensity = bulk._CORE["intensity"]

    def broken(*args, **kwargs):
        results = intensity(*args, **kwargs)
        return results[:extra] if extra < 0 else results + results[:extra]

    monkeypatch.setitem(bulk._CORE, "intensity", broken)
    with pytest.raises(RuntimeError, match="bug in cp_measure"):
        featurize(image, masks, CONFIG_2CH)


def test_numpy_backend_works_when_numba_cannot_import(monkeypatch):
    # numba installed but unimportable (e.g. a NumPy it does not support yet).
    for name in list(sys.modules):
        if name == "numba" or name.startswith(("numba.", "cp_measure.core.numba")):
            monkeypatch.delitem(sys.modules, name)
    monkeypatch.setitem(sys.modules, "numba", None)
    image = np.random.default_rng(0).random((1, 1, 32, 32))
    masks = np.zeros((1, 1, 32, 32), np.int32)
    masks[0, 0, 4:20, 6:24] = 1
    featurize(image, masks, make_featurizer_config(["DNA"]))


MISMATCHED_ZERNIKES = [
    {"zernike_params": {"zernike_degree": 5}},
    {"zernike_params": {"legacy_boundary": True}},
]


@requires_numba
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
def test_fused_numba_zernikes_equal_separate_calls(options):
    # Shape Zernike rides in the radial pass as a weight row of ones, so each
    # family's output equals measuring it alone, on read-only, strided images too.
    cp_measure.set_accelerator("numba")
    image = np.random.default_rng(3).random((2, 40, 44, 3))
    image = np.moveaxis(image, -1, 1)  # channel-last memory
    image.setflags(write=False)
    masks = np.zeros((2, 2, 40, 44), np.int32)
    masks[:, 0, 3:15, 4:20] = 1
    masks[:, 0, 20:36, 10:30] = 2
    masks[:, 1, 5:12, 25:40] = 3
    masks[:, 1, 30, 2] = 4  # single pixel: zero radius
    masks[1, 0, 22:30, 2:9] = 3  # images differ: a wrong per-image slice fails

    def run(*families):
        config = featurizer_config(
            ["a", "b", "c"], *families, objects=["x", "y"], **options
        )
        return config, featurize(image, masks, config)

    config, (data, columns, rows) = run("zernike", "radial_zernikes")
    funcs = get_core_measurements(sanitize=False)
    # Differing degrees or boundary modes are measured separately.
    assert (featurizer._fused_zernike(config, funcs) is None) == (
        options in MISMATCHED_ZERNIKES
    )
    # A float degree too, so shape Zernike raises as it does alone.
    float_degree = {**config, "zernike_params": {"zernike_degree": 9.0}}
    assert featurizer._fused_zernike(float_degree, funcs) is None
    for family in ("zernike", "radial_zernikes"):
        _, (alone, alone_columns, alone_rows) = run(family)
        assert alone_rows == rows
        np.testing.assert_array_equal(
            alone, data[:, [columns.index(c) for c in alone_columns]]
        )


@requires_numba
@pytest.mark.parametrize(
    "params",
    [
        {},
        {"subsample_size": 1.0, "image_sample_size": 0.5},
        {"precision": "float64", "zero_signal_policy": "epsilon_floor"},
        {"subsample_size": 0.3},
        {"subsample_size": 0.3, "resampling": "cellprofiler"},
    ],
)
def test_fused_numba_granularity_equals_separate_calls(monkeypatch, params):
    # One spectrum per image and channel serves every mask type; each mask type's
    # values equal measuring it alone. The second image's second type is empty.
    cp_measure.set_accelerator("numba")
    assert featurizer._fused_granularity(
        make_featurizer_config(["a"]), get_core_measurements(sanitize=False)
    )
    image = np.random.default_rng(5).random((2, 3, 48, 52)).astype(np.float32)
    masks = np.zeros((2, 3, 48, 52), np.int32)
    masks[:, 0, 4:20, 5:24] = 3
    masks[:, 0, 26:44, 10:40] = 9
    masks[:, 1, 6:16, 30:46] = 1
    masks[1, 1] = 0
    masks[:, 2, 2:46, 2:50] = 2
    # Read-only: kernels must never write the masks, and the 1..N type (kept as
    # the caller's array) must mix with the relabelled ones.
    masks.setflags(write=False)
    objects = ["x", "y", "z"]

    def config(objects):
        return featurizer_config(
            ["a", "b", "c"], "granularity", objects=objects, granularity_params=params
        )

    batch_masks = masks[[0, 1, 1]]
    batch_masks[1] = 0
    batch_masks.setflags(write=False)
    with pytest.warns(UserWarning, match=r"1 of 3.*batch indices \[1\]"):
        fused_data, fused_columns, fused_rows = featurize(
            image[[0, 1, 1]], batch_masks, config(objects)
        )
    monkeypatch.setattr(featurizer, "_fused_granularity", lambda *_: None)
    for j, name in enumerate(objects):
        data, columns, rows = featurize(
            image, masks[:, [j]], config([name]), image_ids=[0, 2]
        )
        picked = [i for i, row in enumerate(fused_rows) if row[1] == name]
        assert [fused_rows[i] for i in picked] == rows
        assert fused_columns == columns
        np.testing.assert_array_equal(fused_data[picked], data)
