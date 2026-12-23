"""Featurizer correlation plan: pairs, columns, rows, options and fused calls."""

import itertools
import warnings

import numpy as np
import pytest

import cp_measure
from cp_measure import bulk, featurizer
from cp_measure._sanitize import sanitize_masks
from cp_measure.featurizer import featurize, make_featurizer_config

from conftest import ALL_OFF, forbid, requires_jit, requires_numba

CHANNELS = ["Zeta", "Alpha", "Mu"]  # Orientation follows axis order, not sorting.
OBJECTS = ["cells", "nuclei"]
KEYS = {
    "pearson": ["Correlation_Pearson", "Correlation_Slope"],
    "costes": ["Correlation_Costes_1", "Correlation_Costes_2"],
    "manders_fold": ["Correlation_Manders_1", "Correlation_Manders_2"],
    "rwc": ["Correlation_RWC_1", "Correlation_RWC_2"],
    "overlap": ["Correlation_Overlap", "Correlation_K_1", "Correlation_K_2"],
}


def config(**kwargs):
    options = {
        **ALL_OFF,
        **{f"correlation_{name}": True for name in KEYS},
        "objects": OBJECTS,
    }
    options.update(kwargs)
    return make_featurizer_config(CHANNELS, **options)


def inputs(is_3d=False):
    rng = np.random.default_rng(917)
    base = rng.integers(5, 160, size=(2, 1, 12, 13))
    image = np.concatenate(
        [base + rng.integers(0, 55, size=base.shape) for _ in CHANNELS], axis=1
    ).astype(np.uint8)
    masks = np.zeros((2, 2, 12, 13), dtype=np.int32)
    masks[:, :, 1:6, 1:6] = 7
    masks[:, :, 6:11, 7:12] = 42
    masks[1, 1] = 0
    if is_3d:
        image = np.repeat(image[:, :, None], 2, axis=2)
        masks = np.repeat(masks[:, :, None], 2, axis=2)
    return image, masks


def pairs_for(name, mode):
    ordered = name == "pearson" or (name == "costes" and mode == "ordered")
    iterator = itertools.permutations if ordered else itertools.combinations
    return list(iterator(range(len(CHANNELS)), 2))


@pytest.mark.parametrize("mode", ["unordered", "ordered"])
@pytest.mark.parametrize("scope", ["object", "image"])
@pytest.mark.parametrize("precision, is_3d", [("input", False), ("float64", True)])
def test_execution_and_direct_values(
    monkeypatch, accelerator, mode, scope, precision, is_3d
):
    # The per-family call plan; the fused numba path has its own test.
    monkeypatch.setattr(featurizer, "_fused_correlation", lambda *_: None)
    funcs = bulk.get_correlation_measurements(sanitize=False)
    calls = {name: [] for name in KEYS}

    def spy(name):
        def measure(*, masks, pixels_1, pixels_2, **kwargs):
            calls[name].append((masks, pixels_1, pixels_2, kwargs))
            return funcs[name](
                masks=masks, pixels_1=pixels_1, pixels_2=pixels_2, **kwargs
            )

        return measure

    monkeypatch.setattr(
        bulk, "get_correlation_measurements", lambda **_: {n: spy(n) for n in KEYS}
    )
    image, masks = inputs(is_3d)
    image = image / np.float32(255)  # float input reaches the families as views
    before_image, before_masks = image.copy(), masks.copy()
    cfg = config(
        costes_pair_mode=mode,
        correlation_costes_params={
            "scope": scope,
            "precision": precision,
            "scale_max": 255,
        },
        correlation_manders_fold_params={"thr": 17},
        correlation_overlap_params={"thr": 42, "precision": precision},
        correlation_rwc_params={"thr": 13, "rank_scope": "object_set"},
    )
    actual, columns, rows = featurize(
        image, masks, cfg, image_ids=["fov-z", "fov-a"], is_3d=is_3d
    )
    assert columns == [
        f"{key}__{CHANNELS[a]}__{CHANNELS[b]}"
        for name in KEYS
        for a, b in pairs_for(name, mode)
        for key in KEYS[name]
    ]
    assert len(columns) == len(set(columns))
    assert rows == [
        (fov, obj, label)
        for fov, obj in [("fov-z", "cells"), ("fov-z", "nuclei"), ("fov-a", "cells")]
        for label in (7, 42)
    ]
    np.testing.assert_array_equal(image, before_image)
    np.testing.assert_array_equal(masks, before_masks)
    for name in KEYS:
        pairs = pairs_for(name, mode)
        params = cfg.get(f"correlation_{name}_params", {})
        assert len(calls[name]) == 2  # One batched invocation per mask type.
        assert sum(len(call[0]) for call in calls[name]) == 3 * len(pairs)
        for mask_index, (clean_masks, first, second, kwargs) in enumerate(calls[name]):
            assert kwargs == params
            fovs = [0, 1] if mask_index == 0 else [0]
            work = [(fov, a, b) for fov in fovs for a, b in pairs]
            assert len(clean_masks) == len(work)
            for k, (fov, a, b) in enumerate(work):
                clean, ids = sanitize_masks(masks[fov, mask_index])
                np.testing.assert_array_equal(clean_masks[k], clean)
                assert np.shares_memory(first[k], image[fov, a])
                assert np.shares_memory(second[k], image[fov, b])
                direct = funcs[name](
                    masks=clean,
                    pixels_1=image[fov, a],
                    pixels_2=image[fov, b],
                    **params,
                )
                row_indices = [
                    rows.index((["fov-z", "fov-a"][fov], OBJECTS[mask_index], label))
                    for label in ids
                ]
                for key in KEYS[name]:
                    column = columns.index(f"{key}__{CHANNELS[a]}__{CHANNELS[b]}")
                    np.testing.assert_allclose(
                        actual[row_indices, column],
                        direct[key],
                        rtol=1e-10,
                        atol=1e-12,
                        equal_nan=True,
                    )


def test_default_keeps_both_forward_coefficients_without_reverse_calls(monkeypatch):
    calls = []

    def costes(*, masks, pixels_1, pixels_2, **kwargs):
        calls.extend(
            (int(a.flat[0]), int(b.flat[0])) for a, b in zip(pixels_1, pixels_2)
        )
        return [
            {
                "Correlation_Costes_1": np.array([a.flat[0] * 10 + b.flat[0]]),
                "Correlation_Costes_2": np.array([a.flat[0] * 100 + b.flat[0]]),
            }
            for a, b in zip(pixels_1, pixels_2)
        ]

    monkeypatch.setattr(
        bulk, "get_correlation_measurements", lambda **_: {"costes": costes}
    )
    # Float pixels pass through unscaled, so each channel is tagged by its value.
    image = np.broadcast_to(np.arange(1.0, 4.0)[None, :, None, None], (1, 3, 3, 3))
    masks = np.ones((1, 1, 3, 3), np.int32)
    cfg = config(
        objects=["cells"],
        correlation_pearson=False,
        correlation_manders_fold=False,
        correlation_rwc=False,
        correlation_costes_params={"scale_max": 255},  # float images need one
        correlation_overlap=False,
    )
    assert cfg["costes_pair_mode"] == "unordered"
    values, columns, _ = featurize(image, masks, cfg)
    assert calls == [(1, 2), (1, 3), (2, 3)]
    assert columns == [
        f"Correlation_Costes_{coefficient}__{CHANNELS[a]}__{CHANNELS[b]}"
        for a, b in [(0, 1), (0, 2), (1, 2)]
        for coefficient in (1, 2)
    ]
    np.testing.assert_array_equal(values, [[12, 102, 13, 103, 23, 203]])


def test_new_default_is_exact_subset_of_ordered_results(accelerator):
    image, masks = inputs()
    cfg = config()
    values, columns, rows = featurize(image, masks, cfg)
    old, old_columns, old_rows = featurize(
        image, masks, {**cfg, "costes_pair_mode": "ordered"}
    )
    assert rows == old_rows
    np.testing.assert_array_equal(
        values, old[:, [old_columns.index(c) for c in columns]]
    )
    assert "Correlation_Slope__Mu__Zeta" in columns
    assert "Correlation_Pearson__Mu__Zeta" in columns
    assert "Correlation_Costes_2__Mu__Zeta" not in columns
    assert "Correlation_Costes_2__Mu__Zeta" in old_columns
    assert len(columns) == 39 and len(old_columns) == 45
    assert make_featurizer_config()["correlation_overlap"] is True
    legacy = cfg.copy()
    del legacy["correlation_overlap"], legacy["correlation_overlap_params"]
    previous, names, previous_rows = featurize(image, masks, legacy)
    assert previous_rows == rows and len(names) == 30
    assert not any(
        n.startswith(("Correlation_Overlap__", "Correlation_K_")) for n in names
    )
    np.testing.assert_array_equal(
        previous, values[:, [columns.index(n) for n in names]]
    )
    del cfg["costes_pair_mode"]
    missing, missing_columns, missing_rows = featurize(image, masks, cfg)
    assert columns == missing_columns and rows == missing_rows
    np.testing.assert_array_equal(values, missing)


@pytest.mark.parametrize("mode", [None, "", "cellprofiler", "typo", 1, True, [], {}])
def test_invalid_mode_builder(mode):
    with pytest.raises(ValueError, match="costes_pair_mode"):
        config(costes_pair_mode=mode)


@pytest.mark.parametrize("nchannels", [1, 3])
@pytest.mark.parametrize("mode", [None, "typo", []])
def test_invalid_plain_config_even_with_costes_disabled(mode, nchannels):
    image, masks = inputs()
    cfg = config(**{f"correlation_{name}": False for name in KEYS}, intensity=True)
    cfg["costes_pair_mode"] = mode
    cfg["channels"] = CHANNELS[:nchannels]
    with pytest.raises(ValueError, match="costes_pair_mode"):
        featurize(image[:, :nchannels], masks, cfg)


def test_empty_fov_and_auto_names(accelerator):
    image, masks = inputs()
    masks[0] = 0
    cfg = config()
    cfg["channels"] = None
    with pytest.warns(UserWarning) as caught:
        values, columns, rows = featurize(image, masks, cfg)
    assert any("auto-assigning" in str(w.message) for w in caught)
    assert any("batch indices [0]" in str(w.message) for w in caught)
    assert rows == [(1, "cells", 7), (1, "cells", 42)]
    assert values.shape == (2, 39)
    assert "Correlation_Slope__ch2__ch0" in columns
    assert "Correlation_Costes_2__ch2__ch0" not in columns


@requires_jit
@requires_numba
@pytest.mark.parametrize("dtype", [np.uint8, np.float16, np.float32, ">f8"])
@pytest.mark.parametrize(
    "options",
    [
        {},
        {"correlation_rwc_params": {"thr": 13, "rank_scope": "object_set"}},
        {"correlation_rwc_params": {"rank_scope": "object_set"}},
        {"correlation_manders_fold_params": {"precision": "float64"}},
        {"correlation_pearson": False},
        {"correlation_costes": False},
        {"costes_pair_mode": "ordered"},
        {"correlation_costes_params": {"scale_max": 255, "scipy_ties": True}},
        {"correlation_overlap_params": {"thr": 42}},
        {"correlation_overlap_params": {"empty_intersection": "object_set"}},
    ],
)
def test_fused_numba_correlations_equal_separate_calls(monkeypatch, dtype, options):
    # Pearson, Manders, RWC, Overlap/K and Costes share one numba call per mask;
    # families whose parameters differ run on their own. Either way the output is
    # bit-identical.
    cp_measure.set_accelerator("numba")
    image, masks = inputs(False)
    masks[:, 0, 6:12, :] = 42  # 78 pixels: Costes runs its grid search
    if dtype is not np.uint8:
        image = (image / 255).astype(dtype)  # Costes needs pixels in [0, 1]
    options = {"correlation_costes_params": {"scale_max": 255}, **options}
    image[0, :, 1:6, 1:6] = 0  # undefined Pearson and Costes warn in family order
    cfg = config(**options)
    corr_funcs = bulk.get_correlation_measurements(sanitize=False)
    corr_feats = featurizer._collect_correlation_features(
        cfg, corr_funcs, len(CHANNELS)
    )
    fused_families = featurizer._fused_correlation(cfg, corr_feats)[2]
    # Overlap/K joins the fused call at its defaults, and only then.
    assert ("overlap" in fused_families) == (
        "correlation_overlap_params" not in options
    )
    with warnings.catch_warnings(record=True) as fused_warnings:
        warnings.simplefilter("always")
        fused = featurize(image, masks, cfg)
    monkeypatch.setattr(featurizer, "_fused_correlation", lambda *_: None)
    with warnings.catch_warnings(record=True) as separate_warnings:
        warnings.simplefilter("always")
        separate = featurize(image, masks, cfg)
    assert [str(w.message) for w in fused_warnings] == [
        str(w.message) for w in separate_warnings
    ]
    assert fused[1] == separate[1]
    assert fused[2] == separate[2]
    np.testing.assert_array_equal(fused[0], separate[0])


@requires_numba
def test_fused_numba_correlations_reject_invalid_rank_scope():
    # The fused call must raise like the public RWC, not fall back to "object".
    cp_measure.set_accelerator("numba")
    image, masks = inputs(False)
    cfg = config(
        correlation_costes=False, correlation_rwc_params={"rank_scope": "bogus"}
    )
    with pytest.raises(ValueError, match="rank_scope"):
        featurize(image.astype(np.float32), masks, cfg)


@requires_numba
@pytest.mark.parametrize("scale_max", [255, 2**21])  # 2**21: no grid search
def test_fused_numba_costes_shares_channels_across_pairs(monkeypatch, scale_max):
    # The fused call canonicalizes each channel once and shares its grid entries
    # across the pairs it is first in; objects of 64+ pixels take the grid search.
    cp_measure.set_accelerator("numba")
    rng = np.random.default_rng(3)
    base = rng.random((1, 1, 40, 40))
    image = np.clip(base + 0.3 * rng.random((1, 5, 40, 40)), 0, 1)
    image = (np.rint(image * 255) * (1 / 255)).astype(np.float32)
    masks = np.zeros((1, 1, 40, 40), np.int32)
    masks[0, 0, :20, :20], masks[0, 0, 20:, :8], masks[0, 0, 22:, 10:] = 1, 2, 3
    cfg = make_featurizer_config(
        list("ABCDE"),
        **{**ALL_OFF, "correlation_pearson": True, "correlation_costes": True},
        correlation_costes_params={"scale_max": scale_max},
        objects=["cells"],
    )
    fused = featurize(image, masks, cfg)
    monkeypatch.setattr(featurizer, "_fused_correlation", lambda *_: None)
    separate = featurize(image, masks, cfg)
    assert fused[1] == separate[1]
    np.testing.assert_array_equal(fused[0], separate[0])


@requires_numba
@pytest.mark.parametrize("mode", ["unordered", "ordered"])
@pytest.mark.parametrize("dtype", [np.uint8, np.float32])
@pytest.mark.parametrize("is_3d", [False, True])
def test_image_scope_costes_searches_once_for_all_mask_types(
    monkeypatch, mode, dtype, is_3d
):
    # The image-scope threshold depends on the image pair alone; one search per
    # pair serves every mask type, with the same values and Costes warnings.
    cp_measure.set_accelerator("numba")
    image, masks = inputs(is_3d)
    if dtype is not np.uint8:
        image = (image / 255).astype(dtype)
    image[0, 0] = 0  # a channel without signal: the reference's warnings
    params = {"scale_max": 255, "scope": "image", "precision": "input"}
    cfg = config(costes_pair_mode=mode, correlation_costes_params=params)
    corr_feats = featurizer._collect_correlation_features(
        cfg, bulk.get_correlation_measurements(sanitize=False), len(CHANNELS)
    )
    assert featurizer._fused_costes(corr_feats)  # the shared search runs
    results = []
    for fused in (featurizer._fused_costes, lambda *_: None):
        monkeypatch.setattr(featurizer, "_fused_costes", fused)
        with warnings.catch_warnings(record=True) as recorded:
            warnings.simplefilter("always")
            results.append(
                (
                    featurize(image, masks, cfg, is_3d=is_3d),
                    # Sanitizing every mask type first moves its deprecations.
                    [
                        str(w.message)
                        for w in recorded
                        if w.category is not DeprecationWarning
                    ],
                )
            )
    (shared, shared_warnings), (separate, separate_warnings) = results
    assert shared_warnings == separate_warnings
    assert shared[1:] == separate[1:]
    np.testing.assert_array_equal(shared[0], separate[0])


@requires_numba
@pytest.mark.parametrize("is_3d", [False, True])
@pytest.mark.parametrize("dtype", [np.uint16, np.float32, np.float64])
def test_numba_featurize_equals_numpy_in_the_kernel(monkeypatch, is_3d, dtype):
    from cp_measure.core import measurecolocalization as ref

    rng = np.random.default_rng(604)
    images = rng.integers(0, 4096, (2, 2, 24, 30))
    images[1, 1] %= 5  # many RWC rank ties
    images = images.astype(dtype)
    if dtype != np.uint16:
        images /= dtype(4095)
    masks = np.zeros((2, 1, 24, 30), np.int32)
    masks[0, 0, :12], masks[0, 0, 12:] = 42, 7
    masks[1, 0, 2:20, 3:17], masks[1, 0, 2:20, 17:28] = 10, 4
    if is_3d:
        images = np.stack([images, images[..., ::-1]], axis=2)
        masks = np.stack([masks, masks], axis=2)
    cfg = make_featurizer_config(
        ["first", "second"],
        **{
            **ALL_OFF,
            "correlation_pearson": True,
            "correlation_manders_fold": True,
            "correlation_rwc": True,
        },
        correlation_manders_fold_params={"thr": 73.5},
        correlation_rwc_params={"thr": 61},
    )
    expected, columns, rows = featurize(images, masks, cfg, is_3d=is_3d)
    assert [row[-1] for row in rows] == [7, 42, 4, 10]
    names = ("pearson", "manders_fold", "rwc")
    forbid(monkeypatch, ref, *(f"get_correlation_{name}" for name in names))
    cp_measure.set_accelerator("numba")
    actual, nb_columns, nb_rows = featurize(images, masks, cfg, is_3d=is_3d)
    assert (nb_columns, nb_rows) == (columns, rows)
    assert actual.dtype == expected.dtype
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


@requires_numba
@pytest.mark.parametrize("fast_costes", ["Faster", "Fast", "Accurate"])
@pytest.mark.parametrize("precision", ["float64", "input"])
@pytest.mark.parametrize("scope", ["object", "image"])
def test_fused_costes_include_pixels_on_the_thresholds(scope, precision, fast_costes):
    # The fused calls select the joint numerator with `>=`, as CellProfiler
    # f4f7a371 does. Identical channels on an exact 1/16 grid put pixels on every
    # fitted threshold, and give every coefficient 1 (a strict `>` gives less).
    cp_measure.set_accelerator("numba")
    levels = np.repeat(np.arange(1, 17, dtype=np.float32), 5) / np.float32(16)
    rng = np.random.default_rng(0)
    channel = np.stack([rng.permutation(levels) for _ in range(2)])
    image = np.stack([channel, channel])[None]  # (1, 2 channels, 2, 80)
    masks = np.repeat(np.array([[1], [2]], np.int32), levels.size, axis=1)
    masks = np.stack([masks, masks])[None]  # two mask types share the search
    cfg = make_featurizer_config(
        ["A", "B"],
        **{**ALL_OFF, "correlation_pearson": True, "correlation_costes": True},
        correlation_costes_params=dict(
            scale_max=16, scope=scope, precision=precision, fast_costes=fast_costes
        ),
        objects=OBJECTS,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # SciPy warns on a constant background
        result, columns, _ = featurize(image, masks, cfg)
    costes = [
        i for i, name in enumerate(columns) if name.startswith("Correlation_Costes")
    ]
    assert len(costes) == 2
    np.testing.assert_array_equal(result[:, costes], 1.0)
