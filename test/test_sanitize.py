"""Tests for central non-contiguous label sanitation (cp_measure._sanitize)."""

import numpy as np
import pytest
from conftest import requires_numba

import cp_measure
from cp_measure import _sanitize
from cp_measure._sanitize import sanitize, sanitize_masks
from cp_measure.bulk import get_core_measurements
from cp_measure.featurizer import featurize, make_featurizer_config


def _three_objects(labels):
    """3 squares in a 64x64 frame, labelled with the given (l1, l2, l3)."""
    m = np.zeros((64, 64), dtype=np.int32)
    m[5:19, 5:19] = labels[0]
    m[5:19, 30:44] = labels[1]
    m[35:49, 5:19] = labels[2]
    return m


_M3D = np.zeros((4, 16, 16), dtype=np.int32)
_M3D[0, :4, :4] = 3
_M3D[3, 10:14, 10:14] = 9


@pytest.mark.parametrize(
    "mask, clean, ids",
    [
        (_three_objects((1, 17, 5)), [1, 2, 3], [1, 5, 17]),  # gapped, non-monotonic
        (_M3D, [1, 2], [3, 9]),  # 3D
        (np.zeros((8, 8), np.int32), [], []),  # all background
        (np.zeros((8, 8), dtype=">u8"), [], []),
        (np.array([[False, True], [True, False]]), [1], [1]),  # bool -> one object
        (
            np.array([[0, 4], [2, 0]], np.uint64),
            [1, 2],
            [2, 4],
        ),  # largest label == size
        (_three_objects((1, 2, 3)).astype(np.uint64), [1, 2, 3], [1, 2, 3]),
        (_three_objects((1, 2, 3)).astype(">u8"), [1, 2, 3], [1, 2, 3]),
        (np.array([[0, 2**63 + 9], [5, 0]], np.uint64), [1, 2], [5, 2**63 + 9]),
    ],
)
@pytest.mark.parametrize("numba_path", [True, False])
def test_sanitize_relabels(mask, clean, ids, numba_path, monkeypatch):
    # The numba kernel and the NumPy fallback (no numba, huge or non-native labels)
    # must give the same result.
    monkeypatch.setattr(_sanitize, "HAS_NUMBA", numba_path and _sanitize.HAS_NUMBA)
    out, out_ids = sanitize_masks(mask)
    signed = mask.dtype == bool or mask.dtype.type is np.uint64
    assert out.dtype == (np.intp if signed else mask.dtype.newbyteorder("="))
    assert sorted(set(np.unique(out)) - {0}) == clean
    assert out_ids.tolist() == ids
    np.testing.assert_array_equal(np.insert(out_ids, 0, 0)[out], mask)


@pytest.mark.parametrize("readonly", [False, True])
def test_no_mutation_and_copy_policy(readonly):
    contig, gapped = _three_objects((1, 2, 3)), _three_objects((1, 17, 5))
    for mask in (contig, gapped):
        mask.setflags(write=not readonly)
    assert sanitize_masks(contig)[0] is contig  # already 1..N: no copy
    before = gapped.copy()
    clean, ids = sanitize_masks(gapped)
    assert not np.shares_memory(clean, gapped)
    np.testing.assert_array_equal(clean, _three_objects((1, 3, 2)))
    np.testing.assert_array_equal(ids, [1, 5, 17])
    np.testing.assert_array_equal(gapped, before)
    assert contig.flags.writeable == gapped.flags.writeable == (not readonly)


@pytest.mark.parametrize("bad", [np.array([[0, -1, 2]]), np.array([[1.0, 2.0]])])
def test_invalid_input_raises(bad):
    with pytest.raises(ValueError):
        sanitize_masks(bad)


@pytest.mark.parametrize("strided", [False, True])
def test_sparse_non_native_masks_are_relabelled_without_mutation(strided):
    mask = _three_objects((1, 17, 5))
    swapped = mask.astype(mask.dtype.newbyteorder("S"))
    if strided:
        mask, swapped = mask[:, ::-1], swapped[:, ::-1]
    swapped.flags.writeable = False
    before = swapped.tobytes()
    expected, expected_ids = sanitize_masks(mask)
    clean, ids = sanitize_masks(swapped)
    np.testing.assert_array_equal(clean, expected)
    np.testing.assert_array_equal(ids, expected_ids)
    assert clean.dtype.isnative
    assert swapped.tobytes() == before

    measure = get_core_measurements()["intensity"]
    pixels = np.ones(mask.shape)
    for result, reference in zip(
        measure([swapped, swapped], [pixels, pixels]),
        measure([mask, mask], [pixels, pixels]),
        strict=True,
    ):
        for key in reference:
            np.testing.assert_array_equal(result[key], reference[key])


def test_entry_point_sanitizes_by_default():
    # get_zernike assumes 1..N; the bulk entry point sanitizes by default, so
    # gapped IDs yield the same values as their contiguous relabelling.
    px = np.random.default_rng(0).random((64, 64))
    zernike = get_core_measurements()["zernike"]
    gapped = zernike(_three_objects((1, 17, 5)), px)
    contig = zernike(_three_objects((1, 3, 2)), px)
    for key in gapped:
        np.testing.assert_allclose(gapped[key], contig[key], equal_nan=True)


def test_raw_function_does_not_sanitize():
    # sanitize=False is the bare implementation: it assumes 1..N and does not relabel
    # gapped IDs, so its output differs from the sanitized wrapper.
    px = np.random.default_rng(0).random((64, 64))
    raw = get_core_measurements(sanitize=False)["zernike"]
    sanitized = get_core_measurements(sanitize=True)["zernike"]
    gapped = _three_objects((1, 17, 5))
    raw_out = raw(gapped, px)
    san_out = sanitized(gapped, px)
    key = next(iter(raw_out))
    assert len(raw_out[key]) != len(san_out[key])


def test_sanitize_helper_wraps_raw_function():
    # The user-facing escape hatch: wrap a raw function to handle gapped IDs.
    px = np.random.default_rng(0).random((64, 64))
    raw = get_core_measurements(sanitize=False)["zernike"]
    wrapped = sanitize(raw)
    gapped = wrapped(_three_objects((1, 17, 5)), px)
    contig = raw(_three_objects((1, 3, 2)), px)
    for key in gapped:
        np.testing.assert_allclose(gapped[key], contig[key], equal_nan=True)


def test_featurizer_uses_original_ids_and_sanitizes_once(monkeypatch):
    import cp_measure.featurizer as fz

    calls = []
    real = fz.sanitize_masks

    def record(mask, **kwargs):
        calls.append(1)
        return real(mask, **kwargs)

    monkeypatch.setattr(fz, "sanitize_masks", record)
    img = np.random.default_rng(0).random((1, 2, 64, 64))  # (B=1, C=2, H, W)
    config = make_featurizer_config(
        ["DNA", "ER"], correlation_costes_params={"scale_max": 255}
    )

    # (B=1, M=1, H, W): one object-type mask per image
    masks_g = _three_objects((1, 17, 5))[np.newaxis, np.newaxis]
    masks_c = _three_objects((1, 3, 2))[np.newaxis, np.newaxis]
    data_g, _, rows_g = featurize(img, masks_g, config)
    assert len(calls) == 1  # cost paid once per object-type mask
    data_c, _, _ = featurize(img, masks_c, config)
    # original IDs in the rows, and identical geometry -> identical values
    assert rows_g == [(0, "object", 1), (0, "object", 5), (0, "object", 17)]
    np.testing.assert_allclose(data_g, data_c, equal_nan=True)


def _batch_pair():
    """Two same-shape masks whose label sets are independently gapped."""
    a = np.zeros((8, 8), np.int32)
    a[1:3, 1:3], a[5:7, 5:7] = 1, 17
    b = np.zeros((8, 8), np.int32)
    b[2:5, 2:5] = 5
    return a, b


def _labels_per_image(masks, pixels=None):
    """Stand-in measurement reporting the label set each image arrived with."""
    return [sorted(set(np.unique(m)) - {0}) for m in masks]


@pytest.mark.parametrize("stacked", [False, True], ids=["list", "4d"])
def test_sanitize_relabels_each_image_of_a_batch(stacked):
    # A batch (list, or a 4D (B, Z, Y, X) array) is sanitized per image: every
    # image must arrive as 1..N on its own, since results are per image.
    a, b = _batch_pair()
    batch = np.stack([a[np.newaxis], b[np.newaxis]]) if stacked else [a, b]
    before = [m.copy() for m in batch]
    for array in [batch] if stacked else batch:
        array.setflags(write=False)
    assert sanitize(_labels_per_image)(batch) == [[1, 2], [1]]
    for actual, original in zip(batch, before):
        np.testing.assert_array_equal(actual, original)


def test_sanitize_dense_batch_is_not_copied():
    # Already 1..N: sanitation must not restack or copy the batch.
    a, b = _batch_pair()
    a[a == 17], b[b == 5] = 2, 1
    dense = np.stack([a[np.newaxis], b[np.newaxis]])
    assert sanitize(lambda masks, pixels=None: masks)(dense) is dense
    assert sanitize(lambda masks, pixels=None: masks)([a, b])[0] is a


@pytest.mark.parametrize("dtype", ["<u8", ">u8"], ids=["little-endian", "big-endian"])
@pytest.mark.parametrize(
    "backend",
    [
        None,
        pytest.param("numba", marks=requires_numba),
    ],
    ids=["numpy", "numba"],
)
def test_featurizer_accepts_uint64_masks(dtype, backend):
    cp_measure.set_accelerator(backend)
    image = np.random.default_rng(0).random((1, 2, 64, 64), dtype=np.float32)
    masks = _three_objects((1, 3, 2))[None, None]
    labels = (5, 2**63 + 9, 2**64 - 1)
    masks_u64 = masks.astype(dtype)
    for index, label in enumerate(labels, start=1):
        masks_u64[masks == index] = label
    masks_u64.setflags(write=False)
    config = make_featurizer_config(
        ["a", "b"], objects=["cells"], correlation_costes_params={"scale_max": 255}
    )
    expected, expected_columns, rows = featurize(image, masks, config)
    result, columns, rows_u64 = featurize(image, masks_u64, config)
    np.testing.assert_array_equal(result, expected)
    assert columns == expected_columns
    assert [(*row[:2], int(row[-1])) for row in rows_u64] == [
        (*row[:2], label) for row, label in zip(rows, labels, strict=True)
    ]
