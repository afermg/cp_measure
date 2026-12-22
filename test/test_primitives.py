"""Batch helpers: input normalisation to (B, Z, Y, X), and the thread pool that
maps a per-image function over a batch."""

import sys
import threading

import numpy
import pytest

from cp_measure.primitives.parallel import (
    PIXELS_PER_WORKER,
    _pool,
    _usable_cpus,
    map_images,
)
from cp_measure.primitives.shapes import each_volume, to_bzyx


def _img(shape, seed):
    rng = numpy.random.default_rng(seed)
    return rng.random(shape)


def test_2d_is_single_unit_z():
    m, p = numpy.ones((4, 5), int), _img((4, 5), 0)
    masks, pixels, unwrap = to_bzyx(m, p)
    assert len(masks) == len(pixels) == 1
    assert masks[0].shape == (1, 4, 5)
    assert pixels[0].shape == (1, 4, 5)
    # single input -> unwrap returns the lone result, not a list
    assert unwrap(["only"]) == "only"


def test_3d_is_single_volume_not_batch():
    m, p = numpy.ones((3, 4, 5), int), _img((3, 4, 5), 1)
    masks, pixels, unwrap = to_bzyx(m, p)
    assert len(masks) == 1
    assert masks[0].shape == (3, 4, 5)  # one volume, Z preserved
    assert unwrap(["d"]) == "d"


def test_4d_is_batch():
    m, p = numpy.ones((2, 3, 4, 5), int), _img((2, 3, 4, 5), 2)
    masks, pixels, unwrap = to_bzyx(m, p)
    assert isinstance(masks, numpy.ndarray) and masks.shape == (2, 3, 4, 5)
    assert isinstance(pixels, numpy.ndarray) and pixels.shape == (2, 3, 4, 5)
    out = unwrap([{"a": 1}, {"a": 2}])
    assert isinstance(out, list) and len(out) == 2  # batch -> list


def test_list_of_2d_is_batch_unit_z():
    imgs = [_img((4, 5), i) for i in range(3)]
    masks = [numpy.ones((4, 5), int) for _ in range(3)]
    m, p, unwrap = to_bzyx(masks, imgs)
    assert len(m) == 3
    assert all(a.shape == (1, 4, 5) for a in m)
    assert isinstance(unwrap([1, 2, 3]), list)


@pytest.mark.parametrize("normalize", [to_bzyx, each_volume])
def test_list_ragged_sizes_raise(normalize):
    imgs = [_img((4, 5), 0), _img((7, 3), 1)]
    masks = [numpy.ones((4, 5), int), numpy.ones((7, 3), int)]
    with pytest.raises(ValueError, match="same shape"):
        normalize(masks, imgs)


def test_list_of_3d_volumes_batch():
    vols = [_img((2, 4, 5), 0), _img((2, 4, 5), 1)]
    masks = [numpy.ones((2, 4, 5), int), numpy.ones((2, 4, 5), int)]
    m, _, _ = to_bzyx(masks, vols)
    assert len(m) == 2 and all(a.shape == (2, 4, 5) for a in m)


@pytest.mark.parametrize(
    "masks, pixels, match",
    [
        (
            [numpy.ones((4, 5), int)],
            [_img((4, 5), 0), _img((4, 5), 1)],
            "batch size mismatch",
        ),
        ([numpy.ones((4, 5), int)], _img((4, 5), 0), "both be sequences"),
        (numpy.ones((2, 3, 4, 5), int), _img((3, 4, 5), 0), "both be 4D"),
        (numpy.ones((5,), int), numpy.ones((5,), float), "2D or 3D"),
    ],
)
@pytest.mark.parametrize("normalize", [to_bzyx, each_volume])
def test_normalizer_raises(masks, pixels, match, normalize):
    with pytest.raises(ValueError, match=match):
        normalize(masks, pixels)


@pytest.mark.parametrize("shape", [(4, 5), (1, 4, 5), (2, 4, 5), (2, 1, 4, 5)])
def test_each_volume_preserves_views_and_original_rank(shape):
    masks = numpy.ones(shape, numpy.int32)[..., ::-1]
    pixels = _img(shape, 0)[..., ::-1]
    masks.setflags(write=False)
    pixels.setflags(write=False)
    items, unwrap = each_volume(masks, pixels)
    sources = list(zip(masks, pixels)) if len(shape) == 4 else [(masks, pixels)]
    assert len(items) == len(sources)
    for (mask, image, rank), (original_mask, original_image) in zip(items, sources):
        assert rank == original_image.ndim
        assert (
            mask.shape
            == image.shape
            == ((1, *original_image.shape) if rank == 2 else original_image.shape)
        )
        assert numpy.shares_memory(mask, original_mask)
        assert numpy.shares_memory(image, original_image)
        assert not mask.flags.writeable and not image.flags.writeable
    results = list(range(len(items)))
    assert unwrap(results) == (results if len(shape) == 4 else results[0])


def test_each_volume_mixed_dtype_sequence_keeps_item_dtypes():
    masks = [numpy.ones((4, 5), numpy.int32) for _ in range(2)]
    pixels = [_img((4, 5), 0).astype(dtype) for dtype in (numpy.float32, numpy.float64)]
    items, unwrap = each_volume(masks, pixels)
    assert len(items) == 2
    for (_, image, rank), original in zip(items, pixels):
        assert rank == 2 and image.dtype == original.dtype
        assert numpy.shares_memory(image, original)
    assert unwrap([0, 1]) == [0, 1]


@pytest.mark.parametrize("n", [0, 1, 2, 5, 17])
def test_map_images_matches_serial_and_preserves_order(n):
    items = list(range(n))
    assert map_images(lambda x: x * x, items) == [x * x for x in items]


@pytest.mark.parametrize("max_workers", [0, -1])
def test_map_images_rejects_fewer_than_one_worker(max_workers):
    with pytest.raises(ValueError, match="max_workers"):
        map_images(lambda x: x, [1, 2, 3], max_workers=max_workers)


@pytest.mark.parametrize("pixels", [None, 8 * 512 * 512], ids=["serial", "threaded"])
def test_map_images_raises_the_lowest_index_exception(pixels):
    """Several failing items surface the lowest-index one deterministically, not
    whichever worker finished first. The large batch is threaded when the
    process may use 2+ CPUs."""

    def f(x):
        if x in (3, 7):
            raise ValueError(f"fail-{x}")
        return x

    with pytest.raises(ValueError, match="fail-3"):
        map_images(f, list(range(8)), pixels=pixels)


def test_map_images_sizes_the_pool_by_pixels():
    """A batch with less than two workers' worth of pixels runs on the calling
    thread; a larger one uses threads (when this process may use 2+ CPUs)."""

    def thread_ids(pixels):
        ids = map_images(lambda _: threading.get_ident(), range(8), pixels=pixels)
        return set(ids)

    assert thread_ids(PIXELS_PER_WORKER) == {threading.get_ident()}
    if _usable_cpus() > 1:
        assert threading.get_ident() not in thread_ids(8 * PIXELS_PER_WORKER)


def test_map_images_reuses_its_threads_across_calls():
    """Repeated calls run on one pool's threads instead of starting new ones."""
    names = set()
    for _ in range(5):
        names |= set(
            map_images(
                lambda _: threading.current_thread().name,
                range(64),
                pixels=64 * PIXELS_PER_WORKER,
            )
        )
    assert len(names) <= _usable_cpus()


def test_map_images_nested_in_a_pool_thread_runs_serially():
    """A map_images call from inside a pool task runs on that task's thread, so a
    full pool cannot deadlock waiting on itself."""

    def inner(_):
        here = threading.get_ident()
        ids = map_images(
            lambda _: threading.get_ident(), range(4), pixels=4 * PIXELS_PER_WORKER
        )
        return set(ids) == {here}

    big = 64 * PIXELS_PER_WORKER
    assert all(map_images(inner, range(64), pixels=big))


def test_usable_cpus_without_numba(monkeypatch):
    """The pool size does not need numba, which is optional: the NumPy paths
    (e.g. the featurizer's mask relabelling) use the pool too."""
    monkeypatch.setitem(sys.modules, "numba", None)  # makes `import numba` fail
    assert _usable_cpus() >= 1


def test_pool_is_created_once_under_concurrent_first_use():
    """Threads that ask for a process's pool at the same moment all get one pool."""
    for trial in range(20):
        key = -1 - trial  # a fresh "process id" per trial, so each one is a first use
        start = threading.Barrier(16)
        got = []

        def first_use():
            start.wait()
            got.append(_pool(key))

        threads = [threading.Thread(target=first_use) for _ in range(16)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert len({id(p) for p in got}) == 1
