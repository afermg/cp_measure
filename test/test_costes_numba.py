"""Numba Costes: equal to NumPy in values, dtypes and warnings, and compiled."""

import numpy as np
import pytest
from conftest import assert_results_equal, forbid, record_warnings, requires_numba
from test_costes import (
    FIXTURES,
    MODES,
    arrays,
    costes_images,
    fixture_id,
    mixed_status_objects,
)

from cp_measure.core import _costes_compat as compat
from cp_measure.core import measurecolocalization as ref

pytestmark = requires_numba


def numba_costes(*args, **kwargs):
    from cp_measure.core.numba.measurecolocalization import get_correlation_costes

    return get_correlation_costes(*args, **kwargs)


def parity(first, second, masks, **kwargs):
    """Numba equals NumPy to 1e-12, with the same dtypes and warnings in order."""
    originals = [np.copy(x) for x in (first, second, masks)]
    expected = record_warnings(ref.get_correlation_costes, first, second, masks, **kwargs)  # fmt: skip
    actual = record_warnings(numba_costes, first, second, masks, **kwargs)
    assert actual[1] == expected[1]
    assert_results_equal(actual[0], expected[0], rtol=1e-12, atol=1e-12)
    for key, value in expected[0].items():
        assert actual[0][key].dtype == value.dtype
    for original, value in zip(originals, (first, second, masks)):
        np.testing.assert_array_equal(original, value)


def batch_parity(*args, **kwargs):
    """``parity`` for batches and calls that return a list of results."""
    expected = record_warnings(ref.get_correlation_costes, *args, **kwargs)
    actual = record_warnings(numba_costes, *args, **kwargs)
    assert actual[1] == expected[1]
    assert len(actual[0]) == len(expected[0])
    for got, want in zip(actual[0], expected[0]):
        assert_results_equal(got, want)
        assert all(value.dtype == np.float64 for value in got.values())
    return expected


@pytest.mark.parametrize("case", FIXTURES[0:9:4], ids=fixture_id)
@pytest.mark.parametrize(
    "encoding", ["integer", "division", "float32", "signed", "mixed"]
)
def test_fixture_encodings(case, encoding):
    a, b = arrays(case)
    scale = case["scale_max"]
    kwargs = {"fast_costes": case["mode"]}
    if encoding != "integer":
        kwargs["scale_max"] = scale
    if encoding in ("division", "float32"):
        dtype = np.float32 if encoding == "float32" else np.float64
        a, b = (a / scale).astype(dtype), (b / scale).astype(dtype)
    elif encoding == "signed":
        a, b = a.astype(np.int32), b.astype(np.int32)
    elif encoding == "mixed":
        b = b / scale
    parity(a, b, np.ones(a.shape, np.int32), **kwargs)


def undefined_case(case):
    a = np.array([[0.1, 0.2, 0.4, 0.7], [0.3, 0.5, 0.8, 1.0]])
    b = a[:, ::-1].copy()
    masks = np.ones(a.shape, dtype=np.int32)
    if case == "zero":
        a[:] = b[:] = 0
    elif case == "constant":
        a[:] = 0.1
    elif case in ("tiny", "single"):
        masks[:] = 0
        masks[0, : 2 if case == "tiny" else 1] = 1
    elif case in ("nan", "inf"):
        a[0, 1] = np.nan if case == "nan" else np.inf
    elif case == "covariance":
        a = np.array([[0.1, 0.1, 0.9, 0.9]])
        b = np.array([[0.1, 0.9, 0.1, 0.9]])
        masks = np.ones(a.shape, dtype=int)
    elif case == "anticorrelated":
        b = 1 - a
    elif case == "gaps":
        masks[1] = 3
    elif case == "empty":
        masks[:] = 0
    elif case == "constant_background":
        a = np.r_[np.zeros(12), np.arange(1, 7)].reshape(3, 6) / 10
        b = np.r_[np.zeros(12), [1, 3, 2, 5, 4, 6]].reshape(3, 6) / 10
        masks = np.ones(a.shape, dtype=int)
    return a, b, masks


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize(
    "case",
    [
        "zero",
        "constant",
        "tiny",
        "single",
        "nan",
        "inf",
        "covariance",
        "anticorrelated",
        "gaps",
        "empty",
        "constant_background",
    ],
)
def test_undefined_results_and_labels(mode, case):
    parity(*undefined_case(case), scale_max=255, fast_costes=mode)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("scipy_ties", [False, True])
def test_mixed_statuses_keep_reference_order(mode, scipy_ties):
    a, b, masks = mixed_status_objects()
    if not scipy_ties:
        # The kernel decides ties itself: drop the tie and near-constant objects.
        masks = np.where(np.isin(masks, [3, 6]), 0, masks)
    parity(a, b, masks, scale_max=255, fast_costes=mode, scipy_ties=scipy_ties)


def replay_object(name):
    """Single objects whose decisions only SciPy's last bits settle."""
    if name == "seed96":  # Pearson sums crossed zero the wrong way (C1 off by 0.042)
        a = [5, 4, 7, 6, 0, 2, 6, 5, 5, 1, 5, 3, 1, 6, 5, 4, 5, 6, 0, 3, 5, 4, 1, 2, 7, 5, 5, 5, 2, 3, 7, 2, 4, 1, 3, 1, 0, 7, 7, 6, 6, 2, 6, 4, 4, 0, 0, 7, 2, 5, 0, 7, 4, 0, 0, 7, 6, 1, 7, 7, 6, 4, 5, 7, 1, 3]  # fmt: skip
        b = [5, 5, 5, 4, 2, 4, 2, 6, 2, 4, 0, 3, 5, 4, 3, 4, 7, 5, 5, 1, 3, 1, 7, 6, 4, 1, 4, 5, 1, 5, 2, 7, 0, 3, 0, 2, 0, 3, 0, 5, 2, 3, 1, 3, 2, 1, 1, 7, 0, 2, 0, 4, 5, 2, 2, 1, 3, 4, 2, 5, 0, 7, 6, 4, 5, 2]  # fmt: skip
        return np.array([a]) / 8, np.array([b]) / 8, 255
    if name == "near constant":
        rng = np.random.default_rng(13)
        return 0.1 + rng.random((2, 12)) * 1e-14, 0.1 + rng.random((2, 12)) * 1e-14, 255
    if name == "conditioning 1e10":  # |mean| / std ~ 1e10
        x = [0.5001220702273792, 0.5001220702273793, 0.5001220702935895, 0.5001220703935095, 0.5001220703053191, 0.5001220702452209, 0.5001220703047751, 0.5001220702836826, 0.500122070423178, 0.5001220703200201]  # fmt: skip
        y = [0.500122070337724, 0.5001220702661621, 0.5001220702523903, 0.5001220703152156, 0.5001220702994836, 0.5001220703285519, 0.5001220703045545, 0.5001220703443997, 0.5001220703058452, 0.5001220703133079]  # fmt: skip
        return np.array([x]), np.array([y]), 65535
    if name == "resumed tie":  # r is exactly 0 at a bisection step
        a = np.array([[2, 2, 4, 4, 0, 7, 5, 6, 0, 5]]) / 255
        b = np.array([[4, 2, 6, 3, 1, 6, 8, 8, 8, 0]]) / 255
        return a, b, 255
    # A two-pair background that SciPy finds near-constant.
    a = np.array([[0.02, 0.02 + 1e-14, 0.3, 0.5, 0.7, 0.9]])
    b = np.array([[0.05, 0.06, 0.32, 0.48, 0.71, 0.88]])
    return a, b, 1000


REPLAYS = ["seed96", "near constant", "conditioning 1e10", "resumed tie", "two-pair"]


@pytest.mark.parametrize(
    "name, mode",
    [(n, m) for n in REPLAYS for m in MODES if (n, m) != ("two-pair", ref.M_FASTER)],
)
def test_scipy_ties_replays_reference_decisions(name, mode):
    a, b, scale = replay_object(name)
    masks = np.ones(a.shape, int)
    parity(a, b, masks, scale_max=scale, fast_costes=mode, scipy_ties=True)


def test_resumed_tie_pauses_the_compiled_bisection():
    from cp_measure.core.numba._costes import RESUME, costes_faster
    from cp_measure.primitives._segment_numba import numpy_sum_chunk

    a, b, scale = replay_object("resumed tie")
    status = costes_faster(
        a[0].copy(), b[0].copy(), np.array([0, 10]), 255.0, True, numpy_sum_chunk()
    )[2]
    assert status[0] == RESUME


def test_kernel_decides_ties_by_default():
    """No SciPy call or warning, and the same result every run."""
    for name in ("resumed tie", "near constant"):
        a, b, _ = replay_object(name)
        masks = np.ones(a.shape, int)
        first, caught = record_warnings(numba_costes, a, b, masks, scale_max=255)
        assert not [m for _, m in caught if "nearly constant" in m]
        assert_results_equal(numba_costes(a, b, masks, scale_max=255), first)


@pytest.mark.parametrize("scope", ["object", "image"])
@pytest.mark.parametrize("mode", MODES)
def test_out_of_range_raises_after_the_same_warnings(scope, mode):
    """Objects before the invalid one are measured and warn as in NumPy; the
    undefined-result summary is not emitted, as the call does not finish."""
    if scope == "image":  # the second image of a compiled batch
        first, second, labels = compiled_scenes()["correlated"]
        invalid = first.copy()
        invalid[0, 0] = 1.5
        args = ([first, invalid], [second, second], [labels, labels])
        kwargs = {"scale_max": 65535, "fast_costes": mode, **COMPILED}
    else:  # the last object
        a, b, masks = mixed_status_objects()
        a[5, 3] = 1.5
        args = (a, b, masks)
        kwargs = {"scale_max": 255, "fast_costes": mode, "scipy_ties": True}

    def raises(function):
        with pytest.raises(ValueError, match="normalized pixels"):
            function(*args, **kwargs)

    expected = record_warnings(raises, ref.get_correlation_costes)[1]
    assert record_warnings(raises, numba_costes)[1] == expected != []
    assert not [m for _, m in expected if "Undefined Costes" in m]


@pytest.mark.parametrize("name", ["get_correlation_costes", "get_correlation_rwc"])
def test_threaded_batch_matches_per_image_calls(name):
    """Values and warnings equal per-image calls, in order, also for images whose
    objects warn or fall back to the reference."""
    from cp_measure.core.numba import measurecolocalization as numba_coloc

    function = getattr(numba_coloc, name)
    kwargs = {"scale_max": 255} if name == "get_correlation_costes" else {}
    a = np.array([[0.1, 0.2, 0.4, 0.7], [0.3, 0.5, 0.8, 1.0]] * 4)
    masks = np.repeat(np.arange(1, 5), 2)[:, None] * np.ones((1, 4), dtype=np.int32)
    constant, with_nan = a.copy(), a.copy()
    constant[:2] = 0.1
    with_nan[3, 1] = np.nan
    firsts = [a, constant, a, with_nan, a]
    seconds = [a[:, ::-1].copy(), a[:, ::-1].copy(), 1 - a, a[::-1].copy(), a**2]
    expected = [
        record_warnings(function, f, s, masks, **kwargs)
        for f, s in zip(firsts, seconds)
    ]
    got, caught = record_warnings(function, firsts, seconds, [masks] * 5, **kwargs)
    assert caught == [w for _, ws in expected for w in ws]
    for item, (want, _) in zip(got, expected):
        assert_results_equal(item, want)


@pytest.mark.parametrize("scope", ["object", "image"])
@pytest.mark.parametrize("precision", ["float64", "input"])
def test_scope_and_precision_match_numpy(scope, precision):
    images = costes_images()
    parity(*images, scale_max=255, precision=precision, scope=scope)


# The compiled image-scope fit (precision="input", scope="image")


def compiled_scenes(shape=(24, 32)):
    random = np.random.default_rng(31)
    labels = random.integers(0, 5, shape).astype(np.int32)
    labels[labels == 2] = 0  # an absent label: 0/0 and its warning
    smooth = np.cumsum(np.cumsum(random.random(shape), 0), 1)
    smooth /= smooth.max()
    noise = random.random(shape)
    with_nan = noise.copy()
    with_nan[::5, ::3] = np.nan
    # Zero outside square objects, as after CellProfiler's MaskImage: the search
    # meets a constant background.
    blocks = np.zeros(shape, np.int32)
    for number, (y, x) in enumerate(np.ndindex(shape[0] // 12, shape[1] // 12), 1):
        blocks[12 * y : 12 * y + 8, 12 * x : 12 * x + 8] = number
    bright = (blocks > 0) * (0.05 + 0.9 * random.random(shape))
    dimmer = np.clip(bright + random.normal(0, 0.05, shape), 0, 1) * (blocks > 0)
    return {
        "correlated": (smooth, 0.7 * smooth + 0.3 * noise, labels),
        "anticorrelated": (smooth, 1 - smooth, labels),
        "integer grid": (random.integers(0, 9, shape) / 255, noise, labels),
        "pre-masked": (bright, dimmer, blocks),
        "nan pixels": (with_nan, smooth, labels),
        "constant": (np.full(shape, 0.5), smooth, labels),  # the reference decides
        "no objects": (smooth, noise, np.zeros_like(labels)),
    }


COMPILED = {"precision": "input", "scope": "image"}


@pytest.mark.parametrize("scene", list(compiled_scenes()))
def test_compiled_image_fit_matches_reference(scene, monkeypatch):
    """Single and batched on pool threads, for read-only float32, float64 and
    normalized uint16 inputs."""
    from cp_measure.primitives import parallel

    monkeypatch.setattr(parallel, "PIXELS_PER_WORKER", 1)
    first, second, labels = compiled_scenes()[scene]
    for dtype in (np.float32, np.float64, np.uint16):
        if dtype == np.uint16 and np.isnan(first).any():
            continue
        a, b = (
            np.rint(x * 4095).astype(dtype) if dtype == np.uint16 else x.astype(dtype)
            for x in (first, second)
        )
        for array in (a, b, labels):
            array.setflags(write=False)
        scale = 4095 if dtype == np.uint16 else 65535
        batch_parity([a, b], [b, a], [labels, labels], scale_max=scale, **COMPILED)
        batch_parity([a], [b], [labels], scale_max=scale, **COMPILED)


def test_compiled_image_fit_does_not_replay_the_reference(monkeypatch):
    scenes = compiled_scenes()
    first, second, labels = zip(scenes["correlated"], scenes["pre-masked"])
    args = (
        [x.astype(np.float32) for x in first],
        [x.astype(np.float32) for x in second],
        [labels[0], labels[1].astype(np.uint64)],
    )
    expected = record_warnings(
        ref.get_correlation_costes, *args, scale_max=65535, **COMPILED
    )
    forbid(monkeypatch, compat, "_thresholds")
    actual = record_warnings(numba_costes, *args, scale_max=65535, **COMPILED)
    assert actual[1] == expected[1]
    for got, want in zip(actual[0], expected[0]):
        assert_results_equal(got, want)


@pytest.mark.parametrize("case", ["big-endian", "buffer size"])
def test_compiled_image_fit_uses_the_callers_summation_order(case, monkeypatch):
    """Byte order (NumPy >= 2.3) and ``np.setbufsize`` (NumPy < 2.3) change how
    NumPy sums the regression; this scene's results depend on it."""
    from cp_measure.primitives import parallel

    monkeypatch.setattr(parallel, "PIXELS_PER_WORKER", 1)
    random = np.random.default_rng(1)
    first = random.random((1024, 1024))
    second = np.clip(0.6 * first + 0.4 * random.random(first.shape), 0, 1)
    first, second = first.astype(np.float32), second.astype(np.float32)
    labels = random.integers(0, 100, first.shape).astype(np.int32)
    if case == "big-endian":
        first, second = (a.astype(a.dtype.newbyteorder(">")) for a in (first, second))
    previous = np.setbufsize(4096 if case == "buffer size" else np.getbufsize())
    try:
        batch_parity(
            [first, second],
            [second, first],
            [labels, labels],
            scale_max=65535,
            **COMPILED,
        )
    finally:
        np.setbufsize(previous)


@pytest.mark.parametrize("policy", ["raise", "warn"])
def test_compiled_batch_respects_numpy_errstate(monkeypatch, policy):
    from cp_measure.primitives import parallel

    monkeypatch.setattr(parallel, "PIXELS_PER_WORKER", 1)
    monkeypatch.setattr(parallel, "_usable_cpus", lambda: 2)
    pixels = np.resize(np.array([1e-21, 2e-21, 5e-20, 1e-19], np.float32), (16, 16))
    labels = np.ones(pixels.shape, np.int32)
    args = ([pixels, pixels], [pixels, pixels], [labels, labels])
    with np.errstate(under=policy):
        if policy == "raise":
            for function in (ref.get_correlation_costes, numba_costes):
                with pytest.raises(FloatingPointError, match="underflow"):
                    function(*args, scale_max=255, **COMPILED)
        else:
            expected = batch_parity(*args, scale_max=255, **COMPILED)
            assert any("underflow" in message for _, message in expected[1])


@pytest.mark.parametrize(
    "policy", [{"all": "ignore"}, {"divide": "raise", "invalid": "raise"}]
)
def test_compiled_fit_stays_compiled_under_other_errstates(monkeypatch, policy):
    """Policies that ignore underflow keep the compiled search; the final 0/0 of
    an absent label follows the policy as in NumPy."""
    first, second, labels = compiled_scenes()["correlated"]
    args = (first.astype(np.float32), second.astype(np.float32), labels)
    with np.errstate(**policy):
        if "raise" in policy.values():
            with pytest.raises(FloatingPointError):
                ref.get_correlation_costes(*args, scale_max=65535, **COMPILED)
            forbid(monkeypatch, compat, "_thresholds")
            with pytest.raises(FloatingPointError):
                numba_costes(*args, scale_max=65535, **COMPILED)
        else:
            expected = record_warnings(
                ref.get_correlation_costes, *args, scale_max=65535, **COMPILED
            )
            forbid(monkeypatch, compat, "_thresholds")
            actual = record_warnings(numba_costes, *args, scale_max=65535, **COMPILED)
            assert actual[1] == expected[1]
            assert_results_equal(actual[0], expected[0])


def test_correlated_objects_match_numpy():
    """Correlated channels take the binned search, down to steps with at most two
    background pixels."""
    rng = np.random.default_rng(57127)
    masks = [np.zeros((24, 24), np.int32) for _ in range(2)]
    masks[0][2:10, 3:11] = 1
    masks[0][13:22, 12:23] = 2
    masks[1][4:17, 5:19] = 1
    first = [rng.random((24, 24)) for _ in masks]
    second = [0.65 * p + 0.35 * rng.random((24, 24)) for p in first]
    for item in zip(first, second, masks):
        parity(*item, scale_max=255)


def test_compat_label_count_uint64_boundary():
    from cp_measure.core.numba._costes import compat_label_count

    limit = int(np.iinfo(np.int64).max)
    assert compat_label_count(np.array([1, limit], dtype=np.uint64)) == limit
    with pytest.raises(ValueError, match="labels must fit in int64"):
        compat_label_count(np.array([1, limit + 1], dtype=np.uint64))
