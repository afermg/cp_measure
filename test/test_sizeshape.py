"""Size and shape on both backends: 2D against skimage regionprops, 3D against
analytic and exact rational references."""

import hashlib
from fractions import Fraction
from functools import partial
from itertools import product
from math import prod, sqrt

import numpy as np
import pytest
import scipy.ndimage
import skimage.measure
import skimage.segmentation
from conftest import assert_results_equal, record_warnings, requires_numba

import cp_measure
from cp_measure.bulk import get_core_measurements
from cp_measure.core.measureobjectsizeshape import get_sizeshape as get_sizeshape_numpy


@pytest.fixture
def sizeshape(accelerator):
    return partial(get_core_measurements()["sizeshape"], calculate_advanced=True)


@pytest.mark.parametrize("is_volume,count", [(False, 25), (True, 19)])
def test_default_columns(accelerator, is_volume, count):
    measure = get_core_measurements()["sizeshape"]
    masks = _objects() if is_volume else _scene("ring")
    default = measure(masks, None)
    expected = measure(masks, None, calculate_advanced=False, new_features=True)
    assert len(default) == count
    assert list(default) == list(expected)
    assert_results_equal(default, expected)


# -- 2D ----------------------------------------------------------------------


def _square_objects(size, n):
    masks = np.zeros((size, size), np.int32)
    step = size // n
    side = int(step * 0.7)
    for label, (a, b) in enumerate(product(range(n), repeat=2), 1):
        masks[a * step : a * step + side, b * step : b * step + side] = label
    return masks


def _disks(size, centers_radii):
    yy, xx = np.mgrid[:size, :size]
    masks = np.zeros((size, size), np.int32)
    for label, (cy, cx, r2) in enumerate(centers_radii, 1):
        masks[(yy - cy) ** 2 + (xx - cx) ** 2 < r2] = label
    return masks


def _scene(name):
    if name == "squares":
        return _square_objects(256, 4)
    if name == "disk":
        # Off-grid centroid: the central moments are near-total cancellations.
        return _disks(240, [(119.3, 121.7, 80**2)])
    if name == "irregular":
        rng = np.random.default_rng(0)
        centers = rng.integers(20, 108, size=(6, 2))
        return _disks(128, [(cy, cx, rng.integers(40, 160)) for cy, cx in centers])
    if name == "speckle":
        return np.random.default_rng(78).integers(0, 4, (40, 40), dtype=np.int32)
    if name == "noise":
        # No pixel shares a label with its row neighbours: every pixel is a run of its
        # own, every object is in fragments and touches every border.
        noise = np.random.default_rng(5).integers(1, 4, (24, 31))
        return (noise + 3 * (np.arange(31) % 2)).astype(np.int32)
    masks = np.zeros((64, 64), np.int32)
    if name == "edge_touching":
        masks[0:20, 0:20] = 1
        masks[44:64, 44:64] = 2
    elif name == "degenerate":
        masks[16, 16] = 1
        masks[5, 5:15] = 2
        masks[30:40, 8] = 3
        masks[20:28, 20:24] = 4
    elif name == "ring":
        masks[5:25, 5:25] = 1
        masks[10:20, 10:20] = 0  # Euler number 0
        masks[28:36, 28:36] = 2
    elif name == "holes":
        # A 1-px wall whose hole reaches the outside only diagonally (filled
        # with 8-connectivity), and a hole holding another object.
        masks[2:12, 2:12] = 1
        masks[3:11, 3:11] = 0
        masks[2, 2] = 0
        masks[20:34, 20:34] = 2
        masks[23:31, 23:31] = 0
        masks[25:29, 25:29] = 3
    elif name == "split":
        # Sparse labels. Label 3 is in three parts, with rows and columns of its box
        # that it does not touch and notches in the box's first and last row; label 7
        # is a ring open to one side (rows in two runs, no hole); label 9 has 60
        # pixels whose two middle radii differ.
        masks[4:9, 4:12] = 3
        masks[14:20, 6:9] = 3
        masks[14:20, 20:30] = 3
        masks[4, 6:8] = masks[19, 23:26] = 0
        masks[30:50, 30:50] = 7
        masks[34:46, 34:46] = 0
        masks[39:41, 46:50] = 0
        masks[55:60, 2:14] = 9
    elif name == "comb":
        # Label 1 is a comb of 1-px teeth of uneven length under a spine, with a bar
        # across the right nine: rows of up to 12 runs, seven holes above the bar (one
        # bent around a short tooth and holding label 3), open slots elsewhere, and
        # hull corners at tooth tips in rows of several runs. Label 2 is an off-grid
        # disk.
        masks[4, 4:49] = 1
        for k, length in enumerate([5, 8, 6, 12, 9, 4, 14, 38, 18, 33, 24, 26]):
            masks[4 : 4 + length, 4 + 4 * k] = 1
        masks[11, 16:49] = 1
        masks[_disks(64, [(50.3, 12.6, 90)]) > 0] = 2
        masks[6:9, 21:23] = 3
    elif name == "mixed":
        # A 1-px object, 1-px lines in three directions, an off-grid disk, an
        # L-shape and boxes touching every image border.
        masks = _disks(160, [(80.3, 79.6, 30**2)])
        masks[0:12, 0:40] = 2
        masks[150:160, 120:160] = 3
        masks[40:90, 150:160] = 4
        masks[20, 60] = 5
        masks[30, 50:100] = 6
        masks[115:155, 100] = 7
        for t in range(25):
            masks[120 + t, 40 + t] = 8
        masks[60:110, 0:6] = 9
        masks[104:110, 0:30] = 9
    return masks


# Columns taken exactly from regionprops, and those compared to round-off.
_EXACT = {
    "Area": "area",
    "BoundingBoxArea": "area_bbox",
    "ConvexArea": "area_convex",
    "FilledArea": "area_filled",
    "EulerNumber": "euler_number",
    "BoundingBoxMinimum_X": "bbox-1",
    "BoundingBoxMaximum_X": "bbox-3",
    "BoundingBoxMinimum_Y": "bbox-0",
    "BoundingBoxMaximum_Y": "bbox-2",
    **{
        f"SpatialMoment_{p}_{q}": f"moments-{p}-{q}" for p in range(3) for q in range(4)
    },
}
_CLOSE = {
    "Perimeter": "perimeter",
    "PerimeterCrofton": "perimeter_crofton",
    "Solidity": "solidity",
    "Extent": "extent",
    "EquivalentDiameter": "equivalent_diameter_area",
    "Center_X": "centroid-1",
    "Center_Y": "centroid-0",
    "MajorAxisLength": "axis_major_length",
    "MinorAxisLength": "axis_minor_length",
    "Eccentricity": "eccentricity",
    **{
        f"NormalizedMoment_{p}_{q}": f"moments_normalized-{p}-{q}"
        for p in range(4)
        for q in range(4)
    },
    **{f"HuMoment_{k}": f"moments_hu-{k}" for k in range(7)},
}
# Columns that cancel towards zero, compared relative to the size of each
# object's summed terms: the raw moment of the same order, or the largest
# inertia eigenvalue.
_CENTRAL = {
    f"CentralMoment_{p}_{q}": (f"moments_central-{p}-{q}", f"moments-{p}-{q}")
    for p in range(3)
    for q in range(4)
}
_INERTIA = {
    **{
        f"InertiaTensor_{i}_{j}": f"inertia_tensor-{i}-{j}"
        for i in (0, 1)
        for j in (0, 1)
    },
    **{f"InertiaTensorEigenvalues_{k}": f"inertia_tensor_eigvals-{k}" for k in (0, 1)},
}
_PROPERTIES = [
    "area", "area_bbox", "area_convex", "area_filled", "euler_number", "bbox",
    "perimeter", "perimeter_crofton", "solidity", "extent", "equivalent_diameter_area",
    "centroid", "axis_major_length", "axis_minor_length", "eccentricity", "orientation",
    "moments", "moments_central", "moments_normalized", "moments_hu",
    "inertia_tensor", "inertia_tensor_eigvals",
]  # fmt: skip


def _assert_matches_regionprops(got, masks, rtol=1e-12):
    ref = skimage.measure.regionprops_table(masks, properties=_PROPERTIES)
    for key, prop in _EXACT.items():
        np.testing.assert_array_equal(got[key], ref[prop], err_msg=key)
    for key, prop in _CLOSE.items():
        np.testing.assert_allclose(
            got[key], ref[prop], rtol=rtol, atol=rtol, equal_nan=True, err_msg=key
        )
    cancelling = {
        **_CENTRAL,
        **{key: (prop, "inertia_tensor_eigvals-0") for key, prop in _INERTIA.items()},
    }
    for key, (prop, magnitude) in cancelling.items():
        budget = rtol * np.maximum(np.abs(ref[magnitude]), 1.0)
        assert (np.abs(got[key] - ref[prop]) <= budget).all(), key
    # -90 and 90 degrees are the same orientation.
    difference = (got["Orientation"] - np.degrees(ref["orientation"]) + 90) % 180 - 90
    np.testing.assert_allclose(difference, 0, atol=1e-8, err_msg="Orientation")


_SCENES = ["squares", "disk", "edge_touching", "degenerate", "ring", "holes"]


_MORE_SCENES = ["irregular", "speckle", "noise", "split", "comb", "mixed", "empty"]


@pytest.mark.parametrize("scene", [*_SCENES, *_MORE_SCENES])
def test_2d_matches_regionprops(sizeshape, scene):
    masks = _scene(scene)
    _assert_matches_regionprops(sizeshape(masks, None), masks)


# Columns both backends take from integers or sum in the same order. The others differ
# by the order of a float sum (skimage's, BLAS's) and are compared with regionprops above.
_SAME_ON_BOTH_BACKENDS = [
    "Area", "BoundingBoxArea", "ConvexArea", "EquivalentDiameter", "Center_X",
    "Center_Y", "BoundingBoxMinimum_X", "BoundingBoxMaximum_X", "BoundingBoxMinimum_Y",
    "BoundingBoxMaximum_Y", "Extent", "Solidity", "EulerNumber", "MaximumRadius",
    "MeanRadius", "MedianRadius", "FilledArea",
]  # fmt: skip


def _serial_moments(mask, shift_r=0.0, shift_c=0.0):
    """``sum y**p * x**q`` over one object's box mask as plain serial float sums, in
    the order the numba backend keeps: x powers along a row, then weighted by the
    row's y powers and added over rows."""
    sums = np.zeros((4, 4))
    for r in np.flatnonzero(mask.any(axis=1)):
        x = np.flatnonzero(mask[r]) - shift_c
        row_sums = [np.cumsum(v)[-1] for v in (x**0, x, x * x, x * x * x)]
        y = r - shift_r
        for p, y_pow in enumerate((1.0, y, y * y, y * y * y)):
            for q in range(4):
                sums[p, q] += y_pow * row_sums[q]
    return sums


def _assert_serial_moments(got, masks):
    boxes = [box for box in scipy.ndimage.find_objects(masks) if box is not None]
    for i, (label, box) in enumerate(zip(np.unique(masks[masks > 0]), boxes)):
        mask = masks[box] == label
        raw = _serial_moments(mask)
        central = _serial_moments(mask, raw[1, 0] / raw[0, 0], raw[0, 1] / raw[0, 0])
        for p, q in product(range(3), range(4)):
            assert got[f"SpatialMoment_{p}_{q}"][i] == raw[p, q], (label, p, q)
            assert got[f"CentralMoment_{p}_{q}"][i] == central[p, q], (label, p, q)


def _crofton(masks, coefficients):
    """skimage's ``perimeter_crofton`` of every object: its histogram of 2x2 pixel
    configurations, weighted in one matrix product over all objects as the numba backend
    does, because the last digits of that product are the BLAS's."""
    boxes = [box for box in scipy.ndimage.find_objects(masks) if box is not None]
    histograms = [
        np.bincount(
            scipy.ndimage.convolve(
                np.pad(masks[box] == label, 1).astype(np.int64),
                [[0, 0, 0], [0, 1, 4], [0, 2, 8]],
                mode="constant",
            ).ravel(),
            minlength=16,
        )
        for label, box in zip(np.unique(masks[masks > 0]), boxes)
    ]
    return np.reshape(histograms, (-1, 16)) @ coefficients


@requires_numba
@pytest.mark.parametrize("scene", [*_SCENES, *_MORE_SCENES])
def test_numba_2d_matches_numpy_exactly(scene):
    """The numba backend measures each object from its row runs. What the NumPy backend
    measures exactly must come out bit for bit, the moments as serial sums and the
    Crofton perimeter as the product of an independent histogram."""
    from cp_measure.core.numba._sizeshape import _CROFTON_COEFS_4

    masks = _scene(scene)
    contiguous = skimage.segmentation.relabel_sequential(masks)[0]
    expected = get_sizeshape_numpy(contiguous, None)
    cp_measure.set_accelerator("numba")
    measure = get_core_measurements(sanitize=False)["sizeshape"]
    got = measure(masks, None, calculate_advanced=True)
    assert_results_equal(
        {key: got[key] for key in _SAME_ON_BOTH_BACKENDS},
        {key: expected[key] for key in _SAME_ON_BOTH_BACKENDS},
    )
    _assert_serial_moments(got, masks)
    np.testing.assert_array_equal(
        got["PerimeterCrofton"], _crofton(masks, _CROFTON_COEFS_4)
    )
    default = measure(masks, None)
    assert_results_equal(default, {key: got[key] for key in default})


# The numba 2D outputs for the "comb" scene, recorded from v0.5.0 (2491844): a digest of
# the columns' bytes with and without the advanced features, and the perimeter columns
# as hex floats, so that a failure names a value. Perimeter, FormFactor and Compactness
# are otherwise only compared with regionprops to 1e-12; this holds them exactly.
# Columns whose last digits belong to the platform are not in the digest: libm's pow
# and arctan2 (EquivalentDiameter, Orientation, normalized and Hu moments) and the BLAS
# product of PerimeterCrofton, which the test above holds exactly.
_PLATFORM_COLUMNS = (
    "EquivalentDiameter", "Orientation", "NormalizedMoment_", "HuMoment_",
    "PerimeterCrofton",
)  # fmt: skip
_V050_DIGESTS = {
    False: "637be737c0fd76f923d5dfc273ade2618702664649300c8ea68ea976319c6ab6",
    True: "378caf42020c08d25454bd7de627e93350edf8c67580fdf9c07db659e86cbe56",
}
_V050_PERIMETERS = {
    "Perimeter": ["0x1.e65af78026cdcp+7", "0x1.e2463000f855cp+5", "0x1.8000000000000p+2"],
    "FormFactor": ["0x1.bbe85a095a549p-5", "0x1.f340d526601c6p-1", "0x1.0c152382d7365p+1"],
    "Compactness": ["0x1.2744c588f7cebp+4", "0x1.06893d9d035bcp+0", "0x1.e8ec8a4aeacc4p-2"],
}  # fmt: skip


@requires_numba
@pytest.mark.parametrize("advanced", [False, True])
def test_numba_2d_keeps_v050_bits(advanced):
    cp_measure.set_accelerator("numba")
    measure = get_core_measurements(sanitize=False)["sizeshape"]
    got = measure(_scene("comb"), None, calculate_advanced=advanced)
    for key, values in _V050_PERIMETERS.items():
        assert [value.hex() for value in got[key]] == values, key
    columns = [key for key in sorted(got) if not key.startswith(_PLATFORM_COLUMNS)]
    digest = hashlib.sha256(b"".join(got[key].tobytes() for key in columns))
    assert digest.hexdigest() == _V050_DIGESTS[advanced]


def test_orientation_at_90_degrees(sizeshape):
    # Ellipses whose axes are exactly vertical, with cancellation-sensitive
    # CentralMoment_2_3.
    rng = np.random.default_rng(20261020)
    size, n = 1024, 128
    yy, xx = np.mgrid[:size, :size]
    masks = np.zeros((size, size), np.int32)
    cols = int(np.ceil(np.sqrt(n)))
    rows = int(np.ceil(n / cols))
    for k in range(n):
        r, c = divmod(k, cols)
        cy = (r + 0.5) * size / rows + (0.5 if k % 3 == 0 else 0)
        cx = (c + 0.5) * size / cols + (0.5 if k % 3 == 0 else 0)
        a = (0.27 + 0.06 * rng.random()) * size / rows
        b = (0.27 + 0.06 * rng.random()) * size / cols
        masks[((yy - cy) / a) ** 2 + ((xx - cx) / b) ** 2 <= 1] = k + 1
    got = sizeshape(masks, None)
    assert np.any(np.abs(got["Orientation"]) == 90)
    _assert_matches_regionprops(got, masks)


def test_axes_of_thin_lines_are_never_nan(sizeshape):
    # Round-off can push a 1-px line's minor eigenvalue below zero; it is clipped
    # to 0 as in skimage, so the minor axis and eccentricity stay defined.
    rng = np.random.default_rng(1)
    for _ in range(50):
        masks = np.zeros((40, 40), np.int32)
        r0, c0 = rng.integers(2, 18, 2)
        length = int(rng.integers(6, 18))
        dr, dc = rng.integers(-2, 3, 2)
        for t in range(length):
            r, c = r0 + t * dr, c0 + t * dc
            if 0 <= r < 40 and 0 <= c < 40:
                masks[r, c] = 1
        if masks.max() == 0:
            continue
        got = sizeshape(masks, None)
        ref = skimage.measure.regionprops_table(
            masks, properties=["axis_minor_length", "eccentricity"]
        )
        # skimage reports a zero-width minor axis as float noise (~1e-7).
        for key, prop in [
            ("MinorAxisLength", "axis_minor_length"),
            ("Eccentricity", "eccentricity"),
        ]:
            assert not np.isnan(got[key]).any()
            np.testing.assert_allclose(got[key], ref[prop], rtol=1e-12, atol=1e-6)


# Features of the 0.1.19 release (2D, all options on). Order is not part of the
# schema, the set is: a new feature is a deliberate addition here.
_RELEASE_KEYS = {
    "Area", "BoundingBoxArea", "ConvexArea", "EquivalentDiameter", "Perimeter",
    "MajorAxisLength", "MinorAxisLength", "Eccentricity", "Orientation",
    "Center_X", "Center_Y", "BoundingBoxMinimum_X", "BoundingBoxMaximum_X",
    "BoundingBoxMinimum_Y", "BoundingBoxMaximum_Y", "FormFactor", "Extent",
    "Solidity", "Compactness", "EulerNumber", "MaximumRadius", "MeanRadius",
    "MedianRadius", "FilledArea", "PerimeterCrofton",
    *[f"SpatialMoment_{p}_{q}" for p in range(3) for q in range(4)],
    *[f"CentralMoment_{p}_{q}" for p in range(3) for q in range(4)],
    *[f"NormalizedMoment_{p}_{q}" for p in range(4) for q in range(4)],
    *[f"HuMoment_{k}" for k in range(7)],
    *[f"InertiaTensor_{i}_{j}" for i in range(2) for j in range(2)],
    "InertiaTensorEigenvalues_0", "InertiaTensorEigenvalues_1",
}  # fmt: skip


def test_feature_set_matches_release(sizeshape):
    keys = set(sizeshape(_scene("ring"), None))
    assert keys == _RELEASE_KEYS, {
        "missing": sorted(_RELEASE_KEYS - keys),
        "unexpected": sorted(keys - _RELEASE_KEYS),
    }


@pytest.mark.parametrize("advanced,new", [(False, False), (False, True), (True, False)])
def test_options_only_select_columns(sizeshape, advanced, new):
    masks = _scene("holes")
    pixels = np.random.default_rng(0).random(masks.shape)
    full = sizeshape(masks, pixels)
    kwargs = dict(calculate_advanced=advanced, new_features=new)
    got = sizeshape(masks, pixels, **kwargs)
    assert list(got) == list(get_sizeshape_numpy(masks, pixels, **kwargs))
    assert set(got) < set(full)
    assert_results_equal(got, {key: full[key] for key in got})


@pytest.mark.parametrize(
    "dtype,layout",
    [
        (np.uint8, "C"),
        (np.uint16, "C"),
        (np.uint32, "C"),
        (np.int64, "C"),
        (np.uint64, "F"),
        (np.int32, "strided"),
    ],
)
def test_label_dtype_and_layout(accelerator, dtype, layout):
    sizeshape = get_core_measurements(sanitize=False)["sizeshape"]
    masks = _square_objects(240, 15)  # int32; labels above 127 need a uint8's top bit
    expected = sizeshape(np.ascontiguousarray(masks[::-1, ::-1]), None)
    if layout == "strided":
        masks = masks.astype(dtype)[::-1, ::-1]
    else:
        masks = masks[::-1, ::-1].astype(dtype, order=layout)
    masks.flags.writeable = False
    assert_results_equal(sizeshape(masks, None), expected)


def test_numpy_moment_stacks_are_bounded(monkeypatch):
    """One large object among small ones must not pad every object to its box
    (3.5 GiB for 400 objects in a 1080 x 1080 image). The split stacks give the
    single stack's moments."""
    from cp_measure.primitives import _moments

    masks = np.zeros((120, 120), np.int32)
    for k, (row, col) in enumerate(product(range(10, 110, 12), repeat=2), 1):
        masks[row : row + 6, col : col + 4 + k % 3] = k
    masks[2, 2:118] = masks[2:118, 2] = k + 1  # thin, but its box is the image
    expected = get_sizeshape_numpy(masks, None, calculate_advanced=True)
    monkeypatch.setattr(_moments, "_STACK_ELEMENTS", 20_000)
    boxes = scipy.ndimage.find_objects(masks)
    heights, widths = np.array([[s.stop - s.start for s in box] for box in boxes]).T
    chunks = _moments._stack_chunks(heights, widths)
    assert len(chunks) > 1 and sorted(np.concatenate(chunks)) == list(range(k + 1))
    got = get_sizeshape_numpy(masks, None, calculate_advanced=True)
    assert_results_equal(got, expected, rtol=1e-12, atol=1e-9)


@requires_numba
def test_numba_rejects_negative_labels():
    cp_measure.set_accelerator("numba")
    masks = _scene("ring")
    masks[0, 0] = -1
    with pytest.raises(ValueError, match="no negative elements"):
        get_core_measurements(sanitize=False)["sizeshape"](masks, None)


@pytest.mark.parametrize("shape", [(2, 1, 40), (2, 40, 1)])
def test_thin_volumes_are_measured_in_3d(sizeshape, shape):
    # Only a singleton Z is read as 2D. A thin multi-slice volume is a 3D object
    # with the surface area it has inside a larger volume.
    masks = np.ones(shape, dtype=np.int32)
    got = sizeshape(masks, None)
    np.testing.assert_array_equal(got["Volume"], [80])
    np.testing.assert_array_equal(
        got["SurfaceArea"], sizeshape(np.pad(masks, 2), None)["SurfaceArea"]
    )


# -- 3D ----------------------------------------------------------------------
# Geometry uses rtol=1e-6, atol=1e-8; counts and topology are exact. Raw and
# central moments of order k are compared in object-local units, divided by
# N**(1 + k/3), so neither a fixed pixel**k budget nor a large object hides
# errors in a small one.


def _moment_scale(key, count):
    if key.startswith(("SpatialMoment_", "CentralMoment_")):
        order = sum(map(int, key.split("_")[1:]))
        return count ** (1 + order / 3)
    return 1.0


def _assert_result(actual, expected):
    assert list(actual) == list(expected)
    counts = {"Volume", "BoundingBoxVolume", "FilledArea", "ConvexArea", "EulerNumber"}
    for key, reference in expected.items():
        values = actual[key]
        assert values.shape == reference.shape, key
        assert values.dtype == reference.dtype, key
        for pattern in (np.isnan, np.isposinf, np.isneginf):
            np.testing.assert_array_equal(
                pattern(values), pattern(reference), err_msg=key
            )
        if key in counts or np.issubdtype(reference.dtype, np.integer):
            np.testing.assert_array_equal(values, reference, err_msg=key)
        elif "Moment_" in key:
            scale = _moment_scale(key, expected["Volume"])
            np.testing.assert_allclose(
                values / scale,
                reference / scale,
                rtol=1e-7,
                atol=1e-12,
                equal_nan=True,
                err_msg=key,
            )
        else:
            np.testing.assert_allclose(
                values, reference, rtol=1e-6, atol=1e-8, equal_nan=True, err_msg=key
            )


def _objects():
    masks = np.zeros((14, 20, 26), dtype=np.int32)
    masks[2:6, 2:8, 3:11] = 91
    masks[2, 2:4, 3:5] = 0  # Asymmetry and non-integer centroid.
    masks[8:11, 12:16, 17:22] = 7
    masks[10, 15, 21] = 0
    return masks


def _exact_moments(mask):
    """Python integers/Fraction, not regionprops or NumPy moment reductions."""
    points = [tuple(map(int, row)) for row in np.argwhere(mask)]
    origin = [min(p[d] for p in points) for d in range(3)]
    points = [tuple(p[d] - origin[d] for d in range(3)) for p in points]
    n = len(points)
    sums = [sum(p[d] for p in points) for d in range(3)]
    raw, central = {}, {}
    for powers in product(range(4), repeat=3):
        raw[powers] = sum(prod(p[d] ** powers[d] for d in range(3)) for p in points)
        numerator = sum(
            prod((n * p[d] - sums[d]) ** powers[d] for d in range(3)) for p in points
        )
        central[powers] = Fraction(numerator, n ** sum(powers))
    return n, raw, central


def test_cuboid_geometry(sizeshape):
    masks = np.zeros((9, 12, 15), dtype=np.int32)
    masks[2:6, 3:9, 4:12] = 1
    got = sizeshape(masks, None)
    n = 4 * 6 * 8
    for key in ("Volume", "BoundingBoxVolume", "FilledArea", "ConvexArea"):
        np.testing.assert_array_equal(got[key], [n])
    for axis, low, length in zip("ZYX", (2, 3, 4), (4, 6, 8)):
        np.testing.assert_array_equal(got[f"Center_{axis}"], [low + (length - 1) / 2])
        np.testing.assert_array_equal(got[f"BoundingBoxMinimum_{axis}"], [low])
        np.testing.assert_array_equal(got[f"BoundingBoxMaximum_{axis}"], [low + length])
    variance = [(length**2 - 1) / 12 for length in (4, 6, 8)]
    diagonal = [sum(variance) - value for value in variance]
    for i, j in product(range(3), repeat=2):
        np.testing.assert_allclose(
            got[f"InertiaTensor_{i}_{j}"],
            [diagonal[i] if i == j else 0],
            rtol=1e-6,
            atol=1e-8,
        )
    for i, value in enumerate(sorted(diagonal, reverse=True)):
        np.testing.assert_allclose(
            got[f"InertiaTensorEigenvalues_{i}"], [value], rtol=1e-6, atol=1e-8
        )
    for key, value in {
        "Extent": 1,
        "Solidity": 1,
        "EquivalentDiameter": (6 * n / np.pi) ** (1 / 3),
        "MajorAxisLength": sqrt(20 * max(variance)),
        "MinorAxisLength": sqrt(20 * min(variance)),
    }.items():
        np.testing.assert_allclose(got[key], [value], rtol=1e-6, atol=1e-8, err_msg=key)


def test_moments_against_exact_voxel_sums(sizeshape):
    masks = _objects()
    got = sizeshape(masks, None)
    # The full 4x4x4 set of orders is exported for each moment family.
    assert {key for key in got if "Moment_" in key} == {
        f"{prefix}Moment_{p}_{q}_{r}"
        for prefix in ("Spatial", "Central", "Normalized")
        for p, q, r in product(range(4), repeat=3)
    }
    for index, label in enumerate((7, 91)):
        n, raw, central = _exact_moments(masks == label)
        np.testing.assert_array_equal(got["Volume"][index], n)
        for key, values in got.items():
            if "Moment_" not in key:
                continue
            powers = tuple(map(int, key.split("_")[1:]))
            order = sum(powers)
            if key.startswith("Normalized") and order < 2:
                assert np.isnan(values[index]), key
                continue
            if key.startswith("Spatial"):
                reference = float(raw[powers])
            else:
                reference = float(central[powers])
                if key.startswith("Normalized"):
                    reference /= n ** (1 + order / 3)
            scale = _moment_scale(key, n)
            np.testing.assert_allclose(
                values[index] / scale,
                reference / scale,
                rtol=1e-7,
                atol=1e-12,
                err_msg=f"{label}: {key}",
            )


def test_3d_moment_columns_keep_their_order(sizeshape):
    keys = [k for k in sizeshape(_objects(), None) if "Moment_" in k or "Inertia" in k]
    assert len(keys) == 204
    assert keys[:2] == ["SpatialMoment_0_0_0", "SpatialMoment_0_0_1"]
    assert keys[63:65] == ["SpatialMoment_3_3_3", "CentralMoment_0_0_0"]
    assert keys[-4:] == [
        "InertiaTensor_2_2",
        "InertiaTensorEigenvalues_0",
        "InertiaTensorEigenvalues_1",
        "InertiaTensorEigenvalues_2",
    ]


def test_translation_layout_labels_and_immutability(sizeshape):
    # Sparse, reversed IDs: output order is label order, not raster order.
    masks = _objects()
    pixels = np.arange(masks.size, dtype=float).reshape(masks.shape)
    original, original_pixels = masks.copy(), pixels.copy()
    masks.flags.writeable = False
    pixels.flags.writeable = False
    got = sizeshape(masks, pixels)
    shift = (3, 2, 4)
    moved = np.asfortranarray(np.pad(masks, tuple((s, 1) for s in shift)))
    expected = {key: values.copy() for key, values in got.items()}
    for axis, delta in zip("ZYX", shift):
        for prefix in ("Center", "BoundingBoxMinimum", "BoundingBoxMaximum"):
            expected[f"{prefix}_{axis}"] += delta
    for layout in (moved, moved[:, :, ::-1].copy()[:, :, ::-1]):
        layout.flags.writeable = False
        _assert_result(sizeshape(layout, None), expected)
    for index, label in enumerate((7, 91)):
        isolated = sizeshape((masks == label).astype(np.int32), None)
        _assert_result(
            isolated, {key: value[index : index + 1] for key, value in got.items()}
        )
    np.testing.assert_array_equal(masks, original)
    np.testing.assert_array_equal(pixels, original_pixels)


@pytest.mark.parametrize(
    "kind,euler", [("solid", 1), ("cavity", 2), ("tunnel", 0), ("disconnected", 2)]
)
def test_integer_topology(sizeshape, kind, euler):
    masks = np.zeros((12, 12, 12), dtype=np.int32)
    masks[2:8, 2:8, 2:8] = 1
    if kind == "cavity":
        masks[4:6, 4:6, 4:6] = 0
    elif kind == "tunnel":
        masks[2:8, 4:6, 4:6] = 0
    elif kind == "disconnected":
        masks[:] = 0
        masks[2:5, 2:5, 2:5] = 1
        masks[7:10, 7:10, 7:10] = 1
    got = sizeshape(masks, None)
    assert got["EulerNumber"].dtype == np.int64
    np.testing.assert_array_equal(got["EulerNumber"], [euler])
    np.testing.assert_array_equal(got["Volume"], [np.count_nonzero(masks)])
    if kind == "cavity":
        np.testing.assert_array_equal(got["FilledArea"], [6**3])


@pytest.mark.parametrize("lengths", [(1, 1, 1), (4, 6, 8)])
def test_surface_area_spacing_convention(sizeshape, lengths):
    # The level=0 surface of a box of voxel centres: six offset faces, twelve
    # bevelled edges and eight triangular corners. A single voxel has only the
    # corners (an octahedron), not the six faces of a unit cube.
    masks = np.zeros(tuple(n + 4 for n in lengths), dtype=np.int32)
    masks[tuple(slice(2, n + 2) for n in lengths)] = 1
    unit = sizeshape(masks, None)
    pairs = ((0, 1), (0, 2), (1, 2))
    for spacing in [(1, 1, 1), (2, 2, 2), (2, 1, 0.5), (0.5, 1, 2)]:
        edges = [(n - 1) * s for n, s in zip(lengths, spacing)]
        faces = 2 * sum(edges[i] * edges[j] for i, j in pairs)
        bevels = 4 * sum(
            edges[i] * sqrt(sum(spacing[j] ** 2 for j in range(3) if j != i))
            for i in range(3)
        )
        corners = 4 * sqrt(sum(spacing[i] ** 2 * spacing[j] ** 2 for i, j in pairs))
        got = sizeshape(masks, None, spacing=spacing)
        np.testing.assert_allclose(
            got["SurfaceArea"], [faces + bevels + corners], rtol=1e-6, atol=1e-8
        )
        # Only SurfaceArea uses spacing; other features are in voxels.
        _assert_result({**got, "SurfaceArea": unit["SurfaceArea"]}, unit)


def test_surface_area_is_closed_at_volume_faces(sizeshape):
    # A cuboid has one surface area wherever it lies, also when it fills the
    # volume. CellProfiler's surface is open where the object touches a face.
    lengths = (4, 6, 8)
    interior = np.zeros((9, 12, 15), dtype=np.int32)
    interior[2:6, 3:9, 4:12] = 1
    touching = np.zeros_like(interior)
    touching[0:4, 3:9, 4:12] = 1
    filling = np.ones(lengths, dtype=np.int32)
    closed = sizeshape(interior, None)["SurfaceArea"]
    for masks in (touching, filling):
        np.testing.assert_array_equal(sizeshape(masks, None)["SurfaceArea"], closed)
    np.testing.assert_array_equal(
        sizeshape(interior, None, border_surface_policy="open")["SurfaceArea"], closed
    )
    # The open surface lacks the face at z=0 with its four bevels and four corners.
    _, y, x = (n - 1 for n in lengths)
    missing = y * x + 2 * (y + x) * sqrt(2) + 2 * sqrt(3)
    np.testing.assert_allclose(
        sizeshape(touching, None, border_surface_policy="open")["SurfaceArea"],
        closed - missing,
        rtol=1e-6,
    )
    with pytest.raises(ValueError, match="Surface level"):
        sizeshape(filling, None, border_surface_policy="open")
    with pytest.raises(ValueError, match="border_surface_policy"):
        sizeshape(interior, None, border_surface_policy="cellprofiler")


@pytest.mark.parametrize(
    "advanced,new,count",
    [(False, False, 17), (False, True, 19), (True, False, 18), (True, True, 224)],
)
def test_empty_and_option_schemas_3d(sizeshape, advanced, new, count):
    masks = _objects()
    kwargs = dict(calculate_advanced=advanced, new_features=new)
    filled = sizeshape(masks, None, **kwargs)
    empty = sizeshape(np.zeros_like(masks), None, **kwargs)
    full = sizeshape(masks, None)
    assert_results_equal(filled, {key: full[key] for key in filled})
    assert len(filled) == count
    assert list(empty) == list(filled)
    assert "Volume" in filled and "Area" not in filled
    for key in filled:
        integer = key == "EulerNumber" or key.startswith("BoundingBoxM")
        assert filled[key].shape == (2,)
        assert empty[key].shape == (0,)
        assert filled[key].dtype == empty[key].dtype == (np.int64 if integer else float)


def test_3d_convex_volume_matches_skimage(sizeshape):
    # Objects without a 3D hull (one voxel, a plate, a line, a tilted plate) have
    # an undefined ConvexArea and Solidity, without a division warning. The others,
    # also those cut by the border, match skimage.
    masks = np.zeros((12, 20, 24), np.int32)
    masks[5, 5, 5] = 1
    masks[1, 2:8, 10:20] = 2
    masks[3:11, 12, 3] = 3
    for step in range(4):
        masks[3:6, 14 + step, 8 + step] = 4
    masks[0:4, 15:20, 0:6] = 5
    masks[6:12, 14:20, 16:24] = 6
    masks[6:11, 2:8, 10:17][np.random.default_rng(1).random((5, 6, 7)) < 0.6] = 7
    got, caught = record_warnings(sizeshape, masks, None)
    assert not [w for w in caught if issubclass(w[0], RuntimeWarning)]
    with pytest.warns(UserWarning):
        ref = skimage.measure.regionprops_table(
            masks, properties=["area_convex", "solidity"]
        )
    for key, reference in (("ConvexArea", "area_convex"), ("Solidity", "solidity")):
        assert np.isnan(got[key][:4]).all(), key
        np.testing.assert_array_equal(got[key][4:], ref[reference][4:], err_msg=key)
