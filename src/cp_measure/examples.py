"""
Convenience functions for tests and demos.
"""

import urllib.request
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy

# The URL points to the commit that added the file, so a release keeps working if the file moves.
_DEMO_URL = "https://raw.githubusercontent.com/afermg/cp_measure/67786828bf2387b19d44cf75b5e33a1fa7a67f07/docs/_static/cpm_demo_v1.npz"
_DEMO_TIMEOUT = 30  # seconds without a response before the download fails


def load_demo() -> tuple[numpy.ndarray, numpy.ndarray]:
    """Load the demo image, a 512 x 512 crop of a Cell Painting image.

    Returns ``(image, masks)`` in the shapes :func:`~cp_measure.featurizer.featurize`
    takes: ``image`` is ``(1, 3, 512, 512)`` with the channels DNA, ER and Mito, and
    ``masks`` is ``(1, 2, 512, 512)`` with the nucleus and cell masks. The first call
    downloads the file (1.2 MB) to ``~/.cache/cp_measure``.
    """
    path = Path.home() / ".cache" / "cp_measure" / "cpm_demo_v1.npz"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=path.parent) as staging:
            part = Path(staging) / path.name
            # read() without a size raises if the connection closes early.
            with urllib.request.urlopen(_DEMO_URL, timeout=_DEMO_TIMEOUT) as response:
                part.write_bytes(response.read())
            part.replace(path)
    with numpy.load(path) as demo:
        return demo["pixels"], numpy.stack([demo["nuclei"], demo["cells"]], axis=1)


def get_pixels(size: int = 789, seed: int = 42) -> numpy.ndarray:
    rng = numpy.random.default_rng(seed)
    random_pixels = rng.integers(low=0, high=10, size=(size, size))

    return random_pixels


def get_masks(size: int = 789, mask_width: int = 9) -> dict:
    full = numpy.ones(
        (size, size), dtype=numpy.uint16
    )  # A mask that covers the entire image
    empty = numpy.zeros_like(full)

    # A mask in the center
    center = empty.copy()
    center[mask_width : -mask_width - 1, mask_width : -mask_width - 1] = True

    # Everything but a mask in the center
    edges = (~center.astype(bool)).astype(numpy.uint16)

    # Only corners
    corner = empty.copy()
    corner[:mask_width, :mask_width] = True
    corners = [numpy.rot90(corner, k=i, axes=(0, 1)) for i in range(4)]

    # One pixel mask
    one = empty.copy()
    one[size // 2, size // 2] = True

    # Two pixels' mask
    two = one + numpy.roll(one, shift=1)

    # Two masks
    full_two_masks = full.copy()
    full_two_masks[size // 2 : -1, :] = 2

    return {
        "full": full,
        "full_2": full_two_masks,
        "center": center,
        "edges": edges,
        **{f"corner_{i}": corners[i] for i in range(4)},
        "one": one,
        "two": two,
    }
