from cp_measure._detect import HAS_NUMBA

try:
    from cp_measure._version import __version__
except ImportError:  # hatch-vcs writes the file when the package is built
    __version__ = "unknown"

_VALID_ACCELERATORS = (None, "numba")
_ACCELERATOR: str | None = "numba" if HAS_NUMBA else None


def set_accelerator(backend: str | None) -> None:
    """Select the backend used by ``featurize`` and the bulk getters: ``"numba"`` (the default when numba is installed) or ``None`` (NumPy/SciPy, the default otherwise)."""
    if backend not in _VALID_ACCELERATORS:
        raise ValueError(
            f"unknown accelerator {backend!r}; expected one of {_VALID_ACCELERATORS}"
        )
    if backend == "numba" and not HAS_NUMBA:
        raise RuntimeError(
            "accelerator 'numba' selected but numba is not installed; "
            "you can install it via `pip install cp_measure[numba]`"
        )
    global _ACCELERATOR
    _ACCELERATOR = backend
