from cp_measure._detect import HAS_NUMBA

_VALID_ACCELERATORS = (None, "jax", "numba", "fastest")
_ACCELERATOR: str | None = "numba" if HAS_NUMBA else None


def set_accelerator(backend: str | None) -> None:
    """Select the backend used by ``featurize`` and the bulk getters: ``"numba"`` (the default when numba is installed) or ``None`` (NumPy/SciPy, the default otherwise)."""
    if backend not in _VALID_ACCELERATORS:
        raise ValueError(
            f"unknown accelerator {backend!r}; expected one of {_VALID_ACCELERATORS}"
        )
    global _ACCELERATOR
    _ACCELERATOR = backend
