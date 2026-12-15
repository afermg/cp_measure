_VALID_ACCELERATORS = (None, "jax", "numba", "fastest")
_ACCELERATOR: str | None = None


def set_accelerator(backend: str | None) -> None:
    """Select the backend used by ``featurize`` and the bulk getters: ``None`` (NumPy/SciPy, the default) or ``"numba"``."""
    if backend not in _VALID_ACCELERATORS:
        raise ValueError(
            f"unknown accelerator {backend!r}; expected one of {_VALID_ACCELERATORS}"
        )
    global _ACCELERATOR
    _ACCELERATOR = backend
