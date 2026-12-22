"""Numba-accelerated backend.

Selected globally via ``cp_measure.set_accelerator("numba")``, or by importing an
implementation directly (``from cp_measure.core.numba.measuretexture import
get_texture``). Requires the optional ``numba`` extra; availability is gated by
``cp_measure._detect.HAS_NUMBA``.

Every family has a numba implementation. Most live in a module named after the
NumPy module they replace:

- ``measureobjectintensity`` -> ``get_intensity``
- ``measuretexture`` -> ``get_texture``
- ``measurecolocalization`` -> ``get_correlation_pearson`` /
  ``get_correlation_manders_fold`` / ``get_correlation_rwc`` /
  ``get_correlation_costes`` /
  ``get_correlation_overlap`` (direct API only, like the numpy backend)
- ``measuregranularity`` -> ``get_granularity``
- ``measureobjectsizeshape`` -> ``get_zernike``
- ``_sizeshape`` -> ``get_sizeshape`` and ``_feret`` -> ``get_feret`` (the other
  two ``measureobjectsizeshape`` families, each in its own module)
- ``measureobjectintensitydistribution`` -> ``get_radial_zernikes``,
  ``get_radial_distribution``

``cp_measure.bulk`` collects them into the numba registries. Nothing is
re-exported here: each implementation pulls in its own dependencies, and
importing one should not drag in the rest.
"""
