# API reference

```{eval-rst}
.. currentmodule:: cp_measure

.. autosummary::
   :toctree: generated

   featurizer.make_featurizer_config
   featurizer.featurize
   set_accelerator
   examples.load_demo
   bulk.get_core_measurements
   bulk.get_core_measurements_3d
   bulk.get_correlation_measurements
   bulk.get_multimask_measurements
```

## Measurement functions

The functions below are the NumPy/SciPy implementation of each family. [Measurement functions](functions.md) shows how to call them.

```{eval-rst}
.. currentmodule:: cp_measure

.. autosummary::
   :toctree: generated

   core.measureobjectintensity.get_intensity
   core.measureobjectsizeshape.get_sizeshape
   core.measureobjectsizeshape.get_zernike
   core.measureobjectsizeshape.get_feret
   core.measuretexture.get_texture
   core.measuregranularity.get_granularity
   core.measureobjectintensitydistribution.get_radial_distribution
   core.measureobjectintensitydistribution.get_radial_zernikes
   core.measurecolocalization.get_correlation_pearson
   core.measurecolocalization.get_correlation_costes
   core.measurecolocalization.get_correlation_manders_fold
   core.measurecolocalization.get_correlation_rwc
   core.measurecolocalization.get_correlation_overlap
   multimask.measureobjectneighbors.measureobjectneighbors
```
