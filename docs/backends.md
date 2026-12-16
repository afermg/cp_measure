# Backends

cp_measure has two backends. The numba backend compiles the measurements and runs them on several threads, so it's faster on most workloads. The NumPy/SciPy backend needs no compiler.

## Use numba

```bash
pip install "cp-measure[numba]"
```

When numba is installed, `featurize` and the bulk getters use it by default. Without numba, they use NumPy/SciPy. To switch backends, call `set_accelerator` before `featurize` or a bulk getter:

```python
from cp_measure import set_accelerator

set_accelerator(None)  # NumPy/SciPy
set_accelerator("numba")  # back to numba
```

If numba is installed but cannot be imported, the first call that selects its measurement functions raises the import error. To use NumPy/SciPy instead, call `set_accelerator(None)` before that call.

- The first call in a process compiles the kernels. Later calls reuse the compiled code, and numba caches it on disk between processes.
- Imports from the `cp_measure.core.measure*` modules always use NumPy.

## Threads

The numba backend uses up to one thread per CPU the process may use, and fewer for small batches. The usable CPUs are the process's CPU affinity, which Slurm and cgroups restrict, capped by `NUMBA_NUM_THREADS`. To use fewer threads, set `NUMBA_NUM_THREADS` before starting Python, or run the process on fewer CPUs.

## Where numba results differ from NumPy

The two backends compute the same features with the same names. The values in the table below can differ:

| Case                                                                                                      | Difference                                                                                                                                                                                  |
| --------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| float32 images, which includes integer images in the featurizer                                           | numba sums in float64, NumPy in float32, so colocalization differs by about `1e-7` relative and `Intensity_MassDisplacement` by up to about `1e-4`. The float64 sums are the more accurate. |
| Intensity quartiles of objects that contain both `-0.0` and `0.0`                                         | A quartile, median or MAD of zero can differ in its sign.                                                                                                                                   |
| Undefined Pearson, Manders or RWC values                                                                  | Both return NaN, but numba may not emit NumPy's runtime warnings.                                                                                                                           |
| Costes thresholds when the search is within rounding of a decision point or the subset is nearly constant | The numba search decides those steps itself, so a threshold can differ. Pass `scipy_ties=True` in the Costes params for results identical to NumPy.                                         |
| Granularity on a list of images with mixed dtypes                                                         | numba measures the batch at one common dtype; measure such images in separate calls.                                                                                                        |
