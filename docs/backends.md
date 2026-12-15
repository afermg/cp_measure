# Backends

cp_measure runs on NumPy/SciPy by default. The optional numba backend compiles the measurements and runs them on several threads, so it's faster on most workloads.

## Use numba

```bash
pip install "cp-measure[numba]"
```

Select the backend before you build a featurizer config or fetch bulk functions:

```python
from cp_measure import set_accelerator

set_accelerator("numba")
# ... make_featurizer_config(...), featurize(...)
set_accelerator(None)  # back to NumPy/SciPy
```

- The first call in a process compiles the kernels. Later calls reuse the compiled code, and numba caches it on disk between processes.
- Imports from `cp_measure.core` always use NumPy.

## Threads

The numba backend uses one thread per CPU the process may use. That is the process's CPU affinity, which Slurm and cgroups restrict, capped by `NUMBA_NUM_THREADS`. To use fewer threads, set `NUMBA_NUM_THREADS` before starting Python, or run the process on fewer CPUs.

## Where numba results differ from NumPy

The two backends compute the same features with the same names. A few values differ only by floating-point rounding:

| Case | Difference |
| --- | --- |
| Colocalization on float32 images | numba sums in float64, NumPy in float32, so values differ by about `1e-7` relative. The float64 sums are the more accurate. |
| Intensity quartiles of objects that contain both `-0.0` and `0.0` | A quartile, median or MAD of zero can differ in its sign. |
| Undefined Pearson, Manders or RWC values | Both return NaN, but numba does not emit NumPy's runtime warnings. |
| Granularity on a list of images with mixed dtypes | numba measures the batch at one common dtype; measure such images in separate calls. |
