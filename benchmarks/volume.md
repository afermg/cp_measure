# Multi-slice CPU measurements (#130)

On `11cfe75` all eight 3D core/correlation families already use some compiled work under `numba`. Size/shape is **hybrid**, not a Numba replacement for 3D regionprops. These are complete, sanitized, single-volume **family calls**, not featurizer throughput or isolated kernel speedups.

## Inventory and baseline

24 × 96 × 96 (Z,Y,X), 32 objects. Median of seven warm calls in ms. RSS columns are absolute warm process peaks in MiB (NumPy / Numba). JIT is seconds spent inside Numba compilation on the first call with an empty disk cache. See [raw samples](volume-runs.jsonl) for first-call wall time, cold RSS, warm RSS baseline and every repetition.

| Family       | Actual multi-slice path on main                                                                                                                                                                                      | NumPy ms | Numba ms | JIT s | Warm RSS MiB |
| ------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------: | -------: | ----: | -----------: |
| Intensity    | Foreground segment reductions/quantiles (#57, #159); skimage inner edges. #204's row runs/histograms are 2D only.                                                                                                    |    24.26 |     8.39 |  8.64 |     93 / 214 |
| Size/shape   | Numba row extremes/hull inclusion + SciPy QHull for convex volume/solidity (#161); regionprops moments, inertia, bbox, centroids and marching-cubes surface otherwise. #131 tests, #168 moment schema, not speedups. |   415.13 |    99.19 |  1.15 |     98 / 139 |
| Texture      | 13 spatial offsets, not four; quantization then compiled Haralick (#64, #160), 169 returned arrays.                                                                                                                  |   137.10 |    16.59 |  5.22 |     96 / 182 |
| Granularity  | Trilinear resampling, background subtraction, 3D erosion/reconstruction and readback (#162); not the original NumPy fallback.                                                                                        |   799.36 |     9.82 | 14.43 |    114 / 245 |
| Pearson      | Grouped voxel-pair reductions (#60, #163); no per-slice averaging.                                                                                                                                                   |     4.31 |     1.10 |  6.96 |     90 / 195 |
| Manders fold | Grouped thresholded voxel reductions; float32 input precision here.                                                                                                                                                  |     2.57 |     1.10 |  7.12 |     91 / 195 |
| RWC          | Per-object ranks over voxels, not per plane; default object scope.                                                                                                                                                   |     7.92 |     1.94 |  7.22 |     90 / 195 |
| Costes       | Compiled default Faster object-scope search (#62, #163); float64 precision, scale 255. Other modes/settings are not measured.                                                                                        |    17.58 |     5.99 | 19.21 |     90 / 261 |

Radial distribution, radial Zernikes, shape Zernikes and Feret have **no multi-slice measurement**. Their 2D/singleton-plane kernels and batch throughput are not 3D evidence. Size/shape also switches to planar semantics for Z=1. Multimask measurements use a separate, accelerator-independent registry (neighbors supports volumes; overlap documents 2D); excluded from these backend comparisons.

## Target: intensity inner edges

One warm cProfile trace attributed 36 of 66 ms on 48 × 192 × 192 to `find_boundaries` (5 of 10 ms on the small volume). The Numba change `eb25151` checks six in-bounds neighbours and emits a boolean mask directly. It leaves finite-value filtering, reduction order and all other measurements alone. All 21 returned arrays matched the previous skimage boundary path exactly on both volumes. Regressions also check thin axes, touching objects, excluded out-of-bounds neighbours, non-finite edge intensity and read-only strided labels.

| Large volume, 256 objects                     |      NumPy | Numba before |  Numba after |
| --------------------------------------------- | ---------: | -----------: | -----------: |
| Warm complete call (ms), profiling run        |      90.16 |        63.53 |        30.96 |
| Warm complete call (ms), independent repeat   |          — |        64.16 |        31.00 |
| Warm control, **edges disabled** (ms), repeat |     46.41¹ |        29.36 |        27.79 |
| First call wall / JIT (s), repeat             |  0.10 / 0¹ |  9.05 / 8.20 | 12.03 / 9.69 |
| Cold / warm process peak (MiB), repeat        | 202 / 136¹ |    366 / 260 |    360 / 252 |

¹ NumPy measured once per configuration. Large-volume warm improvement is **2.05–2.07× against main's Numba**, not against a 2D or disabled-edge baseline. The unchanged no-edge path varies by ~5% between builds. On the small volume separate before/after runs gave 8.39/8.32 and 13.59/4.50 ms: too variable to claim a stable small-volume ratio. Compilation and the larger Numba process footprint matter for one-shot use.

## Reproduce

Linux 6.18.57, AMD EPYC 9684X, Python 3.12.12, NumPy 1.26.4, SciPy 1.16.2, scikit-image 0.26.0, mahotas 1.4.18, Numba 0.65.1, llvmlite 0.47.0. Use the same benchmark script for both revisions, setting `PYTHONPATH` to the desired checkout's `src`. From the checkout containing the script:

```bash
export PYTHONPATH=/path/to/checkout/src
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1
for backend in numpy numba; do
  for family in intensity sizeshape texture granularity pearson manders_fold rwc costes; do
    taskset -c 16 python benchmarks/volume.py "$backend" "$family" --profile
  done
  taskset -c 64 python benchmarks/volume.py "$backend" intensity --large --profile
  taskset -c 64 python benchmarks/volume.py "$backend" intensity --large --no-edge
done
```

Each invocation makes deterministic int32 ellipsoid labels and normalized float32 random channels (seed 130); ellipsoids span 11 planes, both volumes use the same object sizes and foreground fraction. Defaults except texture 32 levels, granularity element size 3, Costes scale 255. Timing includes sanitation, preparation, reductions and result packing, excludes imports, registry construction, input generation and profiling. First call has a fresh process and private empty JIT cache; compilation time is Numba's compile event, not first minus warm. Peak RSS is Linux `ru_maxrss`: cold through the first call; warm in a single-threaded fork after warmup to reset the high-water mark. It includes inputs, imports (even NumPy workers import the Numba timer), and retained allocator/JIT state; not per-call allocated bytes. The second timing pass used the same CPU (64) sequentially for both revisions and no profiler; no-edge is a negative control. Shared machine, not an isolated CPU or a statistical population of biological volumes.

## Remaining gaps

- Size/shape's 117 ms profile included 57 ms convex volume and 37 ms `regionprops_table` (17 ms inertia including central moments). A separately tested fusion of object-local moments/geometry is worth investigating; do not replace QHull or marching cubes based on these aggregate times.
- Texture preparation took ~5 of 16 ms. Granularity's compiled 3D path dominates; the 2D shared-spectrum path is not evidence of multi-mask 3D acceleration. For fast correlation calls sanitation is already a substantial fraction. Profiles do not justify changing precision, quantization or rank semantics.
- Not measured: segmentation, I/O, complete featurization, sparse IDs, dense real tissue, batch/channel reuse, other dtypes or thread scaling. Check less regular and denser microscopy volumes before generalizing these results.
