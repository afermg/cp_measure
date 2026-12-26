# Scaling the featurizer

This page shows how `featurize` run time depends on how many fields you pass per call, how you tile them, how many cells they hold, and how many threads it gets, so you can choose how to call it on a large dataset. A field is one image of shape `(C, Y, X)`; a call passes a batch of fields as `(B, C, Y, X)`, see [the featurizer](featurizer.md).

```{image} _static/scaling.svg
:alt: Featurizer run time with the numba backend against fields per call, tile width, share of cells kept and threads.
:width: 100%
```

Each panel's y axis spans the same factor (25), so equal slopes mean equal fold changes.

- **Use [numba](backends.md).** NumPy takes 8 to 11 s per field. At 16 fields per call numba takes 0.09 s, 115 times faster; part of that comes from threads, but numba on one thread is still 18 times faster than NumPy.
- **Pass many fields per call (a).** The time per cell falls from 5.4 ms with one field per call to 0.69 ms with 16 and 0.40 ms with 64, because more fields keep more threads busy; per field it falls from 0.40 s to 0.088 s and 0.044 s. The first field holds only 74 cells, so part of the first step is density (panel c). With all 90 threads each field added about 42 MB of peak memory; memory follows the number of fields processed at once, so with fewer threads it grows less (261 MB for 96 fields on one thread).
- **Don't tile fields into small pieces (b).** Tiles cut cells at their edges, which changes their shape and intensity features, so keep whole fields where you can. Cutting the same 16 fields into 270 px tiles also takes twice as long (2.6 s against 1.4 s); 540 px tiles cost the same as whole fields. Stitching them into four 2,160 px mosaics is slower too (3.3 s), because 4 images can't keep the threads busy.
- **If you must tile, keep cells off the cut edges.** At the image border, cp_measure does what CellProfiler does: a cell that touches the border is measured as if it continued beyond it, so the border is neither an edge of the cell nor background. A tile edge inside the image is different, because zero padding or the cut puts background next to the cells there. That changes the edge intensities and the radial distribution of every cell touching that edge. So measure only the cells that are at least one pixel away from cut edges, and leave the cells at the image border as they are. Granularity uses pixels far from each cell, and zero padding changed it for cells anywhere in the tile in our tests, not only near the cut edges, so take granularity from whole fields or from tiles with the same real surroundings.
- **Expect sparse fields to cost more per cell (c).** Each field has a fixed cost, so with a tenth of the cells each cell costs 3.5 ms instead of 0.68 ms.
- **Most of the thread gain comes by 16 to 32 threads (d).** With 96 fields per call, the time per field falls from 0.57 s on one thread to 0.054 s on 16, 0.042 s on 32 and 0.037 s on 64; all 90 are no faster than 64. With 8 threads this machine takes 0.09 s per field. The thread pool works on one field per thread, so pass at least as many fields per call as you have threads. The gain from 32 to 64 threads (12%) comes from hyperthreads, since the node has 48 physical cores. See [Backends](backends.md) for setting the thread count.

How it was measured:

- Data: 99 fields of 1,080 x 1,080 pixels (wells r02c02 to r02c12, 9 fields each) from the Cell Painting Gallery ([cpg0016-jump](https://github.com/broadinstitute/cellpainting-gallery), plate BR00117035), channels DNA, ER and Mito, as float32 scaled to `[0, 1]`. Nuclei come from a watershed on the distance transform of an Otsu mask of DNA, cells from a watershed on ER seeded with the nuclei. A cell and its nucleus count as one cell.
- Settings: the featurizer defaults of commit `11cfe75` with `correlation_costes_params={"scale_max": 65535}`, numba backend. The defaults at that commit also computed the radial Zernikes and the advanced size and shape features, 623 columns in all, compared with 411 for the three-channel demo under the current defaults. Today both are off by default, and `radial_zernikes=True` with `sizeshape_params={"calculate_advanced": True}` turns them on. Unless a panel varies it, a call has 16 whole fields, all cells and all threads.
- Machine: 2 x Intel Xeon Gold 6248R with 90 CPUs allocated, Python 3.14.5, NumPy 2.5.5, numba 0.68.1, cp_measure commit `11cfe75`.
- Each run is a fresh process; compilation is excluded by a warm-up call. Times are the median of 3 runs. Peak memory is measured above the process's peak before the timed call, so it is a lower bound on what `featurize` adds.
- All numbers, including the NumPy runs, are in [scaling.csv](_static/scaling.csv).
