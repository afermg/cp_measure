# Glossary

```{glossary}
Object
  One labelled region in a mask, e.g. one nucleus. Each object gives one row of output.

Label image
  An integer array the size of the image. `0` is background and each object has its own positive ID.

Mask type
  One kind of object, e.g. nuclei or cells. The featurizer takes several mask types stacked on axis 1.

B, C, M, Z, Y, X
  Array axes: batch (images), channels, mask types, and the spatial axes. 2D inputs have no Z.

`is_3d`
  Featurizer argument that declares the inputs as volumes. cp_measure never guesses this from the shape.

Backend
  The implementation that computes the features: numba (the default when installed) or NumPy/SciPy. See [Backends](backends.md).

Legacy
  Options that restore older behavior: `legacy=True` gives CellProfiler 4.2.8's intensity percentiles, and `legacy_boundary=True` the strict Zernike boundary. See [Differences from CellProfiler 4.2.8](cellprofiler.md).

Costes
  A colocalization method that picks per-channel thresholds automatically, then reports Manders coefficients above them.

Manders coefficients
  The fraction of one channel's intensity that lies where the other channel is above its threshold.

RWC
  Rank-weighted colocalization: like Manders, but each pixel is weighted by how similar its intensity ranks are in the two channels.

Zernike moments
  Coefficients of an object's shape or intensity in a set of circular polynomials; they describe its form independent of rotation.

Granularity
  How an object's intensity is spread over structures of different sizes, measured by repeated morphological openings.
```
