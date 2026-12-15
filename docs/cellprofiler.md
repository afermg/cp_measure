# Differences from CellProfiler 4.2.8

The page lists the known cases where cp_measure and CellProfiler 4.2.8 give different values or columns, and the option that restores CellProfiler's behavior where one exists.

You need it only when you compare or combine cp_measure output with CellProfiler output, e.g. JUMP profiles. If all your profiles come from cp_measure, keep the defaults and scale your images as described in [Inputs](#inputs). Don't mix columns from the two tools in one profile.

The default module settings are the same in both tools: texture scale 3 with 256 grey levels, granularity 0.25, 0.25, 10 and 16, radial distribution 4 bins up to radius 100, Zernike degree 9, Costes "Faster" search, and a 15% threshold for Manders, RWC and Costes.

| Family | Checked against | Agreement with the options below |
| --- | --- | --- |
| Intensity | CellProfiler's code, transcribed, on current NumPy | 1e-12 |
| Size and shape, Feret, shape Zernikes | CellProfiler's code with scikit-image 0.18.3 and centrosome | rtol 1e-9 |
| Texture | CellProfiler's code, transcribed | Identical for float input |
| Granularity | Output of CellProfiler 4.2.8 ([test](https://github.com/afermg/cp_measure/blob/main/test/test_granularity.py)) | Within the test's tolerance |
| Radial distribution | Output of CellProfiler 4.2.8 ([test](https://github.com/afermg/cp_measure/blob/main/test/test_radial_cp428.py)) | Identical |
| Manders, RWC | Output of CellProfiler 4.2.8 on threshold and rank edge cases ([test](https://github.com/afermg/cp_measure/blob/main/test/test_colocalization.py)) | Identical |
| Costes | CellProfiler's threshold search only, not the whole module | Not compared end to end |
| Pearson, radial Zernikes, neighbors | CellProfiler's formulas on edge cases only | Not compared on real images |

## Inputs

Integer images are the most common mistake: cp_measure measures them without rescaling and without a warning, so intensity and texture values come out wrong. Scale them first, e.g. `pixels.astype(np.float32) / np.float32(65535)`.

| Case | CellProfiler 4.2.8 | cp_measure | To match CellProfiler |
| --- | --- | --- | --- |
| Image scaling | Converts every image to float32 in `[0, 1]` when it loads it, dividing by the bit depth from the file metadata (e.g. 4095 for 12-bit data stored as 16-bit), by the dtype maximum, or by a manual value. | Measures the values it gets, in the dtype it gets. Keeping float64 changes a few features slightly, e.g. up to 1e-4 relative in `Intensity_MassDisplacement` and up to 4e-3 in Costes. | Pass float32 images scaled the way CellProfiler loaded them, e.g. `pixels.astype(np.float32) / np.float32(65535)` for 16-bit data, or 4095 if the file metadata declares 12 bits. Set Costes `scale_max` to the same divisor; float images without it raise `ValueError`. |
| Integer images | Never measures integer pixels. | Doesn't rescale them. Intensity values come out multiplied by the scale, texture quantizes uint16 by keeping the top 8 bits, and Costes assumes the dtype maximum (65535 for uint16, even for 12-bit data). | Scale them as in the row above. |
| Image mask (MaskImage, Crop) | Leaves pixels outside the image mask out of intensity, texture, granularity, colocalization and radial Zernike measurements. | Has no image mask argument. | Intensity: set pixels outside the mask to NaN, which reproduces CellProfiler exactly, except for objects with no pixels left inside the mask. Texture: set pixels outside the mask to 0. Other families: no option. |
| Image and label shapes differ | Crops or pads the image to the labels. | Raises `ValueError`. | Crop the arrays yourself. |
| Label IDs that aren't 1..N | The loader renumbers them in raster order and splits disconnected pieces of one label into separate objects. A sparse 2D label file is ranked by value, so a file without 0 pixels loses its lowest label. | The featurizer and bulk getters keep your IDs in the output rows and keep disconnected pieces of one label as one object. Absent IDs get no row. Direct `cp_measure.core` functions need labels 1..N. | No option. For connected labels 1..N, e.g. Cellpose output you didn't filter, both tools see the same objects. |
| Overlapping objects | One object set can hold overlapping objects. | One label image per mask type, so objects in it can't overlap. | Put overlapping objects in separate mask types. |
| One Z slice with `is_3d=True` | Collapses the labels to 2D but keeps the image 3D. | Measures radial distribution, Zernikes, Feret and size and shape on the slice with their 2D names. Texture uses the 13 3D directions and granularity its 3D path. | Pass the slice as 2D (`is_3d=False`). |

## Match CellProfiler

Set the options below, plus your pipeline's own module settings. List `channels` in the order of MeasureColocalization's images, because Costes depends on the channel order.

```python
from cp_measure.featurizer import make_featurizer_config

config = make_featurizer_config(
    ["DNA", "ER"],  # your channels, in MeasureColocalization's order
    objects=["nuclei", "cells"],  # your object sets
    legacy=True,  # quartiles, median and MAD
    sizeshape_params={"calculate_advanced": False, "new_features": False},  # default columns
    zernike_params={"legacy_boundary": True},  # drop pixels with r² > 1
    granularity_params={"zero_signal_policy": "epsilon_floor"},
    radial_distribution_params={
        "center_tie_break": "global_quicksort",  # pass the uncropped label images
        "accumulation_dtype": "input",
    },
    radial_zernikes=False,  # CellProfiler computes none by default
    correlation_costes_params={
        "scope": "image",
        "precision": "input",
        "scale_max": 65535,  # the divisor you scaled the images by
    },
    correlation_rwc_params={"rank_scope": "object_set"},
)
# data, columns, rows = featurize(images, masks, config)
```

If you enabled radial Zernikes in CellProfiler, use `radial_zernikes_params={"legacy_boundary": True}` instead of turning them off.

| CellProfiler setting | cp_measure parameter |
| --- | --- |
| MeasureTexture "Texture scale to measure", "Enter how many gray levels to measure the texture at" | `texture_params={"scale": ..., "gray_levels": ...}` |
| MeasureGranularity "Subsampling factor for granularity measurements", "Subsampling factor for background reduction", "Radius of structuring element", "Range of the granular spectrum" | `granularity_params={"subsample_size": ..., "image_sample_size": ..., "element_size": ..., "granular_spectrum_length": ...}` |
| MeasureObjectIntensityDistribution "Number of bins", "Maximum radius", "Scale the bins?" | `radial_distribution_params={"bin_count": ..., "maximum_radius": ..., "scaled": ...}` |
| MeasureObjectIntensityDistribution "Maximum zernike moment" | `radial_zernikes_params={"zernike_degree": ...}` |
| MeasureColocalization "Set threshold as percentage of maximum intensity for the images" | `thr` in each of `correlation_costes_params`, `correlation_manders_fold_params` and `correlation_rwc_params` |
| MeasureColocalization "Method for Costes thresholding" | `correlation_costes_params={"fast_costes": "Faster"}` or `"Accurate"` |

## Differences by family

### Intensity

| Case | CellProfiler 4.2.8 | cp_measure | To match CellProfiler |
| --- | --- | --- | --- |
| Quartiles, median and MAD | Position `n * q` in the sorted values. In 3D the MAD is the ⅓ quantile of the deviations, not their median ([source](https://github.com/CellProfiler/CellProfiler/blob/v4.2.8/cellprofiler/modules/measureobjectintensity.py#L489)). | Standard linear quantiles, `(n - 1) * q`, and the median for the MAD in 2D and 3D. | `legacy=True` |
| NaN or Inf pixels | Meant to skip them, but an operator precedence bug keeps them ([source](https://github.com/CellProfiler/CellProfiler/blob/v4.2.8/cellprofiler/modules/measureobjectintensity.py#L349)), so one NaN pixel makes most of the object's features NaN. | Leaves non-finite pixels out of every feature, edges included. | No option |
| Object whose pixels are all non-finite | NaN for nearly every feature. | 0 for every feature, locations included. | No option |
| Zero total intensity | Divides anyway, giving NaN, or ±inf when positive and negative pixels cancel ([source](https://github.com/CellProfiler/CellProfiler/blob/v4.2.8/cellprofiler/modules/measureobjectintensity.py#L441)). | NaN for `Location_CenterMassIntensity_*` and `Intensity_MassDisplacement`. | No option |
| Tied maximum, `Location_MaxIntensity_*` | Unspecified: depends on an unstable sort of all object pixels in the image and on the NumPy version ([source](https://github.com/CellProfiler/CellProfiler/blob/v4.2.8/cellprofiler/modules/measureobjectintensity.py#L403)). | Always the last tied pixel in raster order. | No option |

Other differences are rounding only.

### Size and shape

| Case | CellProfiler 4.2.8 | cp_measure | To match CellProfiler |
| --- | --- | --- | --- |
| Zernike pixels on the enclosing circle | Drops pixels with `r² > 1`, so 2 or 3 pixels on the circle fall on either side by float rounding, depending on where the object sits. Values differ by up to 0.035. | Keeps pixels up to `r² ≤ 1 + 1e-9`. | `zernike_params={"legacy_boundary": True}` |
| Default columns | "Calculate the advanced features?" defaults to No ([source](https://github.com/CellProfiler/CellProfiler/blob/v4.2.8/cellprofiler/modules/measureobjectsizeshape.py#L400)). | Computes moments, inertia tensor and extra features by default. Shared columns have the same values either way. | `sizeshape_params={"calculate_advanced": False, "new_features": False}` |
| `Orientation` of objects with equal second moments, e.g. squares and discs | +45 degrees, from scikit-image 0.18.3 ([source](https://github.com/CellProfiler/CellProfiler/blob/v4.2.8/cellprofiler/modules/measureobjectsizeshape.py#L551)). | -45 degrees, as in current scikit-image. | No option |
| 3D `MajorAxisLength` and `MinorAxisLength` | `4 * sqrt(eigenvalue)`, the 2D formula from scikit-image 0.18.3 ([source](https://github.com/CellProfiler/CellProfiler/blob/v4.2.8/cellprofiler/modules/measureobjectsizeshape.py#L577)). | The ellipsoid formula of current scikit-image. | No option. CellProfiler's values are `4 * sqrt(InertiaTensorEigenvalues_0)` and `4 * sqrt(InertiaTensorEigenvalues_2)`. |
| 3D `SurfaceArea` voxel spacing | Uses the image's spacing ([source](https://github.com/CellProfiler/CellProfiler/blob/v4.2.8/cellprofiler/modules/measureobjectsizeshape.py#L789)). | Unit spacing. | `sizeshape_params={"spacing": ...}` with the spacing CellProfiler used |

Other differences are rounding only.

### Texture

| Case | CellProfiler 4.2.8 | cp_measure | To match CellProfiler |
| --- | --- | --- | --- |
| Undefined values, e.g. objects smaller than the scale | Stores 0 for every non-finite value ([source](https://github.com/CellProfiler/CellProfiler/blob/v4.2.8/cellprofiler/modules/measuretexture.py#L656)). | Returns NaN. | No option. Replace NaN with 0 in the texture columns afterwards. |

Values are otherwise identical for float input.

### Granularity

| Case | CellProfiler 4.2.8 | cp_measure | To match CellProfiler |
| --- | --- | --- | --- |
| Image axis times `subsample_size` is not a whole number, e.g. an axis not divisible by 4 at the default 0.25 | The subsampled grid has `ceil(n * subsample_size)` points ([source](https://github.com/CellProfiler/CellProfiler/blob/v4.2.8/cellprofiler/modules/measuregranularity.py#L279)). | The subsampled grid has `floor(n * subsample_size)` points. Values can differ by several percentage points. | No option |
| Objects without signal | Floors the object's mean at machine epsilon ([source](https://github.com/CellProfiler/CellProfiler/blob/v4.2.8/cellprofiler/modules/measuregranularity.py#L386)), giving 0, or very large values (1e15 or more) when a bright neighbor's signal leaks in. | NaN. | `granularity_params={"zero_signal_policy": "epsilon_floor"}` |
| An axis shorter than 2 points after subsampling, e.g. under 8 pixels at the default 0.25 | Finite values, or `ZeroDivisionError` for an axis of length 1 ([source](https://github.com/CellProfiler/CellProfiler/blob/v4.2.8/cellprofiler/modules/measuregranularity.py#L442)). | NaN for every object. | No option |

Other differences are rounding only.

### Radial distribution and radial Zernikes

| Case | CellProfiler 4.2.8 | cp_measure | To match CellProfiler |
| --- | --- | --- | --- |
| Tied radial centers | Sorts the whole image ([source](https://github.com/CellProfiler/CellProfiler/blob/v4.2.8/cellprofiler/modules/measureobjectintensitydistribution.py#L987)), so other objects or a crop can move the center. Values can differ by 0.1 or more, e.g. in `RadialCV`. | First tied pixel in raster order within the object. | `radial_distribution_params={"center_tie_break": "global_quicksort"}`, with full-field masks |
| Float32 images | Sums bins in float32 ([source](https://github.com/CellProfiler/CellProfiler/blob/v4.2.8/cellprofiler/modules/measureobjectintensitydistribution.py#L1057)). | Sums in float64. Values differ by about 1e-4 relative. | `radial_distribution_params={"accumulation_dtype": "input"}` |
| Zernike pixels on the enclosing circle | Drops pixels with `r² > 1`. | Keeps pixels up to `r² ≤ 1 + 1e-9`. | `radial_zernikes_params={"legacy_boundary": True}` |
| Which Zernikes are computed | None by default. "Magnitudes only" or "Magnitudes and phase" on request ([source](https://github.com/CellProfiler/CellProfiler/blob/v4.2.8/cellprofiler/modules/measureobjectintensitydistribution.py#L194)). | Magnitudes and phases by default. | `radial_zernikes=False` for CellProfiler's default. For "Magnitudes only", drop the `ZernikePhase` columns. |
| Phase of a Zernike moment near zero | Computed from sums in CellProfiler's order. | Sums in a different order, so the phase of a near-zero moment can differ, e.g. 0 against π. | No option |

Other differences are rounding only.

### Colocalization

Overlap and K exist only in the direct function `get_correlation_overlap` from `cp_measure.core.measurecolocalization`, not in the featurizer.

| Case | CellProfiler 4.2.8 | cp_measure | To match CellProfiler |
| --- | --- | --- | --- |
| Costes thresholds | Fitted once on all pixels of the image, background included, and applied to every object ([source](https://github.com/CellProfiler/CellProfiler/blob/v4.2.8/cellprofiler/modules/measurecolocalization.py#L1052)). | Fitted per object. | `correlation_costes_params={"scope": "image"}` |
| Costes arithmetic and undefined results | float32 arithmetic. A zero covariance or an empty joint mask gives 0 for every object ([source](https://github.com/CellProfiler/CellProfiler/blob/v4.2.8/cellprofiler/modules/measurecolocalization.py#L1076)). | float64 arithmetic. Undefined fits return NaN with a warning. | `correlation_costes_params={"precision": "input"}`, together with `"scope": "image"` and float32 images |
| Costes acquisition scale | The larger of the two images' scales from the loader, or 255 if neither has one ([source](https://github.com/CellProfiler/CellProfiler/blob/v4.2.8/cellprofiler/modules/measurecolocalization.py#L1045)). It can be 1 for float files and 2**32 for uint32. | `scale_max`, an integer from 2 to 2**32 - 1. Pixels outside `[0, 1]` raise `ValueError`. | `correlation_costes_params={"scale_max": ...}`. Scales 1 and 2**32 have no option. |
| RWC ranks | Ranks pixels across all objects of the image together ([source](https://github.com/CellProfiler/CellProfiler/blob/v4.2.8/cellprofiler/modules/measurecolocalization.py#L873)). | Ranks each object's pixels on their own. | `correlation_rwc_params={"rank_scope": "object_set"}` |
| Pearson for a channel that is constant up to rounding | A small finite number, e.g. 6.8e-17 ([source](https://github.com/CellProfiler/CellProfiler/blob/v4.2.8/cellprofiler/modules/measurecolocalization.py#L712)). | NaN. | No option |
| Overlap and K for an object without jointly above-threshold pixels | NaN when another object in the image has such pixels, otherwise 0 ([source](https://github.com/CellProfiler/CellProfiler/blob/v4.2.8/cellprofiler/modules/measurecolocalization.py#L968)). | 0. | No option |

Other differences are rounding only. Keep Manders and RWC at their default `precision="input"`, because `precision="float64"` can move pixels that sit exactly on the threshold.

### Neighbors

`get_multimask_measurements` in `cp_measure.bulk` measures neighbors. The featurizer doesn't.

| Case | CellProfiler 4.2.8 | cp_measure | To match CellProfiler |
| --- | --- | --- | --- |
| Missing closest distance or angle, e.g. an object without a second neighbor | 0 ([source](https://github.com/CellProfiler/CellProfiler/blob/v4.2.8/cellprofiler/modules/measureobjectneighbors.py#L333)). | NaN. | No option. Replace NaN with 0 in `FirstClosestDistance`, `SecondClosestDistance` and `AngleBetweenNeighbors`. |
| Distances and angles in 3D | Uses only the Z and Y coordinates ([source](https://github.com/CellProfiler/CellProfiler/blob/v4.2.8/cellprofiler/modules/measureobjectneighbors.py#L401)). | Uses all three coordinates. | No option |
| `PercentTouching` in 3D | `ball(distance + 0.5)` is off-center by half a voxel, so touching isn't symmetric between two objects ([source](https://github.com/CellProfiler/CellProfiler/blob/v4.2.8/cellprofiler/modules/measureobjectneighbors.py#L434)). | A centered ball. | No option |
| Another object with the same centroid | Can report the object as its own closest neighbor ([source](https://github.com/CellProfiler/CellProfiler/blob/v4.2.8/cellprofiler/modules/measureobjectneighbors.py#L396)). | Never counts the object itself. | No option |
| Neighbors at equal distance | Can compute the angle with a different second neighbor than the one in `SecondClosestObjectNumber` ([source](https://github.com/CellProfiler/CellProfiler/blob/v4.2.8/cellprofiler/modules/measureobjectneighbors.py#L402)). | Breaks ties by the smaller label, the same way for numbers, distances and angle. | No option |
| Collinear neighbors | Can return NaN for the angle ([source](https://github.com/CellProfiler/CellProfiler/blob/v4.2.8/cellprofiler/modules/measureobjectneighbors.py#L417)). | 0 or 180 degrees. | No option |
| Objects removed after segmentation, e.g. for touching the border | Counts them as neighbors by default ([source](https://github.com/CellProfiler/CellProfiler/blob/v4.2.8/cellprofiler/modules/measureobjectneighbors.py#L306)). | Sees only the labels you pass. | No option. Results match when no objects were removed. |

## Features only in one tool

- Only in cp_measure
  - Per-object Pearson slope, `Correlation_Slope__*`. CellProfiler reports a slope only per image.
  - Pearson for both channel orders, e.g. `Correlation_Pearson__ER__DNA`, which repeats `Correlation_Pearson__DNA__ER`. Drop one before feature selection so Pearson isn't counted twice.
  - Size and shape `FilledArea` and `PerimeterCrofton` in 2D, and `ConvexArea`, `FilledArea`, 3D moments and the 3x3 inertia tensor in 3D.
  - Costes for the reversed channel order, with `costes_pair_mode="ordered"`.
- Only in CellProfiler
  - Image-level measurements, e.g. whole-image texture, granularity and colocalization.
  - Overlap and K in the featurizer output. CellProfiler writes them by default; in cp_measure they come only from `get_correlation_overlap`.
  - Several texture scales or radial bin sets in one module. In cp_measure, run the featurizer again with the other setting.
  - Radial distribution from the centers or edges of other objects, and radial heatmap images.
  - The neighbors relationship table and its output images.

## Before profiling

Where CellProfiler stores 0 and cp_measure returns NaN, e.g. texture of objects smaller than the scale or neighbors without a second neighbor, fill the NaN with 0 to get CellProfiler's values.

## Feature names

cp_measure drops the module prefix of size and shape (`AreaShape_`) and texture (`Texture_`) names, and it moves the channel to the end after a double underscore, so the settings come before it. Channel pairs name both channels, and a coefficient gets `_1`, or `_2` where CellProfiler writes it with the channels swapped.

| CellProfiler 4.2.8 | cp_measure |
| --- | --- |
| `AreaShape_Area` | `Area` |
| `AreaShape_MaxFeretDiameter` | `MaxFeretDiameter` |
| `AreaShape_Zernike_0_0` | `Zernike_0_0` |
| `AreaShape_HuMoment_0` (advanced features only) | `HuMoment_0` |
| `Intensity_MeanIntensity_DNA` | `Intensity_MeanIntensity__DNA` |
| `Location_CenterMassIntensity_X_DNA` | `Location_CenterMassIntensity_X__DNA` |
| `Texture_Contrast_DNA_3_00_256` | `Contrast_3_00_256__DNA` |
| `Texture_Correlation_DNA_3_00_256` | `Correlation_3_00_256__DNA` |
| `Granularity_1_DNA` | `Granularity_1__DNA` |
| `RadialDistribution_FracAtD_DNA_1of4` | `RadialDistribution_FracAtD_1of4__DNA` |
| `RadialDistribution_ZernikeMagnitude_DNA_0_0` | `RadialDistribution_ZernikeMagnitude_0_0__DNA` |
| `RadialDistribution_ZernikePhase_DNA_1_1` | `RadialDistribution_ZernikePhase_1_1__DNA` |
| `Correlation_Correlation_DNA_ER` | `Correlation_Pearson__DNA__ER` |
| `Correlation_Manders_DNA_ER` | `Correlation_Manders_1__DNA__ER` |
| `Correlation_Manders_ER_DNA` | `Correlation_Manders_2__DNA__ER` |
| `Correlation_RWC_DNA_ER` | `Correlation_RWC_1__DNA__ER` |
| `Correlation_Costes_ER_DNA` | `Correlation_Costes_2__DNA__ER` |

Texture's `Correlation_*` columns start with the same prefix as the colocalization columns, so tell them apart by the scale and direction after the name, e.g. `Correlation_3_00_256__DNA`. Direct function calls return the same names without the channel suffix, e.g. `Correlation_Overlap` and `Correlation_K_1`. Neighbors columns keep CellProfiler's names, e.g. `Neighbors_NumberOfNeighbors_Adjacent`, but leave out the neighbor object name that CellProfiler adds when the neighbors are a different object set.
