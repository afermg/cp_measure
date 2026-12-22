import functools
import warnings
from typing import Callable, Optional

from numpy.typing import NDArray

import numpy
import scipy.ndimage
import skimage.measure
from cp_measure.primitives._moments import (
    axes_eccentricity_orientation,
    inertia_2d,
    moment_feature_dict,
    spatial_moments_2d,
)
from cp_measure.primitives.shapes import as_2d, batch_dispatch, feature_dict
from cp_measure._hull import convex_hulls
from cp_measure.utils import _zernike_scores, get_zernike_indexes

__doc__ = """\
MeasureObjectSizeShape
======================

**MeasureObjectSizeShape** measures several area and shape features
of identified objects.

============ ============ ===============
Supports 2D? Supports 3D? Respects masks?
============ ============ ===============
YES          YES          NO
============ ============ ===============

See also
^^^^^^^^

See also **MeasureImageAreaOccupied**.

Measurements made by this module
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
Some measurements are available for 3D and 2D objects, while some are 2D
only.

See the *Technical Notes* below for an explanation of a key step
underlying many of the following metrics: creating an
ellipse with the same second-moments as each object.

-  *Area:* *(2D only)* The number of pixels in the region.
-  *Volume:* *(3D only)* The number of voxels in the region.
-  *Perimeter:* *(2D only)* The total number of pixels around the boundary of each
   region in the image.
-  *SurfaceArea:* *(3D only)* The total number of voxels around the boundary of
   each region in the image.
-  *FormFactor:* *(2D only)* Calculated as 4\*π\*Area/Perimeter\ :sup:`2`. Equals 1
   for a perfectly circular object.
-  *Convex Area:* The area of a convex polygon containing the whole object.
   Best imagined as a rubber band stretched around the object. 
-  *Solidity:* The proportion of the pixels in the convex hull that are
   also in the object, i.e., *ObjectArea/ConvexHullArea*.
-  *Extent:* The proportion of the pixels (2D) or voxels (3D) in the bounding box
   that are also in the region. Computed as the area/volume of the object divided
   by the area/volume of the bounding box.
-  *EulerNumber:* The number of objects in the region minus the number
   of holes in those objects, assuming 8-connectivity.
-  *Center\_X, Center\_Y, Center\_Z:* The *x*-, *y*-, and (for 3D objects) *z-*
   coordinates of the point farthest away from any object edge (the *centroid*).
   Note that this is not the same as the *Location-X* and *-Y* measurements
   produced by the **Identify** or **Watershed**
   modules or the *Location-Z* measurement produced by the **Watershed** module.
-  *BoundingBoxMinimum/Maximum\_X/Y/Z:* The minimum/maximum *x*-, *y*-, and (for 3D objects)
   *z-* coordinates of the object.
-  *BoundingBoxArea:* *(2D only)* The area of a box containing the object.
-  *BoundingBoxVolume:* *(3D only)* The volume of a box containing the object.
-  *Eccentricity:* *(2D only)* The eccentricity of the ellipse that has the same
   second-moments as the region. The eccentricity is the ratio of the
   distance between the foci of the ellipse and its major axis length.
   The value is between 0 and 1. (0 and 1 are degenerate cases; an
   ellipse whose eccentricity is 0 is actually a circle, while an
   ellipse whose eccentricity is 1 is a line segment.)
-  *MajorAxisLength:* The length (in pixels) of the major axis of the
   ellipse that has the same normalized second central moments as the
   region.
-  *MinorAxisLength:* The length (in pixels) of the minor axis of the
   ellipse that has the same normalized second central moments as the
   region.
-  *EquivalentDiameter:* The diameter of a circle or sphere with the same area
   as the object.
-  *Orientation:* *(2D only)* The angle (in degrees ranging from -90 to 90 degrees)
   between the x-axis and the major axis of the ellipse that has the
   same second-moments as the region.
-  *Compactness:* *(2D only)* Calculated as Perimeter\ :sup:`2`/4\*π\*Area, related to 
   Form Factor. A filled circle will have a compactness of 1, with irregular objects or 
   objects with holes having a value greater than 1.
-  *MaximumRadius:* *(2D only)* The maximum distance of any pixel in the object to
   the closest pixel outside of the object. For skinny objects, this is
   1/2 of the maximum width of the object.
-  *MedianRadius:* *(2D only)* The median distance of any pixel in the object to the
   closest pixel outside of the object.
-  *MeanRadius:* *(2D only)* The mean distance of any pixel in the object to the
   closest pixel outside of the object.
-  *MinFeretDiameter, MaxFeretDiameter:* *(2D only)* The Feret diameter is the
   distance between two parallel lines tangent on either side of the
   object (imagine taking a caliper and measuring the object at various
   angles). The minimum and maximum Feret diameters are the smallest and
   largest possible diameters, rotating the calipers along all possible
   angles.
-  *Zernike shape features:* *(2D only)* These metrics of shape describe a binary object
   (or more precisely, a patch with background and an object in the
   center) in a basis of Zernike polynomials, using the coefficients as
   features (*Boland et al., 1998*). Currently, Zernike polynomials from
   order 0 to order 9 are calculated, giving in total 30 measurements.
   While there is no limit to the order which can be calculated (and
   indeed you could add more by adjusting the code), the higher order
   polynomials carry less information.
-  *Spatial Moment features:* *(2D only)* A series of weighted averages 
   representing the shape, size, rotation and location of the object.
-  *Central Moment features:* *(2D only)* Similar to spatial moments, but
   normalized to the object's centroid. These are therefore not influenced
   by an object's location within an image.
-  *Normalized Moment features:* *(2D only)* Similar to central moments,
   but further normalized to be scale invariant. These moments are therefore
   not impacted by an object's size (or location).
-  *Hu Moment features:* *(2D only)* Hu's set of image moment features. These
   are not altered by the object's location, size or rotation. This means that
   they primarily describe the shape of the object.
-  *Inertia Tensor features:* *(2D only)* A representation of rotational
   inertia of the object relative to it's center.
-  *Inertia Tensor Eigenvalues features:* *(2D only)* Values describing 
   the movement of the Inertia Tensor array.



Technical notes
^^^^^^^^^^^^^^^

A number of the object measurements are generated by creating an ellipse
with the same second-moments as the original object region. This is
essentially the best-fitting ellipse for a given object with the same
statistical properties. Furthermore, they are not affected by the
translation or uniform scaling of a region.

Following computer vision conventions, the origin of the X and Y axes is at the top
left of the image rather than the bottom left; the orientation of objects whose topmost point
is on their right (or are rotated counter-clockwise from the horizontal) will therefore
have a negative orientation, while objects whose topmost point is on their left
(or are rotated clockwise from the horizontal) will have a positive orientation.

The Zernike features are computed within the minimum enclosing circle of
the object, i.e., the circle of the smallest diameter that contains all
of the object’s pixels.

References
^^^^^^^^^^

-  Rocha L, Velho L, Carvalho PCP, “Image moments-based structuring and
   tracking of objects”, Proceedings from XV Brazilian Symposium on
   Computer Graphics and Image Processing, 2002. `(pdf)`_
-  Principles of Digital Image Processing: Core Algorithms
   (Undergraduate Topics in Computer Science): `Section 2.4.3 -
   Statistical shape properties`_
-  Chrystal P (1885), “On the problem to construct the minimum circle
   enclosing n given points in a plane”, *Proceedings of the Edinburgh
   Mathematical Society*, vol 3, p. 30
-  Hu MK (1962), “Visual pattern recognition by moment invariants”, *IRE
   transactions on information theory*, 8(2), pp.179-187 `(link)`_

.. _(pdf): http://sibgrapi.sid.inpe.br/col/sid.inpe.br/banon/2002/10.23.11.34/doc/35.pdf
.. _Section 2.4.3 - Statistical shape properties: http://www.scribd.com/doc/58004056/Principles-of-Digital-Image-Processing#page=49
.. _(link): https://ieeexplore.ieee.org/abstract/document/1057692
"""

"""The category of the per-object measurements made by this module"""
AREA_SHAPE = "AreaShape"

"""Calculate Zernike features for N,M where N=0 through ZERNIKE_N"""
ZERNIKE_N = 9

F_AREA = "Area"
F_PERIMETER = "Perimeter"
F_PERIMETER_CROFTON = "PerimeterCrofton"
F_VOLUME = "Volume"
F_CONVEX_VOLUME = "ConvexArea"
F_FILLED_VOLUME = "FilledArea"
F_SURFACE_AREA = "SurfaceArea"
F_ECCENTRICITY = "Eccentricity"
F_SOLIDITY = "Solidity"
F_CONVEX_AREA = "ConvexArea"
F_FILLED_AREA = "FilledArea"
F_EXTENT = "Extent"
F_CENTER_X = "Center_X"
F_CENTER_Y = "Center_Y"
F_CENTER_Z = "Center_Z"
F_BBOX_AREA = "BoundingBoxArea"
F_BBOX_VOLUME = "BoundingBoxVolume"
F_MIN_X = "BoundingBoxMinimum_X"
F_MAX_X = "BoundingBoxMaximum_X"
F_MIN_Y = "BoundingBoxMinimum_Y"
F_MAX_Y = "BoundingBoxMaximum_Y"
F_MIN_Z = "BoundingBoxMinimum_Z"
F_MAX_Z = "BoundingBoxMaximum_Z"
F_EULER_NUMBER = "EulerNumber"
F_FORM_FACTOR = "FormFactor"
F_MAJOR_AXIS_LENGTH = "MajorAxisLength"
F_MINOR_AXIS_LENGTH = "MinorAxisLength"
F_ORIENTATION = "Orientation"
F_COMPACTNESS = "Compactness"
F_INERTIA = "InertiaTensor"
F_MAXIMUM_RADIUS = "MaximumRadius"
F_MEDIAN_RADIUS = "MedianRadius"
F_MEAN_RADIUS = "MeanRadius"
F_MIN_FERET_DIAMETER = "MinFeretDiameter"
F_MAX_FERET_DIAMETER = "MaxFeretDiameter"

F_CENTRAL_MOMENT_0_0 = "CentralMoment_0_0"
F_CENTRAL_MOMENT_0_1 = "CentralMoment_0_1"
F_CENTRAL_MOMENT_0_2 = "CentralMoment_0_2"
F_CENTRAL_MOMENT_0_3 = "CentralMoment_0_3"
F_CENTRAL_MOMENT_1_0 = "CentralMoment_1_0"
F_CENTRAL_MOMENT_1_1 = "CentralMoment_1_1"
F_CENTRAL_MOMENT_1_2 = "CentralMoment_1_2"
F_CENTRAL_MOMENT_1_3 = "CentralMoment_1_3"
F_CENTRAL_MOMENT_2_0 = "CentralMoment_2_0"
F_CENTRAL_MOMENT_2_1 = "CentralMoment_2_1"
F_CENTRAL_MOMENT_2_2 = "CentralMoment_2_2"
F_CENTRAL_MOMENT_2_3 = "CentralMoment_2_3"
F_EQUIVALENT_DIAMETER = "EquivalentDiameter"
F_HU_MOMENT_0 = "HuMoment_0"
F_HU_MOMENT_1 = "HuMoment_1"
F_HU_MOMENT_2 = "HuMoment_2"
F_HU_MOMENT_3 = "HuMoment_3"
F_HU_MOMENT_4 = "HuMoment_4"
F_HU_MOMENT_5 = "HuMoment_5"
F_HU_MOMENT_6 = "HuMoment_6"
F_INERTIA_TENSOR_0_0 = "InertiaTensor_0_0"
F_INERTIA_TENSOR_0_1 = "InertiaTensor_0_1"
F_INERTIA_TENSOR_0_2 = "InertiaTensor_0_2"
F_INERTIA_TENSOR_1_0 = "InertiaTensor_1_0"
F_INERTIA_TENSOR_1_1 = "InertiaTensor_1_1"
F_INERTIA_TENSOR_1_2 = "InertiaTensor_1_2"
F_INERTIA_TENSOR_2_0 = "InertiaTensor_2_0"
F_INERTIA_TENSOR_2_1 = "InertiaTensor_2_1"
F_INERTIA_TENSOR_2_2 = "InertiaTensor_2_2"
F_INERTIA_TENSOR_EIGENVALUES_0 = "InertiaTensorEigenvalues_0"
F_INERTIA_TENSOR_EIGENVALUES_1 = "InertiaTensorEigenvalues_1"
F_INERTIA_TENSOR_EIGENVALUES_2 = "InertiaTensorEigenvalues_2"
F_NORMALIZED_MOMENT_0_0 = "NormalizedMoment_0_0"
F_NORMALIZED_MOMENT_0_1 = "NormalizedMoment_0_1"
F_NORMALIZED_MOMENT_0_2 = "NormalizedMoment_0_2"
F_NORMALIZED_MOMENT_0_3 = "NormalizedMoment_0_3"
F_NORMALIZED_MOMENT_1_0 = "NormalizedMoment_1_0"
F_NORMALIZED_MOMENT_1_1 = "NormalizedMoment_1_1"
F_NORMALIZED_MOMENT_1_2 = "NormalizedMoment_1_2"
F_NORMALIZED_MOMENT_1_3 = "NormalizedMoment_1_3"
F_NORMALIZED_MOMENT_2_0 = "NormalizedMoment_2_0"
F_NORMALIZED_MOMENT_2_1 = "NormalizedMoment_2_1"
F_NORMALIZED_MOMENT_2_2 = "NormalizedMoment_2_2"
F_NORMALIZED_MOMENT_2_3 = "NormalizedMoment_2_3"
F_NORMALIZED_MOMENT_3_0 = "NormalizedMoment_3_0"
F_NORMALIZED_MOMENT_3_1 = "NormalizedMoment_3_1"
F_NORMALIZED_MOMENT_3_2 = "NormalizedMoment_3_2"
F_NORMALIZED_MOMENT_3_3 = "NormalizedMoment_3_3"
F_SPATIAL_MOMENT_0_0 = "SpatialMoment_0_0"
F_SPATIAL_MOMENT_0_1 = "SpatialMoment_0_1"
F_SPATIAL_MOMENT_0_2 = "SpatialMoment_0_2"
F_SPATIAL_MOMENT_0_3 = "SpatialMoment_0_3"
F_SPATIAL_MOMENT_1_0 = "SpatialMoment_1_0"
F_SPATIAL_MOMENT_1_1 = "SpatialMoment_1_1"
F_SPATIAL_MOMENT_1_2 = "SpatialMoment_1_2"
F_SPATIAL_MOMENT_1_3 = "SpatialMoment_1_3"
F_SPATIAL_MOMENT_2_0 = "SpatialMoment_2_0"
F_SPATIAL_MOMENT_2_1 = "SpatialMoment_2_1"
F_SPATIAL_MOMENT_2_2 = "SpatialMoment_2_2"
F_SPATIAL_MOMENT_2_3 = "SpatialMoment_2_3"

F_SPATIAL_MOMENT_0_0_0 = "SpatialMoment_0_0_0"
F_SPATIAL_MOMENT_0_0_1 = "SpatialMoment_0_0_1"
F_SPATIAL_MOMENT_0_0_2 = "SpatialMoment_0_0_2"
F_SPATIAL_MOMENT_0_0_3 = "SpatialMoment_0_0_3"
F_SPATIAL_MOMENT_0_1_0 = "SpatialMoment_0_1_0"
F_SPATIAL_MOMENT_0_1_1 = "SpatialMoment_0_1_1"
F_SPATIAL_MOMENT_0_1_2 = "SpatialMoment_0_1_2"
F_SPATIAL_MOMENT_0_1_3 = "SpatialMoment_0_1_3"
F_SPATIAL_MOMENT_0_2_0 = "SpatialMoment_0_2_0"
F_SPATIAL_MOMENT_0_2_1 = "SpatialMoment_0_2_1"
F_SPATIAL_MOMENT_0_2_2 = "SpatialMoment_0_2_2"
F_SPATIAL_MOMENT_0_2_3 = "SpatialMoment_0_2_3"
F_SPATIAL_MOMENT_0_3_0 = "SpatialMoment_0_3_0"
F_SPATIAL_MOMENT_0_3_1 = "SpatialMoment_0_3_1"
F_SPATIAL_MOMENT_0_3_2 = "SpatialMoment_0_3_2"
F_SPATIAL_MOMENT_0_3_3 = "SpatialMoment_0_3_3"
F_SPATIAL_MOMENT_1_0_0 = "SpatialMoment_1_0_0"
F_SPATIAL_MOMENT_1_0_1 = "SpatialMoment_1_0_1"
F_SPATIAL_MOMENT_1_0_2 = "SpatialMoment_1_0_2"
F_SPATIAL_MOMENT_1_0_3 = "SpatialMoment_1_0_3"
F_SPATIAL_MOMENT_1_1_0 = "SpatialMoment_1_1_0"
F_SPATIAL_MOMENT_1_1_1 = "SpatialMoment_1_1_1"
F_SPATIAL_MOMENT_1_1_2 = "SpatialMoment_1_1_2"
F_SPATIAL_MOMENT_1_1_3 = "SpatialMoment_1_1_3"
F_SPATIAL_MOMENT_1_2_0 = "SpatialMoment_1_2_0"
F_SPATIAL_MOMENT_1_2_1 = "SpatialMoment_1_2_1"
F_SPATIAL_MOMENT_1_2_2 = "SpatialMoment_1_2_2"
F_SPATIAL_MOMENT_1_2_3 = "SpatialMoment_1_2_3"
F_SPATIAL_MOMENT_1_3_0 = "SpatialMoment_1_3_0"
F_SPATIAL_MOMENT_1_3_1 = "SpatialMoment_1_3_1"
F_SPATIAL_MOMENT_1_3_2 = "SpatialMoment_1_3_2"
F_SPATIAL_MOMENT_1_3_3 = "SpatialMoment_1_3_3"
F_SPATIAL_MOMENT_2_0_0 = "SpatialMoment_2_0_0"
F_SPATIAL_MOMENT_2_0_1 = "SpatialMoment_2_0_1"
F_SPATIAL_MOMENT_2_0_2 = "SpatialMoment_2_0_2"
F_SPATIAL_MOMENT_2_0_3 = "SpatialMoment_2_0_3"
F_SPATIAL_MOMENT_2_1_0 = "SpatialMoment_2_1_0"
F_SPATIAL_MOMENT_2_1_1 = "SpatialMoment_2_1_1"
F_SPATIAL_MOMENT_2_1_2 = "SpatialMoment_2_1_2"
F_SPATIAL_MOMENT_2_1_3 = "SpatialMoment_2_1_3"
F_SPATIAL_MOMENT_2_2_0 = "SpatialMoment_2_2_0"
F_SPATIAL_MOMENT_2_2_1 = "SpatialMoment_2_2_1"
F_SPATIAL_MOMENT_2_2_2 = "SpatialMoment_2_2_2"
F_SPATIAL_MOMENT_2_2_3 = "SpatialMoment_2_2_3"
F_SPATIAL_MOMENT_2_3_0 = "SpatialMoment_2_3_0"
F_SPATIAL_MOMENT_2_3_1 = "SpatialMoment_2_3_1"
F_SPATIAL_MOMENT_2_3_2 = "SpatialMoment_2_3_2"
F_SPATIAL_MOMENT_2_3_3 = "SpatialMoment_2_3_3"
F_SPATIAL_MOMENT_3_0_0 = "SpatialMoment_3_0_0"
F_SPATIAL_MOMENT_3_0_1 = "SpatialMoment_3_0_1"
F_SPATIAL_MOMENT_3_0_2 = "SpatialMoment_3_0_2"
F_SPATIAL_MOMENT_3_0_3 = "SpatialMoment_3_0_3"
F_SPATIAL_MOMENT_3_1_0 = "SpatialMoment_3_1_0"
F_SPATIAL_MOMENT_3_1_1 = "SpatialMoment_3_1_1"
F_SPATIAL_MOMENT_3_1_2 = "SpatialMoment_3_1_2"
F_SPATIAL_MOMENT_3_1_3 = "SpatialMoment_3_1_3"
F_SPATIAL_MOMENT_3_2_0 = "SpatialMoment_3_2_0"
F_SPATIAL_MOMENT_3_2_1 = "SpatialMoment_3_2_1"
F_SPATIAL_MOMENT_3_2_2 = "SpatialMoment_3_2_2"
F_SPATIAL_MOMENT_3_2_3 = "SpatialMoment_3_2_3"
F_SPATIAL_MOMENT_3_3_0 = "SpatialMoment_3_3_0"
F_SPATIAL_MOMENT_3_3_1 = "SpatialMoment_3_3_1"
F_SPATIAL_MOMENT_3_3_2 = "SpatialMoment_3_3_2"
F_SPATIAL_MOMENT_3_3_3 = "SpatialMoment_3_3_3"

F_NORMALIZED_MOMENT_0_0_0 = "NormalizedMoment_0_0_0"
F_NORMALIZED_MOMENT_0_0_1 = "NormalizedMoment_0_0_1"
F_NORMALIZED_MOMENT_0_0_2 = "NormalizedMoment_0_0_2"
F_NORMALIZED_MOMENT_0_0_3 = "NormalizedMoment_0_0_3"
F_NORMALIZED_MOMENT_0_1_0 = "NormalizedMoment_0_1_0"
F_NORMALIZED_MOMENT_0_1_1 = "NormalizedMoment_0_1_1"
F_NORMALIZED_MOMENT_0_1_2 = "NormalizedMoment_0_1_2"
F_NORMALIZED_MOMENT_0_1_3 = "NormalizedMoment_0_1_3"
F_NORMALIZED_MOMENT_0_2_0 = "NormalizedMoment_0_2_0"
F_NORMALIZED_MOMENT_0_2_1 = "NormalizedMoment_0_2_1"
F_NORMALIZED_MOMENT_0_2_2 = "NormalizedMoment_0_2_2"
F_NORMALIZED_MOMENT_0_2_3 = "NormalizedMoment_0_2_3"
F_NORMALIZED_MOMENT_0_3_0 = "NormalizedMoment_0_3_0"
F_NORMALIZED_MOMENT_0_3_1 = "NormalizedMoment_0_3_1"
F_NORMALIZED_MOMENT_0_3_2 = "NormalizedMoment_0_3_2"
F_NORMALIZED_MOMENT_0_3_3 = "NormalizedMoment_0_3_3"
F_NORMALIZED_MOMENT_1_0_0 = "NormalizedMoment_1_0_0"
F_NORMALIZED_MOMENT_1_0_1 = "NormalizedMoment_1_0_1"
F_NORMALIZED_MOMENT_1_0_2 = "NormalizedMoment_1_0_2"
F_NORMALIZED_MOMENT_1_0_3 = "NormalizedMoment_1_0_3"
F_NORMALIZED_MOMENT_1_1_0 = "NormalizedMoment_1_1_0"
F_NORMALIZED_MOMENT_1_1_1 = "NormalizedMoment_1_1_1"
F_NORMALIZED_MOMENT_1_1_2 = "NormalizedMoment_1_1_2"
F_NORMALIZED_MOMENT_1_1_3 = "NormalizedMoment_1_1_3"
F_NORMALIZED_MOMENT_1_2_0 = "NormalizedMoment_1_2_0"
F_NORMALIZED_MOMENT_1_2_1 = "NormalizedMoment_1_2_1"
F_NORMALIZED_MOMENT_1_2_2 = "NormalizedMoment_1_2_2"
F_NORMALIZED_MOMENT_1_2_3 = "NormalizedMoment_1_2_3"
F_NORMALIZED_MOMENT_1_3_0 = "NormalizedMoment_1_3_0"
F_NORMALIZED_MOMENT_1_3_1 = "NormalizedMoment_1_3_1"
F_NORMALIZED_MOMENT_1_3_2 = "NormalizedMoment_1_3_2"
F_NORMALIZED_MOMENT_1_3_3 = "NormalizedMoment_1_3_3"
F_NORMALIZED_MOMENT_2_0_0 = "NormalizedMoment_2_0_0"
F_NORMALIZED_MOMENT_2_0_1 = "NormalizedMoment_2_0_1"
F_NORMALIZED_MOMENT_2_0_2 = "NormalizedMoment_2_0_2"
F_NORMALIZED_MOMENT_2_0_3 = "NormalizedMoment_2_0_3"
F_NORMALIZED_MOMENT_2_1_0 = "NormalizedMoment_2_1_0"
F_NORMALIZED_MOMENT_2_1_1 = "NormalizedMoment_2_1_1"
F_NORMALIZED_MOMENT_2_1_2 = "NormalizedMoment_2_1_2"
F_NORMALIZED_MOMENT_2_1_3 = "NormalizedMoment_2_1_3"
F_NORMALIZED_MOMENT_2_2_0 = "NormalizedMoment_2_2_0"
F_NORMALIZED_MOMENT_2_2_1 = "NormalizedMoment_2_2_1"
F_NORMALIZED_MOMENT_2_2_2 = "NormalizedMoment_2_2_2"
F_NORMALIZED_MOMENT_2_2_3 = "NormalizedMoment_2_2_3"
F_NORMALIZED_MOMENT_2_3_0 = "NormalizedMoment_2_3_0"
F_NORMALIZED_MOMENT_2_3_1 = "NormalizedMoment_2_3_1"
F_NORMALIZED_MOMENT_2_3_2 = "NormalizedMoment_2_3_2"
F_NORMALIZED_MOMENT_2_3_3 = "NormalizedMoment_2_3_3"
F_NORMALIZED_MOMENT_3_0_0 = "NormalizedMoment_3_0_0"
F_NORMALIZED_MOMENT_3_0_1 = "NormalizedMoment_3_0_1"
F_NORMALIZED_MOMENT_3_0_2 = "NormalizedMoment_3_0_2"
F_NORMALIZED_MOMENT_3_0_3 = "NormalizedMoment_3_0_3"
F_NORMALIZED_MOMENT_3_1_0 = "NormalizedMoment_3_1_0"
F_NORMALIZED_MOMENT_3_1_1 = "NormalizedMoment_3_1_1"
F_NORMALIZED_MOMENT_3_1_2 = "NormalizedMoment_3_1_2"
F_NORMALIZED_MOMENT_3_1_3 = "NormalizedMoment_3_1_3"
F_NORMALIZED_MOMENT_3_2_0 = "NormalizedMoment_3_2_0"
F_NORMALIZED_MOMENT_3_2_1 = "NormalizedMoment_3_2_1"
F_NORMALIZED_MOMENT_3_2_2 = "NormalizedMoment_3_2_2"
F_NORMALIZED_MOMENT_3_2_3 = "NormalizedMoment_3_2_3"
F_NORMALIZED_MOMENT_3_3_0 = "NormalizedMoment_3_3_0"
F_NORMALIZED_MOMENT_3_3_1 = "NormalizedMoment_3_3_1"
F_NORMALIZED_MOMENT_3_3_2 = "NormalizedMoment_3_3_2"
F_NORMALIZED_MOMENT_3_3_3 = "NormalizedMoment_3_3_3"

F_CENTRAL_MOMENT_0_0_0 = "CentralMoment_0_0_0"
F_CENTRAL_MOMENT_0_0_1 = "CentralMoment_0_0_1"
F_CENTRAL_MOMENT_0_0_2 = "CentralMoment_0_0_2"
F_CENTRAL_MOMENT_0_0_3 = "CentralMoment_0_0_3"
F_CENTRAL_MOMENT_0_1_0 = "CentralMoment_0_1_0"
F_CENTRAL_MOMENT_0_1_1 = "CentralMoment_0_1_1"
F_CENTRAL_MOMENT_0_1_2 = "CentralMoment_0_1_2"
F_CENTRAL_MOMENT_0_1_3 = "CentralMoment_0_1_3"
F_CENTRAL_MOMENT_0_2_0 = "CentralMoment_0_2_0"
F_CENTRAL_MOMENT_0_2_1 = "CentralMoment_0_2_1"
F_CENTRAL_MOMENT_0_2_2 = "CentralMoment_0_2_2"
F_CENTRAL_MOMENT_0_2_3 = "CentralMoment_0_2_3"
F_CENTRAL_MOMENT_0_3_0 = "CentralMoment_0_3_0"
F_CENTRAL_MOMENT_0_3_1 = "CentralMoment_0_3_1"
F_CENTRAL_MOMENT_0_3_2 = "CentralMoment_0_3_2"
F_CENTRAL_MOMENT_0_3_3 = "CentralMoment_0_3_3"
F_CENTRAL_MOMENT_1_0_0 = "CentralMoment_1_0_0"
F_CENTRAL_MOMENT_1_0_1 = "CentralMoment_1_0_1"
F_CENTRAL_MOMENT_1_0_2 = "CentralMoment_1_0_2"
F_CENTRAL_MOMENT_1_0_3 = "CentralMoment_1_0_3"
F_CENTRAL_MOMENT_1_1_0 = "CentralMoment_1_1_0"
F_CENTRAL_MOMENT_1_1_1 = "CentralMoment_1_1_1"
F_CENTRAL_MOMENT_1_1_2 = "CentralMoment_1_1_2"
F_CENTRAL_MOMENT_1_1_3 = "CentralMoment_1_1_3"
F_CENTRAL_MOMENT_1_2_0 = "CentralMoment_1_2_0"
F_CENTRAL_MOMENT_1_2_1 = "CentralMoment_1_2_1"
F_CENTRAL_MOMENT_1_2_2 = "CentralMoment_1_2_2"
F_CENTRAL_MOMENT_1_2_3 = "CentralMoment_1_2_3"
F_CENTRAL_MOMENT_1_3_0 = "CentralMoment_1_3_0"
F_CENTRAL_MOMENT_1_3_1 = "CentralMoment_1_3_1"
F_CENTRAL_MOMENT_1_3_2 = "CentralMoment_1_3_2"
F_CENTRAL_MOMENT_1_3_3 = "CentralMoment_1_3_3"
F_CENTRAL_MOMENT_2_0_0 = "CentralMoment_2_0_0"
F_CENTRAL_MOMENT_2_0_1 = "CentralMoment_2_0_1"
F_CENTRAL_MOMENT_2_0_2 = "CentralMoment_2_0_2"
F_CENTRAL_MOMENT_2_0_3 = "CentralMoment_2_0_3"
F_CENTRAL_MOMENT_2_1_0 = "CentralMoment_2_1_0"
F_CENTRAL_MOMENT_2_1_1 = "CentralMoment_2_1_1"
F_CENTRAL_MOMENT_2_1_2 = "CentralMoment_2_1_2"
F_CENTRAL_MOMENT_2_1_3 = "CentralMoment_2_1_3"
F_CENTRAL_MOMENT_2_2_0 = "CentralMoment_2_2_0"
F_CENTRAL_MOMENT_2_2_1 = "CentralMoment_2_2_1"
F_CENTRAL_MOMENT_2_2_2 = "CentralMoment_2_2_2"
F_CENTRAL_MOMENT_2_2_3 = "CentralMoment_2_2_3"
F_CENTRAL_MOMENT_2_3_0 = "CentralMoment_2_3_0"
F_CENTRAL_MOMENT_2_3_1 = "CentralMoment_2_3_1"
F_CENTRAL_MOMENT_2_3_2 = "CentralMoment_2_3_2"
F_CENTRAL_MOMENT_2_3_3 = "CentralMoment_2_3_3"
F_CENTRAL_MOMENT_3_0_0 = "CentralMoment_3_0_0"
F_CENTRAL_MOMENT_3_0_1 = "CentralMoment_3_0_1"
F_CENTRAL_MOMENT_3_0_2 = "CentralMoment_3_0_2"
F_CENTRAL_MOMENT_3_0_3 = "CentralMoment_3_0_3"
F_CENTRAL_MOMENT_3_1_0 = "CentralMoment_3_1_0"
F_CENTRAL_MOMENT_3_1_1 = "CentralMoment_3_1_1"
F_CENTRAL_MOMENT_3_1_2 = "CentralMoment_3_1_2"
F_CENTRAL_MOMENT_3_1_3 = "CentralMoment_3_1_3"
F_CENTRAL_MOMENT_3_2_0 = "CentralMoment_3_2_0"
F_CENTRAL_MOMENT_3_2_1 = "CentralMoment_3_2_1"
F_CENTRAL_MOMENT_3_2_2 = "CentralMoment_3_2_2"
F_CENTRAL_MOMENT_3_2_3 = "CentralMoment_3_2_3"
F_CENTRAL_MOMENT_3_3_0 = "CentralMoment_3_3_0"
F_CENTRAL_MOMENT_3_3_1 = "CentralMoment_3_3_1"
F_CENTRAL_MOMENT_3_3_2 = "CentralMoment_3_3_2"
F_CENTRAL_MOMENT_3_3_3 = "CentralMoment_3_3_3"

"""The non-Zernike features"""
F_STD_2D = [
    F_AREA,
    F_PERIMETER,
    F_MAXIMUM_RADIUS,
    F_MEAN_RADIUS,
    F_MEDIAN_RADIUS,
    F_MIN_FERET_DIAMETER,
    F_MAX_FERET_DIAMETER,
    F_ORIENTATION,
    F_ECCENTRICITY,
    F_FORM_FACTOR,
    F_SOLIDITY,
    F_CONVEX_AREA,
    F_COMPACTNESS,
    F_BBOX_AREA,
]
F_STD_3D = [
    F_VOLUME,
    F_SURFACE_AREA,
    F_CENTER_Z,
    F_BBOX_VOLUME,
    F_MIN_Z,
    F_MAX_Z,
]
F_ADV_2D = [
    F_SPATIAL_MOMENT_0_0,
    F_SPATIAL_MOMENT_0_1,
    F_SPATIAL_MOMENT_0_2,
    F_SPATIAL_MOMENT_0_3,
    F_SPATIAL_MOMENT_1_0,
    F_SPATIAL_MOMENT_1_1,
    F_SPATIAL_MOMENT_1_2,
    F_SPATIAL_MOMENT_1_3,
    F_SPATIAL_MOMENT_2_0,
    F_SPATIAL_MOMENT_2_1,
    F_SPATIAL_MOMENT_2_2,
    F_SPATIAL_MOMENT_2_3,
    F_CENTRAL_MOMENT_0_0,
    F_CENTRAL_MOMENT_0_1,
    F_CENTRAL_MOMENT_0_2,
    F_CENTRAL_MOMENT_0_3,
    F_CENTRAL_MOMENT_1_0,
    F_CENTRAL_MOMENT_1_1,
    F_CENTRAL_MOMENT_1_2,
    F_CENTRAL_MOMENT_1_3,
    F_CENTRAL_MOMENT_2_0,
    F_CENTRAL_MOMENT_2_1,
    F_CENTRAL_MOMENT_2_2,
    F_CENTRAL_MOMENT_2_3,
    F_NORMALIZED_MOMENT_0_0,
    F_NORMALIZED_MOMENT_0_1,
    F_NORMALIZED_MOMENT_0_2,
    F_NORMALIZED_MOMENT_0_3,
    F_NORMALIZED_MOMENT_1_0,
    F_NORMALIZED_MOMENT_1_1,
    F_NORMALIZED_MOMENT_1_2,
    F_NORMALIZED_MOMENT_1_3,
    F_NORMALIZED_MOMENT_2_0,
    F_NORMALIZED_MOMENT_2_1,
    F_NORMALIZED_MOMENT_2_2,
    F_NORMALIZED_MOMENT_2_3,
    F_NORMALIZED_MOMENT_3_0,
    F_NORMALIZED_MOMENT_3_1,
    F_NORMALIZED_MOMENT_3_2,
    F_NORMALIZED_MOMENT_3_3,
    F_HU_MOMENT_0,
    F_HU_MOMENT_1,
    F_HU_MOMENT_2,
    F_HU_MOMENT_3,
    F_HU_MOMENT_4,
    F_HU_MOMENT_5,
    F_HU_MOMENT_6,
    F_INERTIA_TENSOR_0_0,
    F_INERTIA_TENSOR_0_1,
    F_INERTIA_TENSOR_1_0,
    F_INERTIA_TENSOR_1_1,
    F_INERTIA_TENSOR_EIGENVALUES_0,
    F_INERTIA_TENSOR_EIGENVALUES_1,
]
F_ADV_3D = [F_SOLIDITY]
F_STANDARD = [
    F_EXTENT,
    F_EULER_NUMBER,
    F_EQUIVALENT_DIAMETER,
    F_MAJOR_AXIS_LENGTH,
    F_MINOR_AXIS_LENGTH,
    F_CENTER_X,
    F_CENTER_Y,
    F_MIN_X,
    F_MIN_Y,
    F_MAX_X,
    F_MAX_Y,
]

"""
calculate_advanced : bool, optional
    If True calculate additional statistics for object moments 
    and intertia tensors in **2D mode**. These features should not require much 
    additional time to calculate, but do add many additional columns to the 
    resulting output files.

    For 3D images this setting enables the Solidity measurement, which can be 
    time-consuming to calculate.
    
calculate_zernikes : bool, optional
    If True calculate the Zernike shape features. Because the first 10 
    Zernike polynomials (from order 0 to order 9) are calculated, this operation 
    can be time consuming if the image contains a lot of objects. Set as False
    if you are measuring 3D objects with this module.
    
new_features : bool, optional
   If true calculate additional features not present in CellProfiler4 (e.g., perimeter_crofton).
"""


def _single_slice_inputs(
    masks: NDArray[numpy.integer],
    pixels: NDArray[numpy.floating] | None,
) -> tuple[NDArray[numpy.integer], NDArray[numpy.floating] | None]:
    """Use the sole Z plane without discarding pixel-shape validation."""
    if masks.ndim == 3 and masks.shape[0] == 1:
        if pixels is not None:
            # Match regionprops: an optional intensity-channel axis is last.
            if pixels.ndim not in (3, 4) or pixels.shape[:3] != masks.shape:
                raise ValueError(
                    "Label and intensity image shapes must match, "
                    "except for channel (last) axis."
                )
            pixels = pixels[0]
        masks = masks[0]
    return masks, pixels


@batch_dispatch
def get_sizeshape(
    masks: NDArray[numpy.integer],
    pixels: NDArray[numpy.floating] | None,
    calculate_advanced: bool = False,
    new_features: bool = True,
    spacing: Optional[tuple[float, ...]] = None,
    *,
    border_surface_policy: str = "closed",
) -> dict[str, NDArray[numpy.floating]] | list[dict[str, NDArray[numpy.floating]]]:
    """Compute the size/shape measurements for multiple object masks.

    Advanced measurements are opt-in; ``new_features`` remains enabled.
    Set ``calculate_advanced=True`` to restore the previous full column set.

    Labels must be contiguous ``1..N`` (see :func:`cp_measure._sanitize.sanitize`).
    Singleton-Z inputs use 2D measurements, including the empty-mask schema.
    As for explicit 2D inputs, measurements are in pixels; ``spacing`` applies
    only to the 3D surface-area calculation. A batch (list/tuple or 4D array)
    returns one dict per image.

    The 3D ``SurfaceArea`` is the area of a closed surface, so it does not depend
    on where the object lies in the volume. ``border_surface_policy="open"``
    restores CellProfiler's surface, which is open where the object touches a
    face of the volume. With ``"open"``, an object that fills the volume raises
    ``ValueError``, as in CellProfiler.

    In 3D, ``ConvexArea`` and ``Solidity`` are NaN for an object without a 3D
    convex hull, i.e. a flat object, a line or a single voxel.
    """
    return _get_sizeshape(
        masks, pixels, calculate_advanced, new_features, spacing, border_surface_policy
    )


def _convex_volume_3d(labels: NDArray[numpy.integer]) -> NDArray[numpy.floating]:
    """regionprops' ``area_convex`` of each object of a 3D label volume. For an object
    without a 3D hull, skimage counts 0 voxels and warns. The warning is dropped."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "Failed to get convex hull image")
        return skimage.measure.regionprops_table(labels, properties=["area_convex"])[
            "area_convex"
        ]


def _get_sizeshape(
    masks: NDArray[numpy.integer],
    pixels: NDArray[numpy.floating] | None,
    calculate_advanced: bool,
    new_features: bool,
    spacing: Optional[tuple[float, ...]],
    border_surface_policy: str = "closed",
    convex_volume: Callable[[NDArray], NDArray[numpy.floating]] = _convex_volume_3d,
) -> dict[str, NDArray[numpy.floating]]:
    """:func:`get_sizeshape` for one image. ``convex_volume(labels)`` gives each 3D
    object's ``area_convex``, and 0 for an object without a 3D hull."""
    if border_surface_policy not in ("closed", "open"):
        raise ValueError("border_surface_policy must be 'closed' or 'open'")
    masks, pixels = _single_slice_inputs(masks, pixels)
    # Properties available for both 2d and 3d
    desired_properties = [
        "image",
        "area",
        "area_bbox",
        "equivalent_diameter_area",
        "bbox",
        "centroid",
        "euler_number",
        "extent",
    ]

    # Features not in CellProfiler 4
    if new_features:
        desired_properties += ["area_filled"]

    if masks.ndim == 2:
        # 2D requests NOTHING moment-related from regionprops: the spatial / central / normalized
        # / Hu moments, the inertia tensor, AND the axis lengths / eccentricity / orientation are
        # all derived from the `spatial_moments_2d` central moments below (option B), so
        # regionprops never runs its per-region moment einsum.
        desired_properties += ["area_convex", "perimeter", "solidity"]
        if new_features:
            desired_properties += ["perimeter_crofton"]
    else:
        # 3D: axis lengths still come from regionprops (3D moments are out of scope here).
        desired_properties += ["axis_major_length", "axis_minor_length"]
        # These advanced props were not in CP4 for 3D images
        if calculate_advanced and new_features:
            desired_properties += [
                "inertia_tensor",
                "inertia_tensor_eigvals",
                "moments",
                "moments_central",
                "moments_normalized",
            ]

    labels = masks
    nobjects = int(masks.max())  # contiguous 1..N (see cp_measure._sanitize)
    results: dict[str, NDArray[numpy.floating]] = {}
    if labels.ndim == 2:
        props = skimage.measure.regionprops_table(
            labels, pixels, properties=desired_properties
        )

        # Option B: every moment-derived 2D feature (spatial / central / normalized / Hu moments,
        # the inertia tensor, AND axis lengths / eccentricity / orientation) comes from this one
        # batched-moment pass, so regionprops above ran no moment einsum.
        raw, central, normalized, hu = spatial_moments_2d(labels)
        inertia = inertia_2d(central)
        axis_major, axis_minor, eccentricity, orientation = (
            axes_eccentricity_orientation(inertia)
        )

        formfactor = 4.0 * numpy.pi * props["area"] / props["perimeter"] ** 2
        denom = [max(x, 1) for x in 4.0 * numpy.pi * props["area"]]
        compactness = props["perimeter"] ** 2 / denom

        max_radius = numpy.zeros(nobjects)
        median_radius = numpy.zeros(nobjects)
        mean_radius = numpy.zeros(nobjects)
        for index, mini_image in enumerate(props["image"]):
            # Pad image to assist distance transform
            mini_image = numpy.pad(mini_image, 1)
            distances = scipy.ndimage.distance_transform_edt(mini_image)

            inside = distances[mini_image]
            max_radius[index] = inside.max()
            mean_radius[index] = inside.mean()
            median_radius[index] = numpy.median(inside)

        results |= {
            F_AREA: props["area"],
            F_BBOX_AREA: props["area_bbox"],
            F_CONVEX_AREA: props["area_convex"],
            F_EQUIVALENT_DIAMETER: props["equivalent_diameter_area"],
            F_PERIMETER: props["perimeter"],
            F_MAJOR_AXIS_LENGTH: axis_major,
            F_MINOR_AXIS_LENGTH: axis_minor,
            F_ECCENTRICITY: eccentricity,
            F_ORIENTATION: orientation * (180 / numpy.pi),
            F_CENTER_X: props["centroid-1"],
            F_CENTER_Y: props["centroid-0"],
            F_MIN_X: props["bbox-1"],
            F_MAX_X: props["bbox-3"],
            F_MIN_Y: props["bbox-0"],
            F_MAX_Y: props["bbox-2"],
            F_FORM_FACTOR: formfactor,
            F_EXTENT: props["extent"],
            F_SOLIDITY: props["solidity"],
            F_COMPACTNESS: compactness,
            F_EULER_NUMBER: props["euler_number"],
            F_MAXIMUM_RADIUS: max_radius,
            F_MEAN_RADIUS: mean_radius,
            F_MEDIAN_RADIUS: median_radius,
        }

        if new_features:
            results |= {
                F_CONVEX_AREA: props["area_convex"],
                F_FILLED_AREA: props["area_filled"],
            }

        if calculate_advanced:
            # Spatial / central / normalized / Hu moments and the inertia tensor all come from the
            # batched `central` + the single `inertia_2d` computed above — regionprops ran no
            # moment einsum. moment_feature_dict owns the 53 feature names / orders.
            results |= moment_feature_dict(raw, central, normalized, hu, inertia)

        if new_features:
            results |= {
                F_PERIMETER_CROFTON: props["perimeter_crofton"],
                F_FILLED_AREA: props["area_filled"],
            }

    else:
        props = skimage.measure.regionprops_table(
            labels, pixels, properties=desired_properties
        )
        # The hull is the slowest 3D property by far, so it is built only when a
        # column uses it.
        if new_features or calculate_advanced:
            convex = convex_volume(labels)
            # A flat object, a line and a single voxel have no 3D hull. Their
            # convex volume and solidity are undefined, not 0 and infinite.
            convex = numpy.where(convex > 0, convex, numpy.nan)

        # SurfaceArea
        distinct_labels = numpy.unique(labels[labels > 0])
        surface_areas = numpy.zeros(len(distinct_labels))
        # Marching cubes needs background around the object. Padding its bounding-box
        # mask gives it on every side. CellProfiler grows the box within the volume
        # instead, so its surface stays open where the object touches a volume face.
        for idx, label in enumerate(distinct_labels):
            if border_surface_policy == "closed":
                volume = numpy.pad(props["image"][idx], 1)
            else:
                slices = tuple(
                    slice(
                        max(props[f"bbox-{i}"][idx] - 1, 0),
                        min(props[f"bbox-{i + 3}"][idx] + 1, labels.shape[i]),
                    )
                    for i in range(3)
                )
                volume = labels[slices] == label
            spacing = spacing if spacing is not None else (1.0,) * labels.ndim
            verts, faces, _, _ = skimage.measure.marching_cubes(
                volume,
                method="lewiner",
                spacing=spacing,
                level=0,
            )
            surface_areas[idx] = skimage.measure.mesh_surface_area(verts, faces)

        results = results | {
            F_VOLUME: props["area"],
            F_SURFACE_AREA: surface_areas,
            F_MAJOR_AXIS_LENGTH: props["axis_major_length"],
            F_MINOR_AXIS_LENGTH: props["axis_minor_length"],
            F_CENTER_X: props["centroid-2"],
            F_CENTER_Y: props["centroid-1"],
            F_CENTER_Z: props["centroid-0"],
            F_BBOX_VOLUME: props["area_bbox"],
            F_MIN_X: props["bbox-2"],
            F_MAX_X: props["bbox-5"],
            F_MIN_Y: props["bbox-1"],
            F_MAX_Y: props["bbox-4"],
            F_MIN_Z: props["bbox-0"],
            F_MAX_Z: props["bbox-3"],
            F_EXTENT: props["extent"],
            F_EULER_NUMBER: props["euler_number"],
            F_EQUIVALENT_DIAMETER: props["equivalent_diameter_area"],
        }
        if calculate_advanced:
            results |= {
                F_SOLIDITY: props["area"] / convex,
            }
            if new_features:
                results |= {
                    F_SPATIAL_MOMENT_0_0_0: props["moments-0-0-0"],
                    F_SPATIAL_MOMENT_0_0_1: props["moments-0-0-1"],
                    F_SPATIAL_MOMENT_0_0_2: props["moments-0-0-2"],
                    F_SPATIAL_MOMENT_0_0_3: props["moments-0-0-3"],
                    F_SPATIAL_MOMENT_0_1_0: props["moments-0-1-0"],
                    F_SPATIAL_MOMENT_0_1_1: props["moments-0-1-1"],
                    F_SPATIAL_MOMENT_0_1_2: props["moments-0-1-2"],
                    F_SPATIAL_MOMENT_0_1_3: props["moments-0-1-3"],
                    F_SPATIAL_MOMENT_0_2_0: props["moments-0-2-0"],
                    F_SPATIAL_MOMENT_0_2_1: props["moments-0-2-1"],
                    F_SPATIAL_MOMENT_0_2_2: props["moments-0-2-2"],
                    F_SPATIAL_MOMENT_0_2_3: props["moments-0-2-3"],
                    F_SPATIAL_MOMENT_0_3_0: props["moments-0-3-0"],
                    F_SPATIAL_MOMENT_0_3_1: props["moments-0-3-1"],
                    F_SPATIAL_MOMENT_0_3_2: props["moments-0-3-2"],
                    F_SPATIAL_MOMENT_0_3_3: props["moments-0-3-3"],
                    F_SPATIAL_MOMENT_1_0_0: props["moments-1-0-0"],
                    F_SPATIAL_MOMENT_1_0_1: props["moments-1-0-1"],
                    F_SPATIAL_MOMENT_1_0_2: props["moments-1-0-2"],
                    F_SPATIAL_MOMENT_1_0_3: props["moments-1-0-3"],
                    F_SPATIAL_MOMENT_1_1_0: props["moments-1-1-0"],
                    F_SPATIAL_MOMENT_1_1_1: props["moments-1-1-1"],
                    F_SPATIAL_MOMENT_1_1_2: props["moments-1-1-2"],
                    F_SPATIAL_MOMENT_1_1_3: props["moments-1-1-3"],
                    F_SPATIAL_MOMENT_1_2_0: props["moments-1-2-0"],
                    F_SPATIAL_MOMENT_1_2_1: props["moments-1-2-1"],
                    F_SPATIAL_MOMENT_1_2_2: props["moments-1-2-2"],
                    F_SPATIAL_MOMENT_1_2_3: props["moments-1-2-3"],
                    F_SPATIAL_MOMENT_1_3_0: props["moments-1-3-0"],
                    F_SPATIAL_MOMENT_1_3_1: props["moments-1-3-1"],
                    F_SPATIAL_MOMENT_1_3_2: props["moments-1-3-2"],
                    F_SPATIAL_MOMENT_1_3_3: props["moments-1-3-3"],
                    F_SPATIAL_MOMENT_2_0_0: props["moments-2-0-0"],
                    F_SPATIAL_MOMENT_2_0_1: props["moments-2-0-1"],
                    F_SPATIAL_MOMENT_2_0_2: props["moments-2-0-2"],
                    F_SPATIAL_MOMENT_2_0_3: props["moments-2-0-3"],
                    F_SPATIAL_MOMENT_2_1_0: props["moments-2-1-0"],
                    F_SPATIAL_MOMENT_2_1_1: props["moments-2-1-1"],
                    F_SPATIAL_MOMENT_2_1_2: props["moments-2-1-2"],
                    F_SPATIAL_MOMENT_2_1_3: props["moments-2-1-3"],
                    F_SPATIAL_MOMENT_2_2_0: props["moments-2-2-0"],
                    F_SPATIAL_MOMENT_2_2_1: props["moments-2-2-1"],
                    F_SPATIAL_MOMENT_2_2_2: props["moments-2-2-2"],
                    F_SPATIAL_MOMENT_2_2_3: props["moments-2-2-3"],
                    F_SPATIAL_MOMENT_2_3_0: props["moments-2-3-0"],
                    F_SPATIAL_MOMENT_2_3_1: props["moments-2-3-1"],
                    F_SPATIAL_MOMENT_2_3_2: props["moments-2-3-2"],
                    F_SPATIAL_MOMENT_2_3_3: props["moments-2-3-3"],
                    F_SPATIAL_MOMENT_3_0_0: props["moments-3-0-0"],
                    F_SPATIAL_MOMENT_3_0_1: props["moments-3-0-1"],
                    F_SPATIAL_MOMENT_3_0_2: props["moments-3-0-2"],
                    F_SPATIAL_MOMENT_3_0_3: props["moments-3-0-3"],
                    F_SPATIAL_MOMENT_3_1_0: props["moments-3-1-0"],
                    F_SPATIAL_MOMENT_3_1_1: props["moments-3-1-1"],
                    F_SPATIAL_MOMENT_3_1_2: props["moments-3-1-2"],
                    F_SPATIAL_MOMENT_3_1_3: props["moments-3-1-3"],
                    F_SPATIAL_MOMENT_3_2_0: props["moments-3-2-0"],
                    F_SPATIAL_MOMENT_3_2_1: props["moments-3-2-1"],
                    F_SPATIAL_MOMENT_3_2_2: props["moments-3-2-2"],
                    F_SPATIAL_MOMENT_3_2_3: props["moments-3-2-3"],
                    F_SPATIAL_MOMENT_3_3_0: props["moments-3-3-0"],
                    F_SPATIAL_MOMENT_3_3_1: props["moments-3-3-1"],
                    F_SPATIAL_MOMENT_3_3_2: props["moments-3-3-2"],
                    F_SPATIAL_MOMENT_3_3_3: props["moments-3-3-3"],
                    F_CENTRAL_MOMENT_0_0_0: props["moments_central-0-0-0"],
                    F_CENTRAL_MOMENT_0_0_1: props["moments_central-0-0-1"],
                    F_CENTRAL_MOMENT_0_0_2: props["moments_central-0-0-2"],
                    F_CENTRAL_MOMENT_0_0_3: props["moments_central-0-0-3"],
                    F_CENTRAL_MOMENT_0_1_0: props["moments_central-0-1-0"],
                    F_CENTRAL_MOMENT_0_1_1: props["moments_central-0-1-1"],
                    F_CENTRAL_MOMENT_0_1_2: props["moments_central-0-1-2"],
                    F_CENTRAL_MOMENT_0_1_3: props["moments_central-0-1-3"],
                    F_CENTRAL_MOMENT_0_2_0: props["moments_central-0-2-0"],
                    F_CENTRAL_MOMENT_0_2_1: props["moments_central-0-2-1"],
                    F_CENTRAL_MOMENT_0_2_2: props["moments_central-0-2-2"],
                    F_CENTRAL_MOMENT_0_2_3: props["moments_central-0-2-3"],
                    F_CENTRAL_MOMENT_0_3_0: props["moments_central-0-3-0"],
                    F_CENTRAL_MOMENT_0_3_1: props["moments_central-0-3-1"],
                    F_CENTRAL_MOMENT_0_3_2: props["moments_central-0-3-2"],
                    F_CENTRAL_MOMENT_0_3_3: props["moments_central-0-3-3"],
                    F_CENTRAL_MOMENT_1_0_0: props["moments_central-1-0-0"],
                    F_CENTRAL_MOMENT_1_0_1: props["moments_central-1-0-1"],
                    F_CENTRAL_MOMENT_1_0_2: props["moments_central-1-0-2"],
                    F_CENTRAL_MOMENT_1_0_3: props["moments_central-1-0-3"],
                    F_CENTRAL_MOMENT_1_1_0: props["moments_central-1-1-0"],
                    F_CENTRAL_MOMENT_1_1_1: props["moments_central-1-1-1"],
                    F_CENTRAL_MOMENT_1_1_2: props["moments_central-1-1-2"],
                    F_CENTRAL_MOMENT_1_1_3: props["moments_central-1-1-3"],
                    F_CENTRAL_MOMENT_1_2_0: props["moments_central-1-2-0"],
                    F_CENTRAL_MOMENT_1_2_1: props["moments_central-1-2-1"],
                    F_CENTRAL_MOMENT_1_2_2: props["moments_central-1-2-2"],
                    F_CENTRAL_MOMENT_1_2_3: props["moments_central-1-2-3"],
                    F_CENTRAL_MOMENT_1_3_0: props["moments_central-1-3-0"],
                    F_CENTRAL_MOMENT_1_3_1: props["moments_central-1-3-1"],
                    F_CENTRAL_MOMENT_1_3_2: props["moments_central-1-3-2"],
                    F_CENTRAL_MOMENT_1_3_3: props["moments_central-1-3-3"],
                    F_CENTRAL_MOMENT_2_0_0: props["moments_central-2-0-0"],
                    F_CENTRAL_MOMENT_2_0_1: props["moments_central-2-0-1"],
                    F_CENTRAL_MOMENT_2_0_2: props["moments_central-2-0-2"],
                    F_CENTRAL_MOMENT_2_0_3: props["moments_central-2-0-3"],
                    F_CENTRAL_MOMENT_2_1_0: props["moments_central-2-1-0"],
                    F_CENTRAL_MOMENT_2_1_1: props["moments_central-2-1-1"],
                    F_CENTRAL_MOMENT_2_1_2: props["moments_central-2-1-2"],
                    F_CENTRAL_MOMENT_2_1_3: props["moments_central-2-1-3"],
                    F_CENTRAL_MOMENT_2_2_0: props["moments_central-2-2-0"],
                    F_CENTRAL_MOMENT_2_2_1: props["moments_central-2-2-1"],
                    F_CENTRAL_MOMENT_2_2_2: props["moments_central-2-2-2"],
                    F_CENTRAL_MOMENT_2_2_3: props["moments_central-2-2-3"],
                    F_CENTRAL_MOMENT_2_3_0: props["moments_central-2-3-0"],
                    F_CENTRAL_MOMENT_2_3_1: props["moments_central-2-3-1"],
                    F_CENTRAL_MOMENT_2_3_2: props["moments_central-2-3-2"],
                    F_CENTRAL_MOMENT_2_3_3: props["moments_central-2-3-3"],
                    F_CENTRAL_MOMENT_3_0_0: props["moments_central-3-0-0"],
                    F_CENTRAL_MOMENT_3_0_1: props["moments_central-3-0-1"],
                    F_CENTRAL_MOMENT_3_0_2: props["moments_central-3-0-2"],
                    F_CENTRAL_MOMENT_3_0_3: props["moments_central-3-0-3"],
                    F_CENTRAL_MOMENT_3_1_0: props["moments_central-3-1-0"],
                    F_CENTRAL_MOMENT_3_1_1: props["moments_central-3-1-1"],
                    F_CENTRAL_MOMENT_3_1_2: props["moments_central-3-1-2"],
                    F_CENTRAL_MOMENT_3_1_3: props["moments_central-3-1-3"],
                    F_CENTRAL_MOMENT_3_2_0: props["moments_central-3-2-0"],
                    F_CENTRAL_MOMENT_3_2_1: props["moments_central-3-2-1"],
                    F_CENTRAL_MOMENT_3_2_2: props["moments_central-3-2-2"],
                    F_CENTRAL_MOMENT_3_2_3: props["moments_central-3-2-3"],
                    F_CENTRAL_MOMENT_3_3_0: props["moments_central-3-3-0"],
                    F_CENTRAL_MOMENT_3_3_1: props["moments_central-3-3-1"],
                    F_CENTRAL_MOMENT_3_3_2: props["moments_central-3-3-2"],
                    F_CENTRAL_MOMENT_3_3_3: props["moments_central-3-3-3"],
                    F_NORMALIZED_MOMENT_0_0_0: props["moments_normalized-0-0-0"],
                    F_NORMALIZED_MOMENT_0_0_1: props["moments_normalized-0-0-1"],
                    F_NORMALIZED_MOMENT_0_0_2: props["moments_normalized-0-0-2"],
                    F_NORMALIZED_MOMENT_0_0_3: props["moments_normalized-0-0-3"],
                    F_NORMALIZED_MOMENT_0_1_0: props["moments_normalized-0-1-0"],
                    F_NORMALIZED_MOMENT_0_1_1: props["moments_normalized-0-1-1"],
                    F_NORMALIZED_MOMENT_0_1_2: props["moments_normalized-0-1-2"],
                    F_NORMALIZED_MOMENT_0_1_3: props["moments_normalized-0-1-3"],
                    F_NORMALIZED_MOMENT_0_2_0: props["moments_normalized-0-2-0"],
                    F_NORMALIZED_MOMENT_0_2_1: props["moments_normalized-0-2-1"],
                    F_NORMALIZED_MOMENT_0_2_2: props["moments_normalized-0-2-2"],
                    F_NORMALIZED_MOMENT_0_2_3: props["moments_normalized-0-2-3"],
                    F_NORMALIZED_MOMENT_0_3_0: props["moments_normalized-0-3-0"],
                    F_NORMALIZED_MOMENT_0_3_1: props["moments_normalized-0-3-1"],
                    F_NORMALIZED_MOMENT_0_3_2: props["moments_normalized-0-3-2"],
                    F_NORMALIZED_MOMENT_0_3_3: props["moments_normalized-0-3-3"],
                    F_NORMALIZED_MOMENT_1_0_0: props["moments_normalized-1-0-0"],
                    F_NORMALIZED_MOMENT_1_0_1: props["moments_normalized-1-0-1"],
                    F_NORMALIZED_MOMENT_1_0_2: props["moments_normalized-1-0-2"],
                    F_NORMALIZED_MOMENT_1_0_3: props["moments_normalized-1-0-3"],
                    F_NORMALIZED_MOMENT_1_1_0: props["moments_normalized-1-1-0"],
                    F_NORMALIZED_MOMENT_1_1_1: props["moments_normalized-1-1-1"],
                    F_NORMALIZED_MOMENT_1_1_2: props["moments_normalized-1-1-2"],
                    F_NORMALIZED_MOMENT_1_1_3: props["moments_normalized-1-1-3"],
                    F_NORMALIZED_MOMENT_1_2_0: props["moments_normalized-1-2-0"],
                    F_NORMALIZED_MOMENT_1_2_1: props["moments_normalized-1-2-1"],
                    F_NORMALIZED_MOMENT_1_2_2: props["moments_normalized-1-2-2"],
                    F_NORMALIZED_MOMENT_1_2_3: props["moments_normalized-1-2-3"],
                    F_NORMALIZED_MOMENT_1_3_0: props["moments_normalized-1-3-0"],
                    F_NORMALIZED_MOMENT_1_3_1: props["moments_normalized-1-3-1"],
                    F_NORMALIZED_MOMENT_1_3_2: props["moments_normalized-1-3-2"],
                    F_NORMALIZED_MOMENT_1_3_3: props["moments_normalized-1-3-3"],
                    F_NORMALIZED_MOMENT_2_0_0: props["moments_normalized-2-0-0"],
                    F_NORMALIZED_MOMENT_2_0_1: props["moments_normalized-2-0-1"],
                    F_NORMALIZED_MOMENT_2_0_2: props["moments_normalized-2-0-2"],
                    F_NORMALIZED_MOMENT_2_0_3: props["moments_normalized-2-0-3"],
                    F_NORMALIZED_MOMENT_2_1_0: props["moments_normalized-2-1-0"],
                    F_NORMALIZED_MOMENT_2_1_1: props["moments_normalized-2-1-1"],
                    F_NORMALIZED_MOMENT_2_1_2: props["moments_normalized-2-1-2"],
                    F_NORMALIZED_MOMENT_2_1_3: props["moments_normalized-2-1-3"],
                    F_NORMALIZED_MOMENT_2_2_0: props["moments_normalized-2-2-0"],
                    F_NORMALIZED_MOMENT_2_2_1: props["moments_normalized-2-2-1"],
                    F_NORMALIZED_MOMENT_2_2_2: props["moments_normalized-2-2-2"],
                    F_NORMALIZED_MOMENT_2_2_3: props["moments_normalized-2-2-3"],
                    F_NORMALIZED_MOMENT_2_3_0: props["moments_normalized-2-3-0"],
                    F_NORMALIZED_MOMENT_2_3_1: props["moments_normalized-2-3-1"],
                    F_NORMALIZED_MOMENT_2_3_2: props["moments_normalized-2-3-2"],
                    F_NORMALIZED_MOMENT_2_3_3: props["moments_normalized-2-3-3"],
                    F_NORMALIZED_MOMENT_3_0_0: props["moments_normalized-3-0-0"],
                    F_NORMALIZED_MOMENT_3_0_1: props["moments_normalized-3-0-1"],
                    F_NORMALIZED_MOMENT_3_0_2: props["moments_normalized-3-0-2"],
                    F_NORMALIZED_MOMENT_3_0_3: props["moments_normalized-3-0-3"],
                    F_NORMALIZED_MOMENT_3_1_0: props["moments_normalized-3-1-0"],
                    F_NORMALIZED_MOMENT_3_1_1: props["moments_normalized-3-1-1"],
                    F_NORMALIZED_MOMENT_3_1_2: props["moments_normalized-3-1-2"],
                    F_NORMALIZED_MOMENT_3_1_3: props["moments_normalized-3-1-3"],
                    F_NORMALIZED_MOMENT_3_2_0: props["moments_normalized-3-2-0"],
                    F_NORMALIZED_MOMENT_3_2_1: props["moments_normalized-3-2-1"],
                    F_NORMALIZED_MOMENT_3_2_2: props["moments_normalized-3-2-2"],
                    F_NORMALIZED_MOMENT_3_2_3: props["moments_normalized-3-2-3"],
                    F_NORMALIZED_MOMENT_3_3_0: props["moments_normalized-3-3-0"],
                    F_NORMALIZED_MOMENT_3_3_1: props["moments_normalized-3-3-1"],
                    F_NORMALIZED_MOMENT_3_3_2: props["moments_normalized-3-3-2"],
                    F_NORMALIZED_MOMENT_3_3_3: props["moments_normalized-3-3-3"],
                    F_INERTIA_TENSOR_0_0: props["inertia_tensor-0-0"],
                    F_INERTIA_TENSOR_0_1: props["inertia_tensor-0-1"],
                    F_INERTIA_TENSOR_0_2: props["inertia_tensor-0-2"],
                    F_INERTIA_TENSOR_1_0: props["inertia_tensor-1-0"],
                    F_INERTIA_TENSOR_1_1: props["inertia_tensor-1-1"],
                    F_INERTIA_TENSOR_1_2: props["inertia_tensor-1-2"],
                    F_INERTIA_TENSOR_2_0: props["inertia_tensor-2-0"],
                    F_INERTIA_TENSOR_2_1: props["inertia_tensor-2-1"],
                    F_INERTIA_TENSOR_2_2: props["inertia_tensor-2-2"],
                    F_INERTIA_TENSOR_EIGENVALUES_0: props["inertia_tensor_eigvals-0"],
                    F_INERTIA_TENSOR_EIGENVALUES_1: props["inertia_tensor_eigvals-1"],
                    F_INERTIA_TENSOR_EIGENVALUES_2: props["inertia_tensor_eigvals-2"],
                }
        if new_features:
            results |= {
                F_FILLED_VOLUME: props["area_filled"],
                F_CONVEX_VOLUME: convex,
            }

    return results


@batch_dispatch
def get_zernike(
    masks: NDArray[numpy.integer],
    pixels: NDArray[numpy.floating] | None,
    zernike_numbers: int = 9,
    *,
    legacy_boundary: bool = False,
) -> dict[str, NDArray[numpy.floating]] | list[dict[str, NDArray[numpy.floating]]]:
    """Zernike shape features (including singleton-Z volumes); pixels are unused.

    Labels must be contiguous ``1..N`` (see :func:`cp_measure._sanitize.sanitize`).
    A batch (list/tuple or 4D array) returns one dict per image.
    ``legacy_boundary=True`` restores the previous strict unit-disk cutoff,
    including its position-dependent exclusion of rounded boundary pixels.
    The default includes boundary pixels within a squared-radius tolerance of 1e-9.
    """
    measured_masks = as_2d(masks)
    if measured_masks is None:
        return {}
    masks = measured_masks
    zernike_indexes = get_zernike_indexes(zernike_numbers + 1)

    real_sums, imag_sums, radii, _counts = _zernike_scores(
        masks, zernike_indexes, legacy_boundary=legacy_boundary
    )
    return _zernike_features(real_sums, imag_sums, radii, zernike_indexes)


def _zernike_features(
    real_sums: NDArray[numpy.floating],
    imag_sums: NDArray[numpy.floating],
    radii: NDArray[numpy.floating],
    zernike_indexes: NDArray[numpy.integer],
) -> dict[str, NDArray[numpy.floating]]:
    """Name and normalise the moment sums; shared with the numba backend."""
    return feature_dict(_zernike_block(real_sums, imag_sums, radii, zernike_indexes))


def _zernike_block(real_sums, imag_sums, radii, zernike_indexes):
    """:func:`_zernike_features` as ``(names, (features, objects) array)``."""
    areas = numpy.pi * radii * radii
    with numpy.errstate(divide="ignore", invalid="ignore"):
        score = numpy.sqrt(real_sums**2 + imag_sums**2) / areas[:, numpy.newaxis]
    return _zernike_names(tuple(map(tuple, zernike_indexes.tolist()))), score.T


@functools.cache
def _zernike_names(indexes: tuple) -> tuple[str, ...]:
    return tuple(f"Zernike_{n}_{m}" for n, m in indexes)


# Vertex pairs held in memory at once (about 4 MB)
_FERET_PAIRS = 50_000


def _feret_diameters(hull, counts):
    """Min and max Feret diameter of each object from its convex hull vertices
    (``hull`` rows grouped by object, in hull order; ``counts`` per object).

    The maximum is the largest distance between two vertices. The minimum is the
    smallest width: over the hull's edges, the largest distance of a vertex from
    the edge's line. Small objects are measured together over every (edge, vertex)
    pair of the same object, in chunks of about ``_FERET_PAIRS`` pairs; an object
    with more pairs is measured alone, a block of edges at a time. Same values as
    ``centrosome.cpmorphology.feret_diameter``.
    """
    min_diameter = numpy.zeros(len(counts))
    max_diameter = numpy.zeros(len(counts))
    point_bounds = numpy.r_[0, numpy.cumsum(counts)]
    large = counts**2 > _FERET_PAIRS
    for k in numpy.flatnonzero(large):
        points = hull[point_bounds[k] : point_bounds[k + 1]].astype(float)
        min_diameter[k], max_diameter[k] = _feret_large(points)
    small = numpy.flatnonzero(~large)
    # Runs of consecutive small objects, split into chunks of about _FERET_PAIRS
    run = numpy.cumsum(numpy.diff(small, prepend=-2) != 1)
    chunk = run * len(counts) + numpy.cumsum(counts[small] ** 2) // _FERET_PAIRS
    bounds = numpy.flatnonzero(numpy.diff(chunk, prepend=-1)).tolist() + [len(small)]
    for first, last in zip(bounds[:-1], bounds[1:]):
        objects = small[first:last]
        lo, hi = objects[0], objects[-1] + 1
        min_diameter[lo:hi], max_diameter[lo:hi] = _feret_chunk(
            hull[point_bounds[lo] : point_bounds[hi]], counts[lo:hi]
        )
    return min_diameter, max_diameter


def _feret_large(points):
    """:func:`_feret_diameters` of one object with many vertices, a block of
    ``u`` vertices at a time against all ``v``, so memory stays bounded."""
    n = len(points)
    edge = numpy.roll(points, -1, axis=0) - points
    block = max(1, _FERET_PAIRS // n)
    max2 = 0.0
    edge_width2 = numpy.empty(n)
    for start in range(0, n, block):
        u = slice(start, start + block)
        delta = points[numpy.newaxis] - points[u, numpy.newaxis]
        max2 = max(max2, (delta**2).sum(2).max())
        e = edge[u, numpy.newaxis]
        cross = e[..., 0] * delta[..., 1] - e[..., 1] * delta[..., 0]
        edge_width2[u] = (cross**2 / (e**2).sum(2)).max(1)
    return numpy.sqrt(edge_width2.min()), numpy.sqrt(max2)


def _feret_chunk(hull, counts):
    """:func:`_feret_diameters` for one chunk of objects."""
    min_diameter = numpy.zeros(len(counts))
    max_diameter = numpy.zeros(len(counts))
    measured = counts > 0
    points = hull.astype(float)
    start = numpy.cumsum(counts) - counts
    obj = numpy.repeat(numpy.arange(len(counts)), counts)
    # Every (u, v) pair of vertices of the same object, grouped by u
    size = counts[obj]
    u_start = numpy.cumsum(size) - size  # first pair of each u
    u = numpy.repeat(numpy.arange(len(points)), size)
    v = start[obj[u]] + numpy.arange(len(u)) - u_start[u]
    pairs_start = u_start[start[measured]]  # first pair of each object
    delta = points[v] - points[u]
    max_diameter[measured] = numpy.sqrt(
        numpy.maximum.reduceat((delta**2).sum(1), pairs_start)
    )
    # Edge u runs from vertex u to the next one of its object
    following = start[obj] + (numpy.arange(len(points)) - start[obj] + 1) % size
    edge = points[following] - points
    cross = edge[u, 0] * delta[:, 1] - edge[u, 1] * delta[:, 0]
    # A single vertex has a zero-length edge (0/0); its width is not used.
    with numpy.errstate(invalid="ignore"):
        width2 = cross**2 / (edge[u] ** 2).sum(1)
    edge_width2 = numpy.maximum.reduceat(width2, u_start)
    polygons = (counts >= 3)[measured]
    min_width2 = numpy.minimum.reduceat(edge_width2, start[measured])
    min_diameter[numpy.flatnonzero(measured)[polygons]] = numpy.sqrt(
        min_width2[polygons]
    )
    return min_diameter, max_diameter


@batch_dispatch
def get_feret(
    masks: NDArray[numpy.integer], pixels: NDArray[numpy.floating] | None
) -> dict[str, NDArray[numpy.floating]] | list[dict[str, NDArray[numpy.floating]]]:
    """Feret diameters (2D calculations, including singleton-Z volumes).

    Labels must be contiguous ``1..N`` (see :func:`cp_measure._sanitize.sanitize`).
    A batch (list/tuple or 4D array) returns one dict per image.
    """
    measured_masks = as_2d(masks)
    if measured_masks is None:
        return {}
    if not measured_masks.any():
        # As CellProfiler's (centrosome's) hull, and the numba backend
        raise ValueError("Feret diameters need at least one labelled pixel")
    hull, counts = convex_hulls(measured_masks, int(measured_masks.max()))
    min_feret_diameter, max_feret_diameter = _feret_diameters(hull[:, 1:], counts)

    features_to_record = {
        F_MIN_FERET_DIAMETER: min_feret_diameter,
        F_MAX_FERET_DIAMETER: max_feret_diameter,
    }

    return features_to_record
