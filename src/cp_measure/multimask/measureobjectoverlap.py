"""
MeasureObjectOverlap
====================

**MeasureObjectOverlap** calculates how much overlap occurs between
objects.

This module calculates object overlap by determining a set of statistics
that measure the closeness of an object to its true value. One
object is considered the “ground truth” (possibly the result of
hand-segmentation) and the other is the “test” object; the objects
are determined to overlap most completely when the test object matches
the ground truth perfectly. The module requires input to be objects obtained
after "IdentifyPrimaryObjects", "IdentifySecondaryObjects" or "IdentifyTertiaryObjects".
If your images have been segmented using other image processing software,
or you have hand-segmented them in software such as Photoshop, you will
need to use "Object Processing" modules such as "IdentifyPrimaryObjects" to identify
"ground truth" objects.

Measurements made by this module
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

-  *True positive rate:* Total number of true positive pixels / total number of actual positive pixels.

-  *False positive rate:* Total number of false positive pixels / total number of actual negative pixels

-  *True negative rate:* Total number of true negative pixels / total number of actual negative pixels.

-  *False negative rate:* Total number of false negative pixels / total number of actual positive pixels

-  *Precision:* Number of true positive pixels / (number of true positive pixels + number of false positive pixels)

-  *Recall:* Number of true positive pixels/ (number of true positive pixels + number of false negative pixels)

-  *F-factor:* 2 × (precision × recall)/(precision + recall). Also known as F\ :sub:`1` score, F-score or F-measure.

-  *Earth mover’s distance:* The minimum distance required to move each foreground
   pixel in the test object to some corresponding foreground pixel in the reference object.

-  *Rand index:* A measure of the similarity between two data clusterings. Perfectly random clustering
   returns the minimum score of 0, perfect clustering returns the maximum score of 1.

-  *Adjusted Rand index:* A variation of the Rand index which considers a correction for chance.

References
^^^^^^^^^^

-  Collins LM, Dent CW (1988) “Omega: A general formulation of the Rand
   Index of cluster recovery suitable for non-disjoint solutions”,
   *Multivariate Behavioral Research*, 23, 231-242 `(link)`_

-  Pele O, Werman M (2009) “Fast and Robust Earth Mover’s Distances”,
   *2009 IEEE 12th International Conference on Computer Vision*

.. _(link): https://doi.org/10.1207/s15327906mbr2302_6
"""

import heapq
import itertools
import math
import struct
import warnings
from functools import cache, reduce
from typing import Union

import numpy
import scipy.ndimage
import scipy.optimize
import scipy.sparse

from cp_measure.utils import labels_to_binmasks, masks_to_ijv

# HiGHS, the solver behind scipy's linprog, otherwise starts a thread pool sized
# to the machine, whatever the process's CPU affinity. scipy passes HiGHS's
# `threads` and `parallel` options on but warns that it doesn't know them;
# silence only that warning, for _emd_hat's calls.
warnings.filterwarnings(
    "ignore",
    message=r"Unrecognized options detected: \{'threads': ",
    category=scipy.optimize.OptimizeWarning,
    module=__name__,
)

C_IMAGE_OVERLAP = "Overlap"
FTR_F_FACTOR = "Ffactor"
FTR_PRECISION = "Precision"
FTR_RECALL = "Recall"
FTR_TRUE_POS_RATE = "TruePosRate"
FTR_FALSE_POS_RATE = "FalsePosRate"
FTR_FALSE_NEG_RATE = "FalseNegRate"
FTR_TRUE_NEG_RATE = "TrueNegRate"
FTR_RAND_INDEX = "RandIndex"
FTR_ADJUSTED_RAND_INDEX = "AdjustedRandIndex"
FTR_EARTH_MOVERS_DISTANCE = "EarthMoversDistance"

FTR_ALL = [
    FTR_F_FACTOR,
    FTR_PRECISION,
    FTR_RECALL,
    FTR_TRUE_POS_RATE,
    FTR_TRUE_NEG_RATE,
    FTR_FALSE_POS_RATE,
    FTR_FALSE_NEG_RATE,
    FTR_RAND_INDEX,
    FTR_ADJUSTED_RAND_INDEX,
]

O_OBJ = "Segmented objects"

L_LOAD = "Loaded from a previous run"
L_CP = "From this CP pipeline"

DM_SKEL = "Skeleton"


def nan_divide(
    numerator: Union[numpy.float64, float, int],
    denominator: Union[numpy.float64, float, int],
) -> float:
    if denominator == 0:
        return numpy.nan
    return float(numerator) / float(denominator)


def subscripts(
    condition1: numpy.ndarray,
    condition2: numpy.ndarray,
    GT_pixels: numpy.ndarray,
    ID_pixels: numpy.ndarray,
) -> list:
    x1, y1 = numpy.where(GT_pixels == condition1)
    x2, y2 = numpy.where(ID_pixels == condition2)
    mask = set(zip(x1, y1)) & set(zip(x2, y2))
    return list(mask)


def maskimg(mask, img):
    for ea in mask:
        img[ea] = 1
    return img


def measureobjectoverlap(
    masks1: numpy.ndarray,
    masks2: numpy.ndarray,
    wants_emd: bool = False,
    max_points: int = 250,
    decimation_method: str = DM_SKEL,
    max_distance: int = 100,
    penalize_missing: bool = False,
) -> dict[str, float]:
    r"""
    Compare two 2D label masks.

    All-background images return NaN for undefined metrics and zero EMD when
    requested. Rand index is undefined with fewer than two pixels. If both
    arrays contain zero pixels, every non-EMD metric is undefined. Undefined
    metrics return NaN without floating-point division warnings.

    wants_emd:
        Calculate earth mover's distance?
        The earth mover’s distance computes the shortest distance that would
        have to be travelled to move each foreground pixel in the test object to
        some foreground pixel in the reference object. “Earth mover’s” refers to
        an analogy: the pixels are “earth” that has to be moved by some machine
        at the smallest possible cost.
        It would take too much memory and processing time to compute the exact
        earth mover’s distance, so **MeasureObjectOverlap** chooses
        representative foreground pixels in each object and assigns each
        foreground pixel to its closest representative. The earth mover’s
        distance is then computed for moving the foreground pixels associated
        with each representative in the test object to those in the reference
        object.

    max_points:
        *(Used only when computing the earth mover’s distance)*

        This is the number of representative points that will be taken from the
        foreground of the test objects and from the foreground of the reference
        objects using the point selection method (see below). Minimum value (100).

    decimation_method:
        Point selection method, *(Used only when computing the earth mover’s distance)*

        Points are always picked by skeletonizing the objects and taking points
        equidistant along the skeleton (CellProfiler's "Skeleton"), whatever the
        value. CellProfiler's "K Means" option is not available.

    max_distance: int
        Maximum distance, *(Used only when computing the earth mover’s distance)*

        This setting sets an upper bound to the distance penalty assessed during
        the movement calculation. As an example, the score for moving 10 pixels
        from one location to a location that is 100 pixels away is 10\*100, but
        if the maximum distance were set to 50, the score would be 10\*50
        instead.

        The maximum distance should be set to the largest reasonable distance
        that pixels could be expected to move from one object to the next. Minimum value is 1.

    penalize_missing: bool
        Penalize missing pixels, *(Used only when computing the earth mover’s distance)*

        If one object has more foreground pixels than the other, the earth
        mover’s distance is not well-defined because there is no destination for
        the extra source pixels or vice-versa. It’s reasonable to assess a
        penalty for the discrepancy when comparing the accuracy of a
        segmentation because the discrepancy represents an error. It’s also
        reasonable to assess no penalty if the goal is to compute the cost of
        movement, for example between two frames in a time-lapse movie, because
        the discrepancy is likely caused by noise or artifacts in segmentation.
        Set this setting to “Yes” to assess a penalty equal to the maximum
        distance times the absolute difference in number of foreground pixels in
        the two objects. Set this setting to “No” to assess no penalty.
    """
    # category = "Measurement"
    # variable_revision_number = 2
    # module_name = "MeasureObjectOverlap"

    # object_name_GT = self.object_name_GT.value
    # objects_GT = workspace.get_objects(object_name_GT)
    objects_GT = masks1
    # iGT, jGT, lGT = objects_GT.ijv.transpose()
    iGT, jGT, lGT = masks_to_ijv(objects_GT).transpose()
    # object_name_ID = self.object_name_ID.value
    # objects_ID = workspace.get_objects(object_name_ID)
    objects_ID = masks2
    iID, jID, lID = masks_to_ijv(objects_ID).transpose()
    ID_obj = 0 if len(lID) == 0 else max(lID)
    GT_obj = 0 if len(lGT) == 0 else max(lGT)

    xGT, yGT = objects_GT.shape
    xID, yID = objects_ID.shape
    total_pixels = xGT * yGT

    if len(lGT) == 0 and len(lID) == 0:
        # No foreground: every metric follows from the shapes, so skip the pixel work.
        results = {measurement_name(feature): numpy.nan for feature in FTR_ALL}
        results[measurement_name(FTR_TRUE_NEG_RATE)] = nan_divide(
            total_pixels, total_pixels
        )
        results[measurement_name(FTR_FALSE_POS_RATE)] = nan_divide(0, total_pixels)
        rand_shape = numpy.maximum(numpy.maximum(objects_GT.shape, objects_ID.shape), 1)
        if (total_pixels or objects_ID.size) and rand_shape.prod() > 1:
            results[measurement_name(FTR_RAND_INDEX)] = 1.0
        if wants_emd:
            results[measurement_name(FTR_EARTH_MOVERS_DISTANCE)] = 0
        return results

    GT_pixels = numpy.zeros((xGT, yGT))
    ID_pixels = numpy.zeros((xID, yID))

    GT_pixels[iGT, jGT] = 1
    ID_pixels[iID, jID] = 1

    GT_tot_area = len(iGT)
    # Each pixel carries one GT and one ID label, so the intersection
    # areas are the counts of (ID label, GT label) pixel pairs.
    common = tuple(map(slice, numpy.minimum(objects_GT.shape, objects_ID.shape)))
    gt, id_ = objects_GT[common], objects_ID[common]
    both = (gt != 0) & (id_ != 0)
    intersect_matrix = scipy.sparse.coo_matrix(
        (numpy.ones(numpy.count_nonzero(both)), (id_[both], gt[both])),
        shape=(ID_obj + 1, GT_obj + 1),
    ).toarray()[1:, 1:]

    # TODO adjust
    gt_areas = get_areas(objects_GT)
    id_areas = get_areas(objects_ID)
    FN_area = gt_areas[numpy.newaxis, :] - intersect_matrix
    # all_intersecting_area = numpy.sum(intersect_matrix)
    # all_intersecting_area = numpy.sum(intersect_matrix)
    dom_ID = []

    for i in range(0, ID_obj):
        indices_jj = numpy.nonzero(lID == i)
        indices_jj = indices_jj[0]
        id_i = iID[indices_jj]
        id_j = jID[indices_jj]
        ID_pixels[id_i, id_j] = 1

    for i in intersect_matrix:  # loop through the GT objects first
        if len(i) == 0 or max(i) == 0:
            id = -1  # we missed the object; arbitrarily assign -1 index
        else:
            id = numpy.where(i == max(i))[0][0]  # what is the ID of the max pixels?
        dom_ID += [id]  # for ea GT object, which is the dominating ID?

    dom_ID = numpy.array(dom_ID)

    for i in range(0, len(intersect_matrix.T)):
        if len(numpy.where(dom_ID == i)[0]) > 1:
            final_id = numpy.where(intersect_matrix.T[i] == max(intersect_matrix.T[i]))
            final_id = final_id[0][0]
            all_id = numpy.where(dom_ID == i)[0]
            nonfinal = [x for x in all_id if x != final_id]
            for n in nonfinal:  # these others cannot be candidates for the corr ID now
                intersect_matrix.T[i][n] = 0
        else:
            continue

    TP = 0
    FN = 0
    FP = 0
    for i in range(0, len(dom_ID)):
        d = dom_ID[i]
        if d == -1:
            tp = 0
            fn = id_areas[i]
            fp = 0
        else:
            fp = numpy.sum(intersect_matrix[i][0:d]) + numpy.sum(
                intersect_matrix[i][(d + 1) : :]
            )
            tp = intersect_matrix[i][d]
            fn = FN_area[i][d]
        TP += tp
        FN += fn
        FP += fp

    TN = max(0, total_pixels - TP - FN - FP)

    # This is not used in the original implementation
    # accuracy = nan_divide(TP, all_intersecting_area)
    recall = nan_divide(TP, GT_tot_area)
    precision = nan_divide(TP, (TP + FP))
    F_factor = nan_divide(2 * (precision * recall), (precision + recall))
    true_positive_rate = nan_divide(TP, (FN + TP))
    false_positive_rate = nan_divide(FP, (FP + TN))
    false_negative_rate = nan_divide(FN, (FN + TP))
    true_negative_rate = nan_divide(TN, (FP + TN))
    shape = numpy.maximum(
        numpy.maximum(numpy.array(objects_GT.shape), numpy.array(objects_ID.shape)),
        numpy.ones(2, int),
    )
    rand_index, adjusted_rand_index = compute_rand_index_ijv(
        masks_to_ijv(objects_GT), masks_to_ijv(objects_ID), shape
    )
    results = {}

    measurement_value = {
        FTR_F_FACTOR: F_factor,
        FTR_PRECISION: precision,
        FTR_RECALL: recall,
        FTR_RAND_INDEX: rand_index,
        FTR_TRUE_POS_RATE: true_positive_rate,
        FTR_FALSE_POS_RATE: false_positive_rate,
        FTR_TRUE_NEG_RATE: true_negative_rate,
        FTR_FALSE_NEG_RATE: false_negative_rate,
        FTR_ADJUSTED_RAND_INDEX: adjusted_rand_index,
    }

    for k, v in measurement_value.items():
        results[f"{C_IMAGE_OVERLAP}_{k}"] = v

    TP_mask = subscripts(1, 1, GT_pixels, ID_pixels)
    FN_mask = subscripts(1, 0, GT_pixels, ID_pixels)
    FP_mask = subscripts(0, 1, GT_pixels, ID_pixels)
    TN_mask = subscripts(0, 0, GT_pixels, ID_pixels)

    TP_pixels = numpy.zeros((xGT, yGT))
    FN_pixels = numpy.zeros((xGT, yGT))
    FP_pixels = numpy.zeros((xGT, yGT))
    TN_pixels = numpy.zeros((xGT, yGT))

    TP_pixels = maskimg(TP_mask, TP_pixels)
    FN_pixels = maskimg(FN_mask, FN_pixels)
    FP_pixels = maskimg(FP_mask, FP_pixels)
    TN_pixels = maskimg(TN_mask, TN_pixels)
    if wants_emd:
        emd = compute_emd(
            objects_ID,
            objects_GT,
            max_points,
            max_distance,
            penalize_missing,
        )

        results[measurement_name(FTR_EARTH_MOVERS_DISTANCE)] = emd

    return results


def compute_rand_index_ijv(gt_ijv, test_ijv, shape):
    """Compute the Rand Index for an IJV matrix

    This is in part based on the Omega Index:
    Collins, "Omega: A General Formulation of the Rand Index of Cluster
    Recovery Suitable for Non-disjoint Solutions", Multivariate Behavioral
    Research, 1988, 23, 231-242

    The basic idea of the paper is that a pair should be judged to
    agree only if the number of clusters in which they appear together
    is the same.
    """
    #
    # The idea here is to assign a label to every pixel position based
    # on the set of labels given to that position by both the ground
    # truth and the test set. We then assess each pair of labels
    # as agreeing or disagreeing as to the number of matches.
    #
    # First, add the backgrounds to the IJV with a label of zero
    #
    gt_bkgd = numpy.ones(shape, bool)
    gt_bkgd[gt_ijv[:, 0], gt_ijv[:, 1]] = False
    test_bkgd = numpy.ones(shape, bool)
    test_bkgd[test_ijv[:, 0], test_ijv[:, 1]] = False
    gt_ijv = numpy.vstack(
        [
            gt_ijv,
            numpy.column_stack(
                [
                    numpy.argwhere(gt_bkgd),
                    numpy.zeros(numpy.sum(gt_bkgd), gt_bkgd.dtype),
                ]
            ),
        ]
    )
    test_ijv = numpy.vstack(
        [
            test_ijv,
            numpy.column_stack(
                [
                    numpy.argwhere(test_bkgd),
                    numpy.zeros(numpy.sum(test_bkgd), test_bkgd.dtype),
                ]
            ),
        ]
    )
    #
    # Create a unified structure for the pixels where a fourth column
    # tells you whether the pixels came from the ground-truth or test
    #
    u = numpy.vstack(
        [
            numpy.column_stack([gt_ijv, numpy.zeros(gt_ijv.shape[0], gt_ijv.dtype)]),
            numpy.column_stack(
                [test_ijv, numpy.ones(test_ijv.shape[0], test_ijv.dtype)]
            ),
        ]
    )
    #
    # Sort by coordinates, then by identity
    #
    order = numpy.lexsort([u[:, 2], u[:, 3], u[:, 0], u[:, 1]])
    u = u[order, :]
    # Get rid of any duplicate labellings (same point labeled twice with
    # same label.
    #
    first = numpy.hstack([[True], numpy.any(u[:-1, :] != u[1:, :], 1)])
    u = u[first, :]
    #
    # Create a 1-d indexer to point at each unique coordinate.
    #
    first_coord_idxs = numpy.hstack(
        [
            [0],
            numpy.argwhere((u[:-1, 0] != u[1:, 0]) | (u[:-1, 1] != u[1:, 1])).flatten()
            + 1,
            [u.shape[0]],
        ]
    )
    first_coord_counts = first_coord_idxs[1:] - first_coord_idxs[:-1]
    # The coordinate that each row of u belongs to
    coord_of_row = numpy.repeat(
        numpy.arange(len(first_coord_counts)), first_coord_counts
    )
    #
    # Count the number of labels at each point for both gt and test
    #
    count_test = numpy.bincount(coord_of_row, u[:, 3]).astype(numpy.int64)
    count_gt = first_coord_counts - count_test
    #
    # For each # of labels, pull out the coordinates that have
    # that many labels. Count the number of similarly labeled coordinates
    # and record the count and labels for that group.
    #
    labels = []
    for i in range(1, numpy.max(count_test) + 1):
        for j in range(1, numpy.max(count_gt) + 1):
            match = (count_test[coord_of_row] == i) & (count_gt[coord_of_row] == j)
            if not numpy.any(match):
                continue
            #
            # Arrange into an array where the rows are coordinates
            # and the columns are the labels for that coordinate
            #
            lm = u[match, 2].reshape(numpy.sum(match) // (i + j), i + j)
            #
            # Sort by label.
            #
            order = numpy.lexsort(lm.transpose())
            lm = lm[order, :]
            #
            # Find indices of unique and # of each
            #
            lm_first = numpy.hstack(
                [
                    [0],
                    numpy.argwhere(numpy.any(lm[:-1, :] != lm[1:, :], 1)).flatten() + 1,
                    [lm.shape[0]],
                ]
            )
            lm_count = lm_first[1:] - lm_first[:-1]
            for idx, count in zip(lm_first[:-1], lm_count):
                labels.append((count, lm[idx, :j], lm[idx, j:]))
    #
    # We now have our sets partitioned. Do each against each to get
    # the number of true positive and negative pairs.
    #
    max_t_labels = reduce(max, [len(t) for c, t, g in labels], 0)
    max_g_labels = reduce(max, [len(g) for c, t, g in labels], 0)
    #
    # tbl is the contingency table from Table 4 of the Collins paper
    # It's a table of the number of pairs which fall into M sets
    # in the ground truth case and N in the test case.
    #
    tbl = numpy.zeros(((max_t_labels + 1), (max_g_labels + 1)))
    for i, (c1, tobject_numbers1, gobject_numbers1) in enumerate(labels):
        for j, (c2, tobject_numbers2, gobject_numbers2) in enumerate(labels[i:]):
            nhits_test = numpy.sum(
                tobject_numbers1[:, numpy.newaxis] == tobject_numbers2[numpy.newaxis, :]
            )
            nhits_gt = numpy.sum(
                gobject_numbers1[:, numpy.newaxis] == gobject_numbers2[numpy.newaxis, :]
            )
            if j == 0:
                N = c1 * (c1 - 1) / 2
            else:
                N = c1 * c2
            tbl[nhits_test, nhits_gt] += N

    N = numpy.sum(tbl)
    if N == 0:
        return numpy.float64(numpy.nan), numpy.float64(numpy.nan)
    #
    # Equation 13 from the paper
    #
    min_JK = min(max_t_labels, max_g_labels) + 1
    rand_index = numpy.sum(tbl[:min_JK, :min_JK] * numpy.identity(min_JK)) / N
    #
    # Equation 15 from the paper, the expected index
    #
    e_omega = (
        numpy.sum(
            numpy.sum(tbl[:min_JK, :min_JK], 0) * numpy.sum(tbl[:min_JK, :min_JK], 1)
        )
        / N**2
    )
    #
    # Equation 16 is the adjusted index
    #
    adjusted_rand_index = (
        numpy.float64(numpy.nan)
        if e_omega == 1
        else (rand_index - e_omega) / (1 - e_omega)
    )
    return rand_index, adjusted_rand_index


def compute_emd(
    src_objects,
    dest_objects,
    max_points: int,
    max_distance: int,
    penalize_missing: bool,
):
    """Compute the earthmovers distance between two sets of objects

    src_objects - move pixels from these objects

    dest_objects - move pixels to these objects

    returns the earth mover's distance
    """
    #
    # if either foreground set is empty, the emd is the penalty.
    #
    for angels, demons in (
        (src_objects, dest_objects),
        (dest_objects, src_objects),
    ):
        if angels.size == 0 or angels.max() == 0:
            if penalize_missing:
                return numpy.sum(get_areas(demons)) * max_distance
            else:
                return 0
    isrc, jsrc = get_skeleton_points(src_objects, max_points)
    idest, jdest = get_skeleton_points(dest_objects, max_points)
    src_union_binmask, dest_union_binmask = [
        get_labels_mask(numpy.array(labels_to_binmasks(x)))
        for x in (src_objects, dest_objects)
    ]
    src_weights, dest_weights = [
        get_weights(i, j, object)
        for i, j, object in (
            (
                isrc,
                jsrc,
                src_union_binmask,
            ),
            (
                idest,
                jdest,
                dest_union_binmask,
            ),
        )
    ]
    ioff, joff = [
        src[:, numpy.newaxis] - dest[numpy.newaxis, :]
        for src, dest in ((isrc, idest), (jsrc, jdest))
    ]
    c = numpy.sqrt(ioff * ioff + joff * joff).astype(numpy.int32)
    c[c > max_distance] = max_distance
    extra_mass_penalty = int(max_distance) if penalize_missing else 0
    return _emd_hat(src_weights, dest_weights, c, extra_mass_penalty)


def _emd_hat(src_weights, dest_weights, cost, extra_mass_penalty):
    """Pele and Werman's EMD-hat, as CellProfiler's FastEMD ``emd_hat_int32``.

    Moves ``min(sum(src), sum(dest))`` mass at the lowest total ``cost`` and
    charges ``extra_mass_penalty`` for every unit of mass left over. Solved as a
    linear transportation problem; the optimum is an integer, as the inputs are.

    Like FastEMD, mass that travels at the largest cost goes through a single
    transfer point (here charged on the way in, free on the way out), so only
    pairs closer than the cap need their own variable. This leaves the optimum
    unchanged and keeps the problem small when ``cost`` is capped by
    ``max_distance``.
    """
    n_src, n_dest = cost.shape
    cap = cost.max()
    src, dest = numpy.nonzero(cost < cap)
    n_direct = len(src)
    # Variables: direct flows, then source -> transfer, then transfer -> destination
    n_vars = n_direct + n_src + n_dest
    to_transfer = n_direct + numpy.arange(n_src)
    from_transfer = n_direct + n_src + numpy.arange(n_dest)
    direct = numpy.arange(n_direct)

    # Mass leaving each source point (rows 0..n_src) and arriving at each
    # destination point (rows n_src..n_src + n_dest)
    capacity = scipy.sparse.coo_matrix(
        (
            numpy.ones(2 * n_direct + n_src + n_dest),
            (
                numpy.concatenate(
                    [
                        src,
                        numpy.arange(n_src),
                        n_src + dest,
                        n_src + numpy.arange(n_dest),
                    ]
                ),
                numpy.concatenate([direct, to_transfer, direct, from_transfer]),
            ),
        ),
        shape=(n_src + n_dest, n_vars),
    )
    # All the mass that can move does; the transfer point keeps none.
    moved = numpy.zeros(n_vars)
    moved[: n_direct + n_src] = 1
    kept = numpy.zeros(n_vars)
    kept[to_transfer] = 1
    kept[from_transfer] = -1
    src_total, dest_total = int(src_weights.sum()), int(dest_weights.sum())
    problem = dict(
        c=numpy.concatenate(
            [cost[src, dest], numpy.full(n_src, cap), numpy.zeros(n_dest)]
        ),
        A_ub=capacity,
        b_ub=numpy.concatenate([src_weights, dest_weights]),
        A_eq=numpy.vstack([moved, kept]),
        b_eq=[min(src_total, dest_total), 0],
        method="highs",
    )
    # One solver thread. HiGHS's thread pool is shared by the whole process: if
    # another call already started it with a different size, HiGHS does not run
    # and reports the model status "Not Set". Then solve serially on the
    # existing pool, which starts no threads either.
    result = scipy.optimize.linprog(**problem, options={"threads": 1})
    if result.status == 4 and "HiGHS Status 0:" in result.message:
        result = scipy.optimize.linprog(
            **problem, options={"threads": 0, "parallel": False}
        )
    if not result.success:
        raise RuntimeError(f"Earth mover's distance did not converge: {result.message}")
    return round(result.fun) + abs(src_total - dest_total) * extra_mass_penalty


def get_skeleton_points(labels: numpy.ndarray, max_points: int):
    """Get points by skeletonizing the objects and decimating"""
    total_skel = numpy.zeros(labels.shape, bool)
    # MODIFIED: Obviated get_labels step, which splits overlapping labels
    # as they are passed as arguments and we assume no support for overlaps
    colors = _color_labels(labels)
    for color in range(1, numpy.max(colors) + 1):
        labels_mask = colors == color
        skel = _skeletonize(
            labels_mask,
            ordering=scipy.ndimage.distance_transform_edt(labels_mask)
            * _poisson_equation(labels_mask),
        )
        total_skel = total_skel | skel
    n_pts = numpy.sum(total_skel)
    if n_pts == 0:
        return numpy.zeros(0, numpy.int32), numpy.zeros(0, numpy.int32)
    i, j = numpy.where(total_skel)
    if n_pts > max_points:
        #
        # Decimate the skeleton by finding the branchpoints in the
        # skeleton and propagating from those.
        #
        markers = numpy.zeros(total_skel.shape, numpy.int32)
        neighborhoods = _neighborhood_index(total_skel)
        branchpoints = total_skel & (
            _branchpoint_table()[neighborhoods] | _endpoint_table()[neighborhoods]
        )
        markers[branchpoints] = numpy.arange(numpy.sum(branchpoints)) + 1
        #
        # We compute the propagation distance to that point, then impose
        # a slightly arbitarary order to get an unambiguous ordering
        # which should number the pixels in a skeleton branch monotonically
        #
        ts_labels, distances = _propagate(markers, total_skel)
        order = numpy.lexsort((j, i, distances[i, j], ts_labels[i, j]))
        #
        # Get a linear space of self.max_points elements with bounds at
        # 0 and len(order)-1 and use that to select the points.
        #
        order = order[numpy.linspace(0, len(order) - 1, max_points).astype(int)]
        return i[order], j[order]
    return i, j


def get_weights(i, j, labels_mask):
    """Return the weights to assign each i,j point

    Assign each pixel in the labels mask to the nearest i,j and return
    the number of pixels assigned to each i,j
    """
    #
    # Create a mapping of chosen points to their index in the i,j array
    #

    total_skel = numpy.zeros(labels_mask.shape, int)
    total_skel[i, j] = numpy.arange(1, len(i) + 1)
    #
    # Compute the distance from each chosen point to all others in image,
    # return the nearest point.
    #
    ii, jj = scipy.ndimage.distance_transform_edt(
        total_skel == 0, return_indices=True, return_distances=False
    )
    #
    # Filter out all unmasked points
    #
    ii, jj = [x[labels_mask] for x in (ii, jj)]
    if len(ii) == 0:
        return numpy.zeros(0, numpy.int32)
    #
    # Use total_skel to look up the indices of the chosen points and
    # bincount the indices.
    #
    result = numpy.zeros(len(i), numpy.int32)
    bc = numpy.bincount(total_skel[ii, jj])[1:]
    result[: len(bc)] = bc
    return result


# def measurement_name(feature, object_name_GT, object_name_ID):
def measurement_name(feature, *args):
    # name_components = [C_IMAGE_OVERLAP]
    return "_".join(
        (
            C_IMAGE_OVERLAP,
            feature,
            *args,
            # object_name_GT.value,
            # object_name_ID.value,
        )
    )


def get_areas(masks: numpy.ndarray):
    """
    Assumes mask is an flat array of integer masks
    Works for both 2D and 3D label masks.
    """
    unique_vals = numpy.unique(masks)
    unique_vals = sorted(unique_vals[unique_vals > 0])
    return numpy.array([(masks == i).sum() for i in unique_vals])


def get_labels_mask(label_masks):
    """
    Transform a set of masks into the union of all binary masks. Results in a binary 2D mask.
    """
    labels_mask = numpy.zeros(label_masks.shape[1:], bool)
    for labels in label_masks:
        labels_mask = labels_mask | (labels > 0)
    return labels_mask


# The skeleton helpers below reproduce CellProfiler's centrosome routines
# exactly, so EMD point selection matches CellProfiler.
#
# A pixel's 3x3 neighborhood is coded as the sum of 2**k over its foreground
# neighbors, k numbering the neighborhood row by row (the pixel itself is 16):
#   1   2   4
#   8  16  32
#  64 128 256
_NEIGHBORHOOD_WEIGHTS = 2 ** numpy.arange(9).reshape(3, 3)
_EIGHT_CONNECT = scipy.ndimage.generate_binary_structure(2, 2)


def _neighborhood_index(image):
    """Code of each pixel's 3x3 neighborhood; pixels beyond the image are 0."""
    return scipy.ndimage.correlate(
        image.astype(int), _NEIGHBORHOOD_WEIGHTS, mode="constant"
    )


def _pattern(index):
    """The 3x3 neighborhood coded by ``index``."""
    return (index & _NEIGHBORHOOD_WEIGHTS) > 0


@cache
def _skeleton_table():
    """1 to keep a foreground pixel: removing it would split or remove a
    component, or it has fewer than two foreground neighbors."""
    table = numpy.zeros(512, numpy.uint8)
    for index in range(16, 512):
        pattern = _pattern(index)
        if pattern[1, 1]:
            without = pattern.copy()
            without[1, 1] = False
            table[index] = (
                scipy.ndimage.label(pattern, _EIGHT_CONNECT)[1]
                != scipy.ndimage.label(without, _EIGHT_CONNECT)[1]
                or pattern.sum() < 3
            )
    return table


@cache
def _branchpoint_table():
    """True where removing the pixel leaves more than two 4-connected pieces."""
    return numpy.array(
        [
            _pattern(index)[1, 1] and scipy.ndimage.label(_pattern(index - 16))[1] > 2
            for index in range(512)
        ]
    )


@cache
def _endpoint_table():
    """True for a foreground pixel with at most one foreground neighbor."""
    return numpy.array(
        [_pattern(index)[1, 1] and _pattern(index).sum() <= 2 for index in range(512)]
    )


def _skeletonize(image, ordering):
    """Thin ``image`` to a skeleton, as ``centrosome.cpmorphology.skeletonize``.

    Pixels are visited once, lowest ``ordering`` first, ties broken by most
    foreground pixels in the 3x3 neighborhood first (so corners go last), then
    by a fixed pseudo-random order; each is removed if that keeps the
    connectivity. Like centrosome, pixels in the first image row are never
    removed.
    """
    corner_score = 9 - scipy.ndimage.correlate(
        image.astype(int), numpy.ones((3, 3), int), mode="constant"
    )
    tiebreaker = (
        numpy.random.RandomState(0).permutation(image.size).reshape(image.shape)
    )
    order = numpy.lexsort((tiebreaker[image], corner_score[image], ordering[image]))
    i, j = numpy.nonzero(image)
    # Visit a flat, zero-padded copy so the neighbors need no bounds checks.
    width = image.shape[1] + 2
    pixels = numpy.pad(image, 1).astype(int).ravel().tolist()
    table = _skeleton_table().tolist()
    for row, p in zip(i[order].tolist(), ((i + 1) * width + j + 1)[order].tolist()):
        if row == 0:
            continue
        above, below = p - width, p + width
        pixels[p] = table[
            16
            + pixels[above - 1]
            + 2 * pixels[above]
            + 4 * pixels[above + 1]
            + 8 * pixels[p - 1]
            + 32 * pixels[p + 1]
            + 64 * pixels[below - 1]
            + 128 * pixels[below]
            + 256 * pixels[below + 1]
        ]
    return numpy.array(pixels, bool).reshape(-1, width)[1:-1, 1:-1]


def _poisson_equation(image):
    """Estimate the solution to the Poisson equation, as
    ``centrosome.filter.poisson_equation`` with its default settings.

    Solves laplacian(x) = -4 (a distance of 1 between neighbors) inside the
    foreground, with x = 0 on the background. Large images are seeded from a
    half-resolution solution. Iteration stops after 100 passes, or when the
    90th percentile of the relative change drops to 1%.
    Gorelick et al., "Shape representation and classification using the
    Poisson equation", IEEE TPAMI 28(12), 2006.
    """
    pe = numpy.zeros((image.shape[0] + 2, image.shape[1] + 2))
    if image.shape[0] > 64 and image.shape[1] > 64:
        sub_image = image[::2, ::2]
        sub_pe = _poisson_equation(sub_image)
        coordinates = (
            numpy.mgrid[0 : (sub_pe.shape[0] * 2), 0 : (sub_pe.shape[1] * 2)].astype(
                float
            )
            / 2
        )
        pe[1 : (sub_image.shape[0] * 2 + 1), 1 : (sub_image.shape[1] * 2 + 1)] = (
            scipy.ndimage.map_coordinates(sub_pe, coordinates, order=1)
        )
        # centrosome clears the background with this unshifted, unpadded
        # index; kept for identical results.
        pe[: image.shape[0], : image.shape[1]][~image] = 0
    else:
        pe[1:-1, 1:-1] = image
    # Iterate on flat indices: the foreground pixels and their 4 neighbors
    flat = pe.ravel()
    k = numpy.flatnonzero(numpy.pad(image, 1))
    if len(k) == 0:
        return pe[1:-1, 1:-1]
    if len(k) == 1:
        # An isolated pixel has the value 1
        flat[k] = 1
        return pe[1:-1, 1:-1]
    width = pe.shape[1]
    below, above, right, left = k + width, k - width, k + 1, k - 1
    for _ in range(100):
        next_pe = (flat[below] + flat[above] + flat[right] + flat[left]) / 4 + 1
        difference = numpy.abs((flat[k] - next_pe) / next_pe)
        flat[k] = next_pe
        if numpy.percentile(difference, 90.0) <= 0.01:
            break
    return pe[1:-1, 1:-1]


def _color_labels(labels):
    """Color objects so that no two 8-connected objects share a color, as
    ``centrosome.cpmorphology.color_labels``.

    Greedy (Welsh and Powell, 1967): the objects with the most neighbors pick
    first, each taking the lowest color its neighbors do not use.
    """
    # intp: bincount rejects uint64, and max() + 1 must not wrap in small dtypes
    labels = labels.astype(numpy.intp, copy=False)
    padded = numpy.pad(labels, 1)
    height, width = labels.shape
    pairs = []
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            neighbor = padded[1 + di : 1 + di + height, 1 + dj : 1 + dj + width]
            touching = (labels > 0) & (neighbor > 0) & (labels != neighbor)
            pairs.append(numpy.column_stack((labels[touching], neighbor[touching])))
    pairs = numpy.unique(numpy.vstack(pairs), axis=0)
    n_neighbors = numpy.bincount(pairs[:, 0], minlength=labels.max() + 1)
    neighbors = numpy.split(pairs[:, 1], numpy.cumsum(n_neighbors)[:-1])
    color = numpy.zeros(labels.max() + 1, int)
    color[1:][n_neighbors[1:] == 0] = 1
    connected = numpy.flatnonzero(n_neighbors[1:]) + 1
    for label in connected[numpy.argsort(-n_neighbors[connected], kind="stable")]:
        used = numpy.unique(color[neighbors[label]])
        used = used[used > 0]
        free = numpy.flatnonzero(used != numpy.arange(1, len(used) + 1))
        color[label] = free[0] + 1 if len(free) else len(used) + 1
    return color[labels]


def _propagate(markers, mask):
    """Spread ``markers`` through ``mask`` along shortest 8-connected paths, as
    ``centrosome.propagate.propagate(zeros, markers, mask, 1)``.

    Steps cost 1 (edge) or sqrt(2) (corner). Returns the labels and distances;
    pixels not reached keep label 0 and distance -1. Pixels are settled in
    centrosome's heap order: distance without its last bit, then label, row
    and column.
    """
    labels = numpy.zeros(markers.shape, numpy.int32)
    distances = numpy.full(markers.shape, -1.0)
    distances[markers > 0] = 0
    height, width = mask.shape
    seeded = (markers != 0) & mask
    heap = [
        (0, label, i, j)
        for (i, j), label in zip(
            numpy.argwhere(seeded).tolist(), markers[seeded].tolist()
        )
    ]
    heapq.heapify(heap)
    while heap:
        _, label, i, j = heapq.heappop(heap)
        if labels[i, j]:
            continue
        labels[i, j] = label
        for di, dj in itertools.product((-1, 0, 1), repeat=2):
            if di == dj == 0:
                continue
            ni, nj = i + di, j + dj
            if (
                not (0 <= ni < height and 0 <= nj < width)
                or labels[ni, nj]
                or not mask[ni, nj]
            ):
                continue
            distance = math.sqrt(abs(di) + abs(dj)) + distances[i, j]
            if distances[ni, nj] == -1 or distances[ni, nj] > distance:
                distances[ni, nj] = distance
                heapq.heappush(heap, (_heap_key(distance), label, ni, nj))
    labels[markers > 0] = markers[markers > 0]
    return labels, distances


def _heap_key(distance):
    """A non-negative distance as centrosome orders it: its bits without the last."""
    return struct.unpack("<q", struct.pack("<d", distance))[0] >> 1
