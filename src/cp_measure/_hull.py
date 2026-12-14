"""Convex hulls and minimum enclosing circles of labelled objects, as CellProfiler.

:func:`convex_hulls` gives each object's hull vertices in the order of
centrosome's ``cpmorphology.convex_hull``, for all objects at once.
:func:`minimum_enclosing_circle` copies centrosome's
``cpmorphology.minimum_enclosing_circle`` (Chrystal's algorithm), whose path
depends on that vertex order. Together they give CellProfiler's circles bit for
bit, which the strict Zernike cutoff (``legacy_boundary=True``) needs: the 2-3
pixels lying exactly on a circle fall on either side of it depending on the last
bits of the radius. :func:`_color_labels` ports ``cpmorphology.color_labels``.

Adapted from centrosome 1.3.4 (https://github.com/CellProfiler/centrosome),
under its license:

    The BSD 3-Clause License

    Copyright © 2003 - 2019 Broad Institute, Inc. All rights reserved.

    Redistribution and use in source and binary forms, with or without
    modification, are permitted provided that the following conditions are met:

        1.  Redistributions of source code must retain the above copyright notice,
            this list of conditions and the following disclaimer.

        2.  Redistributions in binary form must reproduce the above copyright
            notice, this list of conditions and the following disclaimer in the
            documentation and/or other materials provided with the distribution.

        3.  Neither the name of the Broad Institute, Inc. nor the names of its
            contributors may be used to endorse or promote products derived from
            this software without specific prior written permission.

    THIS SOFTWARE IS PROVIDED “AS IS.”  BROAD MAKES NO EXPRESS OR IMPLIED
    REPRESENTATIONS OR WARRANTIES OF ANY KIND REGARDING THE SOFTWARE AND
    COPYRIGHT, INCLUDING, BUT NOT LIMITED TO, WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE, CONFORMITY WITH ANY DOCUMENTATION,
    NON-INFRINGEMENT, OR THE ABSENCE OF LATENT OR OTHER DEFECTS, WHETHER OR NOT
    DISCOVERABLE. IN NO EVENT SHALL BROAD, THE COPYRIGHT HOLDERS, OR CONTRIBUTORS
    BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
    CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO PROCUREMENT OF SUBSTITUTE
    GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION)
    HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT
    LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT
    OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF, HAVE REASON TO KNOW, OR IN
    FACT SHALL KNOW OF THE POSSIBILITY OF SUCH DAMAGE.

    If, by operation of law or otherwise, any of the aforementioned warranty
    disclaimers are determined inapplicable, your sole remedy, regardless of the
    form of action, including, but not limited to, negligence and strict
    liability, shall be replacement of the software with an updated version if one
    exists.
"""

import numpy
import scipy.ndimage


def _as_array(result):
    """``centrosome.cpmorphology.fixup_scipy_ndimage_result``: scipy.ndimage
    returns a bare value instead of a list for a single index."""
    if getattr(result, "__getitem__", False):
        return numpy.array(result)
    return numpy.array([result])


def _keep_convex(rows, cols, group):
    """Mask of the chain points that remain once every consecutive triple within
    a group turns left (positive cross product).

    The chain is ordered by column. A point that does not turn left between its
    current neighbors lies on or inside the segment joining them, so it is not a
    hull vertex. Dropping all such points at once is therefore safe, and
    repeating until none is left gives the hull chain.
    """
    keep = numpy.ones(len(rows), bool)
    while True:
        idx = numpy.flatnonzero(keep)
        a, b, c = idx[:-2], idx[1:-1], idx[2:]
        cross = (cols[b] - cols[a]) * (rows[c] - rows[b]) - (cols[c] - cols[b]) * (
            rows[b] - rows[a]
        )
        drop = (group[a] == group[b]) & (group[b] == group[c]) & (cross <= 0)
        if not drop.any():
            return keep
        keep[b[drop]] = False


def convex_hulls(masks, n):
    """Hull vertices of objects ``1..n`` as rows of ``(label, row, column)``,
    sorted by label, and the number of vertices per object.

    Each object's vertices come in centrosome's order: the lower envelope (the
    top pixel of each column) from left to right, then the upper envelope (the
    bottom pixel of each column) from right to left. Only the first and last
    pixel of each vertical run can be a column's top or bottom pixel, so only
    those are sorted.
    """
    padded = numpy.pad(masks, ((1, 1), (0, 0)))
    inner = padded[1:-1]
    run_end = (inner != 0) & ((padded[:-2] != inner) | (padded[2:] != inner))
    rows, cols = numpy.nonzero(run_end)
    labels = inner[rows, cols].astype(numpy.intp)
    key = labels * (masks.shape[1] + 1) + cols
    order = numpy.argsort(key, kind="stable")
    key, rows, cols, labels = key[order], rows[order], cols[order], labels[order]
    # Top and bottom pixel of each (label, column), ordered by label then column
    first = numpy.flatnonzero(numpy.diff(key, prepend=-1))
    label, column = labels[first], cols[first]
    top = numpy.minimum.reduceat(rows, first) if len(first) else first
    bottom = numpy.maximum.reduceat(rows, first) if len(first) else first

    lower = _keep_convex(top, column, label)
    backwards = numpy.lexsort((-column, label))
    upper = backwards[
        _keep_convex(bottom[backwards], column[backwards], label[backwards])
    ]
    lower = numpy.column_stack((label[lower], top[lower], column[lower]))
    upper = numpy.column_stack((label[upper], bottom[upper], column[upper]))

    # The upper envelope starts in the last column and ends in the first: drop
    # those ends where they repeat the lower envelope's (a one-pixel column).
    def ends(chain):
        changes = chain[1:, 0] != chain[:-1, 0]
        return numpy.r_[True, changes], numpy.r_[changes, True]

    lower_starts, lower_ends = ends(lower)
    lower_first = numpy.zeros((n + 1, 2), int)
    lower_last = numpy.zeros((n + 1, 2), int)
    lower_first[lower[lower_starts, 0]] = lower[lower_starts, 1:]
    lower_last[lower[lower_ends, 0]] = lower[lower_ends, 1:]
    upper_starts, upper_ends = ends(upper)
    repeated = (upper_starts & (upper[:, 1:] == lower_last[upper[:, 0]]).all(1)) | (
        upper_ends & (upper[:, 1:] == lower_first[upper[:, 0]]).all(1)
    )
    hull = numpy.vstack((lower, upper[~repeated]))
    hull = hull[numpy.argsort(hull[:, 0], kind="stable")]
    return hull, numpy.bincount(hull[:, 0], minlength=n + 1)[1 : n + 1]


def minimum_enclosing_circle(masks, labels):
    """Centres ``(N, 2)`` and radii ``(N,)``, bit for bit as
    ``centrosome.cpmorphology.minimum_enclosing_circle(masks, labels)`` for
    contiguous labels ``1..N``.

    Chrystal's algorithm ("On the problem to construct the minimum circle
    enclosing n given points in a plane", Proc. Edinburgh Math. Soc. 3, 1884):

    * Take S0 and S1, the first two hull vertices, as the side S.
    * For every other vertex V, compute the angle S0-V-S1. Find the vertex
      with the smallest angle. If that angle is obtuse or right, S is the
      diameter of the circle.
    * If the angles S0-S1-V and S1-S0-V are both acute or right, the circle
      passes through S0, S1 and V.
    * Otherwise the obtuse one of those two vertices lies inside the circle:
      replace it with V and repeat.
    """
    indexes = numpy.asarray(labels, dtype=numpy.int32)
    if indexes.shape[0] == 0:
        return numpy.zeros((0, 2)), numpy.zeros((0,))
    hull, point_count = convex_hulls(masks, len(indexes))
    centers = numpy.zeros((len(indexes), 2))
    radii = numpy.zeros((len(indexes),))
    # point_index is the index to the first point in "hull" for a label
    point_index = numpy.zeros((indexes.shape[0],), int)
    point_index[1:] = numpy.cumsum(point_count[:-1])
    # anti_indexes turns a label into an index into the arrays above;
    # anti_indexes_per_point gives the label index of every vertex.
    anti_indexes = numpy.zeros((numpy.max(indexes) + 1,), int)
    anti_indexes[indexes] = list(range(indexes.shape[0]))
    anti_indexes_per_point = anti_indexes[hull[:, 0]]
    # The degenerate cases: 0, 1 and 2 vertices
    centers[point_count == 0, :] = numpy.nan
    if numpy.all(point_count == 0):
        return centers, radii
    centers[point_count == 1, :] = hull[point_index[point_count == 1], 1:]
    radii[point_count < 2] = 0
    centers[point_count == 2, :] = (
        hull[point_index[point_count == 2], 1:]
        + hull[point_index[point_count == 2] + 1, 1:]
    ) / 2
    distance = centers[point_count == 2, :] - hull[point_index[point_count == 2], 1:]
    radii[point_count == 2] = numpy.sqrt(distance[:, 0] ** 2 + distance[:, 1] ** 2)
    keep_me = point_count > 2
    # S0 is the first point of each label and S1 the second
    s0_idx = point_index.copy()
    s1_idx = s0_idx + 1
    # Each vertex's position within its label; positions 2.. are candidate Vs
    within_label_indexes = (
        numpy.array(list(range(hull.shape[0])), int)
        - point_index[anti_indexes_per_point]
    )

    while numpy.any(keep_me):
        labels_to_consider = indexes[keep_me]
        anti_indexes_to_consider = numpy.zeros(
            (numpy.max(labels_to_consider) + 1,), int
        )
        anti_indexes_to_consider[labels_to_consider] = numpy.array(
            list(range(labels_to_consider.shape[0]))
        )
        # The vertices other than S0 and S1 of the unfinished labels
        keep_me_vertices = numpy.logical_and(
            keep_me[anti_indexes_per_point], within_label_indexes >= 2
        )
        v = hull[keep_me_vertices, 1:]
        v_labels = hull[keep_me_vertices, 0]
        v_indexes = numpy.argwhere(keep_me_vertices).flatten().astype(numpy.int32)
        anti_indexes_to_consider_per_vertex = anti_indexes_to_consider[v_labels]
        s0 = hull[s0_idx[keep_me], 1:]
        s1 = hull[s1_idx[keep_me], 1:]
        s0 = s0[anti_indexes_to_consider_per_vertex]
        s1 = s1[anti_indexes_to_consider_per_vertex]
        # The angles S0-S1-V and S1-S0-V from their cosines; S0-V-S1 is the rest
        s01 = (s0 - s1).astype(float)
        vs0 = (v - s0).astype(float)
        vs1 = (v - s1).astype(float)
        dot_vs1s0 = numpy.sum(s01 * vs1, 1) / numpy.sqrt(
            numpy.sum(s01**2, 1) * numpy.sum(vs1**2, 1)
        )
        angle_vs1s0 = numpy.abs(numpy.arccos(dot_vs1s0))
        s10 = -s01
        dot_vs0s1 = numpy.sum(s10 * vs0, 1) / numpy.sqrt(
            numpy.sum(s01**2, 1) * numpy.sum(vs0**2, 1)
        )
        angle_vs0s1 = numpy.abs(numpy.arccos(dot_vs0s1))
        angle_s0vs1 = numpy.pi - angle_vs1s0 - angle_vs0s1
        # The minimum angle per label, and the position of its vertex in V
        min_angle = scipy.ndimage.minimum(angle_s0vs1, v_labels, labels_to_consider)
        min_angle = _as_array(min_angle)
        min_position = scipy.ndimage.minimum_position(angle_s0vs1, v_labels, indexes)
        min_position = _as_array(min_position).astype(int).flatten()
        # Case 1: the minimum angle is obtuse or right, or there are no
        # other vertices. S is the diameter.
        vertex_counts = scipy.ndimage.sum(
            keep_me_vertices, hull[:, 0], labels_to_consider
        )
        vertex_counts = _as_array(vertex_counts)
        case_1 = numpy.logical_or(min_angle >= numpy.pi / 2, vertex_counts == 0)
        if numpy.any(case_1):
            finish_me = numpy.zeros((indexes.shape[0],), bool)
            finish_me[anti_indexes[labels_to_consider[case_1]]] = True
            s0_finish_me = hull[s0_idx[finish_me], 1:].astype(float)
            s1_finish_me = hull[s1_idx[finish_me], 1:].astype(float)
            centers[finish_me] = (s0_finish_me + s1_finish_me) / 2
            radii[finish_me] = (
                numpy.sqrt(numpy.sum((s0_finish_me - s1_finish_me) ** 2, 1)) / 2
            )
            keep_me[finish_me] = False
        # Case 2: all angles at the minimum-angle vertex are acute or right.
        # The circle is the circumcircle of S0, S1 and V.
        case_2 = keep_me.copy()
        case_2[angle_vs1s0[min_position] > numpy.pi / 2] = False
        case_2[angle_vs0s1[min_position] > numpy.pi / 2] = False
        case_2[angle_s0vs1[min_position] > numpy.pi / 2] = False
        if numpy.any(case_2):
            ss0 = hull[s0_idx[case_2], 1:].astype(float)
            ss1 = hull[s1_idx[case_2], 1:].astype(float)
            vv = v[min_position[case_2]].astype(float)
            Y = 0
            X = 1
            D = 2 * (
                ss0[:, X] * (ss1[:, Y] - vv[:, Y])
                + ss1[:, X] * (vv[:, Y] - ss0[:, Y])
                + vv[:, X] * (ss0[:, Y] - ss1[:, Y])
            )
            x = (
                numpy.sum(ss0**2, 1) * (ss1[:, Y] - vv[:, Y])
                + numpy.sum(ss1**2, 1) * (vv[:, Y] - ss0[:, Y])
                + numpy.sum(vv**2, 1) * (ss0[:, Y] - ss1[:, Y])
            ) / D
            y = (
                numpy.sum(ss0**2, 1) * (vv[:, X] - ss1[:, X])
                + numpy.sum(ss1**2, 1) * (ss0[:, X] - vv[:, X])
                + numpy.sum(vv**2, 1) * (ss1[:, X] - ss0[:, X])
            ) / D
            centers[case_2, X] = x
            centers[case_2, Y] = y
            distances = ss0 - centers[case_2]
            radii[case_2] = numpy.sqrt(numpy.sum(distances**2, 1))
            keep_me[case_2] = False
        # Otherwise the obtuse one of S0 and S1 is inside the circle: V
        # replaces it, taking its within-label index 0 or 1.
        if numpy.any(keep_me):
            labels_to_consider = indexes[keep_me]
            indexes_to_consider = anti_indexes[labels_to_consider]
            v_obtuse_indexes = v_indexes[min_position[keep_me]]
            angle_vs0s1_to_consider = angle_vs0s1[min_position[keep_me]]
            s0_is_obtuse = angle_vs0s1_to_consider > numpy.pi / 2
            if numpy.any(s0_is_obtuse):
                v_obtuse_s0_indexes = v_obtuse_indexes[s0_is_obtuse]
                obtuse_s0_idx = s0_idx[indexes_to_consider[s0_is_obtuse]]
                within_label_indexes[obtuse_s0_idx] = within_label_indexes[
                    v_obtuse_s0_indexes
                ]
                s0_idx[indexes_to_consider[s0_is_obtuse]] = v_obtuse_s0_indexes
                within_label_indexes[v_obtuse_s0_indexes] = 0
            s1_is_obtuse = numpy.logical_not(s0_is_obtuse)
            if numpy.any(s1_is_obtuse):
                v_obtuse_s1_indexes = v_obtuse_indexes[s1_is_obtuse]
                obtuse_s1_idx = s1_idx[indexes_to_consider[s1_is_obtuse]]
                within_label_indexes[obtuse_s1_idx] = within_label_indexes[
                    v_obtuse_s1_indexes
                ]
                s1_idx[indexes_to_consider[s1_is_obtuse]] = v_obtuse_s1_indexes
                within_label_indexes[v_obtuse_s1_indexes] = 1
    return centers, radii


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
