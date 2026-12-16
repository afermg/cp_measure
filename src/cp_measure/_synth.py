"""Synthetic multi-channel fluorescence images of cell populations, with labels.

Internal module with no stability promise: names, parameters and outputs may change
in any release. It is the one shared generator for the docs examples, the CI
benchmark and the synthetic scaling runs.

``_generate(size, n_cells, channels, seed, **params)`` returns ``(image uint16 [C,H,W], labels int32
[2,H,W] (cells, nuclei), meta dict)``. Every input is recorded in ``meta``; the same inputs and seed
give the same output.

Model, in order:
1. Seeds: clustered or uniform placement with a minimum spacing, then Lloyd relaxation.
2. Cells: weighted, anisotropic Voronoi regions on domain-warped coordinates. A per-cell fill in (0, 1]
   decides whether neighbours touch (pixel kept if d1 <= fill * (d1 + d2) / 2). Optional rejection
   resamples cells until area, eccentricity and solidity fall in target ranges (a "cell line" is
   just these ranges).
3. Nuclei: ellipses with a radial Fourier wobble, aligned with the cell; the cell always contains its whole nucleus.
4. Fluorophores: each channel is a weighted sum of localization profiles (nucleus with chromatin,
   nucleoli, cytoplasm, perinuclear, membrane, puncta, fibres), times per-cell expression drawn
   lognormal with a given correlation matrix, times a within-cell polarity gradient; some cells
   unstained or bleached.
5. Optics: some cells out of focus, PSF blur, bleedthrough matrix between channels, off-centre
   illumination, autofluorescence.
6. Camera: QE, Poisson, dark current, full-well clip, read noise, electrons per ADU, offset, bit depth.

Ideas follow SimuCell, SIMCEP, CellOrganizer, SynOrg and microsim; no code is taken from them.
"""

from __future__ import annotations

import copy
import warnings

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from skimage.measure import regionprops_table
from skimage.segmentation import find_boundaries

__version__ = "0.6.2"

# Five Cell Painting-like channels as weights over profiles (AGP, DNA, ER, Mito, RNA).
CELL_PAINTING = [
    {"cytoplasm": 1.0, "membrane": 0.3, "fibres": 0.15, "puncta": 0.3},
    {"nucleus": 1.0},
    {"perinuclear": 1.0, "cytoplasm": 0.6, "nucleus": 0.15},
    {"puncta": 1.0, "perinuclear": 0.5, "cytoplasm": 0.5},
    {"nucleoli": 1.0, "cytoplasm": 0.7, "nucleus": 0.35},
]
PROFILES = (
    "nucleus",
    "nucleoli",
    "cytoplasm",
    "perinuclear",
    "membrane",
    "puncta",
    "fibres",
)

# Morphology presets: only shape and layout inputs differ.
PRESETS = {
    "spread": {
        "elongation": (1.6, 3.5),
        "fill": (1.0, 1.0),
        "reach": 0.45,
        "warp": 0.18,
        "lloyd": 1,
        "cluster_prob": 0.85,
    },
    "cobblestone": {
        "elongation": (1.0, 1.4),
        "fill": (0.97, 1.0),
        "warp": 0.12,
        "lloyd": 4,
        "cluster_prob": 0.0,
        "reach": 0.75,
    },
    "sparse": {
        "elongation": (1.1, 2.0),
        "fill": (0.55, 0.85),
        "warp": 0.15,
        "lloyd": 0,
        "cluster_prob": 0.3,
    },
}


def _noise(rng, shape, sigma):
    """Gaussian-filtered white noise, unit variance. Large sigma: filter on a coarse grid, then upsample."""
    step = max(1, int(sigma // 3))
    small = tuple(-(-n // step) + 2 for n in shape)
    f = ndi.gaussian_filter(
        rng.standard_normal(small, dtype=np.float32), sigma / step, mode="wrap"
    )
    if step > 1:
        f = ndi.zoom(f, step, order=1)
    f = f[: shape[0], : shape[1]]
    return f / (f.std() + 1e-12)


def _fractal(rng, shape, scales, persistence):
    """Multi-octave texture: sum of smooth noises at each scale, weights persistence**k."""
    out = np.zeros(shape, np.float32)
    for k, s in enumerate(scales):
        out += persistence**k * _noise(rng, shape, s)
    return out / out.std()


def _seeds(rng, size, n, cell_scale, cluster_prob, n_clusters, cluster_width, spacing):
    """Clustered or uniform dart throwing with a minimum spacing (fraction of cell_scale)."""
    centres = rng.uniform(0, size, (max(n_clusters, 1), 2))
    pts, tree_pts, tries = [], [], 0
    r_min = spacing * cell_scale
    while len(pts) < n and tries < 200 * n:
        tries += 1
        if rng.random() < cluster_prob:
            p = centres[rng.integers(len(centres))] + rng.normal(
                0, cluster_width * size, 2
            )
        else:
            p = rng.uniform(0, size, 2)
        if not (0 <= p[0] < size and 0 <= p[1] < size):
            continue
        if tree_pts and np.min(np.hypot(*(np.array(tree_pts) - p).T)) < r_min:
            continue
        pts.append(p)
        tree_pts.append(p)
    if len(pts) < n:
        raise ValueError(f"only {len(pts)} of {n} cells fit at spacing {spacing}")
    return np.array(pts)


def _lloyd(pts, size, steps):
    g = (np.stack(np.mgrid[0:size:4, 0:size:4], -1).reshape(-1, 2) + 2.0).astype(
        np.float64
    )
    for _ in range(steps):
        own = cKDTree(pts).query(g)[1]
        cnt = np.bincount(own, minlength=len(pts))[:, None]
        sums = np.stack([np.bincount(own, g[:, i], len(pts)) for i in (0, 1)], 1)
        pts = np.where(cnt > 0, sums / np.maximum(cnt, 1), pts)
    return pts


def _tessellate(pts, weight, theta, elong, fill, wy, wx, reach, block=256):
    """Owner, d1 (weighted anisotropic distance) and in-cell mask, in row blocks to bound memory."""
    H, W = wy.shape
    tree = cKDTree(pts)
    owner = np.empty((H, W), np.int32)
    d1 = np.empty((H, W), np.float32)
    inside = np.empty((H, W), bool)
    k = min(8, len(pts))
    for r0 in range(0, H, block):
        q = np.stack([wy[r0 : r0 + block].ravel(), wx[r0 : r0 + block].ravel()], 1)
        idx = tree.query(q, k=k)[1].reshape(len(q), k)
        d = q[:, None, :] - pts[idx]
        c, s = np.cos(theta[idx]), np.sin(theta[idx])
        dist = (
            np.hypot(
                (d[..., 0] * c + d[..., 1] * s) / elong[idx],
                -d[..., 0] * s + d[..., 1] * c,
            )
            / weight[idx]
        )
        part = np.argpartition(dist, 1, axis=1)[:, :2]
        two = np.take_along_axis(dist, part, 1)
        first = np.argmin(two, 1)
        a = two[np.arange(len(q)), first]
        b = two[np.arange(len(q)), 1 - first]
        o = np.take_along_axis(idx, part, 1)[np.arange(len(q)), first]
        rows = slice(r0, r0 + block)
        owner[rows] = o.reshape(-1, W)
        d1[rows] = a.reshape(-1, W)
        inside[rows] = (
            (a <= fill[o] * (a + b) / 2) & (a * weight[o] <= reach)
        ).reshape(-1, W)
    return owner, d1, inside


def _largest_component(lab):
    for i, sl in enumerate(ndi.find_objects(lab), 1):
        if sl is None:
            continue
        comp, n = ndi.label(lab[sl] == i)
        if n > 1:
            keep = 1 + np.argmax(np.bincount(comp.ravel())[1:])
            lab[sl][(lab[sl] == i) & (comp != keep)] = 0
    return lab


def _per_cell_bernoulli(rng, labels, weight, counts):
    """Spots: each cell gets about counts[i] pixels, drawn with probability proportional to weight."""
    w = np.where(labels > 0, weight, 0).astype(np.float64)
    tot = np.bincount(labels.ravel(), w.ravel(), minlength=len(counts))
    p = w * (counts / np.maximum(tot, 1e-12))[labels]
    return rng.random(labels.shape) < p


def _generate(
    size: int = 1080,
    n_cells: int = 125,
    channels: list[dict] | int = CELL_PAINTING,
    seed: int = 0,
    *,
    # layout and shape
    cell_size=97.0,
    cluster_prob=0.8,
    cells_per_cluster=25,
    cluster_width=2.5,
    spacing=0.45,
    lloyd=1,
    elongation=(1.6, 3.5),
    size_spread=0.3,
    warp=0.18,
    fill=(1.0, 1.0),
    reach=0.45,
    targets: dict | None = None,
    reject_iters=3,
    nucleus_frac=(0.08, 0.16),
    nucleus_wobble=0.06,
    # expression
    corr=None,
    expr_sigma=0.15,
    shared_texture=0.6,
    bright=0.03,
    unstained=0.02,
    bleached=0.03,
    polarity=0.25,
    # texture and spots
    texture_scales=(1.5, 4.0, 10.0),
    persistence=0.8,
    texture_amp=0.2,
    nucleoli=(1, 4),
    chromatin=0.002,
    puncta_mean=250,
    puncta_shape=3.0,
    puncta_beta=(-5.0, 8.0, 0.8),
    fibres_per_cell=12,
    fibre_persistence=0.15,
    # optics and camera
    edge_soft=6.0,
    halo=0.2,
    halo_sigma=5.0,
    defocus=0.1,
    defocus_sigma=(1.5, 4.0),
    psf=1.1,
    bleedthrough=0.05,
    illum=0.25,
    illum_offset=(0.15, -0.1),
    autofluor=0.08,
    photons=1800.0,
    qe=0.7,
    dark=2.0,
    full_well=18000.0,
    read_noise=6.0,
    e_per_adu=0.5,
    offset=700,
    bits=16,
):
    params = copy.deepcopy(
        dict(locals())
    )  # first statement: only the arguments are locals here
    params.pop("channels")
    if not 1 <= bits <= 16:
        raise ValueError("bits must be in 1..16 (uint16 output)")
    for name in (
        "cluster_prob",
        "unstained",
        "bleached",
        "bright",
        "defocus",
        "shared_texture",
    ):
        if not 0 <= params[name] <= 1:
            raise ValueError(f"{name} must be in [0, 1]")
    if isinstance(channels, int):  # many channels (CODEX-like): random profile mixtures
        r = np.random.default_rng(seed + 1)
        channels = [
            {
                p: float(r.uniform(0.2, 1))
                for p in r.choice(PROFILES, r.integers(1, 3), replace=False)
            }
            for _ in range(channels)
        ]
    C = len(channels)
    if n_cells < 2:
        raise ValueError("n_cells must be >= 2")
    rng = np.random.default_rng(seed)
    H = W = size
    # cell_size is the typical cell spacing at confluence (px; Shata AASDHPPT_01 gives about 97), so density
    # changes how much of the image is covered, not how big cells are. Above confluence cells get squeezed.
    cell_scale = min(cell_size, size / np.sqrt(n_cells))
    n_clusters = max(1, round(n_cells / cells_per_cluster))

    # 1-2. seeds and cells
    pts = _lloyd(
        _seeds(
            rng,
            size,
            n_cells,
            cell_scale,
            cluster_prob,
            n_clusters,
            cluster_width * cell_scale / size,
            spacing,
        ),
        size,
        lloyd,
    )
    amp = warp * cell_scale
    wy = np.arange(H, dtype=np.float32)[:, None] + amp * _noise(
        rng, (H, W), cell_scale / 3
    )
    wx = np.arange(W, dtype=np.float32)[None, :] + amp * _noise(
        rng, (H, W), cell_scale / 3
    )
    theta = rng.uniform(0, np.pi, n_cells)
    elong = rng.uniform(*elongation, n_cells)
    weight = np.exp(rng.normal(0, size_spread, n_cells))
    fill_i = rng.uniform(*fill, n_cells)
    for it in range(reject_iters + 1 if targets else 1):
        owner, d1, inside = _tessellate(
            pts, weight, theta, elong, fill_i, wy, wx, reach * cell_scale
        )
        cells = _largest_component(np.where(inside, owner + 1, 0).astype(np.int32))
        if not targets:
            break
        t = regionprops_table(
            cells, properties=("label", "area", "eccentricity", "solidity")
        )
        bad = np.zeros(n_cells, bool)
        bad[:] = True
        bad[t["label"] - 1] = False
        for key, (lo, hi) in targets.items():
            out = (t[key] < lo) | (t[key] > hi)
            bad[t["label"][out] - 1] = True
        if not bad.any():
            break
        if it == reject_iters:
            warnings.warn(
                f"{int(bad.sum())} cells outside targets after {reject_iters} rejection rounds",
                stacklevel=2,
            )
            break
        m = bad.sum()
        theta[bad] = rng.uniform(0, np.pi, m)
        elong[bad] = rng.uniform(*elongation, m)
        weight[bad] = np.exp(rng.normal(0, size_spread, m))
        fill_i[bad] = rng.uniform(*fill, m)
    cells = _largest_component(cells)

    # 3. nuclei: ellipse with radial Fourier wobble around the seed, mostly unwarped, clipped to its own cell
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    o = np.clip(cells - 1, 0, None)
    oy, ox = (
        yy + 0.3 * (wy - yy) - pts[o, 0],
        xx + 0.3 * (wx - xx) - pts[o, 1],
    )  # 30% of the cells' warp: smooth nuclei
    ct, st = np.cos(theta[o]), np.sin(theta[o])
    a = (oy * ct + ox * st) / np.sqrt(elong[o])
    b = -oy * st + ox * ct
    phi = np.arctan2(b, a)
    harm = (
        rng.normal(0, nucleus_wobble, (n_cells, 3)),
        rng.uniform(0, 2 * np.pi, (n_cells, 3)),
    )
    wob = 1 + sum(
        harm[0][o, k] * np.cos((k + 2) * phi + harm[1][o, k]) for k in range(3)
    )
    rn = (
        np.sqrt(rng.uniform(*nucleus_frac, n_cells))
        * 0.42
        * cell_size
        * np.sqrt(weight)
    )  # nuclei keep their size when cells are squeezed
    nuclei = np.where((cells > 0) & (np.hypot(a, b) <= rn[o] * wob), cells, 0).astype(
        np.int32
    )
    nuclei = _largest_component(nuclei)
    has_nuc = np.zeros(n_cells + 1, bool)
    has_nuc[np.unique(nuclei)] = True
    cells[~has_nuc[cells]] = (
        0  # rare: a cell whose seed region was cut off; dropped, counted in meta
    )
    has_nuc[0] = False
    o = np.clip(cells - 1, 0, None)
    del oy, ox, a, b, wob, wy, wx, owner, d1, inside

    # geometry shared by profiles
    fg, in_nuc = cells > 0, nuclei > 0
    cyto = fg & ~in_nuc
    edge = find_boundaries(cells, mode="inner")
    d_edge = ndi.distance_transform_edt(~edge).astype(np.float32)
    # thin, dim periphery where a cell faces background (not between touching cells)
    soft = (
        (1 - 0.7 * np.exp(-ndi.distance_transform_edt(fg) / edge_soft)).astype(
            np.float32
        )
        if edge_soft
        else 1
    )
    d_nuc = np.full(
        (H, W), 4 * cell_scale, np.float32
    )  # distance to the cell's own nucleus
    for i, sl in enumerate(ndi.find_objects(cells), 1):
        if sl is not None:
            own = cells[sl] == i
            d_nuc[sl][own] = ndi.distance_transform_edt(nuclei[sl] != i)[own]
    r_norm = d_nuc / (d_nuc + d_edge + 1e-6)  # 0 at the nucleus, 1 at the membrane
    ang = np.arctan2(yy - pts[o, 0], xx - pts[o, 1])
    pol_phi = rng.uniform(0, 2 * np.pi, n_cells)

    # 4. profiles (computed once, shared by channels)
    def spots(mask, counts, sigma, w=None):
        lab = np.where(mask, cells, 0)
        hit = _per_cell_bernoulli(
            rng,
            lab,
            np.ones(mask.shape, np.float32) if w is None else w,
            np.r_[0, counts],
        )
        return ndi.gaussian_filter(hit.astype(np.float32), sigma) * (
            2 * np.pi * sigma**2
        )

    prof = {}
    need = {p for ch in channels for p in ch}
    area = np.bincount(cells.ravel(), minlength=n_cells + 1)[1:]
    if "nucleus" in need:
        chrom = spots(in_nuc, chromatin * area, 1.2)
        prof["nucleus"] = in_nuc * (1 + 0.3 * chrom)
    if "nucleoli" in need:
        hit = np.zeros((H, W), np.float32)
        k = rng.integers(nucleoli[0], nucleoli[1] + 1, n_cells + 1)
        for i, sl in enumerate(ndi.find_objects(nuclei), 1):
            if sl is not None:
                idx = np.flatnonzero(nuclei[sl] == i)
                pick = rng.choice(idx, min(k[i], idx.size), replace=False)
                hit[sl].flat[pick] = 1.0
        sig = 0.12 * float(rn.mean())
        prof["nucleoli"] = ndi.gaussian_filter(hit, sig) * (2 * np.pi * sig**2) * 2.5
    if "cytoplasm" in need:
        prof["cytoplasm"] = fg * (0.12 + 0.88 * np.exp(-d_nuc / (0.22 * cell_scale)))
    if "perinuclear" in need:
        prof["perinuclear"] = cyto * np.exp(-d_nuc / (0.1 * cell_scale))
    if "membrane" in need:
        ring = ndi.binary_dilation(edge) & fg
        prof["membrane"] = ring * 0.3 + fg * np.exp(-d_edge / 2.5) * 0.2
    if (
        "puncta" in need
    ):  # vesicles: count ~ gamma, position logistic in r_norm and angle
        b0, b1, b2 = puncta_beta
        w = 1 / (1 + np.exp(-(b0 + b1 * (1 - r_norm) + b2 * np.cos(ang - pol_phi[o]))))
        n_p = (
            rng.gamma(puncta_shape, puncta_mean / puncta_shape, n_cells)
            * area
            / area.mean()
        )
        prof["puncta"] = spots(cyto, n_p, 1.0, w) * 1.5
    if (
        "fibres" in need
    ):  # persistent random walks from the nucleus edge, stopped at the cell edge
        starts = np.argwhere(
            _per_cell_bernoulli(
                rng,
                np.where(ndi.binary_dilation(in_nuc) & ~in_nuc, cells, 0),
                np.ones_like(d_nuc),
                np.r_[0, np.full(n_cells, fibres_per_cell)],
            )
        )
        fib = np.zeros((H, W), np.float32)
        if len(starts):
            p = starts.astype(np.float32)
            lab0 = cells[starts[:, 0], starts[:, 1]]
            dirn = np.arctan2(
                p[:, 0] - pts[lab0 - 1, 0], p[:, 1] - pts[lab0 - 1, 1]
            ) + rng.normal(0, 0.4, len(p))
            alive = np.ones(len(p), bool)
            for _ in range(int(1.5 * cell_scale)):
                dirn += rng.normal(0, fibre_persistence, len(p))
                p += np.stack([np.sin(dirn), np.cos(dirn)], 1)
                alive &= (p[:, 0] >= 0) & (p[:, 0] < H) & (p[:, 1] >= 0) & (p[:, 1] < W)
                iy, ix = (
                    np.clip(p[:, 0].astype(int), 0, H - 1),
                    np.clip(p[:, 1].astype(int), 0, W - 1),
                )
                alive &= cells[iy, ix] == lab0
                np.add.at(fib, (iy[alive], ix[alive]), 1.0)
        prof["fibres"] = ndi.gaussian_filter(fib, 0.7) * 2.5
    del d_edge, d_nuc, r_norm

    # expression: lognormal with correlation, unstained and bleached cells, polarity
    corr = np.full((C, C), 0.7) + 0.3 * np.eye(C) if corr is None else np.asarray(corr)
    expr = np.exp(
        expr_sigma * rng.standard_normal((n_cells, C)) @ np.linalg.cholesky(corr).T
    )
    expr[rng.random(n_cells) < bright] *= 3.0  # e.g. rounded mitotic cells
    expr[rng.random(n_cells) < unstained] *= 0.05
    expr[rng.random(n_cells) < bleached] *= 0.4
    expr = np.vstack([np.zeros(C), expr])
    pol = np.where(fg, 1 + polarity * np.cos(ang - pol_phi[o]), 1).astype(np.float32)
    del ang, o

    # 5. fluorophores -> defocus -> PSF -> bleedthrough
    lvl = np.zeros(n_cells + 1, int)
    blurry = rng.random(n_cells) < defocus
    lvl[1:][blurry] = rng.integers(1, len(defocus_sigma) + 1, blurry.sum())
    lvl_map = lvl[cells]
    flu = np.empty((C, H, W), np.float32)
    shared = _fractal(
        rng, (H, W), texture_scales, persistence
    )  # pixel-level co-localisation
    for c, mix in enumerate(channels):
        f = sum(w * prof[p] for p, w in mix.items()).astype(np.float32)
        tex = np.sqrt(shared_texture) * shared + np.sqrt(1 - shared_texture) * _fractal(
            rng, (H, W), texture_scales, persistence
        )
        f *= np.clip(1 + texture_amp * tex, 0, None)
        f *= expr[cells, c] * pol * soft
        if halo:  # out-of-focus glow: signal bleeds past the mask
            f += halo * ndi.gaussian_filter(f, halo_sigma)
        if blurry.any():
            for k, s in enumerate(defocus_sigma, 1):
                f = np.where(lvl_map == k, ndi.gaussian_filter(f, s), f)
        flu[c] = ndi.gaussian_filter(f, psf)
    M = np.eye(C) + bleedthrough * (np.eye(C, k=1) + np.eye(C, k=-1))
    flu = np.einsum("cd,dhw->chw", M.astype(np.float32), flu)

    # illumination and autofluorescence
    cy, cx = (0.5 + illum_offset[0]) * H, (0.5 + illum_offset[1]) * W
    bowl = 1 - illum * ((yy - cy) ** 2 + (xx - cx) ** 2) / (H * H / 2)
    bg = autofluor * np.clip(
        1 + 0.5 * _fractal(rng, (H, W), (size / 16, size / 6), 0.7), 0, None
    )

    # 6. camera
    img = np.empty((C, H, W), np.uint16)
    for c in range(C):
        ph = photons * (flu[c] + bg) * bowl
        e = rng.poisson(np.clip(qe * ph + dark, 0, None)).astype(np.float32)
        e = np.minimum(e, full_well) + rng.normal(0, read_noise, (H, W)).astype(
            np.float32
        )
        img[c] = np.clip(np.round(e / e_per_adu + offset), 0, 2**bits - 1)
    # consecutive labels 1..n (CellProfiler needs them; dropped cells leave gaps otherwise), nuclei keep their cell's label
    lut = np.zeros(n_cells + 1, np.int32)
    keep = np.unique(cells[cells > 0])
    lut[keep] = np.arange(1, len(keep) + 1, dtype=np.int32)
    cells, nuclei = lut[cells], lut[nuclei]
    meta = {
        "version": __version__,
        "size": size,
        "n_cells": n_cells,
        "seed": seed,
        "channels": copy.deepcopy(channels),
        "cells_made": int(len(np.unique(cells)) - 1),
        **{k: v for k, v in params.items() if k not in ("size", "n_cells", "seed")},
    }
    return img, np.stack([cells, nuclei]), meta
