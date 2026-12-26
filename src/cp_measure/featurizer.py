"""High-level featurization wrapper for cp_measure.

Provides two stateless functions:

- :func:`make_featurizer_config` builds a plain configuration dictionary.
- :func:`featurize` takes that configuration together with image and mask
  arrays and returns a numpy feature matrix with column and row metadata.

``featurize`` takes images shaped ``(B, C, *spatial)`` and masks shaped
``(B, M, *spatial)``: B is the batch size, C the channel count, and M the number
of mask types. A single image still needs a batch axis, with ``B == 1``.
Dimensionality is declared with ``is_3d``, never inferred from shape. Images and
masks must have matching spatial dimensions; no axes are broadcast automatically.

Example
-------
>>> from cp_measure.featurizer import make_featurizer_config, featurize
>>> config = make_featurizer_config(channels=["DNA", "ER"], objects=["nuclei", "cells"])
>>> # image: (B, 2, Y, X)   masks: (B, 2, Y, X)
>>> data, columns, rows = featurize(image=image, masks=masks, config=config)  # is_3d=False (2-D)
"""

from __future__ import annotations

import inspect
import itertools
import warnings
from collections import Counter
from collections.abc import Callable, Sequence
from numbers import Integral
from typing import Any

import numpy as np

from cp_measure._sanitize import sanitize_masks
from cp_measure.primitives.parallel import map_images

_Measurement = Callable[..., list[dict[str, np.ndarray]]]  # batch in, one dict per item
_Feature = tuple[_Measurement, dict]  # measurement function, keyword arguments
# (family name, function, kwargs, once-per-pair flag)
_CorrelationFeature = tuple[str, _Measurement, dict, bool]
# A private numba call measuring several families (or mask types) at once:
# (function, kwargs, {family name: the public function its results stand in for})
_Fused = tuple[Callable, dict, dict[str, _Measurement]]
# Costes parameters the fused numba calls take.
_COSTES_KEYS = {"fast_costes", "thr", "scale_max", "scipy_ties", "precision", "scope"}
_CHANNEL_FEATURE_NAMES = (
    "intensity",
    "texture",
    "granularity",
    "radial_distribution",
    "radial_zernikes",
)
_CORRELATION_FEATURE_NAMES = (
    "correlation_pearson",
    "correlation_costes",
    "correlation_manders_fold",
    "correlation_rwc",
    "correlation_overlap",
)


def _validate_enabled_features(config: dict) -> None:
    families = (
        "sizeshape",
        "zernike",
        "feret",
        *_CHANNEL_FEATURE_NAMES,
        *_CORRELATION_FEATURE_NAMES,
    )
    if not any(config[name] for name in families):
        raise ValueError(
            "at least one feature must be enabled (e.g., intensity=True, sizeshape=True)"
        )


def _feature_rows(output) -> tuple[tuple, Any]:
    """``(names, rows)`` of one measurement output: a feature dict, or the
    ``(names, values)`` form of the numba drivers (``values`` a ``(features,
    objects)`` array or one array per name), which skips a dict entry per feature."""
    if isinstance(output, tuple):
        return output
    return tuple(output), list(output.values())


def _fill_block(groups, n_columns: int, n_objects: int, object_name: str):
    """One item's ``(objects, features)`` block, written in place from its
    ``(suffix, names, rows)`` groups: a ``(features, objects)`` array is one slice
    copy (a copy per feature held the GIL for most of the assembly on a many-core
    batch), and a dict's features one row each, as before."""
    block = np.empty((n_columns, n_objects))
    start = 0
    for suffix, names, rows in groups:
        stop = start + len(names)
        if isinstance(rows, np.ndarray) and rows.ndim == 2:
            if rows.shape != (len(names), n_objects):
                raise RuntimeError(
                    f"features {[n + suffix for n in names[:2]]}... have the wrong "
                    f"shape {rows.shape} for object {object_name!r} — this is a bug "
                    f"in cp_measure"
                )
            block[start:stop] = rows
        else:
            for j, (name, values) in enumerate(zip(names, rows, strict=True)):
                if np.ndim(values) != 1 or len(values) != n_objects:
                    raise RuntimeError(
                        f"feature {name + suffix!r} has the wrong length for "
                        f"object {object_name!r} — this is a bug in cp_measure"
                    )
                block[start + j] = values
        start = stop
    return block.T


def _check_unique(columns: list[str]) -> None:
    """Reject channel names that give two features the same column name."""
    repeated = [name for name, n in Counter(columns).items() if n > 1]
    if repeated:
        raise ValueError(
            f"{len(repeated)} feature columns appear more than once, e.g. "
            f"{repeated[0]!r}: give the channels names that stay distinct when "
            f"joined with '__'"
        )


def _batch_results(
    results: list, size: int, *, expected_rows: int | None = None
) -> list[tuple]:
    """Group results without copying their arrays, and reject incomplete rows."""
    if size < 1:
        raise ValueError("batch size must be positive")
    if expected_rows is not None and len(results) != size * expected_rows:
        raise RuntimeError(
            f"measurement returned {len(results)} results, expected "
            f"{size * expected_rows} — this is a bug in cp_measure"
        )
    return list(zip(*[iter(results)] * size, strict=True))


def make_featurizer_config(
    channels: list[str] | None = None,
    *,
    objects: list[str] | None = None,
    intensity: bool = True,
    intensity_params: dict | None = None,
    texture: bool = True,
    texture_params: dict | None = None,
    granularity: bool = True,
    granularity_params: dict | None = None,
    radial_distribution: bool = True,
    radial_distribution_params: dict | None = None,
    radial_zernikes: bool = False,
    radial_zernikes_params: dict | None = None,
    sizeshape: bool = True,
    sizeshape_params: dict | None = None,
    zernike: bool = True,
    zernike_params: dict | None = None,
    feret: bool = True,
    correlation_pearson: bool = True,
    correlation_costes: bool = True,
    correlation_costes_params: dict | None = None,
    costes_pair_mode: str = "unordered",
    correlation_manders_fold: bool = True,
    correlation_manders_fold_params: dict | None = None,
    correlation_rwc: bool = True,
    correlation_rwc_params: dict | None = None,
    correlation_overlap: bool = True,
    correlation_overlap_params: dict | None = None,
) -> dict:
    """Build a featurizer configuration dictionary.

    The returned dictionary can be passed to :func:`featurize`.  It is
    plain data (no callables, no state) and can be serialised, compared,
    or used as a "published config" (e.g. JUMP parameters).

    Parameters
    ----------
    channels : list[str], optional
        Names for each channel in the image.  If ``None`` a warning is
        emitted and channels are auto-named ``ch0, ch1, …`` (zero-padded
        when there are 10 or more channels). For images with channels, ``[]``
        is only valid with shape-only settings.
    objects : list[str], optional
        Names for each object mask.  Defaults to ``["object"]``.
    intensity, texture, granularity, radial_distribution, radial_zernikes, sizeshape, zernike, feret : bool
        Enable / disable individual feature groups. All are on by default except
        ``radial_zernikes``, which CellProfiler also leaves off by default.
    intensity_params, texture_params, granularity_params, radial_distribution_params, radial_zernikes_params, sizeshape_params, zernike_params : dict, optional
        Extra keyword arguments forwarded to the underlying functions.
    correlation_pearson, correlation_costes, correlation_manders_fold, correlation_rwc, correlation_overlap : bool
        Enable / disable correlation feature groups.
    correlation_costes_params, correlation_manders_fold_params, correlation_rwc_params, correlation_overlap_params : dict, optional
        Extra keyword arguments forwarded to the underlying functions.
    costes_pair_mode : {"unordered", "ordered"}, default "unordered"
        Fit Costes once per unordered channel pair, oriented by channel-list
        order (image axis 1), and retain both coefficients from that fit.
        Channel names are not alphabetically sorted. Swapping the configured
        channels can change the fitted thresholds and coefficients.
        ``ordered`` additionally fits the reverse order, retaining the extra
        coefficients produced by the 0.4.1 featurizer. This affects only Costes
        pair execution: Pearson correlations/slopes, Manders, RWC and all
        numerical parameters (including Costes scope/precision) are unchanged.

    Returns
    -------
    dict
        Configuration dictionary accepted by :func:`featurize`. Granularity,
        Manders and RWC parameter dictionaries explicitly record the default
        ``precision="input"``; set ``precision="float64"`` in each feature's
        params to opt in. Save the config with results for reproducibility.
        Caller-owned parameter dictionaries are copied, not modified.

    Raises
    ------
    ValueError
        If no features are enabled, if channel/object names are not
        unique, if ``objects`` is explicitly empty, or if ``costes_pair_mode``
        is not a supported string.

    Examples
    --------
    >>> config = make_featurizer_config(channels=["DNA", "ER"], objects=["nuclei", "cells"])
    >>> config = make_featurizer_config()  # auto-named channels, single "object" mask
    """
    _validate_costes_pair_mode(costes_pair_mode)
    for kind, names in (("channels", channels), ("objects", objects)):
        if isinstance(names, str):  # list("DNA") would be three channels
            raise TypeError(f"{kind} must be a list of names, got the string {names!r}")
    if channels is not None:
        if len(set(channels)) != len(channels):
            raise ValueError("channel names must be unique")

    if objects is None:
        objects = ["object"]
    if not objects:
        raise ValueError("objects must be a non-empty list of object names")
    if len(set(objects)) != len(objects):
        raise ValueError("object names must be unique")

    config = {
        "channels": list(channels) if channels is not None else None,
        "objects": list(objects),
        "intensity": intensity,
        "intensity_params": dict(intensity_params or {}),
        "texture": texture,
        "texture_params": dict(texture_params or {}),
        "granularity": granularity,
        "granularity_params": {"precision": "input", **(granularity_params or {})},
        "radial_distribution": radial_distribution,
        "radial_distribution_params": dict(radial_distribution_params or {}),
        "radial_zernikes": radial_zernikes,
        "radial_zernikes_params": dict(radial_zernikes_params or {}),
        "sizeshape": sizeshape,
        "sizeshape_params": dict(sizeshape_params or {}),
        "zernike": zernike,
        "zernike_params": dict(zernike_params or {}),
        "feret": feret,
        "correlation_pearson": correlation_pearson,
        "correlation_costes": correlation_costes,
        "costes_pair_mode": costes_pair_mode,
        "correlation_costes_params": dict(correlation_costes_params or {}),
        "correlation_manders_fold": correlation_manders_fold,
        "correlation_manders_fold_params": {
            "precision": "input",
            **(correlation_manders_fold_params or {}),
        },
        "correlation_overlap": correlation_overlap,
        "correlation_overlap_params": {
            "precision": "input",
            **(correlation_overlap_params or {}),
        },
        "correlation_rwc": correlation_rwc,
        "correlation_rwc_params": {
            "precision": "input",
            **(correlation_rwc_params or {}),
        },
    }
    _validate_enabled_features(config)
    return config


def _featurize_batch(
    image: np.ndarray,
    masks: np.ndarray,
    image_ids: Sequence[str | int],
    channels: list[str],
    objects: list[str],
    shape_feats: list[_Feature],
    channel_feats: list[_Feature],
    corr_feats: list[_CorrelationFeature],
    fused_corr: _Fused | None = None,
    fused_zernike: _Fused | None = None,
    fused_granularity: _Fused | None = None,
    fused_costes: _Fused | None = None,
    max_workers: int | None = None,
) -> tuple[list[tuple[list[np.ndarray], list[tuple]]], list[str]]:
    """Measure the batch with pre-resolved names and features.

    Internal worker: all setup (config/name resolution, feature collection,
    user-facing warnings) is done once by the public batcher :func:`featurize`.
    For each mask type, every channel feature runs ONE call over all images and
    channels, and every correlation feature ONE call over all images and channel
    pairs, so a backend can parallelize across the whole batch and reuse per-mask
    work. Returns ``([(blocks, rows), ...], columns)``: one block per non-empty mask
    type of each item, with the same columns and order as measuring each image on
    its own.

    ``shape_feats`` and ``channel_feats`` contain ``(function, kwargs)`` pairs:
    shape measurements run once per mask type, channel measurements once per mask
    type and channel. ``corr_feats`` contains ``(name, function, kwargs,
    once_per_pair)`` entries. The flag selects channel-index combinations versus
    permutations; it describes execution policy, not numerical symmetry.
    ``fused_corr``, ``fused_zernike``, ``fused_granularity`` and ``fused_costes``
    (see :func:`_fused_correlation`, :func:`_fused_zernike`,
    :func:`_fused_granularity`, :func:`_fused_costes`) measure several families or
    mask types in one call; the loops take the replaced functions'
    outputs from them, so columns keep their place. ``max_workers`` bounds the
    relabelling here and every measurement call.
    """
    n_ch = len(channels)
    block_forms = _block_forms()

    # Every family takes max_workers (the NumPy ones ignore it). A family's own
    # max_workers (in its params) applies within the call's budget.
    def call(func, *args, **params):
        own = params.pop("max_workers", None)
        budget = [w for w in (own, max_workers) if w is not None]
        if budget:
            params["max_workers"] = min(budget)
        return func(*args, **params)

    batch_idx = range(image.shape[0])
    out: list[tuple[list[np.ndarray], list[tuple]]] = [([], []) for _ in batch_idx]
    columns: list[str] | None = None

    def sanitize_set(mask_idx):
        # Relabel arbitrary IDs to 1..N once up front; keep originals for rows.
        # Relabelled on the thread pool: one image after another on the calling
        # thread left the workers idle (sort and relabel release the GIL).
        return map_images(
            lambda b: sanitize_masks(masks[b, mask_idx], skip_empty=True),
            batch_idx,
            max_workers=max_workers,
            pixels=masks[:, mask_idx].size,
        )

    # ``fused_granularity`` and ``fused_costes`` measure every mask type in one call,
    # so they need all mask types up front. With one mask type there is nothing to
    # share, so the plain calls run instead.
    granularity_out = costes_out = sanitized_sets = None
    share_granularity = fused_granularity is not None and n_ch and len(objects) > 1
    share_costes = fused_costes is not None and n_ch > 1 and len(objects) > 1
    if share_granularity or share_costes:
        sanitized_sets = [sanitize_set(j) for j in range(len(objects))]
        present = [  # per item, the mask types with objects
            [j for j, sanitized in enumerate(sanitized_sets) if sanitized[k][1].size]
            for k in range(len(batch_idx))
        ]
        active = [(k, b) for k, b in enumerate(batch_idx) if present[k]]
    if share_granularity and active:
        func, params, _ = fused_granularity
        entries = [(k, b, c, present[k]) for k, b in active for c in range(n_ch)]
        outputs = call(
            func,
            [[sanitized_sets[j][k][0] for j in js] for k, _, _, js in entries],
            [image[b, c] for _, b, c, _ in entries],
            **params,
        )
        granularity_out = {  # (mask type, image, channel) -> features
            (j, b, c): features
            for (_, b, c, js), per_mask in zip(entries, outputs, strict=True)
            for j, features in zip(js, per_mask, strict=True)
        }
    if share_costes and active:
        func, params, _ = fused_costes
        once = next(flag for name, _, _, flag in corr_feats if name == "costes")
        costes_pairs = _channel_pairs(n_ch, once)
        entries = [(k, b, p, present[k]) for k, b in active for p in costes_pairs]
        outputs = call(
            func,
            [image[b, ch_i] for _, b, (ch_i, _), _ in entries],
            [image[b, ch_j] for _, b, (_, ch_j), _ in entries],
            [[sanitized_sets[j][k][0] for j in js] for k, _, _, js in entries],
            **params,
        )
        costes_out = {  # (mask type, image, pair) -> features
            (j, b, pair): features
            for (_, b, pair, js), per_mask in zip(entries, outputs, strict=True)
            for j, features in zip(js, per_mask, strict=True)
        }

    for mask_idx, object_name in enumerate(objects):
        if sanitized_sets:  # free each mask type's set once it is measured
            sanitized, sanitized_sets[mask_idx] = sanitized_sets[mask_idx], None
        else:
            sanitized = sanitize_set(mask_idx)
        items = [
            (b, clean, ids) for b, (clean, ids) in zip(batch_idx, sanitized) if ids.size
        ]
        if not items:
            continue
        # Per item, ``(suffix, names, rows)`` per measurement output, in column
        # order; the column names are built from the first item only.
        groups: list[list[tuple[str, tuple, Any]]] = [[] for _ in items]

        def add(i, output, suffix=""):
            groups[i].append((suffix, *_feature_rows(output)))

        def measure_pairs(func, params, pairs):
            return _batch_results(
                measure(
                    func,
                    pixels_1=[image[b, c] for b, _, _ in items for c, _ in pairs],
                    pixels_2=[image[b, c] for b, _, _ in items for _, c in pairs],
                    masks=[clean for _, clean, _ in items for _ in pairs],
                    **params,
                ),
                len(pairs),
                expected_rows=len(items),
            )

        # Outputs of the fused calls, keyed by the public function they stand in
        # for: the loops below take a function's outputs from here instead of
        # calling it.
        fused: dict[Callable, list] = {}

        def measure(func, *args, **params):
            if func in fused:
                out = fused.pop(func)
                return out() if callable(out) else out
            # (names, values) instead of a dict per image
            if func in block_forms:
                return call(block_forms[func], *args, **params)
            return call(func, *args, **params)

        if granularity_out is not None:
            fused[fused_granularity[2]["granularity"]] = [
                granularity_out.pop((mask_idx, b, c))
                for b, _, _ in items
                for c in range(n_ch)
            ]
        if costes_out is not None:
            keys = [(mask_idx, b, pair) for b, _, _ in items for pair in costes_pairs]
            # Finished when the loop reaches Costes, so warnings keep family order.
            fused[fused_costes[2]["costes"]] = lambda keys=keys: [
                costes_out.pop(key)() for key in keys
            ]
        if fused_zernike is not None and n_ch:
            func, params, replaced = fused_zernike
            radial, shape = call(
                func,
                [clean for _, clean, _ in items for _ in range(n_ch)],
                [image[b, c] for b, _, _ in items for c in range(n_ch)],
                **params,
            )
            fused[replaced["radial_zernikes"]] = radial
            fused[replaced["zernike"]] = shape[::n_ch]  # one per image
        # The fused kernel takes float pixels; other dtypes fall back to the NumPy
        # references, which separate calls run (and warn) family by family.
        if (
            fused_corr is not None
            and n_ch > 1
            and image.dtype.newbyteorder("=") in (np.float32, np.float64)
        ):
            func, params, replaced = fused_corr
            unordered = _channel_pairs(n_ch, once_per_pair=True)
            by_pair = [
                dict(zip(unordered, row))
                for row in measure_pairs(func, params, unordered)
            ]
            for name, public, _, once_per_pair in corr_feats:
                if name in replaced:
                    # Pearson's reversed pairs come from the same unordered pair.
                    fused[public] = [
                        by_pair[i][ch_i, ch_j][name]
                        if ch_i < ch_j
                        else by_pair[i][ch_j, ch_i][f"{name}_swapped"]
                        for i in range(len(items))
                        for ch_i, ch_j in _channel_pairs(n_ch, once_per_pair)
                    ]

        # Shape features are purely geometric and ignore pixel values. One call
        # per feature over the whole batch.
        for func, params in shape_feats:
            outputs = measure(func, [clean for _, clean, _ in items], None, **params)
            for i, output in zip(range(len(items)), outputs, strict=True):
                add(i, output)

        # One call per channel feature, returned channel-major (image i, channel c).
        # Reshape each flat result to one row of n_ch per image, so the scatter
        # indexes [i][c] explicitly instead of computing i * n_ch + c; strict=True
        # fails if the backend returned the wrong count. Columns stay channel-major.
        per_feature = [
            _batch_results(
                measure(
                    func,
                    [clean for _, clean, _ in items for _ in range(n_ch)],
                    [image[b, c] for b, _, _ in items for c in range(n_ch)],
                    **params,
                ),
                n_ch,
                expected_rows=len(items),
            )
            for func, params in (channel_feats if n_ch else [])
        ]
        for i in range(len(items)):
            for c, ch_name in enumerate(channels):
                for channel_rows in per_feature:
                    add(i, channel_rows[i][c], f"__{ch_name}")

        # One call per correlation feature, returned pair-major (image i, pair p);
        # reshaped to one row of len(pairs) per image so the scatter indexes [i][p].
        for _, func, params, once_per_pair in corr_feats:
            pairs = _channel_pairs(n_ch, once_per_pair)
            if not pairs:
                continue
            pair_rows = measure_pairs(func, params, pairs)
            for i in range(len(items)):
                for p, (ch_i, ch_j) in enumerate(pairs):
                    add(i, pair_rows[i][p], f"__{channels[ch_i]}__{channels[ch_j]}")

        # Every item uses the same feature lists, and all measurement functions
        # return their features in a deterministic order, so the names must match.
        for item_groups, (b, _, ids) in zip(groups, items):
            layout = [(suffix, names) for suffix, names, _ in item_groups]
            if columns is None:
                columns = [f"{n}{suffix}" for suffix, names in layout for n in names]
                first_layout = layout
                _check_unique(columns)
            elif layout != first_layout:
                raise RuntimeError(
                    f"feature keys for object {object_name!r} differ from "
                    f"the first object — this is a bug in cp_measure"
                )
            blocks, rows = out[b]
            blocks.append(_fill_block(item_groups, len(columns), ids.size, object_name))
            rows.extend(
                zip(
                    itertools.repeat(image_ids[b]),
                    itertools.repeat(object_name),
                    ids.tolist(),  # plain ints: one type for any mask dtype, JSON-safe
                )
            )
    if columns is None:
        raise ValueError("no images had labelled objects (all batch items were empty)")
    return out, columns


def featurize(
    image: np.ndarray,
    masks: np.ndarray,
    config: dict | None = None,
    *,
    is_3d: bool = False,
    image_ids: list[str | int] | None = None,
    max_workers: int | None = None,
) -> tuple[np.ndarray, list[str], list[tuple]]:
    """Compute all configured features for a batch of images.

    The single public entry point. Input is strictly ``(B, C, *spatial)``:
    ``(B, C, Y, X)`` when ``is_3d=False`` and ``(B, C, Z, Y, X)`` when ``is_3d=True``;
    masks are ``(B, M, *spatial)`` with matching rank and spatial dimensions.
    A single image is ``B == 1``.

    Image dimensionality is *declared* via ``is_3d``, never inferred from shape, so
    a single-channel volume ``(1, 1, Z, Y, X)`` is never mistaken for a multichannel
    2D image. To use a 2D mask through a volume, the caller must explicitly repeat
    it along Z before calling this function. Inputs are not modified. A volume
    with one Z slice is measured as the 2D image of that slice, so every family
    returns its 2D features and names. For Z>1, the 2D-only families are skipped.

    Only labelled objects produce rows. If measurements run, one warning reports
    the count and up to ten original indices of images with no labels in any mask type.
    An entirely unlabelled or zero-length batch raises ValueError. If features
    are enabled but none apply to the batch (e.g. one channel, correlation
    only), labelled objects retain their rows and the matrix has zero columns.

    Parameters
    ----------
    image : numpy.ndarray
        ``(B, C, Y, X)`` or ``(B, C, Z, Y, X)`` (see ``is_3d``). 8- to 32-bit integer
        images are mapped to ``[0, 1]`` as CellProfiler 5 does, by
        ``(x - min) / (max - min)`` of their dtype; for uint8 and uint16 that is a
        division by 255 or 65535, and the divisor is the Costes ``scale_max``.
        Float images are measured as given; for Costes, pass the value you divided
        them by as ``scale_max``. The caller's array is never modified.
    masks : numpy.ndarray
        ``(B, M, Y, X)`` or ``(B, M, Z, Y, X)``; integer labels, background 0.
        With ``is_3d=True``, all five axes are required. Batch size and spatial
        dimensions must match the image exactly; no axes are broadcast.
    config : dict, optional
        A configuration as built by :func:`make_featurizer_config`, which is also
        the default.
    is_3d : bool, default False
        Declare 3-D input (adds the ``Z`` axis). Rank is validated against this.
    image_ids : list, optional
        One identifier per batch item, stored in each row. Defaults to the batch
        index; pass caller-unique ids to keep provenance across multiple calls.
    max_workers : int, optional
        The most threads this call runs at once: the CPU budget for the whole call,
        including the featurizer's own steps. ``None`` (default) uses up to every
        CPU the process may use, and fewer for small batches. Either way the
        process's thread pool caps it; that pool is sized once per process from
        the CPU affinity and ``NUMBA_NUM_THREADS``. On the NumPy backend the
        measurements are serial, so this bounds only the featurizer's own steps.
        Pass one batch with your whole CPU budget instead of calling ``featurize``
        from your own process or thread pools.

    Returns
    -------
    data : numpy.ndarray
        2-D float array ``(n_rows, n_features)`` stacked over all non-empty images.
    columns : list[str]
        Feature column names (identical across batch items).
    rows : list[tuple]
        One ``(image_id, object_name, label)`` per row; ``label`` is a Python int.

    Raises
    ------
    ValueError
        If ``max_workers`` is below 1.

        If two feature columns would get the same name, e.g. channels ``"A"`` and
        ``"B__C"`` against ``"A__B"`` and ``"C"`` in a correlation pair. Give the
        channels names that stay distinct once joined with ``__``.
    TypeError
        If ``max_workers`` is not an integer.
    """
    _validate_batch_inputs(image, masks, is_3d)
    _validate_max_workers(max_workers)
    if is_3d and image.shape[2] == 1:
        # One Z slice is a 2D image. Texture and granularity are undefined on a
        # one-slice volume, and the other families give the same values in 2D.
        image, masks, is_3d = image[:, :, 0], masks[:, :, 0], False
    batch_size = image.shape[0]
    if image_ids is not None and len(image_ids) != batch_size:
        raise ValueError(
            f"image_ids has {len(image_ids)} entries but batch has {batch_size} images"
        )

    # Resolve config, names and feature lists ONCE — they are constant across the batch,
    # so user-facing warnings fire a single time and setup is not repeated per item.
    if config is None:
        config = make_featurizer_config()
    else:
        config = {
            "correlation_overlap": False,
            "correlation_overlap_params": {},
            **config,
        }
        _validate_enabled_features(config)
    channels, objects = _resolve_names(config, image.shape[1])
    if (
        not channels
        and image.shape[1]
        and any(
            config[name]
            for name in (*_CHANNEL_FEATURE_NAMES, *_CORRELATION_FEATURE_NAMES)
        )
    ):
        raise ValueError(
            "empty channel names are only valid for shape-only configurations "
            "when the image has channels; provide channel names or use channels=None"
        )
    _validate_names(image, masks, channels, objects)
    if image.shape[1] and any(
        config[name] for name in (*_CHANNEL_FEATURE_NAMES, *_CORRELATION_FEATURE_NAMES)
    ):
        image, config = _scale_integer_images(image, config, max_workers)
    if (
        config["correlation_costes"]
        and len(channels) > 1
        and (config.get("correlation_costes_params") or {}).get("scale_max") is None
    ):
        # Before any measurement: Costes itself would raise this after the others ran.
        raise ValueError(
            f"Costes needs the value the {image.dtype} image was divided by: pass "
            'correlation_costes_params={"scale_max": ...} to make_featurizer_config '
            "(e.g. 65535 for 16-bit data divided by 65535), or correlation_costes=False"
        )

    from cp_measure.bulk import (
        get_core_measurements,
        get_core_measurements_3d,
        get_correlation_measurements,
    )

    # Sanitize each mask once per item below, so fetch raw (unsanitized) funcs.
    core_funcs = (
        get_core_measurements_3d(sanitize=False)
        if is_3d
        else get_core_measurements(sanitize=False)
    )
    corr_funcs = get_correlation_measurements(sanitize=False)
    if is_3d:
        _warn_2d_only_in_3d(config)
    shape_feats = _collect_shape_features(config, core_funcs)
    channel_feats = _collect_channel_features(config, core_funcs)
    corr_feats = _collect_correlation_features(config, corr_funcs, len(channels))
    ids = image_ids if image_ids is not None else range(batch_size)
    measured, columns = _featurize_batch(
        image,
        masks,
        ids,
        channels,
        objects,
        shape_feats,
        channel_feats,
        corr_feats,
        _fused_correlation(config, corr_feats),
        _fused_zernike(config, core_funcs),
        None if is_3d else _fused_granularity(config, core_funcs),
        _fused_costes(corr_feats),
        max_workers,
    )
    # Rows stay image-major, then mask type, as when measuring image by image.
    all_blocks = []
    all_rows = []
    skipped_count = 0
    skipped_indices = []
    for index, (blocks, rows) in enumerate(measured):
        if not blocks:
            skipped_count += 1
            if len(skipped_indices) < 10:
                skipped_indices.append(index)
        all_blocks.extend(blocks)
        all_rows.extend(rows)
    if skipped_count:
        truncated = " (first 10 shown)" if skipped_count > len(skipped_indices) else ""
        warnings.warn(
            f"{skipped_count} of {batch_size} image(s) had no labelled objects; "
            f"skipped object measurements for batch indices {skipped_indices}{truncated}.",
            UserWarning,
            stacklevel=2,
        )
    if not columns:
        warnings.warn(
            "no enabled feature applies to this input; "
            f"returning {len(all_rows)} rows with 0 feature columns",
            UserWarning,
            stacklevel=2,
        )

    # One C-ordered matrix; the blocks are transposed views, copied into it once.
    data = np.empty((sum(len(block) for block in all_blocks), len(columns)))
    starts = itertools.accumulate((len(block) for block in all_blocks), initial=0)

    def place(job):
        start, block = job
        data[start : start + len(block)] = block

    # On the thread pool: the copies release the GIL, and one after another on the
    # calling thread left the other threads idle.
    map_images(
        place,
        list(zip(starts, all_blocks)),
        max_workers=max_workers,
        pixels=data.size,
    )
    return data, columns, all_rows


def _scale_integer_images(
    image: np.ndarray, config: dict, max_workers: int | None
) -> tuple[np.ndarray, dict]:
    """Map integer images to ``[0, 1]`` like CellProfiler 5: ``(x - min) / (max - min)``.

    Unsigned images are divided by their dtype maximum. The divisor is also the
    Costes ``scale_max``, so the caller passes none.
    """
    if image.dtype.kind not in "ui":
        return image, config
    if image.dtype.itemsize > 4:
        raise TypeError(
            f"{image.dtype} images are not supported; pass 8- to 32-bit integer "
            "images or float images scaled to [0, 1]"
        )
    info = np.iinfo(image.dtype)
    scale = int(info.max) - int(info.min)
    costes = config.get("correlation_costes_params") or {}
    given = costes.get("scale_max")
    if config.get("correlation_costes") and image.shape[1] > 1 and given is not None:
        if isinstance(given, bool) or not isinstance(given, Integral) or given != scale:
            raise ValueError(
                f"{image.dtype} images are divided by {scale}; to use "
                f"scale_max={given!r}, pass float images divided by it"
            )
    config = {**config, "correlation_costes_params": {**costes, "scale_max": scale}}
    # ponytail: the scaled batch is one float32 array (2x a uint16 input); scale each
    # image where it is measured, in _featurize_batch, if that peak matters.
    scaled = np.empty(image.shape, dtype=np.float32)

    def scale_item(b):
        # Shift signed images exactly (in int64) before the one rounding to float32.
        shifted = (
            np.subtract(image[b], info.min, dtype=np.int64) if info.min else image[b]
        )
        # ``dtype`` keeps the division in float32: without it, 32-bit images are
        # divided in float64 and rounded a second time.
        np.divide(shifted, scale, out=scaled[b], dtype=np.float32)

    # Per image on the thread pool: the division releases the GIL, and one pass over
    # the batch on the calling thread left the other threads idle.
    map_images(
        scale_item, range(len(image)), max_workers=max_workers, pixels=image.size
    )
    return scaled, config


def _validate_batch_inputs(image: np.ndarray, masks: np.ndarray, is_3d: bool) -> None:
    """Check batch/channel axes, matching spatial dimensions, and integer labels."""
    expected_ndim = 5 if is_3d else 4
    img_shape = "(B, C, Z, Y, X)" if is_3d else "(B, C, Y, X)"
    mask_shape = "(B, M, Z, Y, X)" if is_3d else "(B, M, Y, X)"
    if image.ndim != expected_ndim:
        hint = ""
        if image.ndim == 4:
            hint = (
                " For a 2D batch (B, C, Y, X), pass is_3d=False."
                " For 3D data, keep is_3d=True and supply all five axes."
            )
        elif image.ndim == 5:
            hint = " For a 3D batch (B, C, Z, Y, X), pass is_3d=True."
        raise ValueError(
            f"image must be {img_shape} for is_3d={is_3d} (ndim {expected_ndim}), "
            f"got ndim {image.ndim} with shape {image.shape}.{hint}"
        )
    if masks.ndim != expected_ndim:
        raise ValueError(
            f"masks must be {mask_shape} for is_3d={is_3d} (ndim {expected_ndim}), "
            f"got ndim {masks.ndim} with shape {masks.shape}"
        )
    if image.shape[0] != masks.shape[0]:
        raise ValueError(
            f"batch size mismatch: image has {image.shape[0]} items, "
            f"masks has {masks.shape[0]}"
        )
    if image.shape[2:] != masks.shape[2:]:
        raise ValueError(
            f"spatial dims mismatch: image {image.shape[2:]}, masks {masks.shape[2:]}"
        )
    if not np.issubdtype(masks.dtype, np.integer):
        raise TypeError(f"masks must be integer dtype, got {masks.dtype}")


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _resolve_channels(n_channels: int) -> list[str]:
    """Generate default channel names, zero-padded when n >= 10."""
    width = len(str(n_channels - 1)) if n_channels >= 10 else 1
    return [f"ch{i:0{width}d}" for i in range(n_channels)]


def _resolve_names(config: dict, n_image_channels: int) -> tuple[list[str], list[str]]:
    """Resolve channel and object names from config, warning if auto-named."""
    channels = config["channels"]
    if channels is None:
        channels = _resolve_channels(n_image_channels)
        warnings.warn(
            "No channel names provided — auto-assigning "
            f"{channels}. Consider passing explicit channel names "
            "for reproducibility.",
            UserWarning,
            stacklevel=3,
        )
    objects = config["objects"]
    return channels, objects


def _validate_names(
    image: np.ndarray,
    masks: np.ndarray,
    channels: list[str],
    objects: list[str],
) -> None:
    """Check channel/object counts against the provided names.

    Rank, spatial dims, batch size and dtype are already enforced by
    :func:`_validate_batch_inputs`; this only checks that axis 1 matches the
    number of channel names (image) or mask-type names (masks).
    """
    if channels and image.shape[1] != len(channels):
        raise ValueError(
            f"image has {image.shape[1]} channels but "
            f"{len(channels)} channel names were provided"
        )
    if masks.shape[1] != len(objects):
        raise ValueError(
            f"masks has {masks.shape[1]} object masks but "
            f"{len(objects)} object names were provided"
        )


def _collect_channel_features(config: dict, core_funcs: dict) -> list[_Feature]:
    """Collect enabled per-channel feature functions and their params.

    Features missing from ``core_funcs`` (e.g. 2D-only features when the
    registry is the 3D one) are silently skipped.
    """
    feats: list[_Feature] = []
    for name in _CHANNEL_FEATURE_NAMES:
        if config[name] and name in core_funcs:
            feats.append((core_funcs[name], config[f"{name}_params"]))
    return feats


def _collect_shape_features(config: dict, core_funcs: dict) -> list[_Feature]:
    """Collect enabled shape feature functions and their params.

    Features missing from ``core_funcs`` (e.g. 2D-only features when the
    registry is the 3D one) are silently skipped.
    """
    feats: list[_Feature] = []
    for name in ("sizeshape", "zernike"):
        if config[name] and name in core_funcs:
            feats.append((core_funcs[name], config[f"{name}_params"]))
    if config["feret"] and "feret" in core_funcs:
        feats.append((core_funcs["feret"], {}))
    return feats


def _fused_zernike(config: dict, core_funcs: dict) -> _Fused | None:
    """Shape and radial Zernike in one numba call per mask type, or ``None``.

    With the numba backend, when both are enabled with the same degree and boundary
    mode, the radial pass measures the shape moments as one more weight row of ones,
    so each mask's Zernike basis is evaluated once. The results equal the separate
    calls exactly.
    """
    funcs = {name: core_funcs.get(name) for name in ("zernike", "radial_zernikes")}
    if not (config["zernike"] and config["radial_zernikes"]):
        return None
    if not _numba_measures(funcs, "core"):
        return None
    shape, radial = config["zernike_params"], config["radial_zernikes_params"]
    if set(shape) - {"zernike_degree", "legacy_boundary"} or set(radial) - {
        "zernike_degree",
        "legacy_boundary",
    }:
        return None
    shape = _with_defaults(funcs["zernike"], shape)
    radial = _with_defaults(funcs["radial_zernikes"], radial)
    degree, legacy = radial["zernike_degree"], radial["legacy_boundary"]
    # Same type too: a float degree must fail in shape Zernike as it does alone.
    if (
        type(shape["zernike_degree"]) is not type(degree)
        or shape["zernike_degree"] != degree
        or shape["legacy_boundary"] != legacy
    ):
        return None
    from cp_measure.core.numba.measureobjectintensitydistribution import (
        _radial_and_shape_zernikes,
    )

    params = {"zernike_degree": degree, "legacy_boundary": legacy}
    return _radial_and_shape_zernikes, params, funcs


def _fused_granularity(config: dict, core_funcs: dict) -> _Fused | None:
    """Granularity of every mask type in one numba call, or ``None``.

    Only the per-object readback of the granularity spectrum depends on the mask;
    the subsampled image, its background and the spectrum steps depend on the image
    alone. With the numba backend and 2D images, the call computes them once per
    image and channel and reads back every mask type; the results equal the
    per-mask-type calls exactly.
    """
    funcs = {"granularity": core_funcs.get("granularity")}
    if (
        not config["granularity"]
        or config["granularity_params"].get("readback", "optimized") != "optimized"
        or not _numba_measures(funcs, "core")
    ):
        return None
    from cp_measure.core.numba.measuregranularity import _granularity_shared

    return _granularity_shared, config["granularity_params"], funcs


def _block_forms() -> dict[Callable, Callable]:
    """The numba families whose batch driver can return ``(names, values)`` per
    image (see :func:`_block`), keyed by their public function. Empty unless the
    numba backend is selected."""
    from cp_measure import _ACCELERATOR

    if _ACCELERATOR != "numba":
        return {}
    from cp_measure.core.numba import measureobjectintensity as intensity
    from cp_measure.core.numba import measureobjectintensitydistribution as radial
    from cp_measure.core.numba import measuretexture as texture

    return {
        radial.get_radial_distribution: radial._radial_distribution_blocks,
        intensity.get_intensity: intensity._intensity_blocks,
        texture.get_texture: texture._texture_blocks,
    }


def _fused_costes(corr_feats: list[_CorrelationFeature]) -> _Fused | None:
    """Image-scope Costes of every mask type in one numba call, or ``None``.

    With ``scope="image"`` the CellProfiler-compatible search (Faster, input
    precision) fits each image pair's thresholds over the whole image, so they do
    not depend on the mask; the call searches once per image pair and sums each
    mask type's objects. The results equal the per-mask-type calls exactly.
    """
    funcs = {name: func for name, func, _, _ in corr_feats if name == "costes"}
    if not funcs or not _numba_measures(funcs, "correlation"):
        return None
    (given,) = (params for name, _, params, _ in corr_feats if name == "costes")
    if set(given) - _COSTES_KEYS:
        return None
    params = _with_defaults(funcs["costes"], given)
    if (params["fast_costes"], params["precision"], params["scope"]) != (
        "Faster",
        "input",
        "image",
    ):
        return None
    from cp_measure.core.numba.measurecolocalization import _compat_costes_shared

    return _compat_costes_shared, {"scale_max": params["scale_max"]}, funcs


def _numba_measures(funcs: dict[str, Callable | None], kind: str) -> bool:
    """Whether the numba backend is selected and each of ``funcs`` (family name to
    function) is that family's numba function, so a fused numba call can stand in
    for it. Checked before any numba import: the NumPy backend must work when
    numba is installed but cannot be imported."""
    from cp_measure import _ACCELERATOR

    if _ACCELERATOR != "numba":
        return False
    from cp_measure.bulk import _numba_registries

    registry = _numba_registries()[kind]
    return all(
        func is not None and registry.get(name) is func for name, func in funcs.items()
    )


def _with_defaults(func: Callable, params: dict) -> dict:
    """``params`` over ``func``'s keyword defaults, so a fused call's conditions
    read the defaults from the public function instead of repeating them."""
    defaults = {
        name: p.default
        for name, p in inspect.signature(func).parameters.items()
        if p.default is not p.empty
    }
    return {**defaults, **params}


def _channel_pairs(n_ch: int, once_per_pair: bool) -> list[tuple[int, int]]:
    """Channel-index pairs: unordered (combinations) or both orders (permutations)."""
    iter_fn = itertools.combinations if once_per_pair else itertools.permutations
    return list(iter_fn(range(n_ch), 2))


def _warn_2d_only_in_3d(config: dict) -> None:
    """Warn if the config enables 2D-only features for a multi-slice volume."""
    from cp_measure.bulk import _2D_ONLY

    requested = sorted(name for name in _2D_ONLY if config.get(name, False))
    if requested:
        warnings.warn(
            f"3D input — skipping 2D-only feature(s): {requested}",
            UserWarning,
            stacklevel=3,
        )


def _validate_max_workers(max_workers: int | None) -> None:
    if max_workers is None:
        return
    if isinstance(max_workers, bool) or not isinstance(max_workers, Integral):
        raise TypeError(
            f"max_workers must be a positive integer or None, got {max_workers!r}"
        )
    if max_workers < 1:
        raise ValueError(
            f"max_workers must be at least 1 (or None for every usable CPU), "
            f"got {max_workers}"
        )


def _validate_costes_pair_mode(mode: str) -> None:
    if not isinstance(mode, str) or mode not in ("unordered", "ordered"):
        raise ValueError("costes_pair_mode must be 'unordered' or 'ordered'")


def _collect_correlation_features(
    config: dict,
    corr_funcs: dict,
    n_channels: int,
) -> list[_CorrelationFeature]:
    """Collect enabled correlation feature functions.

    The fourth element selects one execution per unordered pair (combinations)
    or both channel orders (permutations). Costes is order-sensitive even when
    configured to run once per pair. Configs without a mode use the new default.
    """
    mode = config.get("costes_pair_mode", "unordered")
    _validate_costes_pair_mode(mode)
    if n_channels < 2:
        has_corr = any(config[name] for name in _CORRELATION_FEATURE_NAMES)
        if has_corr:
            warnings.warn(
                "correlation features require at least 2 channels; "
                f"skipping correlation for {n_channels} input channel(s)",
                UserWarning,
                stacklevel=3,
            )
        return []

    feats: list[_CorrelationFeature] = []
    # (config key, corr_funcs key, params key, once per unordered pair)
    specs = [
        ("correlation_pearson", "pearson", None, False),
        (
            "correlation_costes",
            "costes",
            "correlation_costes_params",
            mode == "unordered",
        ),
        (
            "correlation_manders_fold",
            "manders_fold",
            "correlation_manders_fold_params",
            True,
        ),
        ("correlation_rwc", "rwc", "correlation_rwc_params", True),
        ("correlation_overlap", "overlap", "correlation_overlap_params", True),
    ]
    for cfg_key, func_key, params_key, once_per_pair in specs:
        if config[cfg_key]:
            params = config[params_key] if params_key else {}
            feats.append((func_key, corr_funcs[func_key], params, once_per_pair))
    return feats


def _fused_correlation(
    config: dict, corr_feats: list[_CorrelationFeature]
) -> _Fused | None:
    """Pearson, Manders fold, RWC, Overlap/K and Costes in one numba call per mask
    type, when it gives the same results as their separate calls, else ``None``.

    The numba call groups each mask once and runs one kernel pass per unordered
    channel pair for Pearson, Manders, RWC and Overlap/K (Pearson's other channel
    order comes from the same sums), then Costes on the same grouped pixels.
    Manders, RWC and Overlap/K share that pass only with the same threshold, at the
    default ``precision="input"``, and Overlap/K only with its default per-object
    rule for empty intersections; Costes only once per unordered pair, at its
    default Faster search, object scope and float64 precision. A family that cannot
    share the call runs on its own.
    """
    funcs = {name: func for name, func, _, _ in corr_feats}
    if not _numba_measures(funcs, "correlation"):
        return None
    from cp_measure.core.numba.measurecolocalization import _featurize_pairs

    given = {name: params for name, _, params, _ in corr_feats}
    families, kwargs = set(), {}
    if "pearson" in funcs:
        families.add("pearson")
    # Overlap/K's empty_intersection is not allowed: its object-set rule reads
    # every object of the image.
    for name, allowed in (
        ("manders_fold", {"thr"}),
        ("rwc", {"thr", "rank_scope"}),
        ("overlap", {"thr"}),
    ):
        if name not in funcs or set(given[name]) - allowed - {"precision"}:
            continue
        params = _with_defaults(funcs[name], given[name])
        if params["precision"] != "input":
            continue
        # Same type too: under NumPy 2 a NumPy scalar ``thr`` rounds differently
        # from an equal Python number (see _float32_fraction).
        shared = kwargs.setdefault("thr", params["thr"])
        if type(shared) is not type(params["thr"]) or shared != params["thr"]:
            continue
        families.add(name)
        if name == "rwc":
            kwargs["rank_scope"] = params["rank_scope"]
    once = {name: flag for name, _, _, flag in corr_feats}
    if "costes" in funcs and once["costes"] and not set(given["costes"]) - _COSTES_KEYS:
        params = _with_defaults(funcs["costes"], given["costes"])
        if (params["fast_costes"], params["precision"], params["scope"]) == (
            "Faster",
            "float64",
            "object",
        ):
            families.add("costes")
            kwargs["costes"] = dict(given["costes"])
    # Costes alone shares nothing worth a coarser task per image.
    if not families or families == {"costes"}:
        return None
    kwargs.update(
        {
            name: name in families
            for name in ("pearson", "manders_fold", "rwc", "overlap")
        }
    )
    return _featurize_pairs, kwargs, {name: funcs[name] for name in families}
