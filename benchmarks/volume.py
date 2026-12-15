"""Linux single-process benchmark; see volume.md for invocation and controls."""

import argparse
import cProfile
import json
import os
import pstats
import resource
import tempfile
from time import perf_counter

import numpy as np


def volume(large):
    shape = (48, 192, 192) if large else (24, 96, 96)
    depth, row, col = np.indices(shape, sparse=True)
    inside = ((depth % 12 - 6) / 5) ** 2 + ((row % 24 - 12) / 9) ** 2 + (
        (col % 24 - 12) / 9
    ) ** 2 <= 1
    labels = (
        1 + (depth // 12 * (shape[1] // 24) + row // 24) * (shape[2] // 24) + col // 24
    ) * inside
    rng = np.random.default_rng(130)
    first = rng.random(shape, dtype=np.float32)
    second = (first + rng.random(shape, dtype=np.float32)) / 2
    return labels.astype(np.int32), first, second


def peak_mib():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def run(args):
    from numba.core import event
    from cp_measure import bulk, set_accelerator

    set_accelerator(None if args.backend == "numpy" else "numba")
    masks, first, second = volume(args.large)
    core = bulk.get_core_measurements_3d()
    if args.family in core:
        func = core[args.family]
        inputs = masks, first
    else:
        func = bulk.get_correlation_measurements()[args.family]
        inputs = first, second, masks
    kwargs = {
        "texture": {"gray_levels": 32},
        "granularity": {"element_size": 3},
        "costes": {"scale_max": 255},
    }.get(args.family, {})
    if args.no_edge:
        kwargs["edge_measurements"] = False
    record = dict(
        vars(args), shape=masks.shape, objects=int(masks.max()), kwargs=kwargs
    )
    compile_times = []
    start = perf_counter()
    with event.install_timer("numba:compile", compile_times.append):
        result = func(*inputs, **kwargs)
    record.update(
        first_s=perf_counter() - start,
        compile_s=sum(compile_times),
        cold_peak_mib=peak_mib(),
        features=len(result),
    )
    del result
    warm = []
    for _ in range(7):
        start = perf_counter()
        func(*inputs, **kwargs)
        warm.append(perf_counter() - start)
    record["warm_s"] = warm
    child = os.fork()
    if not child:
        record["warm_start_mib"] = peak_mib()
        func(*inputs, **kwargs)
        record["warm_peak_mib"] = peak_mib()
        print(json.dumps(record), flush=True)
        os._exit(0)
    if os.waitpid(child, 0)[1]:
        raise RuntimeError("memory measurement failed")
    if args.profile:
        profile = cProfile.Profile()
        profile.runcall(func, *inputs, **kwargs)
        pstats.Stats(profile).sort_stats("cumulative").print_stats(20)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=["numpy", "numba"])
    parser.add_argument("family")
    parser.add_argument("--large", action="store_true")
    parser.add_argument("--no-edge", action="store_true")
    parser.add_argument("--profile", action="store_true")
    with tempfile.TemporaryDirectory() as cache:
        os.environ["NUMBA_CACHE_DIR"] = cache
        run(parser.parse_args())
