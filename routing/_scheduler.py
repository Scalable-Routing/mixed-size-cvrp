import logging
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor

import numpy as np


logger = logging.getLogger(__name__)

# =============================================================================
# Parallel routing of decomposition blocks
# =============================================================================

MAX_PARALLEL_ROUTING = 6        # routing processes run at once

_shared = None                  # instance data inherited by forked routing workers


def _tasks(xy, decomposition):
    """One task per block: (block index, customer indices, vehicles, warm-start routes)."""
    tasks = []
    for k, ((idx, nveh), loads) in enumerate(zip(decomposition["blocks"], decomposition["packing"])):
        local = {g: i for i, g in enumerate(idx.tolist())}
        start = [[local[g] for g in _angular_order(xy, l).tolist()] for l in loads if len(l)]
        tasks.append((k, idx, nveh, start))
    return tasks


def _run(tasks, xy, demand, capacity, depot, runtime_ms, solver="ortools"):
    """Routes the tasks in up to MAX_PARALLEL_ROUTING forked processes, in order."""
    global _shared
    workers = min(MAX_PARALLEL_ROUTING, len(tasks))
    logger.debug("routing %d blocks in %d processes, %d ms each", len(tasks), workers, runtime_ms)
    # workers are forked, so they read the instance from here instead of a pickle
    _shared = (xy, demand, capacity, depot, runtime_ms, len(tasks), solver)
    try:
        with ProcessPoolExecutor(workers, mp_context=mp.get_context("fork")) as pool:
            return list(pool.map(_route_block, tasks))
    finally:
        _shared = None


def _route_block(task):
    k, idx, nveh, start = task
    from . import get_solver
    xy, demand, capacity, depot, runtime_ms, n_blocks, solver = _shared
    label = f"block {k + 1}/{n_blocks}"
    bxy, bd = xy[idx], demand[idx]
    warm_dropped = float(bd.sum() - sum(bd[r].sum() for r in start))
    logger.info("%s: %d customers, %d vehicles, warm-start dropped_demand=%g",
                label, len(idx), nveh, warm_dropped)
    if nveh == 0:                       # no vehicle: the block's demand is unserved
        r = dict(routes=[], status="NO_VEHICLE")
    else:
        r = get_solver(solver)(bxy, bd, capacity, nveh, depot, runtime_ms, initial_routes=start, label=label)
    routes, status = r["routes"], r["status"]
    if routes is not None and bd.sum() - sum(bd[rt].sum() for rt in routes if rt) > warm_dropped + 1e-9:
        # never lose more than the certified packing: keep what fits of the solver's routes
        routes = _hybrid(bxy, bd, capacity, depot, nveh, routes, start) if warm_dropped == 0 else None
        if routes is not None:
            status = "HYBRID"
            logger.warning("%s: kept %d solver routes, repacked the rest", label, routes[1])
            routes = routes[0]
    if routes is None:
        logger.warning("%s: keeping the warm start (dropped_demand=%g)", label, warm_dropped)
        routes, status = [_two_opt(bxy, depot, rt) for rt in start], "WARM_START"
    routes = [rt for rt in routes if rt]
    served = np.zeros(len(idx), bool)
    for rt in routes:
        served[rt] = True
    return dict(block=k + 1, status=status,
                routes=[idx[rt].tolist() for rt in routes],
                loads=[float(bd[rt].sum()) for rt in routes],
                lengths=[_route_length(bxy, depot, rt) for rt in routes],
                dropped=idx[~served].tolist(), dropped_demand=float(bd[~served].sum()),
                raw=[idx[rt].tolist() for rt in r["raw_routes"]] if r.get("raw_routes") else None)


def _hybrid(xy, d, capacity, depot, nveh, routes, start):
    """The solver's fullest routes, as many as leave the other customers packable into the remaining
    vehicles, plus those customers repacked and ordered by 2-opt: (routes, solver routes kept), or None."""
    from decomposition._splits import _bfd_bins
    routes = sorted((rt for rt in routes if rt), key=lambda rt: -d[rt].sum())

    def rest(k):
        used = np.zeros(len(d), bool)
        for rt in routes[:k]:
            used[rt] = True
        return np.flatnonzero(~used)

    def packs(k):
        c = rest(k)
        return len(c) == 0 or _bfd_bins(d[c], capacity)[0] <= nveh - k

    lo, hi = 0, min(len(routes), nveh)
    if not packs(lo):
        return None
    while lo < hi:                      # largest k that still packs
        mid = (lo + hi + 1) // 2
        lo, hi = (mid, hi) if packs(mid) else (lo, mid - 1)
    k, c = lo, rest(lo)
    if k == 0:
        return None
    bins = _geo_bins(xy, d, capacity, depot, c, start, nveh - k)
    out = [list(rt) for rt in routes[:k]] + [_two_opt(xy, depot, b) for b in bins]
    return out, k


def _geo_bins(xy, d, capacity, depot, c, start, n_bins):
    """Customers c packed into at most n_bins vehicles: their warm-start loads, else a sweep around
    the depot, else best-fit decreasing."""
    from decomposition._splits import _bfd_bins
    inc = set(c.tolist())
    warm = [[g for g in l if g in inc] for l in start]
    warm = [b for b in warm if b]
    if len(warm) <= n_bins:
        return warm
    order = c[np.argsort(np.arctan2(*(xy[c] - depot).T[::-1]))]
    sweep, load = [[]], 0.0
    for g in order.tolist():
        if load + d[g] > capacity:
            sweep.append([]); load = 0.0
        sweep[-1].append(g); load += d[g]
    if len(sweep) <= n_bins:
        return sweep
    nb, lab = _bfd_bins(d[c], capacity)
    return [c[lab == j].tolist() for j in range(nb)]


def _two_opt(xy, depot, route):
    """A route's stops reordered by 2-opt until no reversal shortens it."""
    rt = list(route)
    if len(rt) < 3:
        return rt
    p = np.vstack([depot, xy[rt], depot])
    improved = True
    while improved:
        improved = False
        for i in range(1, len(p) - 2):
            a, b = p[i - 1], p[i]
            c, e = p[i + 1:-1], p[i + 2:]
            gain = (np.linalg.norm(b - a) + np.linalg.norm(e - c, axis=1)
                    - np.linalg.norm(c - a, axis=1) - np.linalg.norm(e - b, axis=1))
            j = int(np.argmax(gain))
            if gain[j] > 1e-9:
                j += i + 1
                p[i:j + 1] = p[i:j + 1][::-1].copy()
                rt[i - 1:j] = rt[i - 1:j][::-1]
                improved = True
    return rt


def _angular_order(xy, load):
    """A vehicle's load ordered by angle around its centroid."""
    p = xy[load] - xy[load].mean(axis=0)
    return load[np.argsort(np.arctan2(p[:, 1], p[:, 0]))]


def _route_length(xy, depot, route):
    p = np.vstack([depot[None, :], xy[route], depot[None, :]])
    return float(np.sqrt((np.diff(p, axis=0) ** 2).sum(axis=1)).sum())
