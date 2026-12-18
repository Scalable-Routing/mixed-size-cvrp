import math
import time

import numpy as np

from . import route_leaves
from ._scheduler import MAX_PARALLEL_ROUTING, _route_length


def length(xy, depot, routes):
    return sum(_route_length(xy, depot, r) for r in routes)


def truck_pool(xy, depot, dec, rt, B):
    """Vehicles the blocks leave unused go to blocks whose untruncated solver solution needed more than their
    allotment, largest saving per extra vehicle first, while the fleet lasts. No customer loses service and the
    fleet stays within B. Needs the untruncated routes (`raw`) that the FILO2 block solver reports."""
    blocks = {b["block"] - 1: b for b in rt["blocks"]}
    spare = B - sum(len(b["routes"]) for b in blocks.values())
    cands = []
    for k, b in blocks.items():
        if not b.get("raw"):
            continue
        raw = [r for r in b["raw"] if r]
        assert sorted(c for r in raw for c in r) == sorted(dec["blocks"][k][0].tolist())
        extra, gain = len(raw) - len(b["routes"]), sum(b["lengths"]) - length(xy, depot, raw)
        if extra > 0 and gain > 0:
            cands.append((gain / extra, k, extra, raw))
    spare0, moved = spare, 0
    for _, k, extra, raw in sorted(cands, key=lambda c: -c[0]):
        if extra <= spare:
            blocks[k] = dict(routes=raw, dropped_demand=0.0)
            spare, moved = spare - extra, moved + 1
    routes = [np.asarray(r, int) for k in sorted(blocks) for r in blocks[k]["routes"]]
    return routes, dict(pool_trucks=spare0 - spare, pool_blocks=moved,
                        unserved=sum(b["dropped_demand"] for b in blocks.values()))


def improvement_rounds(xy, d, Q, depot, routes, n_max, deadline, solver="filo2", seed=0, block_s=10.0):
    """Rounds of barycenter re-clustering (Santini et al. 2023): k = ceil(n / n_max) k-means clusters of the route
    barycentres, each re-solved by the block solver with as many vehicles as it has routes; a cluster keeps its new
    routes only if they serve all its customers with no more routes and are shorter. Served customers and fleet do
    not change and length does not increase. Runs until `deadline` (time.perf_counter())."""
    rng = np.random.default_rng(seed)
    k = math.ceil(len(xy) / n_max)
    waves = math.ceil(k / MAX_PARALLEL_ROUTING)
    rounds = max(1, int((deadline - time.perf_counter()) // (waves * block_s)))
    done = 0
    for r in range(rounds):
        left = deadline - time.perf_counter()
        if left < waves:
            break
        lab = _lloyd(np.array([xy[q].mean(axis=0) for q in routes]), min(k, len(routes)), 50, rng)
        groups = [np.flatnonzero(lab == j) for j in np.unique(lab)]
        blocks = [(np.concatenate([routes[i] for i in g]), len(g)) for g in groups]
        ms = max(1000, int(1000 * left / (rounds - r) / math.ceil(len(groups) / MAX_PARALLEL_ROUTING)))
        res = route_leaves(xy, d, Q, depot, dict(blocks=blocks, packing=[[routes[i] for i in g] for g in groups],
                                                 U=None), runtime_ms=ms, solver=solver)
        new = []
        for g, b in zip(groups, res["blocks"]):
            old = [routes[i] for i in g]
            cand = [np.asarray(x, int) for x in b["routes"]]
            if b["dropped_demand"] <= 1e-9 and len(cand) <= len(old) and sum(b["lengths"]) < length(xy, depot, old) - 1e-6:
                new += cand
            else:
                new += old
        routes, done = new, done + 1
    return routes, done


def _lloyd(x, k, iters, rng):
    """k-means with k-means++ seeding: cluster label of every point."""
    cents = x[_seeds(x, k, rng)]
    lab = None
    for _ in range(iters):
        new = _nearest(x, cents)
        if lab is not None and np.array_equal(new, lab):
            break
        lab = new
        for j in range(k):
            m = lab == j
            if m.any():
                cents[j] = x[m].mean(axis=0)
    return lab


def _seeds(x, k, rng):
    first = int(rng.integers(len(x)))
    chosen = [first]
    d = ((x - x[first]) ** 2).sum(axis=1)
    for _ in range(1, k):
        i = int(rng.choice(len(x), p=d / d.sum())) if d.sum() > 0 else int(rng.integers(len(x)))
        chosen.append(i)
        d = np.minimum(d, ((x - x[i]) ** 2).sum(axis=1))
    return np.array(chosen)


def _nearest(x, cents, chunk=4096):
    out = np.empty(len(x), int)
    for s in range(0, len(x), chunk):
        d = ((x[s:s + chunk, None, :] - cents[None, :, :]) ** 2).sum(axis=2)
        out[s:s + chunk] = np.argpartition(d, 0, axis=1)[:, 0] if len(cents) > 1 else 0
    return out
