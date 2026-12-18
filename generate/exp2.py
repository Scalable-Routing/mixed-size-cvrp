import bisect
import itertools
import math
import multiprocessing as mp
from statistics import NormalDist

import numpy as np

from common import index, save

# Sections 5.3-5.4, loss before routing: about 50,000 customers, Q = 27720 (every class size Q/k is whole), fleet 5%
# above best fit decreasing. Demand: K classes at Q/k (k = 2..K+1), class k with k times as many orders as class 1,
# each jittered by +-eta Q. Locations: loc_K Gaussian clusters on a grid, std loc * spacing / 2. Coupling rho: large
# orders where dense (rho > 0) or sparse (rho < 0). Each axis is swept from the base setting, five seeds each; the
# base setting is also the instance of the block-size runs.
N, Q, SLACK, SIDE = 50_000, 27720, 1.05, 1000.0
DEPOT = (SIDE / 2, SIDE / 2)
BASE = dict(K=3, eta=0.01, loc_K=9, loc=0.5, rho=1.0)
AXES = (
    dict(K=(2, 3, 4, 5, 6, 7, 8, 9, 10)),
    dict(eta=(0.0, 0.005, 0.01, 0.02, 0.05, 0.1, 0.15)),
    dict(loc_K=(1, 4, 9, 25, 36, 49, 64, 81, 100), loc=(0.0, 0.25, 0.5, 0.75, 1.0)),
    dict(rho=(-1.0, -0.5, 0.0, 0.5, 1.0)),
)
SEEDS = range(5)


def demands(K, eps, seed):
    ks = np.arange(2, K + 2)
    n_unit = N // ks.sum()
    rng = np.random.default_rng(seed)
    d = np.concatenate([np.clip(np.round(Q / k + rng.uniform(-eps, eps, n_unit * k)), 1, Q) for k in ks])
    return d[rng.permutation(len(d))]


def locations(n, M, w, seed):
    rng = np.random.default_rng(seed)
    r, s = int(round(np.sqrt(M))), SIDE / np.sqrt(M)
    g = (np.arange(r) + 0.5) * s
    C = np.stack(np.meshgrid(g, g), -1).reshape(-1, 2)
    cluster = rng.integers(0, M, n)
    return np.clip(C[cluster] + rng.normal(0, w * s / 2, (n, 2)), 0, SIDE)


def knn_radius(xy, k, chunk=2048):
    r = np.empty(len(xy))
    sq = (xy ** 2).sum(1)
    for a in range(0, len(xy), chunk):
        D = sq[a:a + chunk, None] + sq[None] - 2 * xy[a:a + chunk] @ xy.T
        r[a:a + chunk] = np.partition(D, k, axis=1)[:, k]
    return np.sqrt(np.maximum(r, 0))


def coupling(xy, d, rho, seed, k=20):
    n = len(d)
    rng = np.random.default_rng(seed)
    u = np.empty(n)
    u[np.argsort(-knn_radius(xy, k), kind="stable")] = np.arange(1, n + 1) / n
    q = np.array([NormalDist().inv_cdf(p) for p in u - 1 / (2 * n)])
    v = rho * q + np.sqrt(1 - rho ** 2) * rng.standard_normal(n)
    out = np.empty_like(d)
    out[np.argsort(v)] = np.sort(d)
    return out


def best_fit(d):
    free = []
    for x in np.sort(d)[::-1]:
        i = bisect.bisect_left(free, x)
        bisect.insort(free, (free.pop(i) if i < len(free) else Q) - x)
    return len(free)


def instance(p, seed):
    d = demands(p["K"], p["eta"] * Q, seed)
    xy = locations(len(d), p["loc_K"], p["loc"], seed)
    d = coupling(xy, d, p["rho"], seed)
    return xy, d, math.ceil(SLACK * best_fit(d))


def settings():
    out = []
    for axis in AXES:
        for vals in itertools.product(*axis.values()):
            p = {**BASE, **dict(zip(axis, vals))}
            if p not in out:
                out.append(p)
    return out


def job(k, p, seed):
    xy, d, B = instance(p, seed)
    print(f"instance_{k}: {p} seed {seed} n={len(d)} B={B}", flush=True)
    return save("exp2", k, xy, d, Q, B, DEPOT, **p, seed=seed)


if __name__ == "__main__":
    jobs = [(k, p, seed) for k, (p, seed) in enumerate(((p, s) for p in settings() for s in SEEDS), 1)]
    with mp.Pool(4) as pool:
        index("exp2", pool.starmap(job, jobs))
