import bisect
import math

import numpy as np

from common import index, save

# Sections 5.5 and 5.7, uneven placement of large orders, seed 0, Q = 27720. Locations: 30 Gaussian clusters of very
# uneven size, width and elongation plus a 25% uniform background on [0, 1000]^2, depot at (150, 150). Family A: 20% of
# the customers order 0.55-0.65 Q (one per vehicle); family B: 60% order 0.35-0.45 Q (two per vehicle). The rest order
# 0.03-0.07 Q. The layout decides which customers get the large orders. Fleet: 90% of best fit decreasing.
Q, SEED, SIDE = 27720, 0, 1000.0
DEPOT = np.array([150.0, 150.0])
M, BG, FLEET = 30, 0.25, 0.90
FILL, CLUMP = (0.03, 0.07), np.array([700.0, 700.0])
FAMILIES = dict(A=((0.55, 0.65), 0.2), B=((0.35, 0.45), 0.6))
_r = lambda xy: np.linalg.norm(xy - DEPOT, axis=1)
LAYOUTS = dict(
    near=lambda xy, rng: _r(xy),                                         # nearest to the depot
    sector=lambda xy, rng: np.arctan2(*(xy - DEPOT).T[::-1]) % (2 * np.pi),   # in a wedge seen from the depot
    clump=lambda xy, rng: np.linalg.norm(xy - CLUMP, axis=1),            # in one region away from the depot
    far=lambda xy, rng: -_r(xy),                                         # farthest from the depot
    mixed=lambda xy, rng: rng.random(len(xy)),                           # spread evenly (control)
)
CASES = [("A", l) for l in ("near", "sector", "clump", "far", "mixed")] + [("B", l) for l in ("near", "sector", "mixed")]
NS = (10_000, 100_000, 1_000_000)


def locations(n, rng):
    w = 1 / np.arange(1, M + 1)
    cl = rng.choice(M, n, p=w / w.sum())
    c, sd = rng.uniform(50, SIDE - 50, (M, 2)), rng.uniform(10, 80, M)
    asp, th = rng.uniform(1, 4, M), rng.uniform(0, np.pi, M)
    xy, todo = np.empty((n, 2)), np.arange(n)
    while len(todo):                                                     # redraw points that fall off the map
        k = cl[todo]
        z = rng.standard_normal((len(todo), 2)) * np.stack([sd[k], sd[k] / asp[k]], 1)
        cs, sn = np.cos(th[k]), np.sin(th[k])
        xy[todo] = c[k] + np.stack([cs * z[:, 0] - sn * z[:, 1], sn * z[:, 0] + cs * z[:, 1]], 1)
        todo = todo[((xy[todo] < 0) | (xy[todo] > SIDE)).any(1)]
    return xy


def instance(n, family, layout):
    (lo, hi), share = FAMILIES[family]
    rng = np.random.default_rng(SEED)
    nb = int(BG * n)
    xy = np.vstack([locations(n - nb, rng), rng.uniform(0, SIDE, (nb, 2))])
    m = round(share * n)
    d = np.round(rng.uniform(FILL[0] * Q, FILL[1] * Q, n))
    d[np.argsort(LAYOUTS[layout](xy, rng))[:m]] = np.round(rng.uniform(lo * Q, hi * Q, m))
    free = []
    for x in np.sort(d)[::-1]:                                           # best fit decreasing
        i = bisect.bisect_left(free, x)
        bisect.insort(free, (free.pop(i) if i < len(free) else Q) - x)
    return xy, d, math.floor(FLEET * len(free))


if __name__ == "__main__":
    rows = []
    for n in NS:
        for family, layout in CASES:
            xy, d, B = instance(n, family, layout)
            rows.append(save("exp3", len(rows) + 1, xy, d, Q, B, DEPOT, family=family, layout=layout))
            print(f"instance_{len(rows)}: n={n} family {family} {layout} B={B}", flush=True)
    index("exp3", rows)
