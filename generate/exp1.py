import math

import numpy as np

from common import index, save

# Section 5.2, certificate check: uniform locations on [0, 1000]^2, depot at the centre, Q = 100. A share p of the
# customers order 51-90 (above Q/2), the rest 1-50; fleet ceil(s * W / Q). 6 sizes x 3 shares x 3 slacks x 20 seeds.
Q, DEPOT = 100, (500.0, 500.0)
NS = (50, 100, 200, 500, 1000, 2000)
P_LARGE = (0.05, 0.2, 0.5)
SLACK = (1.0, 1.05, 1.1)
SEEDS = range(20)


def instance(n, p, s, seed):
    rng = np.random.default_rng((n, int(100 * p), int(100 * s), seed))
    xy = rng.uniform(0, 1000, (n, 2))
    large = rng.random(n) < p
    d = np.where(large, rng.integers(51, 91, n), rng.integers(1, 51, n)).astype(float)
    return xy, d, math.ceil(s * d.sum() / Q)


if __name__ == "__main__":
    rows = []
    for n in NS:
        for p in P_LARGE:
            for s in SLACK:
                for seed in SEEDS:
                    xy, d, B = instance(n, p, s, seed)
                    rows.append(save("exp1", len(rows) + 1, xy, d, Q, B, DEPOT, p_large=p, slack=s, seed=seed))
    index("exp1", rows)
    print(f"exp1: {len(rows)} instances", flush=True)
