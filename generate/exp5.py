import math

import numpy as np

from common import index, save

# Section 5.8, scalability of the split: uniform locations on [0, 1000]^2, depot at the centre, demands uniform on
# 1..Q/2 with Q = 1000, fleet 5% above the expected demand, seed 0. The baseline runs up to 2M customers had 5% above
# the drawn demand, ceil(1.05 W / Q) (vehicles_baselines in index.csv); the instances are otherwise the same.
Q, SIDE, SLACK = 1000, 1000.0, 1.05
DEPOT = (SIDE / 2, SIDE / 2)
NS = (10_000, 30_000, 100_000, 300_000, 1_000_000, 2_000_000, 5_000_000, 10_000_000, 30_000_000, 100_000_000)


def instance(n, seed=0):
    rng = np.random.default_rng(seed)
    xy = rng.uniform(0, SIDE, (n, 2))
    d = rng.integers(1, Q // 2 + 1, n).astype(float)
    return xy, d, math.ceil(SLACK * n * (Q // 2 + 1) / 2 / Q)


if __name__ == "__main__":
    rows = []
    for n in NS:
        xy, d, B = instance(n)
        old = math.ceil(SLACK * d.sum() / Q) if n <= 2_000_000 else B
        rows.append(save("exp5", len(rows) + 1, xy, d, Q, B, DEPOT, seed=0, vehicles_baselines=old))
        print(f"instance_{len(rows)}: n={n:,} B={B:,}", flush=True)
        del xy, d
    index("exp5", rows)
