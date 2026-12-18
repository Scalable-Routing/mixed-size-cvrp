import logging
import os
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np

from ._scheduler import _route_length

logger = logging.getLogger(__name__)

# =============================================================================
# FILO2 block solver (Accorsi and Vigo 2024; github.com/acco93/filo2)
#   Binary from FILO2_BIN, built with -DENABLE_VERBOSE=1 -DENABLE_TIMELIMIT=1.
#   FILO2 serves every customer with as many routes as it needs and takes no warm start:
#   routes beyond n_vehicles (least demand first) are dissolved and their customers reinserted
#   where capacity allows; the rest are dropped.
#   Coordinates are written as integers times SCALE (EUC_2D), unscaled when already large (FILO2
#   overflows on large scaled coordinates); distances are reported unrounded.
# =============================================================================

SCALE = 1000


def solve(xy, demand, capacity, n_vehicles, depot, runtime_ms, initial_routes=None, label=None, seed=0):
    """Same interface and result as routing.ortools.solve; initial_routes is ignored."""
    xy = np.asarray(xy, float); depot = np.asarray(depot, float); d = np.asarray(demand, float)
    n, tag = len(xy), f"{label}: " if label else ""
    if n == 0:
        return dict(routes=[], dropped=[], served_demand=0.0, dropped_demand=0.0, distance=0.0, objective=0.0,
                    status="EMPTY")
    binary = os.environ.get("FILO2_BIN", "filo2")
    t = time.perf_counter()
    with tempfile.TemporaryDirectory() as tmp:
        vrp = Path(tmp) / "block.vrp"
        _write_vrp(vrp, xy, d, capacity, depot)
        cmd = [binary, str(vrp), "--outpath", tmp, "--seed", str(seed),
               "--optimization-seconds", f"{runtime_ms / 1000:.3f}"]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            logger.warning("%sfilo2 failed (%d): %s", tag, r.returncode, r.stderr[-500:])
            return dict(routes=None, dropped=None, served_demand=None, dropped_demand=None, distance=None,
                        objective=None, status="FILO2_FAILED")
        routes = _read_sol(Path(tmp) / f"{vrp.name}_seed-{seed}.vrp.sol")
    raw = [list(rt) for rt in routes]
    routes.sort(key=lambda rt: -d[rt].sum())
    kept = _repair(xy, d, capacity, depot, routes[:int(n_vehicles)],
                   sorted((c for rt in routes[int(n_vehicles):] for c in rt), key=lambda c: -d[c]))
    served = np.zeros(n, bool)
    for rt in kept:
        served[rt] = True
    dist = sum(_route_length(xy, depot, rt) for rt in kept)
    out = dict(routes=kept, dropped=np.flatnonzero(~served).tolist(), served_demand=float(d[served].sum()),
               dropped_demand=float(d[~served].sum()), distance=dist, objective=dist,
               status="TRUNCATED" if len(routes) > n_vehicles else "OK", raw_routes=raw)
    logger.info("%sfilo2: %s routes=%d/%d dropped_demand=%g distance=%g (%.2fs)", tag, out["status"],
                len(kept), len(routes), out["dropped_demand"], dist, time.perf_counter() - t)
    return out


def _repair(xy, d, capacity, depot, kept, extra):
    """Cheapest feasible insertion of the customers of dropped routes into the kept routes."""
    kept = [list(rt) for rt in kept]
    loads = [d[rt].sum() for rt in kept]
    for c in extra:
        best = None
        for k, rt in enumerate(kept):
            if loads[k] + d[c] > capacity:
                continue
            p = np.vstack([depot, xy[rt], depot])
            delta = (np.linalg.norm(p[:-1] - xy[c], axis=1) + np.linalg.norm(p[1:] - xy[c], axis=1)
                     - np.linalg.norm(p[1:] - p[:-1], axis=1))
            i = int(np.argmin(delta))
            if best is None or delta[i] < best[0]:
                best = (delta[i], k, i)
        if best is not None:
            _, k, i = best
            kept[k].insert(i, c); loads[k] += d[c]
    return kept


def _write_vrp(path, xy, demand, capacity, depot):
    pts = np.vstack([depot, xy])
    pts = np.rint(pts * (SCALE if np.abs(pts).max() < 1e4 else 1)).astype(np.int64)
    dem = np.concatenate([[0], np.rint(demand).astype(np.int64)])
    with open(path, "w") as f:
        f.write(f"NAME : block\nTYPE : CVRP\nDIMENSION : {len(pts)}\nEDGE_WEIGHT_TYPE : EUC_2D\n"
                f"CAPACITY : {int(capacity)}\nNODE_COORD_SECTION\n")
        f.writelines(f"{i + 1} {x} {y}\n" for i, (x, y) in enumerate(pts.tolist()))
        f.write("DEMAND_SECTION\n")
        f.writelines(f"{i + 1} {q}\n" for i, q in enumerate(dem.tolist()))
        f.write("DEPOT_SECTION\n1\n-1\nEOF\n")


def _read_sol(path):
    """Routes as lists of 0-based customer indices (the .sol numbers customers 1..n)."""
    return [[int(c) - 1 for c in line.split(":", 1)[1].split()]
            for line in path.read_text().splitlines() if line.startswith("Route")]
