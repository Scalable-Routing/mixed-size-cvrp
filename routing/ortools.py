import logging
import math
import time

import numpy as np
from ortools.constraint_solver import pywrapcp, routing_enums_pb2

logger = logging.getLogger(__name__)

# =============================================================================
# OR-Tools block solver: CVRP with optional customers on one depot. Dropping a customer costs its demand times a
# unit that outweighs any total route length, so served demand comes first and distance second.
# =============================================================================

CACHE_MAX_NODES = 7_000         # distance matrix cached up to this many customers
DIST_SCALE = 100                # distances are rounded to 1/DIST_SCALE of a coordinate unit
MAX_TOTAL_PENALTY = 2 ** 62     # keeps the objective inside int64

_STATUS = {getattr(pywrapcp.RoutingModel, s): s for s in dir(pywrapcp.RoutingModel)
           if s.startswith("ROUTING_") and isinstance(getattr(pywrapcp.RoutingModel, s), int)}


def solve(xy, demand, capacity, n_vehicles, depot, runtime_ms, initial_routes=None, label=None):
    """Routes of at most n_vehicles vehicles, warm-started from initial_routes (one list of customer indices per
    vehicle). Returns dict(routes, dropped, served_demand, dropped_demand, distance, objective, status)."""
    xy = np.asarray(xy, float); depot = np.asarray(depot, float)
    n = len(xy)
    if int(runtime_ms) != runtime_ms or runtime_ms <= 0:
        raise ValueError(f"runtime_ms must be a positive int, got {runtime_ms!r}")
    dem = np.asarray(demand, float)
    if not np.allclose(dem, np.rint(dem)):
        raise ValueError("demands must be integers")
    dem = np.rint(dem).astype(np.int64)
    pts = np.vstack([depot[None, :], xy])            # node 0 is the depot

    manager = pywrapcp.RoutingIndexManager(n + 1, int(n_vehicles), 0)
    routing = pywrapcp.RoutingModel(manager)
    transit, _keep = _register_transit(routing, manager, pts, n <= CACHE_MAX_NODES)
    routing.SetArcCostEvaluatorOfAllVehicles(transit)
    load = routing.RegisterUnaryTransitVector([0] + dem.tolist())
    routing.AddDimension(load, 0, int(round(capacity)), True, "Capacity")
    for i, p in enumerate(_penalties(pts, dem, int(n_vehicles)).tolist(), start=1):
        routing.AddDisjunction([manager.NodeToIndex(i)], p)

    params = pywrapcp.DefaultRoutingSearchParameters()
    params.first_solution_strategy = routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
    params.local_search_metaheuristic = routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    params.time_limit.FromMilliseconds(int(runtime_ms))
    tag = f"{label}: " if label else ""
    t = time.perf_counter()
    start = _warm_start(routing, manager, params, initial_routes, n, int(n_vehicles))
    solution = (routing.SolveFromAssignmentWithParameters(start, params) if start is not None
                else routing.SolveWithParameters(params))
    status = _STATUS.get(routing.status(), str(routing.status()))
    if solution is None:
        logger.warning("%srouting: no solution (%s) after %.2fs", tag, status, time.perf_counter() - t)
        return dict(routes=None, dropped=None, served_demand=None, dropped_demand=None,
                    distance=None, objective=None, status=status)

    routes, cost = [], 0
    for v in range(routing.vehicles()):
        idx, route = routing.Start(v), []
        while not routing.IsEnd(idx):
            nxt = solution.Value(routing.NextVar(idx))
            cost += routing.GetArcCostForVehicle(idx, nxt, v)
            if not routing.IsStart(idx):
                route.append(manager.IndexToNode(idx) - 1)
            idx = nxt
        routes.append(route)
    served = np.zeros(n, bool)
    for r in routes:
        served[r] = True
    d = np.asarray(demand, float)
    return dict(routes=routes, dropped=np.flatnonzero(~served).tolist(), served_demand=float(d[served].sum()),
                dropped_demand=float(d[~served].sum()), distance=cost / DIST_SCALE,
                objective=solution.ObjectiveValue(), status=status)


def _warm_start(routing, manager, params, initial_routes, n, n_vehicles):
    if initial_routes is None:
        return None
    if len(initial_routes) > n_vehicles:
        raise ValueError(f"{len(initial_routes)} initial routes for {n_vehicles} vehicles")
    if any(int(c) < 0 or int(c) >= n for r in initial_routes for c in r):
        raise ValueError("initial_routes contain an unknown customer index")
    routes = [[manager.NodeToIndex(int(c) + 1) for c in r] for r in initial_routes]
    routes += [[] for _ in range(n_vehicles - len(routes))]
    routing.CloseModelWithParameters(params)
    start = routing.ReadAssignmentFromRoutes(routes, True)
    if start is None:
        logger.warning("routing: initial routes are infeasible; solving without warm start")
    return start


def _register_transit(routing, manager, pts, cache):
    """Registers the arc cost; returns (callback index, callback to keep alive)."""
    if cache:
        return routing.RegisterTransitMatrix(_distance_rows(pts)), None
    xs, ys = pts[:, 0].tolist(), pts[:, 1].tolist()

    def dist(i, j):
        a, b = manager.IndexToNode(i), manager.IndexToNode(j)
        dx, dy = xs[a] - xs[b], ys[a] - ys[b]
        return int(round(math.sqrt(dx * dx + dy * dy) * DIST_SCALE))
    return routing.RegisterTransitCallback(dist), dist


def _distance_rows(pts, chunk=512):
    """Rounded distance matrix as lists; equal values share one int object."""
    span = pts.max(axis=0) - pts.min(axis=0)
    top = int(math.ceil(math.hypot(*span) * DIST_SCALE)) + 1
    table = np.array(range(top + 1), dtype=object)
    rows = []
    for i in range(0, len(pts), chunk):
        d = pts[i:i + chunk, None, :] - pts[None, :, :]
        rows.extend(table[np.rint(np.sqrt((d * d).sum(axis=2)) * DIST_SCALE).astype(np.int64)].tolist())
    return rows


def _penalties(pts, dem, n_vehicles):
    """Drop penalty per customer: its demand times a unit larger than any total route length."""
    span = pts.max(axis=0) - pts.min(axis=0)
    diag = int(math.ceil(math.hypot(*span) * DIST_SCALE)) + 1
    p = dem * ((len(dem) + min(n_vehicles, len(dem))) * diag + 1)
    if p.astype(float).sum() > MAX_TOTAL_PENALTY:
        raise ValueError("total drop penalty overflows int64")
    return p
