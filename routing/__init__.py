import importlib

import numpy as np

from ._scheduler import _run, _tasks

SOLVERS = ("filo2", "ortools")                      # block solvers, each a module with solve()
__all__ = ["SOLVERS", "get_solver", "route_leaves"]


def get_solver(name):
    """solve() of a block solver; both share the same interface and result."""
    if name not in SOLVERS:
        raise ValueError(f"unknown solver {name!r}; one of {SOLVERS}")
    return importlib.import_module(f".{name}", __name__).solve


def route_leaves(xy, demand, capacity, depot, decomposition, runtime_ms, solver="filo2"):
    """Route every block of a `decompose` result, warm-started from its packing.

    Blocks run in parallel processes; a block whose solve fails keeps its warm start, so every customer is either
    routed or reported as dropped. Returns dict(routes, dropped_demand, distance, fallback_blocks, blocks), where
    blocks holds the per-block results (routes, loads, lengths, dropped, status, raw).
    """
    xy = np.asarray(xy, float); demand = np.asarray(demand)
    blocks = _run(_tasks(xy, decomposition), xy, demand, capacity, np.asarray(depot, float), runtime_ms, solver)
    return dict(routes=[r for b in blocks for r in b["routes"]],
                dropped_demand=sum(b["dropped_demand"] for b in blocks),
                distance=sum(sum(b["lengths"]) for b in blocks),
                fallback_blocks=sum(b["status"] == "WARM_START" for b in blocks), blocks=blocks)
