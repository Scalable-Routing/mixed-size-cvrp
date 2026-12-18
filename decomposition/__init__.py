import logging

import numpy as np

from ._evaluation import _Instance, _lower_bound
from ._hierarchy import _build_hierarchy, _cut
from ._repair import _State, _repair

__all__ = ["decompose"]

logger = logging.getLogger(__name__)


def decompose(xy, demand, capacity, n_vehicles, depot, budget, n_max=None, b_max=None, thresholds=10,
              band_ratio=1.25, eps=0.05, repair_eval_factor=30):
    """Cut, repair and certify a decomposition of one CVRP instance with a limited fleet.

    Parameters
    ----------
    xy, demand   : (n,2) coordinates and (n,) demands.
    capacity     : Q, identical vehicles.
    n_vehicles   : B, size of the fleet.
    depot        : (2,) coordinates.
    budget       : largest acceptable unserved volume.
    n_max, b_max : largest block, in customers and in vehicles; None means no limit.
    thresholds   : t >= 2; the lower bound uses the levels Q/2 ... Q/t.
    band_ratio   : geometric ratio of the size bands of band packing.
    eps          : additive rounding of the frontier, as a share of total demand.
    repair_eval_factor : repair stops after this many block evaluations per block.

    Returns
    -------
    dict with
      blocks   : list of (customer index array, number of vehicles)
      packing  : list of per-block lists of index arrays, one per vehicle
                 (the incumbent; unserved customers are those in no load)
      U        : unserved volume of the incumbent
      LB_root  : lower bound on the loss of any plan of this instance
      gap      : U - LB_root
      outcome  : 'met' | 'impossible' | 'unresolved' | 'limits_infeasible'
    """
    if int(thresholds) != thresholds or thresholds < 2:
        raise ValueError(f"thresholds must be an int >= 2, got {thresholds!r}")
    I = _Instance(np.asarray(xy, float), np.asarray(demand, float), float(capacity), int(n_vehicles),
                  np.asarray(depot, float), tuple(range(2, int(thresholds) + 1)), band_ratio)
    n_max = I.n if n_max is None else n_max
    b_max = I.B if b_max is None else b_max
    none = dict(blocks=None, packing=None, U=None, gap=None)
    lb_root = _lower_bound(I, np.arange(I.n), I.B * I.Q, I.B)
    if lb_root > budget:
        logger.warning("lower bound %g exceeds budget %g: outcome=impossible", lb_root, budget)
        return dict(none, LB_root=lb_root, outcome="impossible")
    root, stats = _build_hierarchy(I, np.arange(I.n), n_max, b_max)
    if stats["infeasible"]:
        return dict(none, LB_root=lb_root, outcome="limits_infeasible")
    _, choice = _cut(I, root, stats["height"], budget, eps, n_max, b_max)
    state = _repair(I, _State(I, choice), budget, repair_eval_factor, n_max, b_max)
    blocks = [state.blocks[k] for k in sorted(state.blocks)]
    return dict(blocks=[(b.idx, b.nveh) for b in blocks], packing=[b.loads for b in blocks], U=state.U,
                LB_root=lb_root, gap=state.U - lb_root, outcome="met" if state.U <= budget else "unresolved")
