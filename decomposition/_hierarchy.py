import logging
import math
from itertools import count

from ._evaluation import _evaluate, _totals, _merge_totals, _phi_totals, _lower_bound_totals
from ._splits import Split

logger = logging.getLogger(__name__)

SPLIT = Split()

# =============================================================================
# Hierarchy and cut (Algorithm 3)
# =============================================================================

class _Node:
    __slots__ = ("id", "n", "nveh", "depth", "idx", "loads", "children", "t", "lb", "ub", "phi", "F")

    def __init__(self, nid, idx, nveh, depth):
        self.id = nid; self.idx = idx; self.n = len(idx); self.nveh = nveh; self.depth = depth
        self.children = None          # tuple of parts; customers live only at leaves
        self.loads = self.t = self.lb = self.ub = self.phi = self.F = None


def _build_hierarchy(I, idx, n_max, b_max):
    """Returns (root, stats). stats['infeasible'] lists nodes that cannot be split."""
    ids = count()
    root = _Node(next(ids), idx, I.B, 0)
    stack, internal, infeasible = [root], [], []
    leaves = height = 0
    while stack:
        a = stack.pop()
        if (len(a.idx) <= n_max or a.nveh <= 1) and a.nveh <= b_max:   # one vehicle: an oversized leaf
            a.t = _totals(I, a.idx)
            a.lb, a.ub, a.loads, a.phi = _evaluate(I, a.idx, a.nveh)
            leaves += 1; height = max(height, a.depth + 1)
            continue
        s = SPLIT.split(I, a.idx, a.nveh)
        if s is None:
            a.t = _totals(I, a.idx)
            infeasible.append(f"limits infeasible at node {a.id}: {len(a.idx)} customers, "
                              f"{a.nveh} vehicles (n_max={n_max}, b_max={b_max})")
            logger.warning(infeasible[-1])
            leaves += 1; height = max(height, a.depth + 1)
            continue
        parts, shares, _, _ = s
        a.children = tuple(_Node(next(ids), p, v, a.depth + 1) for p, v in zip(parts, shares))
        a.idx = None
        internal.append(a); stack += reversed(a.children)
    for a in reversed(internal):      # children before parents
        a.t = a.children[0].t
        for c in a.children[1:]:
            a.t = _merge_totals(a.t, c.t)
        a.phi = _phi_totals(a.t)
        a.lb = _lower_bound_totals(I, a.t, a.nveh)
        ubs = [c.ub for c in a.children]
        a.ub = None if None in ubs else sum(ubs)
    return root, dict(nodes=len(internal) + leaves, leaves=leaves, height=height, infeasible=infeasible)


def _cut(I, root, height, budget, eps, n_max, b_max):
    """Pareto frontier of (UB, Phi) over cuts, rounded to O(h/eps) labels per
    node. Returns the root frontier and the selected cut (list of leaves)."""
    R_tot = I.d.sum(); h = height

    def pareto(labels):
        labels.sort(key=lambda t: (t[0], t[1]))
        out, best_phi = [], math.inf
        for u, phi, choice in labels:
            if phi < best_phi:
                out.append((u, phi, choice)); best_phi = phi
        return out

    order, stack = [], [root]
    while stack:
        a = stack.pop(); order.append(a)
        if a.children:
            stack.extend(a.children)
    for a in reversed(order):         # children before parents
        adm = (a.t.cnt <= n_max or a.nveh <= 1) and a.nveh <= b_max
        labels = [(a.ub, a.phi, None)] if adm else []
        if a.children:
            # fold the children's frontiers in; dominated partial sums stay dominated
            combos = [(0.0, 0.0, ())]
            for c in a.children:
                combos = pareto([(u + uc, p + pc, ch + (i,))
                                 for u, p, ch in combos for i, (uc, pc, _) in enumerate(c.F)])
            labels += combos
        if not labels:
            a.F = []
            continue
        unit = eps * a.t.vol / ((h + 1) * R_tot) * R_tot
        labels = [(math.ceil(u / unit) * unit if unit > 0 else u, p, c) for u, p, c in labels]
        a.F = pareto(labels)

    F = root.F
    within = [k for k in range(len(F)) if F[k][0] <= budget]
    chosen = (min(within, key=lambda k: F[k][1]) if within
              else min(range(len(F)), key=lambda k: F[k][0]))
    cut, stack = [], [(root, chosen)]
    while stack:
        a, k = stack.pop()
        choice = a.F[k][2]
        if choice is None:
            cut.append(a)
        else:
            stack += reversed(list(zip(a.children, choice)))
    return [(u, p) for u, p, _ in F], cut
