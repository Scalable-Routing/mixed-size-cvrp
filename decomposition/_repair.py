import logging
import math
from collections import defaultdict
from itertools import count

import numpy as np

from ._evaluation import _evaluate

logger = logging.getLogger(__name__)

# =============================================================================
# Repair loop around an incumbent packing (Algorithm 4)
# =============================================================================

class _Block:
    __slots__ = ("id", "idx", "nveh", "lb", "ub", "loads", "phi", "cx", "cy", "nlarge")

    def __init__(self, I, bid, idx, nveh, evaluated):
        self.id, self.idx, self.nveh = bid, idx, nveh
        self.lb, self.ub, self.loads, self.phi = evaluated
        self.cx, self.cy = (float(v) for v in I.xy[idx].mean(axis=0))
        self.nlarge = int(I.large[idx].sum())


class _State:
    """Mutable blocks keyed by id, with running totals U and Phi."""

    def __init__(self, I, nodes):
        self.ids = count()
        self.blocks = {}
        for a in nodes:
            b = _Block(I, next(self.ids), a.idx, a.nveh, (a.lb, a.ub, a.loads, a.phi))
            self.blocks[b.id] = b
        self.U = math.fsum(b.ub for b in self.blocks.values())
        self.Phi = math.fsum(b.phi for b in self.blocks.values())

    def key(self, budget, dU=0.0, dPhi=0.0):
        U, P = self.U + dU, self.Phi + dPhi
        return (1, U, P) if U > budget else (0, P, U)


class _Proposal:
    __slots__ = ("seq", "kind", "ids", "args", "dU", "dPhi")


class _Grid:
    """Uniform grid over block centroids for nearest-neighbour queries."""

    def __init__(self, lo, hi, n):
        self.g = max(1, int(math.sqrt(n)))
        self.lo = lo
        self.cs = np.maximum(hi - lo, 1e-12) / self.g
        self.cells = defaultdict(dict)
        self.where = {}

    def _cell(self, x, y):
        i = min(max(int((x - self.lo[0]) / self.cs[0]), 0), self.g - 1)
        j = min(max(int((y - self.lo[1]) / self.cs[1]), 0), self.g - 1)
        return i, j

    def add(self, b):
        c = self._cell(b.cx, b.cy); self.cells[c][b.id] = b; self.where[b.id] = c

    def remove(self, b):
        del self.cells[self.where.pop(b.id)][b.id]

    def knn(self, b, k, pred=None):
        ci, cj = self._cell(b.cx, b.cy)
        reach = float(self.cs.min())
        found = []
        for r in range(self.g + 1):
            for i in range(ci - r, ci + r + 1):
                for j in range(cj - r, cj + r + 1):
                    if max(abs(i - ci), abs(j - cj)) != r:
                        continue
                    for o in self.cells.get((i, j), {}).values():
                        if o.id != b.id and (pred is None or pred(o)):
                            found.append(((o.cx - b.cx) ** 2 + (o.cy - b.cy) ** 2, o.id))
            if len(found) >= k:
                found.sort()
                if found[k - 1][0] <= (r * reach) ** 2:
                    break
        found.sort()
        return [i for _, i in found[:k]]


def _repair(I, state, budget, eval_factor, n_max, b_max):
    """Worklist sweeps; each sweep accepts every improving proposal that is
    disjoint from those already accepted. Capped at eval_factor * K evaluations."""
    blocks = state.blocks
    cap = eval_factor * max(len(blocks), 1)
    evals = 0

    def evaluate(idx, nveh):
        nonlocal evals
        evals += 1
        return _evaluate(I, idx, nveh)

    grid = _Grid(I.xy.min(axis=0), I.xy.max(axis=0), len(blocks))
    for b in blocks.values():
        grid.add(b)

    props = {}                        # origin block -> its proposals
    refs = defaultdict(set)           # block -> origins whose proposals involve it
    seq = count()

    def drop(i):
        for p in props.pop(i, ()):
            for j in p.ids:
                refs[j].discard(i)

    def specs(p):
        b, c = blocks[p.ids[0]], blocks[p.ids[1]]
        if p.kind == 'merge':
            return [(np.concatenate([b.idx, c.idx]), b.nveh + c.nveh)]
        if p.kind == 'realloc':
            return [(b.idx, b.nveh + 1), (c.idx, c.nveh - 1)]
        if p.kind == 'transfer':
            moved = p.args
            return [(b.idx[~np.isin(b.idx, moved)], b.nveh), (np.concatenate([c.idx, moved]), c.nveh)]
        g, s = p.args
        return [(np.append(b.idx[b.idx != g], s), b.nveh), (np.append(c.idx[c.idx != s], g), c.nveh)]

    def propose(kind, i, j, args=None):
        p = _Proposal()
        p.seq, p.kind, p.ids, p.args = next(seq), kind, (i, j), args
        new = [evaluate(idx, nveh) for idx, nveh in specs(p)]
        p.dU = math.fsum(e[1] for e in new) - math.fsum(blocks[k].ub for k in p.ids)
        p.dPhi = math.fsum(e[3] for e in new) - math.fsum(blocks[k].phi for k in p.ids)
        return p

    def generate(i):
        b = blocks[i]
        excess = b.nlarge - b.nveh
        if excess <= 0 and b.ub == 0:
            return []
        out = []
        for j in grid.knn(b, 3):
            c = blocks[j]
            if len(b.idx) + len(c.idx) <= n_max and b.nveh + c.nveh <= b_max:
                out.append(propose('merge', i, j))
        if b.nveh + 1 <= b_max:
            # a vehicle from a nearby lossless block, for stranded larges or a packing shortfall
            for j in grid.knn(b, 6, lambda c: c.nveh > 0 and c.ub == 0):
                out.append(propose('realloc', i, j))
        if b.ub > 0:
            # small customers nearest a lossless neighbour with free capacity, about the lost volume
            small = b.idx[~I.large[b.idx]]
            room = lambda c: c.ub == 0 and c.nveh * I.Q - I.d[c.idx].sum() > 0 and len(c.idx) < n_max
            for j in grid.knn(b, 12, room):
                c = blocks[j]
                free = c.nveh * I.Q - I.d[c.idx].sum()
                order = small[np.argsort((I.xy[small, 0] - c.cx) ** 2 + (I.xy[small, 1] - c.cy) ** 2)]
                vol = np.cumsum(I.d[order])
                m = min(int(np.searchsorted(vol, b.ub)) + 1, n_max - len(c.idx), len(order) - 1)
                if m > 0 and vol[m - 1] <= free:
                    out.append(propose('transfer', i, j, order[:m]))
        if excess > 0:
            # one stranded large for the nearest small of a neighbour with a free slot
            big = b.idx[I.large[b.idx]]
            served = set(np.concatenate(b.loads).tolist()) if any(len(l) for l in b.loads) else set()
            stranded = [k for k in big.tolist() if k not in served] or [int(big[np.argmin(I.d[big])])]
            g = stranded[0]
            free = lambda c: c.nveh > c.nlarge and len(c.idx) > c.nlarge
            for j in grid.knn(b, 3, free):
                c = blocks[j]
                small = c.idx[~I.large[c.idx]]
                s = int(small[np.argmin((I.xy[small, 0] - b.cx) ** 2 + (I.xy[small, 1] - b.cy) ** 2)])
                out.append(propose('exchange', i, j, (g, s)))
        return out

    def apply(p):
        new = []
        for idx, nveh in specs(p):
            nb = _Block(I, next(state.ids), idx, nveh, evaluate(idx, nveh))
            new.append(nb)
        touched = set()
        for k in p.ids:
            old = blocks.pop(k); grid.remove(old)
            drop(k); touched |= refs.pop(k, set())
        for nb in new:
            blocks[nb.id] = nb; grid.add(nb)
        state.U += p.dU; state.Phi += p.dPhi
        for nb in new:
            touched.add(nb.id); touched.update(grid.knn(nb, 6))
        return touched

    work, sweeps, reason = set(blocks), 0, None
    while True:
        for i in sorted(work):
            if evals >= cap:
                reason = "evaluation cap"; break
            if i in blocks:
                drop(i)
                props[i] = generate(i)
                for p in props[i]:
                    for j in p.ids:
                        refs[j].add(i)
        work = set()
        cur = state.key(budget)
        cands = sorted(((state.key(budget, p.dU, p.dPhi), p.seq, p)
                        for i in props for p in props[i]
                        if all(k in blocks for k in p.ids)
                        and state.key(budget, p.dU, p.dPhi) < cur),
                       key=lambda t: (t[0], t[1]))
        used, accepted = set(), 0
        for _, _, p in cands:
            if used.intersection(p.ids) or not state.key(budget, p.dU, p.dPhi) < state.key(budget):
                continue
            used.update(p.ids)
            work |= apply(p)
            accepted += 1
        sweeps += 1
        if reason:
            break
        if not accepted:
            reason = "no improving move"; break
    state.U = math.fsum(b.ub for b in blocks.values())
    state.Phi = math.fsum(b.phi for b in blocks.values())
    logger.info("repair stopped: %s after %d sweeps, %d evaluations (cap %d)", reason, sweeps, evals, cap)
    return state
