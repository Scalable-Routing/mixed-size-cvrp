import math
from bisect import bisect_left, insort

import numpy as np

# =============================================================================
# Instance and block evaluation (Algorithm 1)
# =============================================================================

class _Instance:
    def __init__(self, xy, demand, Q, B, depot, levels, band_ratio):
        self.xy, self.d, self.Q, self.B, self.depot = xy, demand, Q, B, depot
        self.n = len(demand); self.levels = levels
        self.large = demand > Q / 2
        # geometric bands (lo, hi], largest first, for band packing
        edges = [Q]
        while edges[-1] > demand.min() / band_ratio and len(edges) < 60:
            edges.append(edges[-1] / band_ratio)
        edges.append(0.0)
        self.band_edges = edges


def _lower_bound(I, idx, free_cap_total, nveh, free_caps=None):
    """max{capacity gap, slot terms}. At the half-vehicle level the stranded
    demands are charged at their own sizes (sum of the K smallest)."""
    d = I.d[idx]
    lb = max(0.0, d.sum() - free_cap_total)
    for l in I.levels:
        t = I.Q / l
        big = np.sort(d[d > t])
        if len(big) == 0:
            continue
        v = big[0]
        slots = (np.floor(free_caps / v).sum() if free_caps is not None
                 else nveh * math.floor(I.Q / v))
        K = int(len(big) - slots)
        if K > 0:
            lb = max(lb, big[:K].sum() if l == 2 else v * K)
    return lb


def _best_fit(I, idx, free_caps):
    """Best-fit decreasing. Returns (loads as list of index lists, unserved volume).
    Free capacities are kept sorted as (free, vehicle) pairs, so the tightest
    vehicle that fits (lowest index on ties) is found by bisection."""
    free = sorted(zip(free_caps.tolist(), range(len(free_caps))))
    loads = [[] for _ in free]
    loss = 0.0
    order = idx[np.argsort(-I.d[idx], kind='stable')]
    for i, d in zip(order.tolist(), I.d[order].tolist()):
        pos = bisect_left(free, (d - 1e-12, -1))
        if pos == len(free):
            loss += d
        else:
            f, j = free.pop(pos)
            insort(free, (f - d, j))
            loads[j].append(i)
    return [np.array(l, int) for l in loads], loss


def _band_pack(I, idx, free_caps):
    """Reservation by size band: every demand of a band is treated as the band's
    largest member. Returns (loads, unserved volume)."""
    free = free_caps.tolist()
    d = I.d[idx]
    groups = []
    for hi, lo in zip(I.band_edges[:-1], I.band_edges[1:]):
        m = idx[(d > lo) & (d <= hi)]
        if len(m):
            groups.append(m[np.argsort(-I.d[m], kind='stable')])
    groups.sort(key=lambda g: -I.d[g[0]])
    loads = [[] for _ in free]
    by_free = sorted((-f, j) for j, f in enumerate(free))   # most free first
    loss = float(d[d > I.band_edges[0]].sum())              # above Q: in no band, never served
    for g in groups:
        u = I.d[g[0]]; pos = 0; m = 0
        while m < len(by_free) and pos < len(g):
            j = by_free[m][1]
            a = min(len(g) - pos, int(free[j] // u + 1e-9))
            if a == 0:
                break                     # no later vehicle can hold one either
            loads[j].extend(g[pos:pos + a]); free[j] -= a * u; pos += a; m += 1
        touched = by_free[:m]; del by_free[:m]
        for _, j in touched:
            insort(by_free, (-free[j], j))
        loss += I.d[g[pos:]].sum()
    return [np.array(l, int) for l in loads], loss


def _evaluate(I, idx, nveh):
    """(LB, UB, loads, Phi) of a block with `nveh` empty vehicles."""
    free = np.full(nveh, I.Q)
    lb = _lower_bound(I, idx, nveh * I.Q, nveh)
    l1, u1 = _best_fit(I, idx, free)
    l2, u2 = _band_pack(I, idx, free)
    loads, ub = (l1, u1) if u1 <= u2 else (l2, u2)
    return lb, ub, loads, _phi(I, idx)


def _phi(I, idx):
    p = I.xy[idx]
    return float(((p - p.mean(axis=0)) ** 2).sum()) if len(idx) else 0.0


# =============================================================================
# Block totals (what an internal hierarchy node keeps instead of customers)
# =============================================================================

_KEEP_LARGE = 32        # smallest large demands kept per node


class _Totals:
    __slots__ = ("cnt", "sx", "sy", "sxx", "vol", "nbig", "small_large", "lvl")


def _totals(I, idx):
    p = I.xy[idx]; d = I.d[idx]
    t = _Totals()
    t.cnt = len(idx)
    t.sx, t.sy = (float(v) for v in p.sum(axis=0))
    t.sxx = float((p * p).sum()); t.vol = float(d.sum())
    big = d[I.large[idx]]
    t.nbig = len(big)
    t.small_large = np.sort(big)[:_KEEP_LARGE].tolist()
    lvl = []
    for l in I.levels:
        above = d[d > I.Q / l]
        lvl.append((len(above), float(above.min()) if len(above) else math.inf))
    t.lvl = tuple(lvl)
    return t


def _merge_totals(a, b):
    t = _Totals()
    t.cnt = a.cnt + b.cnt
    t.sx, t.sy, t.sxx, t.vol = a.sx + b.sx, a.sy + b.sy, a.sxx + b.sxx, a.vol + b.vol
    t.nbig = a.nbig + b.nbig
    t.small_large = sorted(a.small_large + b.small_large)[:_KEEP_LARGE]
    t.lvl = tuple((ca + cb, min(ma, mb)) for (ca, ma), (cb, mb) in zip(a.lvl, b.lvl))
    return t


def _phi_totals(t):
    return max(t.sxx - (t.sx * t.sx + t.sy * t.sy) / t.cnt, 0.0) if t.cnt else 0.0


def _lower_bound_totals(I, t, nveh):
    """`_lower_bound` from totals; stranded demands beyond the kept ones are
    charged at the largest kept size."""
    lb = max(0.0, t.vol - nveh * I.Q)
    for l, (c, v) in zip(I.levels, t.lvl):
        if c == 0:
            continue
        K = int(c - nveh * math.floor(I.Q / v))
        if K > 0:
            if l == 2:
                s = t.small_large
                lb = max(lb, sum(s[:K]) + max(K - len(s), 0) * s[-1])
            else:
                lb = max(lb, v * K)
    return lb
