import math
from bisect import bisect_left, insort

import numpy as np

# =============================================================================
# Split of a node into two children (Algorithm 2)
# =============================================================================

class Split:
    """Binary split certified by a recount. Large class
    L = {d > Q/(k+1)} with k = floor(Q / max d); measures mu1 = h/k, mu2 = d/Q; COUNT = bins
    of best-fit decreasing (the closed form max(ceil mu1, ceil mu2) when the demands are the
    two sizes A and 1). Lines at the median of the binding measure along the axes, the short
    side and the ham-sandwich directions of (mu1, mu2); CORRECT moves the customers nearest
    the line until both children are within their targets floor(m/2), ceil(m/2) in slots and
    capacity; certify by recount, up to 3 residual one-load moves; key (waste, flip, cost),
    cost = 4 chord + 2 sum of the moved customers' distance to their new child; PEEL one BFD
    bin when nothing certifies. Children get their count plus half the spare vehicles."""

    angles = 24         # ham-sandwich scan: angle samples in [0, pi)
    bisections = 12     # refinement steps per sign change

    def setup(self, I):
        if getattr(self, "_setup", (None,))[0] is not I:
            A = float(I.d.max())
            k = max(1, int(math.floor(I.Q / A + 1e-9)))
            L = I.d > I.Q / (k + 1)
            two = bool(np.all((I.d == A) | (I.d == 1)))
            Qi = float(I.Q).is_integer() and I.Q <= GROUPED_Q_MAX
            self.grouped = Qi and bool(np.all((I.d == np.rint(I.d)) & (I.d >= 1) & (I.d <= I.Q)))
            self._setup = (I, A, k, L, two)
        return self._setup[1:]

    def count(self, I, idx, k, L, two):
        if two:
            return max(math.ceil(int(L[idx].sum()) / k - 1e-9), math.ceil(float(I.d[idx].sum()) / I.Q - 1e-9))
        if self.grouped and len(idx) >= GROUPED_MIN:
            return bfd_count(I.d[idx], I.Q)
        return _bfd_bins(I.d[idx], I.Q)[0]

    def split(self, I, idx, nveh):
        if nveh < 2:
            return None
        A, k, L, two = self.setup(I)
        Q = I.Q
        xy, dd, lg = I.xy[idx], I.d[idx], L[idx]
        h, D = int(lg.sum()), float(dd.sum())
        m = self.count(I, idx, k, L, two)
        b1s, b2s = (m // 2, m - m // 2) if m >= 2 else (1, 1)
        sgn = _sign(h / k - D / Q)
        hull = _hull(xy)
        best = None
        for name, th in self.directions(xy, dd, lg, h, D, Q):
            nrm = np.array([math.cos(th), math.sin(th)])
            proj = xy @ nrm
            t = self.line(proj, dd, lg, h, sgn)
            side0 = proj < t
            if side0.all() or not side0.any():
                continue
            dist = np.abs(proj - t)
            side1 = side0.copy()
            self.correct(side1, dist, dd, lg, h, D, b1s, b2s, k, Q)
            if side1.all() or not side1.any():
                continue
            m1, m2 = self.count(I, idx[side1], k, L, two), self.count(I, idx[~side1], k, L, two)
            waste = max(m1 + m2 - nveh, 0)
            keep = (waste, side1.copy(), m1, m2)
            for _ in range(3):                                    # residual moves, one load each
                if waste == 0:
                    break
                from1 = m1 - b1s >= m2 - b2s
                pool = np.flatnonzero(side1 if from1 else ~side1)
                pool = pool[np.argsort(dist[pool], kind="stable")]
                side1[pool[:int(np.searchsorted(np.cumsum(dd[pool]), Q)) + 1]] = not from1
                if side1.all() or not side1.any():
                    break
                m1, m2 = self.count(I, idx[side1], k, L, two), self.count(I, idx[~side1], k, L, two)
                waste = max(m1 + m2 - nveh, 0)
                if waste < keep[0]:
                    keep = (waste, side1.copy(), m1, m2)
            waste, side1, m1, m2 = keep
            moved = np.flatnonzero(side1 != side0)
            h1, D1 = int((lg & side1).sum()), float(dd[side1].sum())
            s1, s2 = _sign(h1 / k - D1 / Q), _sign((h - h1) / k - (D - D1) / Q)
            flip = int(sgn != 0 and ((s1 != 0 and s1 != sgn) or (s2 != 0 and s2 != sgn)))
            c = _chord(hull, nrm, t)
            if best is not None and (waste, flip, 4 * c + 2 * float(dist[moved].sum())) >= best[0]:
                continue                                          # delta >= distance to the line: cannot win
            cost = 4 * c + 2 * self.move_cost(xy, dist, side1, moved, np.array([-nrm[1], nrm[0]]))
            key = (waste, flip, cost)
            if best is None or key < best[0]:
                best = (key, side1, m1, m2, f"{name}/{math.degrees(th):.0f}deg")
        if best is None:
            return self.peel(I, idx, nveh)
        (waste, flip, cost), side1, m1, m2, label = best
        if m1 + m2 <= nveh:
            b1 = m1 + (nveh - m1 - m2) // 2
        else:
            b1 = _apportion(nveh, [m1, m2])[0]
        b1 = min(max(b1, 1), nveh - 1)
        return [idx[side1], idx[~side1]], [b1, nveh - b1], label, cost

    def directions(self, xy, dd, lg, h, D, Q):
        """Axes, the normal of the principal axis (cut across the short side) and, when both
        measures carry several vehicles, the ham-sandwich directions of (mu1, mu2): normals
        whose large-median line also halves the demand (sign changes of the scan, bisected)."""
        c = xy - xy.mean(axis=0)
        major = np.linalg.eigh(c.T @ c)[1][:, -1]
        out = []
        if h >= 4 and D - dd[lg].sum() >= 10 * Q:
            def f(th):
                p = xy @ np.array([math.cos(th), math.sin(th)])
                return dd[p < np.median(p[lg])].sum() / Q - D / Q / 2

            ths = np.linspace(0, math.pi, self.angles, endpoint=False)
            vals = [f(th) for th in ths]
            for i in range(len(ths)):
                a, fa = ths[i], vals[i]
                b, fb = (ths[i + 1], vals[i + 1]) if i + 1 < len(ths) else (math.pi, -vals[0])
                if fa * fb < 0:
                    for _ in range(self.bisections):
                        mid = (a + b) / 2; fm = f(mid)
                        if fa * fm <= 0:
                            b, fb = mid, fm
                        else:
                            a, fa = mid, fm
                    out.append(("ham", (a + b) / 2))
        return out + [("short", math.atan2(major[1], major[0])), ("x", 0.0), ("y", math.pi / 2)]

    @staticmethod
    def line(proj, dd, lg, h, sgn):
        """Median of the binding measure: of the large projections when mu1 binds (and there
        are at least 4 large), else the demand-weighted median of all projections."""
        if sgn >= 0 and h >= 4:
            return float(np.median(proj[lg]))
        o = np.argsort(proj, kind="stable")
        j = int(np.searchsorted(np.cumsum(dd[o]), dd.sum() / 2))
        return float(proj[o[min(j, len(o) - 1)]])

    @staticmethod
    def correct(side1, dist, dd, lg, h, D, b1s, b2s, k, Q):
        """Fewest moves of the customers nearest the line so that h(S1) in [h - k b2*, k b1*]
        (large customers) and d(S1) in [d - Q b2*, Q b1*] (the others)."""
        h1 = int((lg & side1).sum())
        need = min(max(h1, h - k * b2s), k * b1s) - h1
        if need:
            pool = np.flatnonzero(lg & (~side1 if need > 0 else side1))
            side1[pool[np.argsort(dist[pool], kind="stable")[:abs(need)]]] = need > 0
        d1 = float(dd[side1].sum())
        amount, into = 0.0, True
        if d1 > Q * b1s:
            amount, into = d1 - Q * b1s, False
        elif d1 < D - Q * b2s:
            amount, into = D - Q * b2s - d1, True
        if amount > 1e-9:
            pool = np.flatnonzero(~lg & (~side1 if into else side1))
            pool = pool[np.argsort(dist[pool], kind="stable")]
            side1[pool[:int(np.searchsorted(np.cumsum(dd[pool]), amount - 1e-9)) + 1]] = into

    @staticmethod
    def move_cost(xy, dist, side1, moved, along):
        """Sum over moved customers of the distance to the nearest unmoved customer of their
        new child, searched within four times the moved customers' distance to the line;
        the distance to the line when that band holds none."""
        if not len(moved):
            return 0.0
        stay = dist <= max(4 * float(dist[moved].max()), 1e-9)
        stay[moved] = False
        total = 0.0
        for to in (True, False):
            mv = moved[side1[moved] == to]
            if not len(mv):
                continue
            cand = np.flatnonzero(stay & (side1 == to))
            total += float(_nearest_dist(xy[mv], xy[cand], along).sum()) if len(cand) else float(dist[mv].sum())
        return total

    def peel(self, I, idx, nveh):
        """One bin of the best-fit-decreasing packing of the block, the most compact one
        (least mean squared distance to its centroid)."""
        nb, lab = _bfd_bins(I.d[idx], I.Q)
        xy = I.xy[idx]
        cnt = np.bincount(lab, minlength=nb).astype(float)
        sx = np.bincount(lab, weights=xy[:, 0], minlength=nb)
        sy = np.bincount(lab, weights=xy[:, 1], minlength=nb)
        sxx = np.bincount(lab, weights=(xy ** 2).sum(axis=1), minlength=nb)
        spread = (sxx - (sx ** 2 + sy ** 2) / cnt) / cnt
        V = lab == int(np.argmin(spread))
        if V.all() or not V.any():
            return None
        return [idx[V], idx[~V]], [1, nveh - 1], "peel", 0.0


GROUPED_MIN = 5000      # below this the loop is faster (Q = 1000)
GROUPED_Q_MAX = 4096    # the division table grows with Q^2

_DIV = {}


def bfd_count(d, Q):
    """Number of bins of best-fit decreasing, for integer demands in [1, Q] and integer Q.
    Bins with the same free space are interchangeable for the count, so all orders of one size
    are placed at once: a bin with free space f >= v takes floor(f / v) orders of size v in a row
    (it stays the smallest fit), buckets are used from the smallest f up, then new bins."""
    Q = int(Q)
    if Q not in _DIV:
        _DIV[Q] = [None] + [np.arange(v, Q + 1) // v for v in range(1, Q + 1)]
    div = _DIV[Q]
    mult = np.bincount(d.astype(np.int64), minlength=Q + 1)
    cnt = np.zeros(Q + 1, np.int64)                       # open bins by free space
    nb = 0
    for v in np.flatnonzero(mult)[::-1].tolist():
        c = int(mult[v])
        cs = np.cumsum(cnt[v:] * div[v])                  # orders of size v the buckets >= v take
        if c >= cs[-1]:
            k, r = Q + 1 - v, c - int(cs[-1])
        else:
            k = int(np.searchsorted(cs, c))
            r = c - (int(cs[k - 1]) if k else 0)
        if k:                                             # buckets used up go to f mod v
            nz = np.flatnonzero(cnt[v:v + k])
            moved = cnt[v + nz]
            cnt[v + nz] = 0
            np.add.at(cnt, (v + nz) % v, moved)
        if k < Q + 1 - v:                                 # last bucket, partly
            f = v + k; t = f // v
            full, rem = divmod(r, t)
            cnt[f] -= full; cnt[f % v] += full
            if rem:
                cnt[f] -= 1; cnt[f - rem * v] += 1
        elif r:                                           # new bins of free space Q
            t = Q // v
            full, rem = divmod(r, t)
            nb += full; cnt[Q % v] += full
            if rem:
                nb += 1; cnt[Q - rem * v] += 1
    return nb


def _sign(x):
    return int(np.sign(round(x, 9)))


def _nearest_dist(P, C, along=None):
    """Distance from every row of P to its nearest row of C (exact). C is sorted along the
    direction `along` (default: its wider axis); each point scans a window around its
    position that doubles until the nearest point found is closer than the unscanned rest."""
    if along is None:
        ext = C.max(axis=0) - C.min(axis=0)
        along = np.array([1.0, 0.0]) if ext[0] >= ext[1] else np.array([0.0, 1.0])
    m = len(C)
    order = np.argsort(C @ along, kind="stable")
    Cs, us = C[order], (C @ along)[order]
    up = P @ along
    lo = np.searchsorted(us, up); hi = lo.copy()
    best = np.full(len(P), np.inf)
    active, w = np.arange(len(P)), 1
    while len(active):
        a = active
        for side in (-1, 1):
            idx = lo[a][:, None] - np.arange(1, w + 1)[None, :] if side < 0 else hi[a][:, None] + np.arange(w)[None, :]
            valid = (idx >= 0) & (idx < m)
            d = np.sqrt(((P[a][:, None, :] - Cs[np.clip(idx, 0, m - 1)]) ** 2).sum(axis=2))
            d[~valid] = np.inf
            best[a] = np.minimum(best[a], d.min(axis=1))
        lo[a] -= w; hi[a] += w
        gl = np.where(lo[a] > 0, up[a] - us[np.clip(lo[a] - 1, 0, m - 1)], np.inf)
        gr = np.where(hi[a] < m, us[np.clip(hi[a], 0, m - 1)] - up[a], np.inf)
        active = a[best[a] > np.minimum(gl, gr)]
        w = min(2 * w, 4096)
    return best


def _bfd_bins(d, Q):
    """Best-fit decreasing with unlimited bins: (number of bins, bin label of each item)."""
    order = np.argsort(-d, kind="stable")
    free, lab, nb = _Sorted(), np.empty(len(d), int), 0
    for i, v in zip(order.tolist(), d[order].tolist()):
        f, j = free.pop_ge((v - 1e-9, -1))
        if j is None:
            lab[i] = nb; free.add((Q - v, nb)); nb += 1
        else:
            free.add((f - v, j)); lab[i] = j
    return nb, lab


class _Sorted:
    """Sorted list in buckets of at most 2 * LOAD items: insert and pop cost O(LOAD + log n)
    instead of the O(n) shift of one flat list."""
    LOAD = 256

    def __init__(self):
        self.buckets, self.maxes = [], []

    def pop_ge(self, x):
        """Remove and return the smallest item >= x; (None, None) when there is none."""
        i = bisect_left(self.maxes, x)
        if i == len(self.maxes):
            return None, None
        b = self.buckets[i]
        item = b.pop(bisect_left(b, x))
        if b:
            self.maxes[i] = b[-1]
        else:
            del self.buckets[i], self.maxes[i]
        return item

    def add(self, x):
        if not self.buckets:
            self.buckets.append([x]); self.maxes.append(x)
            return
        i = min(bisect_left(self.maxes, x), len(self.maxes) - 1)
        b = self.buckets[i]
        insort(b, x)
        self.maxes[i] = b[-1]
        if len(b) > 2 * self.LOAD:
            self.buckets[i:i + 1] = [b[:self.LOAD], b[self.LOAD:]]
            self.maxes[i:i + 1] = [b[self.LOAD - 1], b[-1]]


def _hull(p):
    """Convex hull (monotone chain), counter-clockwise. Points strictly inside the
    quadrilateral of the four axis-extreme points are dropped first (Akl-Toussaint)."""
    if len(p) > 64:
        ext = p[[p[:, 0].argmin(), p[:, 1].argmin(), p[:, 0].argmax(), p[:, 1].argmax()]]
        inside = np.ones(len(p), bool)
        for i in range(4):
            a, b = ext[i], ext[(i + 1) % 4]
            inside &= (b[0] - a[0]) * (p[:, 1] - a[1]) - (b[1] - a[1]) * (p[:, 0] - a[0]) > 1e-9
        p = p[~inside]
    pts = np.unique(p, axis=0)
    if len(pts) < 3:
        return pts
    pts = pts[np.lexsort((pts[:, 1], pts[:, 0]))]

    def half(seq):
        out = []
        for q in seq:
            while len(out) >= 2 and ((out[-1][0] - out[-2][0]) * (q[1] - out[-2][1])
                                     - (out[-1][1] - out[-2][1]) * (q[0] - out[-2][0])) <= 0:
                out.pop()
            out.append(q)
        return out
    pl = pts.tolist()                                   # Python floats: same arithmetic, faster loop
    lower, upper = half(pl), half(pl[::-1])
    return np.array(lower[:-1] + upper[:-1])


def _chord(hull, nrm, t):
    """Length of the line nrm . x = t inside the convex polygon `hull`."""
    if len(hull) < 2:
        return 0.0
    f = hull @ nrm - t
    nxt = np.roll(np.arange(len(hull)), -1)
    pts = []
    for i, j in zip(range(len(hull)), nxt):
        if f[i] == 0:
            pts.append(hull[i])
        elif f[i] * f[j] < 0:
            pts.append(hull[i] + (hull[j] - hull[i]) * f[i] / (f[i] - f[j]))
    if len(pts) < 2:
        return 0.0
    along = np.array(pts) @ np.array([-nrm[1], nrm[0]])
    return float(along.max() - along.min())


def _apportion(total, weights):
    """Largest-remainder split of `total` by `weights` (lower index on ties)."""
    W = sum(weights)
    q = [total * w / W if W > 0 else total / len(weights) for w in weights]
    out = [int(math.floor(x + 1e-9)) for x in q]
    for j in sorted(range(len(q)), key=lambda j: (-(q[j] - out[j]), j))[:total - sum(out)]:
        out[j] += 1
    return out
