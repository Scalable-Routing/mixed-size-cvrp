from pathlib import Path
import bisect
import math
import pickle
import struct
import zipfile

import numpy as np
import pandas as pd
from matplotlib.path import Path as MPath

# Real-demand instances on the 1M FILO2 Lazio addresses (Accorsi & Vigo 2024: OpenAddresses points, depot = Rome).
# Order sizes: CFS 2022 public microdata, local truck shipments (for-hire or company truck, same CFS area, <= 50 miles),
# drawn with the survey weights; shipments heavier than the truck are left out (full truckloads). Payloads are real (lb).
# "business": orders above Q/2 go to the addresses nearest OSM commercial / retail / industrial land use (in-zone first,
# then 200 m rings, ties random); all other orders go to the remaining addresses at random. "random": sizes at random.
# Coordinates stay in the FILO2 frame (m), which is UTM 32N (WGS84) minus SHIFT, recovered by matching the points to
# OSM buildings. Writes out/lazio/lazio_<name>.pkl.

HERE = Path(__file__).resolve().parent
RAW, OUT = HERE / "raw", HERE / "out"
LAZIO = RAW / "addresses" / "Lazio.vrp"
CFS = RAW / "cfs" / "cfs_2022_pums.zip"
OSM = RAW / "osm" / "centro-latest-free.shp.zip"
OLIST = RAW / "olist"
SHIFT = np.array([702002.0, 701998.0])
BUSINESS = ("commercial", "retail", "industrial")
CELL, RING, MAX_MILES, SLACK, N_MAX, SEED = 50.0, 200.0, 50, 1.05, 1000, 0

INSTANCES = {                     # name -> (orders, payload, placement)
    "manufacturing_trailer53_business": ("manufacturing", 45_000, "business"),
    "all_local_trailer53_business": ("all local", 45_000, "business"),
    "wholesale_box26_business": ("wholesale", 10_000, "business"),
    "wholesale_box26_random": ("wholesale", 10_000, "random"),
    "olist_cargo_bike_random": ("olist", 100_000, "random"),
}


def lazio():
    lines = LAZIO.read_text().splitlines()
    i = next(k for k, l in enumerate(lines) if l.startswith("NODE_COORD_SECTION")) + 1
    j = next(k for k in range(i, len(lines)) if not lines[k].strip()[:1].isdigit())
    xy = np.array([l.split()[1:3] for l in lines[i:j]], dtype=float)
    return xy[0], xy[1:]


def cfs():
    cols = ["ORIG_CFS_AREA", "DEST_CFS_AREA", "SECTOR", "MODE", "SHIPMT_WGHT", "SHIPMT_DIST_GC", "WGT_FACTOR"]
    keep = []
    with zipfile.ZipFile(CFS).open("cfs_2022_pums.csv") as f:
        for c in pd.read_csv(f, usecols=cols, dtype=str, chunksize=2_000_000):
            c = c[c.MODE.isin(["111", "112"]) & (c.ORIG_CFS_AREA == c.DEST_CFS_AREA) & ~c.ORIG_CFS_AREA.str.endswith("00000")]
            c = c.assign(w=c.SHIPMT_WGHT.astype(float), f=c.WGT_FACTOR.astype(float))
            keep.append(c[(c.SHIPMT_DIST_GC.astype(float) <= MAX_MILES) & (c.w > 0)][["SECTOR", "w", "f"]])
    df = pd.concat(keep)
    return {"all local": df, "wholesale": df[df.SECTOR == "42"], "manufacturing": df[df.SECTOR == "31-33"]}


def olist():
    it = pd.read_csv(OLIST / "olist_order_items_dataset.csv", usecols=["order_id", "product_id"])
    p = pd.read_csv(OLIST / "olist_products_dataset.csv", usecols=["product_id", "product_weight_g"])
    it = it.merge(p, on="product_id", how="left")
    bad = it.loc[it.product_weight_g.isna(), "order_id"].unique()
    g = it[~it.order_id.isin(bad)].groupby("order_id").product_weight_g.sum()
    g = g[g > 0]
    return pd.DataFrame({"w": g.to_numpy(float), "f": 1.0})


def utm32(lon, lat):
    a, fl, k0, l0 = 6378137.0, 1 / 298.257223563, 0.9996, np.radians(9.0)
    e2 = fl * (2 - fl); ep2 = e2 / (1 - e2); p, l = np.radians(lat), np.radians(lon)
    N = a / np.sqrt(1 - e2 * np.sin(p) ** 2); T = np.tan(p) ** 2; C = ep2 * np.cos(p) ** 2; A = np.cos(p) * (l - l0)
    M = a * ((1 - e2 / 4 - 3 * e2 ** 2 / 64 - 5 * e2 ** 3 / 256) * p - (3 * e2 / 8 + 3 * e2 ** 2 / 32 + 45 * e2 ** 3 / 1024) * np.sin(2 * p)
             + (15 * e2 ** 2 / 256 + 45 * e2 ** 3 / 1024) * np.sin(4 * p) - (35 * e2 ** 3 / 3072) * np.sin(6 * p))
    x = k0 * N * (A + (1 - T + C) * A ** 3 / 6 + (5 - 18 * T + T ** 2 + 72 * C - 58 * ep2) * A ** 5 / 120) + 500000
    y = k0 * (M + N * np.tan(p) * (A ** 2 / 2 + (5 - T + 9 * C + 4 * C ** 2) * A ** 4 / 24
                                   + (61 - 58 * T + T ** 2 + 600 * C - 330 * ep2) * A ** 6 / 720))
    return np.c_[x, y] - SHIFT


def business_mask(lo, shape):
    z = zipfile.ZipFile(OSM)
    dbf, shx, shp = (z.read(f"gis_osm_landuse_a_free_1.{e}") for e in ("dbf", "shx", "shp"))
    n, hlen, rlen = struct.unpack("<IHH", dbf[4:12])
    off, pos, at = 1, 32, None
    while dbf[pos] != 0x0D:
        if dbf[pos:pos + 11].split(b"\0")[0] == b"fclass":
            at = (off, dbf[pos + 16])
        off += dbf[pos + 16]; pos += 32
    rec = np.frombuffer(dbf[hlen:hlen + n * rlen], dtype=np.uint8).reshape(n, rlen)[:, at[0]:at[0] + at[1]]
    keep = np.flatnonzero([bytes(r).decode().strip() in BUSINESS for r in rec])
    offs = np.frombuffer(shx[100:], dtype=">i4").reshape(-1, 2)[:, 0] * 2
    mask = np.zeros(shape, bool)
    for i in keep:
        o = offs[i] + 8
        typ, _, _, _, _, npart, npt = struct.unpack("<i4d2i", shp[o:o + 44])
        if typ != 5:
            continue
        parts = np.frombuffer(shp[o + 44:o + 44 + 4 * npart], dtype="<i4")
        ll = np.frombuffer(shp[o + 44 + 4 * npart:o + 44 + 4 * npart + 16 * npt], dtype="<f8").reshape(-1, 2)
        xy = utm32(ll[:, 0], ll[:, 1])
        cx = np.arange(max(0, int((xy[:, 0].min() - lo[0]) // CELL)), min(shape[1], int((xy[:, 0].max() - lo[0]) // CELL) + 1))
        cy = np.arange(max(0, int((xy[:, 1].min() - lo[1]) // CELL)), min(shape[0], int((xy[:, 1].max() - lo[1]) // CELL) + 1))
        if not len(cx) or not len(cy):
            continue
        gx, gy = np.meshgrid(lo[0] + (cx + .5) * CELL, lo[1] + (cy + .5) * CELL)
        codes = np.full(npt, MPath.LINETO, dtype=np.uint8); codes[parts] = MPath.MOVETO
        inside = MPath(xy, codes).contains_points(np.c_[gx.ravel(), gy.ravel()]).reshape(gx.shape)
        mask[cy[0]:cy[-1] + 1, cx[0]:cx[-1] + 1] |= inside
    return mask


def near_business(xy, rng):
    lo = xy.min(0) - 1000
    g = ((xy - lo) // CELL).astype(int)
    biz = business_mask(lo, (g[:, 1].max() + 21, g[:, 0].max() + 21))
    k = int(RING // CELL)
    seen = np.zeros((biz.shape[0] // k + 1, biz.shape[1] // k + 1), bool)
    iy, ix = np.nonzero(biz); seen[iy // k, ix // k] = True
    ring, r = np.zeros(seen.shape, np.int32), 0
    while not seen.all():
        r += 1; grown = seen.copy()
        grown[1:] |= seen[:-1]; grown[:-1] |= seen[1:]; grown[:, 1:] |= seen[:, :-1]; grown[:, :-1] |= seen[:, 1:]
        ring[grown & ~seen] = r; seen = grown
    dist = np.where(biz[g[:, 1], g[:, 0]], -1, ring[g[:, 1] // k, g[:, 0] // k])
    return np.lexsort((rng.random(len(xy)), dist)), int(biz[g[:, 1], g[:, 0]].sum())


def best_fit(d, Q):
    free = []
    for x in np.sort(d)[::-1].tolist():
        i = bisect.bisect_left(free, x)
        bisect.insort(free, (free.pop(i) if i < len(free) else Q) - x)
    return len(free)


def instance(name, pool, Q, place, depot, xy, order):
    rng = np.random.default_rng(SEED)
    fit_q = pool.w <= Q
    d = rng.choice(pool.w[fit_q].to_numpy(), size=len(xy), p=(pool.f[fit_q] / pool.f[fit_q].sum()).to_numpy())
    d = np.maximum(np.rint(d), 1).astype(np.int64)
    if place == "business":
        big = d > Q / 2
        out = np.empty_like(d)
        out[order[:big.sum()]] = rng.permutation(d[big]); out[order[big.sum():]] = rng.permutation(d[~big])
        d = out
    fit = best_fit(d, Q)
    B = math.ceil(SLACK * fit)
    customers = pd.DataFrame({"id": np.arange(len(xy), dtype=np.int32), "x": xy[:, 0].astype(np.float32),
                              "y": xy[:, 1].astype(np.float32), "demand": d})
    vehicles = pd.DataFrame({"id": np.arange(B, dtype=np.int32), "x": np.float32(depot[0]), "y": np.float32(depot[1]),
                             "cap": np.int64(Q)})
    olist = name.startswith("olist")
    meta = dict(source="Olist Brazilian E-Commerce (CC BY-NC-SA 4.0)" if olist else
                f"CFS 2022 PUMS, local truck shipments (<= {MAX_MILES} mi, same CFS area), weighted",
                locations="FILO2 Lazio (Accorsi & Vigo 2024; OpenAddresses), depot Rome",
                land_use=f"OSM via Geofabrik centro, 2026-11-19, {'/'.join(BUSINESS)}", placement=place,
                payload=Q, demand_unit="g" if olist else "lb", coord_unit="m, UTM 32N minus " + str(SHIFT.tolist()),
                depot=depot.tolist(), best_fit=fit, slack=SLACK, n_max=N_MAX, seed=SEED,
                left_out_over_Q=float(pool.f[~fit_q].sum() / pool.f.sum()))
    (OUT / "lazio").mkdir(parents=True, exist_ok=True)
    with (OUT / "lazio" / f"lazio_{name}.pkl").open("wb") as f:
        pickle.dump({"customers": customers, "vehicles": vehicles, "meta": meta}, f, protocol=pickle.HIGHEST_PROTOCOL)
    big = d > Q / 2
    print(f"lazio_{name}: Q={Q:,} B={B:,} (best fit {fit:,}) large={big.mean():.2%} of orders, {d[big].sum() / d.sum():.0%} of demand, "
          f"{big.sum() / B:.2f} per vehicle, {len(d) / B:.0f} stops per vehicle", flush=True)


if __name__ == "__main__":
    depot, xy = lazio()
    order, n_biz = near_business(xy, np.random.default_rng(SEED))
    print(f"Lazio: {len(xy):,} addresses, {n_biz:,} inside business land use", flush=True)
    pools = cfs()
    pools["olist"] = olist()
    for name, (src, Q, place) in INSTANCES.items():
        instance(name, pools[src], Q, place, depot, xy, order)
