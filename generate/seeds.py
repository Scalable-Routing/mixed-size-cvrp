import math
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# The Exp 6 real-demand instances (lazio.py and regions.py, seed 0) redrawn with other seeds: same
# addresses, order pools, payloads, placement rule and fleet rule. The seed draws the order sizes, their placement and
# the ring ties of the business ordering. Writes seed<S>/<region>/<region>_<name>.pkl under OUT (default: out/);
# the seed-0 instances are not touched. Usage: seeds.py [--out DIR] SEED [SEED ...]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lazio as G

OSM = G.RAW / "osm"
REGIONS = {                       # name -> (FILO2 .vrp stem, Geofabrik extract, SHIFT), as in the seed-0 generators
    "valle_d_aosta": ("Valle-D-Aosta", "nord-ovest-latest-free.shp.zip", (348129.0, 348115.0)),
    "trentino_alto_adige": ("Trentino-Alto-Adige", "nord-est-latest-free.shp.zip", (611567.0, 611581.0)),
    "lazio": ("Lazio", "centro-latest-free.shp.zip", (702002.0, 701998.0)),
}


def instance(path, seed, region, name, pool, Q, place, depot, xy, order):
    rng = np.random.default_rng(seed)
    fit_q = pool.w <= Q
    d = rng.choice(pool.w[fit_q].to_numpy(), size=len(xy), p=(pool.f[fit_q] / pool.f[fit_q].sum()).to_numpy())
    d = np.maximum(np.rint(d), 1).astype(np.int64)
    if place == "business":
        big = d > Q / 2
        out = np.empty_like(d)
        out[order[:big.sum()]] = rng.permutation(d[big]); out[order[big.sum():]] = rng.permutation(d[~big])
        d = out
    fit = G.best_fit(d, Q)
    B = math.ceil(G.SLACK * fit)
    customers = pd.DataFrame({"id": np.arange(len(xy), dtype=np.int32), "x": xy[:, 0].astype(np.float32),
                              "y": xy[:, 1].astype(np.float32), "demand": d})
    vehicles = pd.DataFrame({"id": np.arange(B, dtype=np.int32), "x": np.float32(depot[0]), "y": np.float32(depot[1]),
                             "cap": np.int64(Q)})
    olist = name.startswith("olist")
    meta = dict(source="Olist Brazilian E-Commerce (CC BY-NC-SA 4.0)" if olist else
                f"CFS 2022 PUMS, local truck shipments (<= {G.MAX_MILES} mi, same CFS area), weighted",
                locations=f"FILO2 {REGIONS[region][0]} (Accorsi & Vigo 2024; OpenAddresses)",
                land_use=f"OSM via Geofabrik {REGIONS[region][1]}, {'/'.join(G.BUSINESS)}", placement=place,
                payload=Q, demand_unit="g" if olist else "lb", coord_unit="m, UTM 32N minus " + str(G.SHIFT.tolist()),
                depot=depot.tolist(), best_fit=fit, slack=G.SLACK, n_max=G.N_MAX, seed=seed,
                left_out_over_Q=float(pool.f[~fit_q].sum() / pool.f.sum()))
    path.mkdir(parents=True, exist_ok=True)
    with (path / f"{region}_{name}.pkl").open("wb") as f:
        pickle.dump({"customers": customers, "vehicles": vehicles, "meta": meta}, f, protocol=pickle.HIGHEST_PROTOCOL)
    big = d > Q / 2
    print(f"seed {seed} {region}_{name}: n={len(d):,} Q={Q:,} B={B:,} (best fit {fit:,}) large={big.mean():.2%} of orders, "
          f"{d[big].sum() / d.sum():.0%} of demand, {big.sum() / B:.2f} per vehicle, {len(d) / B:.0f} stops per vehicle",
          flush=True)


if __name__ == "__main__":
    args = sys.argv[1:]
    out = G.OUT
    if args[0] == "--out":
        out, args = Path(args[1]), args[2:]
    pools = G.cfs()
    pools["olist"] = G.olist()
    for region, (stem, extract, shift) in REGIONS.items():
        G.LAZIO, G.OSM, G.SHIFT = G.RAW / "addresses" / f"{stem}.vrp", OSM / extract, np.array(shift, float)
        depot, xy = G.lazio()
        for seed in map(int, args):
            order, n_biz = G.near_business(xy, np.random.default_rng(seed))
            for name, (src, Q, place) in G.INSTANCES.items():
                instance(out / f"seed{seed}" / region, seed, region, name, pools[src], Q, place, depot, xy, order)
