import math
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# The Lazio real-demand instances (lazio.py) rebuilt on smaller FILO2 regions, for a size sweep:
# Valle d'Aosta (20k addresses, the smallest FILO2 region) and Trentino-Alto-Adige (100k). Same order pools, payloads,
# placement rule, fleet rule and seed. Each region's frame is UTM 32N minus SHIFT, recovered by matching the addresses
# onto OSM buildings (Lazio check: 702000, 701994 vs 702002, 701998).
# Writes out/<region>/<region>_<name>.pkl (same layout as the Lazio pickles). Usage: regions.py [region ...]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lazio as G

OSM = G.RAW / "osm"
REGIONS = {                       # name -> (FILO2 .vrp stem, Geofabrik extract, SHIFT from the registration)
    "valle_d_aosta": ("Valle-D-Aosta", "nord-ovest-latest-free.shp.zip", (348129.0, 348115.0)),           # 72.7% on buildings
    "trentino_alto_adige": ("Trentino-Alto-Adige", "nord-est-latest-free.shp.zip", (611567.0, 611581.0)),  # 70.2%
}


def instance(region, stem, extract, name, pool, Q, place, depot, xy, order):
    rng = np.random.default_rng(G.SEED)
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
                locations=f"FILO2 {stem} (Accorsi & Vigo 2024; OpenAddresses)",
                land_use=f"OSM via Geofabrik {extract}, 2026-11-23, {'/'.join(G.BUSINESS)}", placement=place,
                payload=Q, demand_unit="g" if olist else "lb", coord_unit="m, UTM 32N minus " + str(G.SHIFT.tolist()),
                depot=depot.tolist(), best_fit=fit, slack=G.SLACK, n_max=G.N_MAX, seed=G.SEED,
                left_out_over_Q=float(pool.f[~fit_q].sum() / pool.f.sum()))
    (G.OUT / region).mkdir(parents=True, exist_ok=True)
    with (G.OUT / region / f"{region}_{name}.pkl").open("wb") as f:
        pickle.dump({"customers": customers, "vehicles": vehicles, "meta": meta}, f, protocol=pickle.HIGHEST_PROTOCOL)
    big = d > Q / 2
    print(f"{region}_{name}: n={len(d):,} Q={Q:,} B={B:,} (best fit {fit:,}) large={big.mean():.2%} of orders, "
          f"{d[big].sum() / d.sum():.0%} of demand, {big.sum() / B:.2f} per vehicle, {len(d) / B:.0f} stops per vehicle",
          flush=True)


if __name__ == "__main__":
    pools = G.cfs()
    pools["olist"] = G.olist()
    for region in sys.argv[1:] or REGIONS:
        stem, extract, shift = REGIONS[region]
        G.LAZIO, G.OSM, G.SHIFT = G.RAW / "addresses" / f"{stem}.vrp", OSM / extract, np.array(shift, float)
        depot, xy = G.lazio()
        order, n_biz = G.near_business(xy, np.random.default_rng(G.SEED))
        print(f"{stem}: {len(xy):,} addresses, {n_biz:,} inside business land use, shift {G.SHIFT.tolist()}", flush=True)
        for name, (src, Q, place) in G.INSTANCES.items():
            instance(region, stem, extract, name, pools[src], Q, place, depot, xy, order)
