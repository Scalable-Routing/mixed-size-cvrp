import math
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# The Lazio real-demand instances (lazio.py) on all of Italy, for the 10M point of the size sweep:
# the addresses of the 20 FILO2 regions (9,709,980) in one frame, depot Rome (the Lazio depot). Same order pools,
# payloads, placement rule, fleet rule and seed. Each region's FILO2 frame is UTM 32N minus its own SHIFT, recovered by
# matching its addresses onto OSM buildings (as for Valle d'Aosta and
# Trentino); every region is moved into the Lazio frame (UTM 32N minus the Lazio SHIFT), so Lazio is unchanged.
# Business land use from the 5 Geofabrik Italy extracts. Fleet: best fit decreasing as in Lazio, with the sorted-bucket
# version of decomposition._splits (same count on all 10 region instances, minutes instead of hours at 10M).
# Writes out/italy/italy_<name>.pkl (same layout as the Lazio pickles).
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import lazio as G
from decomposition._splits import _bfd_bins

OSM = G.RAW / "osm"
EXTRACTS = {"nord-ovest-latest-free.shp.zip": "2026-11-22", "nord-est-latest-free.shp.zip": "2026-11-22",
            "centro-latest-free.shp.zip": "2026-11-19", "sud-261130-free.shp.zip": "2026-11-30",
            "isole-261130-free.shp.zip": "2026-11-30"}
SHIFTS = {                        # FILO2 .vrp stem -> SHIFT of its frame (addresses on a building cell; 500 m off)
    "Valle-D-Aosta": (348129.0, 348115.0),          # 72.7%   (regions.py)
    "Piemonte": (316955.0, 316959.0),               # 63.5%, 33%
    "Lombardia": (462758.0, 462758.0),              # 71.4%, 41%
    "Liguria": (380472.0, 380476.0),                # 75.0%, 43%
    "Trentino-Alto-Adige": (611567.0, 611581.0),    # 70.2%   (regions.py)
    "Veneto": (628489.0, 628487.0),                 # 72.8%, 41%
    "Friuli-Venezia-Giulia": (756619.0, 756621.0),  # 77.4%, 40%
    "Emilia-Romagna": (515963.0, 515971.0),         # 56.6%, 31%
    "Toscana": (557405.0, 557395.0),                # 73.4%, 42%
    "Umbria": (737104.0, 737092.0),                 # 49.9%, 22%
    "Marche": (760468.0, 760468.0),                 # 57.8%, 25%
    "Lazio": (702002.0, 701998.0),                  # 65%     (lazio.py)
    "Abruzzo": (833971.0, 833965.0),                # 49.9%, 22%
    "Molise": (917847.0, 917837.0),                 # 51.3%, 17%
    "Campania": (901317.0, 901301.0),               # 57.4%, 40%
    "Puglia": (998002.0, 998006.0),                 # 85.8%, 60%
    "Basilicata": (1039445.0, 1039435.0),           # 67.0%, 26%
    "Calabria": (1077951.0, 1077949.0),             # 52.5%, 23%
    "Sicilia": (801928.0, 801924.0),                # 73.3%, 43% (box on the main island: no Egadi or Pantelleria)
    "Sardegna": (428036.0, 428030.0),               # 82.4%, 40%
}
_mask = G.business_mask


def business_mask(lo, shape):
    m = np.zeros(shape, bool)
    for z in EXTRACTS:
        G.OSM = OSM / z
        m |= _mask(lo, shape)
    return m


def addresses():
    xy, region = [], []
    for k, (stem, shift) in enumerate(SHIFTS.items()):
        G.LAZIO = G.RAW / "addresses" / f"{stem}.vrp"
        dep, p = G.lazio()
        if stem == "Lazio":
            depot = dep
        xy.append(p + np.array(shift) - G.SHIFT); region.append(np.full(len(p), k, np.int8))
    return depot, np.concatenate(xy), np.concatenate(region)


def instance(name, pool, Q, place, depot, xy, order):
    rng = np.random.default_rng(G.SEED)
    fit_q = pool.w <= Q
    d = rng.choice(pool.w[fit_q].to_numpy(), size=len(xy), p=(pool.f[fit_q] / pool.f[fit_q].sum()).to_numpy())
    d = np.maximum(np.rint(d), 1).astype(np.int64)
    if place == "business":
        big = d > Q / 2
        out = np.empty_like(d)
        out[order[:big.sum()]] = rng.permutation(d[big]); out[order[big.sum():]] = rng.permutation(d[~big])
        d = out
    fit = _bfd_bins(d.astype(float), Q)[0]
    B = math.ceil(G.SLACK * fit)
    customers = pd.DataFrame({"id": np.arange(len(xy), dtype=np.int32), "x": xy[:, 0].astype(np.float32),
                              "y": xy[:, 1].astype(np.float32), "demand": d})
    vehicles = pd.DataFrame({"id": np.arange(B, dtype=np.int32), "x": np.float32(depot[0]), "y": np.float32(depot[1]),
                             "cap": np.int64(Q)})
    olist = name.startswith("olist")
    meta = dict(source="Olist Brazilian E-Commerce (CC BY-NC-SA 4.0)" if olist else
                f"CFS 2022 PUMS, local truck shipments (<= {G.MAX_MILES} mi, same CFS area), weighted",
                locations="FILO2 Italy, all 20 regions (Accorsi & Vigo 2024; OpenAddresses), depot Rome",
                regions=list(SHIFTS), region_shifts={k: list(v) for k, v in SHIFTS.items()},
                land_use=f"OSM via Geofabrik {', '.join(f'{z} ({t})' for z, t in EXTRACTS.items())}, {'/'.join(G.BUSINESS)}",
                placement=place, payload=Q, demand_unit="g" if olist else "lb",
                coord_unit="m, UTM 32N minus " + str(G.SHIFT.tolist()), depot=depot.tolist(), best_fit=fit,
                slack=G.SLACK, n_max=G.N_MAX, seed=G.SEED, left_out_over_Q=float(pool.f[~fit_q].sum() / pool.f.sum()))
    with (G.OUT / "italy" / f"italy_{name}.pkl").open("wb") as f:
        pickle.dump({"customers": customers, "vehicles": vehicles, "meta": meta}, f, protocol=pickle.HIGHEST_PROTOCOL)
    big = d > Q / 2
    print(f"italy_{name}: n={len(d):,} Q={Q:,} B={B:,} (best fit {fit:,}) large={big.mean():.2%} of orders, "
          f"{d[big].sum() / d.sum():.0%} of demand, {big.sum() / B:.2f} per vehicle, {len(d) / B:.0f} stops per vehicle",
          flush=True)


if __name__ == "__main__":
    G.business_mask = business_mask
    depot, xy, region = addresses()
    (G.OUT / "italy").mkdir(parents=True, exist_ok=True)
    np.save(G.OUT / "italy" / "italy_region.npy", region)
    order, n_biz = G.near_business(xy, np.random.default_rng(G.SEED))
    print(f"Italy: {len(xy):,} addresses, {n_biz:,} inside business land use, depot {depot.tolist()}", flush=True)
    pools = G.cfs()
    pools["olist"] = G.olist()
    for name, (src, Q, place) in G.INSTANCES.items():
        instance(name, pools[src], Q, place, depot, xy, order)
