import argparse
import json
import logging
import math
import os
import pickle
import time
from pathlib import Path

import numpy as np
import yaml

DEFAULTS = dict(
    instance=None,          # pickle with customers (x, y, demand), vehicles (cap) and meta (depot)
    n_max=1000,             # largest block, in customers
    b_max=None,             # largest block, in vehicles; none if omitted
    time=300,               # wall-clock budget, s
    solver="filo2",         # block solver: filo2 or ortools
    filo2_bin=None,         # FILO2 binary; default: FILO2_BIN, else filo2 on the PATH
    truck_pool=True,        # unused vehicles go to blocks whose untruncated FILO2 solution needed more (filo2 only)
    rounds_share=0.5,       # share of the budget for improvement rounds; 0 = none
    levels=10,              # lower bound size thresholds Q/2 .. Q/levels
    seed=0,
    output=None,            # JSON with the summary and the routes; none if omitted
)


def load(path):
    z = pickle.load(open(path, "rb"))
    c, v = z["customers"], z["vehicles"]
    return (c[["x", "y"]].to_numpy(float), c["demand"].to_numpy(float), float(v["cap"].iloc[0]), len(v),
            np.array(z["meta"]["depot"], float))


def main():
    ap = argparse.ArgumentParser(description="Decompose a limited-fleet CVRP instance with certified service, route "
                                             "the blocks and improve the routes.")
    ap.add_argument("--config", type=Path, required=True, help="YAML file; keys and defaults in DEFAULTS")
    user = yaml.safe_load(ap.parse_args().config.read_text())
    if set(user) - set(DEFAULTS):
        raise SystemExit(f"unknown config keys: {sorted(set(user) - set(DEFAULTS))}")
    cfg = dict(DEFAULTS, **user)
    if cfg["filo2_bin"]:
        os.environ["FILO2_BIN"] = str(cfg["filo2_bin"])
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    from decomposition import decompose
    from routing import route_leaves
    from routing._improve import improvement_rounds, length, truck_pool
    from routing._scheduler import MAX_PARALLEL_ROUTING

    xy, d, Q, B, depot = load(cfg["instance"])
    t0 = time.perf_counter()
    first = (1 - cfg["rounds_share"]) * cfg["time"]
    dec = decompose(xy, d, Q, B, depot, 0.0, n_max=cfg["n_max"], b_max=cfg["b_max"], thresholds=cfg["levels"])
    if dec["blocks"] is None:
        raise SystemExit(f"no decomposition: {dec['outcome']}")
    t_split = time.perf_counter() - t0
    waves = math.ceil(len(dec["blocks"]) / MAX_PARALLEL_ROUTING)
    ms = max(1000, int(1000 * (first - t_split) / waves))
    rt = route_leaves(xy, d, Q, depot, dec, runtime_ms=ms, solver=cfg["solver"])
    if cfg["truck_pool"]:
        routes, pool = truck_pool(xy, depot, dec, rt, B)
    else:
        routes, pool = [np.asarray(r, int) for r in rt["routes"]], dict(pool_trucks=0, unserved=rt["dropped_demand"])
    rounds = 0
    if cfg["rounds_share"] > 0:
        routes, rounds = improvement_rounds(xy, d, Q, depot, routes, cfg["n_max"], t0 + cfg["time"],
                                            solver=cfg["solver"], seed=cfg["seed"])
    out = dict(instance=str(cfg["instance"]), customers=len(d), vehicles=B, capacity=Q, blocks=len(dec["blocks"]),
               served_share=float(1 - pool["unserved"] / d.sum()), unserved=float(pool["unserved"]),
               distance=length(xy, depot, routes), routes=len(routes), pool_trucks=pool["pool_trucks"], rounds=rounds,
               certificate=dict(U=float(dec["U"]), LB_root=float(dec["LB_root"]), gap=float(dec["gap"])),
               split_s=t_split, wall_s=time.perf_counter() - t0, config={k: str(v) for k, v in cfg.items()})
    print(json.dumps({k: v for k, v in out.items() if k != "config"}, indent=1))
    if cfg["output"]:
        Path(cfg["output"]).parent.mkdir(parents=True, exist_ok=True)
        Path(cfg["output"]).write_text(json.dumps(dict(out, route_list=[r.tolist() for r in routes])))


if __name__ == "__main__":
    main()
