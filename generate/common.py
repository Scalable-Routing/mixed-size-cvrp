import pickle
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data"


def save(exp, k, xy, d, Q, B, depot, **meta):
    """Writes data/<exp>/instance_<k>.pkl in the layout of data/exp4 and returns its index row."""
    assert (d == np.round(d)).all()
    path = DATA / exp / f"instance_{k}.pkl"
    path.parent.mkdir(parents=True, exist_ok=True)
    customers = pd.DataFrame({"x": xy[:, 0], "y": xy[:, 1], "demand": d.astype(np.int64)})
    vehicles = pd.DataFrame({"cap": np.full(B, int(Q), np.int64)})
    with path.open("wb") as f:
        pickle.dump({"customers": customers, "vehicles": vehicles, "meta": dict(depot=[float(v) for v in depot], **meta)},
                    f, protocol=pickle.HIGHEST_PROTOCOL)
    return dict(instance=k, file=path.name, customers=len(d), vehicles=B, capacity=float(Q), **meta)


def index(exp, rows):
    pd.DataFrame(rows).to_csv(DATA / exp / "index.csv", index=False)
