import pickle
import shutil
from pathlib import Path

import pandas as pd

# Collects the 50 instances of the paper's real-data experiments from out/ into data/exp4/instance_<k>.pkl, with
# index.csv. Run after lazio.py, regions.py, seeds.py 1 2 and italy.py.
HERE = Path(__file__).resolve().parent
OUT, DEST = HERE / "out", HERE.parent / "data" / "exp4"
REGIONS = ("valle_d_aosta", "trentino_alto_adige", "lazio")
NAMES = {                         # name -> (demand, vehicle, placement)
    "all_local_trailer53_business": ("all_local", "trailer53", "business"),
    "manufacturing_trailer53_business": ("manufacturing", "trailer53", "business"),
    "olist_cargo_bike_random": ("olist", "cargo_bike", "random"),
    "wholesale_box26_business": ("wholesale", "box26", "business"),
    "wholesale_box26_random": ("wholesale", "box26", "random"),
}

jobs = [(r, n, s, Path(r if s == 0 else f"seed{s}/{r}") / f"{r}_{n}.pkl")
        for r in REGIONS for n in NAMES for s in (0, 1, 2)]
jobs += [("italy", n, 0, Path("italy") / f"italy_{n}.pkl") for n in NAMES]
DEST.mkdir(parents=True, exist_ok=True)
rows = []
for k, (region, name, seed, src) in enumerate(jobs, 1):
    shutil.copyfile(OUT / src, DEST / f"instance_{k}.pkl")
    z = pickle.load((OUT / src).open("rb"))
    rows.append(dict(instance=k, file=f"instance_{k}.pkl", region=region, customers=len(z["customers"]),
                     demand=NAMES[name][0], vehicle=NAMES[name][1], placement=NAMES[name][2], seed=seed,
                     vehicles=len(z["vehicles"]), capacity=float(z["vehicles"].cap.iloc[0]), source=str(src)))
    print(f"instance_{k}: {src}", flush=True)
pd.DataFrame(rows).to_csv(DEST / "index.csv", index=False)
