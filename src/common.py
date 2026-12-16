"""Shared utilities for the DMVA reproduction scripts.

Paths, data loading/cleaning, the LightGBM learner, error decomposition (Eqs. 1-2),
AOA / adversarial validation flags, the local probe, calibration methods (Section 3.5)
and table writers.  Every section script imports from here.
"""
from __future__ import annotations

import csv
import json
import math
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# Windows: scikit-learn's KMeans (kNNDM step) asks joblib/loky for the number of physical
# cores; loky does this by launching `wmic`, which newer Windows versions no longer ship.
# It then prints a long subprocess traceback (harmless) and falls back to logical cores.
# Setting LOKY_MAX_CPU_COUNT skips that probe.
os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 1))
# Consoles with a non-UTF-8 code page (e.g. cp950) must not crash on symbols such as τ or →.
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(errors="replace")
    except (AttributeError, ValueError):
        pass

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "output"
FIG = OUT / "figures"
TAB = OUT / "tables"
CACHE = OUT / "cache"
for _p in (FIG, TAB, CACHE):
    _p.mkdir(parents=True, exist_ok=True)

QUICK = os.environ.get("DMVA_QUICK", "0") == "1"   # set by run_all.py --quick
N_JOBS = int(os.environ.get("DMVA_NJOBS", "2"))

SPLIT_DATE = pd.Timestamp("2023-04-11")          # Section 3.7: last 20% of date-sorted data
TAU, C_OBS, K_PROBE, W_RETRAIN, M_VAL = 0.20, 0.75, 30, 10, 10   # Algorithm 1 note

# ----------------------------------------------------------------------------- learner
LGB_PARAMS = dict(n_estimators=300, learning_rate=0.1, num_leaves=31,
                  min_child_samples=20, subsample_freq=0, verbose=-1)


def fit_lgb(X, y, seed=0, weight=None, **over):
    import lightgbm as lgb
    p = dict(LGB_PARAMS, random_state=seed, n_jobs=N_JOBS)
    p.update(over)
    m = lgb.LGBMRegressor(**p)
    m.fit(X, y, sample_weight=weight)
    return m


# ----------------------------------------------------------------------------- Taiwan data
TW_STATIONS = [  # the 26 station areas of Section 3.7 (same names as taiwan_shops_density.csv)
    "Taipei Station", "Nangang Station", "Banqiao Station", "Yilan Station", "Taitung Station",
    "Tainan Station", "Taichung Station", "Miaoli Station", "Keelung Station", "Zuoying Station",
    "Hsinchu Station", "Pingtung Station", "Hualien Station", "Songzhu Station", "Songshan Station",
    "Gangshan Station", "Kaohsiung Station", "Yingge Station", "Chiayi Station", "Taoyuan Station",
    "Changhua Station", "Yunlin Station", "Fu Jen University Station", "Daan Forest Park Station",
    "Wenxin Forest Park Station", "Central Park Station"]

# Hub coordinates that are wrong in the raw file (Supplementary S2: "corrections to hub
# coordinates"); replaced by the station locations and distances recomputed.
HUB_FIX = {
    "Keelung Station": (25.1320, 121.7400), "Yilan Station": (24.7545, 121.7581),
    "Hualien Station": (23.9930, 121.6013), "Taitung Station": (22.7932, 121.1236),
    "Pingtung Station": (22.6690, 120.4862), "Tainan Station": (22.9249, 120.2857),  # HSR Tainan
    "Miaoli Station": (24.6055, 120.8255),                                          # HSR Miaoli
}

TW_CAT = ["City", "District", "Station"]
TW_DENS = ["dens500", "dens1000", "dens1500"]
TW_OBJ = ["dist", "t_days", "land_area", "bldg_area", "floor", "bedrooms",
          "living_rooms", "parking", "age"]
FEATURE_SETS = {
    "F0": TW_CAT + TW_DENS + TW_OBJ,       # full feature set
    "F1": TW_DENS + TW_OBJ,                # no city / district / station identifiers
    "F2": [c for c in TW_OBJ],             # object-level features only
}


def _num(s):
    try:
        return float(str(s).replace(",", "").strip())
    except ValueError:
        return np.nan


def _first_int(s):
    s = str(s).replace("，", ",").split(",")[0].strip()
    try:
        return float(s)
    except ValueError:
        return np.nan


def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371.0088 * 2 * np.arcsin(np.sqrt(a))


def prepare_taiwan(force=False) -> pd.DataFrame:
    """Clean the actual-price registration file (Section 3.7) -> data/taiwan_housing_clean.csv.

    The four metro-only station areas carry an extra total-area column after `Floor`
    and no `Station Distance`; those rows are realigned and the distance recomputed.
    """
    out = DATA / "taiwan_housing_clean.csv"
    if out.exists() and not force:
        return load_taiwan()
    rows = []
    with open(DATA / "taiwan_housing_raw.csv", encoding="utf-8-sig") as fh:
        rd = csv.reader(fh)
        next(rd)
        for r in rd:
            if len(r) < 18:
                continue
            if r[13].strip().endswith("Station"):            # misaligned metro-only rows
                rec = dict(City=r[0], District=r[1], land=r[2], floor=r[3], bed=r[5],
                           liv=r[6], total=r[7], unit=r[8], park=r[9], main=r[10],
                           date=r[11], age=r[12], Station=r[13], slat=r[14], slon=r[15],
                           hlat=r[16], hlon=r[17], dist=None)
            else:
                rec = dict(City=r[0], District=r[1], land=r[2], floor=r[3], bed=r[4],
                           liv=r[5], total=r[6], unit=r[7], park=r[8], main=r[9],
                           date=r[10], age=r[11], Station=r[12], slat=r[13], slon=r[14],
                           hlat=r[15], hlon=r[16], dist=r[17])
            rows.append(rec)
    d = pd.DataFrame(rows)
    d["Station"] = d["Station"].str.strip()
    d["City"] = d["City"].str.strip()
    d["District"] = d["District"].str.strip()
    for c in ["land", "bed", "liv", "total", "unit", "park", "main", "slat", "slon", "hlat", "hlon", "dist"]:
        d[c] = d[c].map(_num)
    d["floor"] = d["floor"].map(_first_int)
    d["age"] = d["age"].map(_num)
    d["date"] = pd.to_datetime(d["date"], errors="coerce", format="%Y/%m/%d")
    for st, (la, lo) in HUB_FIX.items():
        m = d["Station"] == st
        d.loc[m, "slat"], d.loc[m, "slon"], d.loc[m, "dist"] = la, lo, np.nan
    miss = d["dist"].isna()
    d.loc[miss, "dist"] = haversine_km(d.loc[miss, "slat"], d.loc[miss, "slon"],
                                       d.loc[miss, "hlat"], d.loc[miss, "hlon"])
    n0 = len(d)
    keep = (d["date"] >= "2012-08-01") & (d["date"] <= "2026-05-31") & (d["unit"] >= 10000) \
        & (d["dist"] <= 10) & (d["land"] > 0) & (d["main"] > 0) & d["Station"].isin(TW_STATIONS)
    d = d[keep].copy()
    dens = pd.read_csv(DATA / "taiwan_shops_density.csv")
    dens.columns = ["Station", "dens500", "dens1000", "dens1500"]
    dens["Station"] = dens["Station"].str.strip()
    d = d.merge(dens, on="Station", how="left")
    d["parking"] = (d["park"].fillna(0) > 0).astype(int)
    d = d.rename(columns={"land": "land_area", "main": "bldg_area", "bed": "bedrooms",
                          "liv": "living_rooms", "unit": "y", "hlat": "lat", "hlon": "lon"})
    d["t_days"] = (d["date"] - pd.Timestamp("2012-08-01")).dt.days
    d = d.sort_values(["date", "Station"], kind="stable").reset_index(drop=True)
    cols = ["date", "City", "District", "Station", "lat", "lon", "y"] + TW_DENS + TW_OBJ
    d[cols].to_csv(out, index=False)
    print(f"  Taiwan: {n0:,} raw rows -> {len(d):,} after Section 3.7 filters; "
          f"{d.Station.nunique()} station areas")
    return load_taiwan()


def load_taiwan() -> pd.DataFrame:
    d = pd.read_csv(DATA / "taiwan_housing_clean.csv", parse_dates=["date"])
    for c in TW_CAT:
        d[c] = pd.Categorical(d[c])            # fixed categories: unseen groups -> "other" side
    return d


# ----------------------------------------------------------------------------- California data
CA_NUM = ["housing_median_age", "rooms_per_hh", "bedrooms_per_room", "persons_per_hh",
          "population", "households", "median_income"]
CA_FEATS = CA_NUM + ["ocean_proximity", "county"]


def _point_in_counties(lon, lat, gj):
    from matplotlib.path import Path as MPath
    out = np.array([None] * len(lon), dtype=object)
    pts = np.column_stack([lon, lat])
    for f in gj["features"]:
        name = f["properties"]["NAME"]
        geom = f["geometry"]
        polys = geom["coordinates"] if geom["type"] == "MultiPolygon" else [geom["coordinates"]]
        for poly in polys:
            m = MPath(np.asarray(poly[0])).contains_points(pts)
            out[m & (out == None)] = name  # noqa: E711
    return out


def prepare_california(force=False) -> pd.DataFrame:
    out = DATA / "california_clean.csv"
    if out.exists() and not force:
        return load_california()
    d = pd.read_csv(DATA / "california_housing.csv")
    n0 = len(d)
    d = d[(d.median_house_value < 500000) & d.total_bedrooms.notna()].copy()
    gj = json.load(open(DATA / "california_counties.geojson", encoding="utf-8"))
    d["county"] = _point_in_counties(d.longitude.values, d.latitude.values, gj)
    # coastal points just outside the generalised polygons -> nearest county centroid
    miss = d["county"].isna()
    if miss.any():
        cent = d[~miss].groupby("county")[["longitude", "latitude"]].mean()
        from scipy.spatial import cKDTree
        tr = cKDTree(cent.values)
        _, ix = tr.query(d.loc[miss, ["longitude", "latitude"]].values)
        d.loc[miss, "county"] = cent.index.values[ix]
    d["rooms_per_hh"] = d.total_rooms / d.households
    d["bedrooms_per_room"] = d.total_bedrooms / d.total_rooms
    d["persons_per_hh"] = d.population / d.households
    d = d.rename(columns={"median_house_value": "y"}).reset_index(drop=True)
    d.to_csv(out, index=False)
    print(f"  California: {n0:,} block groups -> {len(d):,}; "
          f"{(d.county.value_counts() >= 120).sum()} counties with >=120 block groups")
    return load_california()


def load_california():
    d = pd.read_csv(DATA / "california_clean.csv")
    d["ocean_proximity"] = pd.Categorical(d["ocean_proximity"])
    d["county"] = pd.Categorical(d["county"])
    return d


# ----------------------------------------------------------------------------- metrics
def r2(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    ss = ((y - y.mean()) ** 2).sum()
    return 1 - ((y - p) ** 2).sum() / ss if ss > 0 else np.nan


def mape(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    return float(np.mean(np.abs(p - y) / np.abs(y)))


def group_stats(y, p, y_train_mean):
    """Eqs. (1)-(2) for one held-out group + failure rule of Algorithm 1 line 4."""
    from scipy.stats import spearmanr
    y, p = np.asarray(y, float), np.asarray(p, float)
    e = (p - y) / y
    a = p - y
    mae = np.mean(np.abs(a))
    mae_lvl = np.mean(np.abs(a - a.mean()))
    R2 = r2(y, p)
    M = mape(y, p)
    M0 = mape(y, np.full_like(y, y_train_mean))
    rho = spearmanr(y, p).correlation if len(y) > 2 else np.nan
    return dict(n=len(y), bias=e.mean(), B=a.mean(), R2=R2, MAPE=M, MAPE0=M0,
                fail=bool((R2 <= 0) or (M >= M0)), mae_red=1 - mae_lvl / mae if mae > 0 else 0.0,
                spearman=rho, R2_oracle=r2(y, p - a.mean()), MAPE_oracle=mape(y, p - a.mean()))


def auroc(labels, scores):
    from sklearn.metrics import roc_auc_score
    labels = np.asarray(labels, int)
    if labels.min() == labels.max():
        return np.nan
    return float(roc_auc_score(labels, scores))


def boot_ci(x, stat=np.mean, B=10000, seed=0):
    rng = np.random.default_rng(seed)
    x = np.asarray(x, float)
    s = [stat(x[rng.integers(0, len(x), len(x))]) for _ in range(B)]
    return np.percentile(s, [2.5, 97.5])


def auroc_ci(labels, scores, B=2000, seed=0):
    rng = np.random.default_rng(seed)
    labels, scores = np.asarray(labels), np.asarray(scores)
    out = []
    for _ in range(B):
        ix = rng.integers(0, len(labels), len(labels))
        if labels[ix].min() != labels[ix].max():
            out.append(auroc(labels[ix], scores[ix]))
    return np.percentile(out, [2.5, 97.5])


# ----------------------------------------------------------------------------- label-free flags
def aoa_share(Xtr, Xte, weights=None, n_ref=5000, seed=0):
    """Area of applicability (Meyer & Pebesma 2021) with a k-d tree.

    Returns the share of Xte inside the AOA.  DI = NN distance to training data /
    mean pairwise training distance; threshold = upper whisker of cross-validated DI
    of n_ref reference points.
    """
    from scipy.spatial import cKDTree
    Xtr = np.asarray(Xtr, float)
    Xte = np.asarray(Xte, float)
    mu, sd = np.nanmean(Xtr, 0), np.nanstd(Xtr, 0)
    sd[sd == 0] = 1
    w = np.ones(Xtr.shape[1]) if weights is None else np.asarray(weights, float)
    w = w / (w.mean() if w.mean() > 0 else 1)
    Ztr = np.nan_to_num((Xtr - mu) / sd * w)
    Zte = np.nan_to_num((Xte - mu) / sd * w)
    rng = np.random.default_rng(seed)
    ref = Ztr[rng.choice(len(Ztr), min(n_ref, len(Ztr)), replace=False)]
    sub = ref[rng.choice(len(ref), min(1500, len(ref)), replace=False)]
    from scipy.spatial.distance import pdist
    dbar = float(np.mean(pdist(sub)))
    fold = rng.integers(0, 5, len(ref))
    di_ref = np.empty(len(ref))
    for f in range(5):
        tr = cKDTree(ref[fold != f])
        di_ref[fold == f] = tr.query(ref[fold == f])[0] / dbar
    q1, q3 = np.percentile(di_ref, [25, 75])
    thr = min(q3 + 1.5 * (q3 - q1), di_ref.max())
    tree = cKDTree(Ztr)                                   # O(n d log n) build
    di = tree.query(Zte)[0] / dbar
    return float(np.mean(di <= thr))


def adversarial_auc(Xtr, Xte, seed=0, cap=20000):
    import lightgbm as lgb
    from sklearn.model_selection import cross_val_predict
    rng = np.random.default_rng(seed)
    a = np.asarray(Xtr, float)
    b = np.asarray(Xte, float)
    a = a[rng.choice(len(a), min(cap, len(a)), replace=False)]
    b = b[rng.choice(len(b), min(cap, len(b)), replace=False)]
    X = np.vstack([a, b])
    z = np.r_[np.zeros(len(a)), np.ones(len(b))]
    clf = lgb.LGBMClassifier(n_estimators=100, num_leaves=15, verbose=-1, n_jobs=N_JOBS,
                             random_state=seed)
    p = cross_val_predict(clf, X, z, cv=3, method="predict_proba")[:, 1]
    return auroc(z, p)


# ----------------------------------------------------------------------------- probe / gate
def k_eff(k, rho):
    rho = max(rho, 0.0)
    return k / (1 + (k - 1) * rho)


def gate(bhat, tau=TAU, c=C_OBS, flag=False):
    if (abs(bhat) <= c * tau) and not flag:
        return "Release"
    if (abs(bhat) <= tau) and not flag:
        return "Observe"
    return "Calibrate"


def eb_factor(s_alpha2, sigma2, k):
    return s_alpha2 / (s_alpha2 + sigma2 / max(k, 1)) if k > 0 else 0.0


# ----------------------------------------------------------------------------- writers
def save_table(df: pd.DataFrame, name: str, title: str, note: str = ""):
    """Write CSV + Markdown for one table."""
    df.to_csv(TAB / f"{name}.csv", index=False, encoding="utf-8-sig")
    md = [f"**{title}**", "", df.to_markdown(index=False)]
    if note:
        md += ["", f"Note. {note}"]
    (TAB / f"{name}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"  wrote output/tables/{name}.csv / .md")


def save_fig(fig, name):
    fig.savefig(FIG / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    print(f"  wrote output/figures/{name}.png / .pdf")


def fmt_pct(x, nd=1):
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{100 * x:.{nd}f}%"


def fmt(x, nd=2):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "—"
    return f"{x:.{nd}f}".replace("-", "−")


class Timer:
    def __init__(self, label):
        self.label = label

    def __enter__(self):
        self.t = time.perf_counter()
        return self

    def __exit__(self, *a):
        self.dt = time.perf_counter() - self.t
        print(f"  [{self.label}] {self.dt:.1f}s")
