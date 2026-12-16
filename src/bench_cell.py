"""One benchmark cell for Section 4.9 (run as a fresh process; prints one JSON line).

usage: python bench_cell.py --proc {random,block,logo,phaseA,phaseB} --n N --G G
                            [--learner lgb|rf] [--taiwan]
"""
import argparse
import json
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
import common as C  # noqa: E402

FITS = {"n": 0}


def friedman1(x):
    return 10 * np.sin(np.pi * x[:, 0] * x[:, 1]) + 20 * (x[:, 2] - 0.5) ** 2 + 10 * x[:, 3] + 5 * x[:, 4]


def synth(n, G, seed=0):
    """Eq. (3): 10 features, Friedman #1 mechanism, group intercepts sigma_a = 1.3 SD(f),
    Dirichlet group sizes, group mean shift of the inputs, spatial coordinates in km."""
    rng = np.random.default_rng(seed)
    sizes = rng.multinomial(n - 60 * G, rng.dirichlet(np.full(G, 2.0))) + 60
    g = np.repeat(np.arange(G), sizes)
    shift = rng.normal(0, 0.5, (G, 10))
    x = rng.uniform(0, 1, (n, 10)) + shift[g]
    f = friedman1(x)
    sf = f.std()
    alpha = rng.normal(0, 1.3 * sf, G)
    y = f + alpha[g] + rng.normal(0, 0.5 * sf, n)
    y = y - y.min() + 2 * sf                                     # positive targets for relative errors
    cen = rng.uniform(0, 200, (G, 2))
    xy = cen[g] + rng.normal(0, 5, (n, 2))
    X = pd.DataFrame(x, columns=[f"x{i}" for i in range(10)])
    return X, y, g, xy


class Learner:
    def __init__(self, kind):
        self.kind = kind

    def fit(self, X, y, w=None):
        FITS["n"] += 1
        if self.kind == "rf":
            from sklearn.ensemble import RandomForestRegressor
            m = RandomForestRegressor(n_estimators=200, min_samples_leaf=5, max_features=0.5, n_jobs=C.N_JOBS,
                                      random_state=0)
            m.fit(X, y, sample_weight=w)
            m.importance = m.feature_importances_
        else:
            m = C.fit_lgb(X, y, weight=w)
            m.importance = m.booster_.feature_importance("gain")
        return m


def num_matrix(X):
    return X.select_dtypes(include=[np.number]).values


def peak_rss_mb():
    """Peak resident memory of this process in MB on Windows, Linux and macOS."""
    if sys.platform == "win32":
        import psutil                                   # ships with Anaconda
        return psutil.Process().memory_info().peak_wset / 2 ** 20
    if sys.platform.startswith("linux"):
        # VmHWM belongs to this process image; ru_maxrss would inherit the parent's peak
        with open("/proc/self/status") as fh:
            return next(int(l.split()[1]) for l in fh if l.startswith("VmHWM")) / 1024
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20   # macOS: bytes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--proc", required=True)
    ap.add_argument("--n", type=int, default=10000)
    ap.add_argument("--G", type=int, default=26)
    ap.add_argument("--learner", default="lgb")
    ap.add_argument("--taiwan", action="store_true")
    a, _ = ap.parse_known_args()
    L = Learner(a.learner)
    if a.taiwan:
        d = C.load_taiwan()
        X = d[C.FEATURE_SETS["F0"]]
        y = d["y"].values
        g = d["Station"].cat.codes.values
        xy = np.column_stack([d["lon"].values * 101.9, d["lat"].values * 110.57])
        pre = (d["date"] < C.SPLIT_DATE).values
        order = np.arange(len(y))                                # already date-sorted
        blk_km = 1.0
    else:
        X, y, g, xy = synth(a.n, a.G)
        pre = np.ones(len(y), bool)
        order = np.random.default_rng(1).permutation(len(y))     # "most recent" = random order
        blk_km = 10.0
    n, G = len(y), len(np.unique(g))
    num = num_matrix(X)
    steps = {"A1 LOGO fits": 0.0, "A2 AOA": 0.0, "A3 calibration": 0.0, "A2 decomposition, A4, final fit": 0.0}
    t0 = time.perf_counter()

    def logo_pred(gid, future):
        tr = np.where((g != gid) & pre)[0] if future else np.where(g != gid)[0]
        te = np.where(g == gid)[0]
        m = L.fit(X.iloc[tr], y[tr])
        return m, tr, te, m.predict(X.iloc[te])

    if a.proc in ("random", "block"):
        if a.proc == "random":
            fold = np.random.default_rng(0).integers(0, 5, n)
        else:
            blk = (np.floor(xy[:, 0] / blk_km).astype(int) * 100000 + np.floor(xy[:, 1] / blk_km).astype(int))
            u, inv = np.unique(blk, return_inverse=True)
            fold = np.random.default_rng(0).integers(0, 5, len(u))[inv]
        for f in range(5):
            m = L.fit(X[fold != f], y[fold != f])
            m.predict(X[fold == f])
    elif a.proc == "logo":
        for gid in np.unique(g):
            logo_pred(gid, False)
    elif a.proc == "phaseA":
        groups = np.unique(g)
        res = {}
        for gid in groups:
            s = time.perf_counter()
            m, tr, te, p = logo_pred(gid, a.taiwan)
            steps["A1 LOGO fits"] += time.perf_counter() - s
            s = time.perf_counter()
            yy = y[te]
            e = (p - yy) / yy
            res[gid] = (yy - p)
            C.group_stats(yy, p, y[tr].mean())
            steps["A2 decomposition, A4, final fit"] += time.perf_counter() - s
            s = time.perf_counter()
            C.aoa_share(num[tr], num[te], np.asarray(m.importance, float)[:num.shape[1]] + 1e-9)
            steps["A2 AOA"] += time.perf_counter() - s
            s = time.perf_counter()
            gi = te[np.argsort(order[te])]
            probe = (gi[pre[gi]] if a.taiwan else gi)[-C.K_PROBE:]
            ev = np.setdiff1d(te, probe)
            if len(probe) == 0 or len(ev) == 0:
                steps["A3 calibration"] += time.perf_counter() - s
                continue
            pp = m.predict(X.iloc[probe])
            c_hat = np.mean(y[probe] - pp)
            pe = m.predict(X.iloc[ev])
            C.mape(y[ev], pe + c_hat)                                          # level shift
            C.mape(y[ev], pe + 0.9 * c_hat)                                    # EB shrinkage
            tr2 = np.r_[tr, probe]
            w = np.r_[np.ones(len(tr)), np.full(len(probe), C.W_RETRAIN)]
            C.mape(y[ev], L.fit(X.iloc[tr2], y[tr2], w).predict(X.iloc[ev]))  # weighted retraining
            steps["A3 calibration"] += time.perf_counter() - s
        s = time.perf_counter()
        sw = np.median([np.std(v / y[g == k]) for k, v in res.items()])
        int(np.ceil((1.645 * sw / 0.10) ** 2))                                 # A4 k_min
        L.fit(X, y)                                                            # final model
        steps["A2 decomposition, A4, final fit"] += time.perf_counter() - s
    elif a.proc == "phaseB":
        h = (pd.Series(g).map(dict(enumerate(d["Station"].cat.categories))).values == "Yilan Station") if a.taiwan \
            else (g == np.bincount(g).argsort()[len(np.unique(g)) // 2])
        src = np.where(~h & pre)[0] if a.taiwan else np.where(~h)[0]
        f_hat = L.fit(X.iloc[src], y[src])                                     # frozen in Phase A
        from scipy.spatial import cKDTree
        mu, sd = num[src].mean(0), num[src].std(0) + 1e-12
        tree = cKDTree((num[src] - mu) / sd)                                   # prebuilt AOA index
        hi = np.where(h)[0]
        hi = hi[np.argsort(order[hi])]
        probe = (hi[pre[hi]] if a.taiwan else hi)[-C.K_PROBE:]
        val = (hi[~pre[hi]] if a.taiwan else np.setdiff1d(hi, probe))[:C.M_VAL]
        FITS["n"] = 0
        t0 = time.perf_counter()
        s = time.perf_counter()
        b = np.mean((f_hat.predict(X.iloc[probe]) - y[probe]) / y[probe])     # B3 probe bias
        tree.query((num[probe] - mu) / sd)                                     # B2 AOA of probe
        C.gate(b)                                                              # B4
        steps["gate"] = time.perf_counter() - s
        tr2 = np.r_[src, probe]
        w = np.r_[np.ones(len(src)), np.full(len(probe), C.W_RETRAIN)]
        f_h = L.fit(X.iloc[tr2], y[tr2], w)                                    # B5 weighted retraining
        np.mean((f_h.predict(X.iloc[val]) - y[val]) / y[val])                  # B6 validation
    wall = time.perf_counter() - t0
    rss = peak_rss_mb()
    print(json.dumps(dict(proc=a.proc, learner=a.learner, taiwan=a.taiwan, n=n, G=G, time=wall,
                          fits=FITS["n"], rss_mb=rss, steps=steps)))


if __name__ == "__main__":
    main()
