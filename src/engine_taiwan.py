"""Taiwan engine: all learner fits shared by Tables 1-4 (cached in output/cache/tw_engine.pkl).

* Table 2 validation designs (random, location-grouped, spatial-block, temporal, rolling
  origin, leave-one-city-out, LOGO, LOGO + future), two seeds.
* Full-period LOGO per station area -> failure set, error decomposition (Eqs. 1-2),
  AOA share and adversarial-validation AUC (Section 4.3).
* LOGO + future per station area -> probe bias (30 most recent pre-split labels),
  post-split bias, pre-split residuals for EB shrinkage, F3 (log target) predictions.
"""
import pickle
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
import common as C  # noqa: E402

CACHE_FILE = C.CACHE / "tw_engine.pkl"


def _oof(d, X, y, splits, seed):
    p = np.full(len(d), np.nan)
    for tr, te in splits:
        m = C.fit_lgb(X.iloc[tr], y[tr], seed=seed)
        p[te] = m.predict(X.iloc[te])
    return p


def group_folds(groups, k, seed):
    """Random assignment of whole groups to k folds (equivalent to shuffled GroupKFold)."""
    u, inv = np.unique(groups, return_inverse=True)
    f = np.random.default_rng(seed).integers(0, k, len(u))[inv]
    return [(np.where(f != i)[0], np.where(f == i)[0]) for i in range(k)]


def run(force=False):
    if CACHE_FILE.exists() and not force:
        return pickle.load(open(CACHE_FILE, "rb"))
    d = C.load_taiwan()
    n = len(d)
    X = d[C.FEATURE_SETS["F0"]]
    y = d["y"].values
    test = np.arange(n) >= n - round(0.2 * n)          # final 20% of date-sorted data
    pre = (d["date"] < C.SPLIT_DATE).values
    stations = list(d["Station"].cat.categories)
    st = d["Station"].astype(str).values
    seeds = [0] if C.QUICK else [0, 1]
    out = dict(n=n, test=test, pre=pre, station=st, y=y, seeds=seeds, designs={})

    # ------------------------------------------------------------------ Table 2 designs
    loc = (d["lat"].round(4).astype(str) + "_" + d["lon"].round(4).astype(str)).values
    blk = ((d["lat"] // 0.009).astype(int).astype(str) + "_" +
           (d["lon"] // 0.0099).astype(int).astype(str)).values        # ~1 km blocks
    for seed in seeds:
        P = {}
        with C.Timer(f"TW random 5-fold s{seed}"):
            P["Random five-fold"] = _oof(d, X, y, KFold(5, shuffle=True, random_state=seed).split(X), seed)
        with C.Timer(f"TW location-grouped s{seed}"):
            P["Location-grouped five-fold"] = _oof(d, X, y, group_folds(loc, 5, seed), seed)
        with C.Timer(f"TW spatial-block s{seed}"):
            P["Spatial-block five-fold"] = _oof(d, X, y, group_folds(blk, 5, seed), seed)
        with C.Timer(f"TW temporal holdout s{seed}"):
            P["Temporal holdout (final 20%)"] = _oof(d, X, y, [(np.where(~test)[0], np.where(test)[0])], seed)
        with C.Timer(f"TW rolling origin s{seed}"):
            sp = []
            for yr in range(2018, 2027):
                o0, o1 = pd.Timestamp(f"{yr}-01-01"), pd.Timestamp(f"{yr + 1}-01-01")
                sp.append((np.where(d["date"] < o0)[0], np.where((d["date"] >= o0) & (d["date"] < o1))[0]))
            P["Rolling origin (2018–2026)"] = _oof(d, X, y, sp, seed)
        with C.Timer(f"TW leave-one-city-out s{seed}"):
            city = d["City"].astype(str).values
            P["Leave-one-city-out"] = _oof(d, X, y, [(np.where(city != c)[0], np.where(city == c)[0])
                                                     for c in np.unique(city)], seed)
        with C.Timer(f"TW LOGO full period s{seed}"):
            P["Leave-one-group-out (station area / county)"] = _oof(
                d, X, y, [(np.where(st != g)[0], np.where(st == g)[0]) for g in stations], seed)
        with C.Timer(f"TW LOGO + future s{seed}"):
            pf = np.full(n, np.nan)
            pf3 = np.full(n, np.nan)
            imp = {}
            for g in stations:
                tr = np.where((st != g) & pre)[0]
                te = np.where(st == g)[0]
                m = C.fit_lgb(X.iloc[tr], y[tr], seed=seed)
                pf[te] = m.predict(X.iloc[te])
                if seed == seeds[0]:
                    imp[g] = dict(zip(X.columns, m.booster_.feature_importance("gain")))
                    m3 = C.fit_lgb(X.iloc[tr], np.log(y[tr]), seed=seed)        # F3: log target
                    pf3[te] = np.exp(m3.predict(X.iloc[te]))
            P["Leave-one-group-out + future period"] = pf
            if seed == seeds[0]:
                out["logo_future"], out["f3_future"], out["imp_future"] = pf, pf3, imp
        out["designs"][seed] = P

    # ------------------------------------------------------------------ per-station audit
    p_full = out["designs"][seeds[0]]["Leave-one-group-out (station area / county)"]
    num = C.TW_DENS + C.TW_OBJ
    rows = []
    with C.Timer("TW per-station decomposition, AOA, adversarial"):
        for g in stations:
            ig, ir = st == g, st != g
            s = C.group_stats(y[ig], p_full[ig], y[ir].mean())
            imp = out["imp_future"][g]
            w = np.array([imp.get(c, 0.0) for c in num]) + 1e-9
            s["aoa"] = C.aoa_share(d.loc[ir, num].values, d.loc[ig, num].values, w)
            # adversarial validation on object-level features (station-level density is constant
            # within a station and would separate every held-out station perfectly)
            s["adv_auc"] = C.adversarial_auc(d.loc[ir, C.TW_OBJ].values, d.loc[ig, C.TW_OBJ].values)
            s["r_out"] = float(np.mean(y[ig] > np.percentile(y[ir], 99)))
            # LOGO + future: probe and post-split quantities
            pf = out["logo_future"]
            gpre = np.where(ig & pre)[0]
            gpost = np.where(ig & ~pre)[0]
            probe = gpre[-C.K_PROBE:]                  # 30 most recent pre-split labels (date-sorted)
            e_probe = (pf[probe] - y[probe]) / y[probe]
            ytr_pre = y[ir & pre]
            sp = C.group_stats(y[gpost], pf[gpost], ytr_pre.mean())
            s.update(station=g, n_pre=len(gpre), n_post=len(gpost), probe_bias=e_probe.mean(),
                     probe_sd=e_probe.std(ddof=1), post_bias=sp["bias"], post_R2=sp["R2"],
                     post_MAPE=sp["MAPE"], post_fail=sp["fail"],
                     probe_aoa=C.aoa_share(d.loc[ir & pre, num].values, d.loc[probe, num].values, w),
                     probe_r_out=float(np.mean(y[probe] > np.percentile(ytr_pre, 99))))
            rows.append(s)
    out["stations"] = pd.DataFrame(rows).set_index("station")
    pickle.dump(out, open(CACHE_FILE, "wb"))
    return out


if __name__ == "__main__":
    r = run(force=True)
    print(r["stations"][["n", "R2", "MAPE", "fail", "bias", "aoa", "adv_auc", "probe_bias", "post_bias"]])
