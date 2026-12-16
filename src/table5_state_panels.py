"""Table 5 (Section 4.8): DMVA on two non-housing US state panels (deployment unit = state).

Cigar (Baltagi & Levin 1992; 46 states, 1963-1992) and Produc (Munnell 1990; 48 states,
1970-1986), both from the R package plm (data/us_cigar.csv, data/us_produc.csv).
"""
import pickle
import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.model_selection import KFold

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
import common as C  # noqa: E402

TAUS = np.round(np.arange(0.10, 0.501, 0.05), 2)
PANELS = {
    "Cigar: cigarette sales per capita": dict(file="us_cigar.csv", unit="state", target="sales",
                                              feats=["price", "pop", "cpi", "ndi", "pimin"], split=85,
                                              years=(1963, 1992), yoff=1900),
    "Produc: gross state product": dict(file="us_produc.csv", unit="state", target="gsp",
                                        feats=["pcap", "pc", "emp", "unemp"], split=1983, years=(1970, 1986), yoff=0),
}
K = 10


def fit(X, y, w=None):
    return C.fit_lgb(X, y, weight=w, min_child_samples=10)


def select_tau(b, f):
    cost = [2 * ((np.abs(b) <= t) & f).sum() + ((np.abs(b) > t) & ~f).sum() for t in TAUS]
    return TAUS[int(np.argmin(cost))]


def run_panel(cfg):
    d = pd.read_csv(C.DATA / cfg["file"])
    d = d.sort_values([cfg["unit"], "year"]).reset_index(drop=True)
    X, y = d[cfg["feats"]], d[cfg["target"]].values.astype(float)
    u = d[cfg["unit"]].astype(str).values
    units = list(pd.unique(u))
    pre = (d["year"] < cfg["split"]).values
    out = dict(G=len(units), n=len(d))

    p = np.empty(len(d))
    for tr, te in KFold(5, shuffle=True, random_state=0).split(X):
        p[te] = fit(X.iloc[tr], y[tr]).predict(X.iloc[te])
    out["rand_r2"], out["rand_mape"] = C.r2(y, p), C.mape(y, p)

    t0 = time.perf_counter()                                     # ---- DMVA Phase A
    pfull = np.empty(len(d))
    pf = np.empty(len(d))
    rows = []
    for g in units:
        ig = u == g
        m = fit(X[~ig], y[~ig])
        pfull[ig] = m.predict(X[ig])
        imp = m.booster_.feature_importance("gain") + 1e-9
        mf = fit(X[~ig & pre], y[~ig & pre])
        pf[ig] = mf.predict(X[ig])
        s = C.group_stats(y[ig], pfull[ig], y[~ig].mean())
        s["aoa"] = C.aoa_share(X[~ig].values, X[ig].values, imp, n_ref=2000)
        s["unit"] = g
        rows.append(s)
    S = pd.DataFrame(rows).set_index("unit")
    res_pre = {g: y[(u == g) & pre] - pf[(u == g) & pre] for g in units}
    pb, lb, M = [], [], {m: [] for m in ("Uncalibrated", "Level shift", "EB shrinkage", "Weighted retraining")}
    for g in units:
        ig = u == g
        gpre, gpost = np.where(ig & pre)[0], np.where(ig & ~pre)[0]
        probe = gpre[-K:]
        yt = y[gpost]
        pb.append(np.mean((pf[probe] - y[probe]) / y[probe]))
        lb.append(np.mean((pf[gpost] - yt) / yt))
        oth = [h for h in units if h != g]
        s_a2 = np.var([res_pre[h].mean() for h in oth], ddof=1)
        sig2 = np.mean([res_pre[h].var() for h in oth])
        c_hat = np.mean(y[probe] - pf[probe])
        tr = np.r_[np.where(~ig & pre)[0], probe]
        w = np.r_[np.ones(len(tr) - len(probe)), np.full(len(probe), C.W_RETRAIN)]
        M["Uncalibrated"].append(C.mape(yt, pf[gpost]))
        M["Level shift"].append(C.mape(yt, pf[gpost] + c_hat))
        M["EB shrinkage"].append(C.mape(yt, pf[gpost] + C.eb_factor(s_a2, sig2, len(probe)) * c_hat))
        M["Weighted retraining"].append(C.mape(yt, fit(X.iloc[tr], y[tr], w).predict(X.iloc[gpost])))
    S["probe_bias"], S["later_bias"] = pb, lb
    for k, v in M.items():
        S[f"MAPE_{k}"] = v
    fail = S["fail"].values
    b = S["probe_bias"].values
    cal = ["Level shift", "EB shrinkage", "Weighted retraining"]
    Mm = S[[f"MAPE_{c}" for c in cal]].values
    corr = miss = fa = 0
    taus, chosen = [], []
    for i in range(len(units)):                                   # nested LOGO
        inn = np.arange(len(units)) != i
        t = select_tau(b[inn], fail[inn])
        taus.append(t)
        flag = abs(b[i]) > t
        corr += int(flag == fail[i])
        miss += int(fail[i] and not flag)
        fa += int(flag and not fail[i])
        chosen.append(cal[int(np.argmin(Mm[inn].mean(0)))])
    fit(X, y)                                                     # final model
    out["phaseA_time"] = time.perf_counter() - t0
    tau_mode = pd.Series(taus).mode().iloc[0]
    ch = pd.Series(chosen).value_counts()
    out.update(
        S=S, pooled_r2=C.r2(y, pfull), mean_r2=S["R2"].mean(), n_fail=int(fail.sum()),
        mae_red=S["mae_red"].median(), spearman=S["spearman"].median(), r_probe=pearsonr(b, S["later_bias"]).statistic,
        auroc_probe=C.auroc(fail, np.abs(b)), auroc_aoa=C.auroc(fail, 1 - S["aoa"].values),
        tau=tau_mode, gate=(corr, miss, fa), mape={k: np.mean(v) for k, v in M.items()},
        chosen=(ch.index[0], int(ch.iloc[0])), median_probe_fail=np.median(np.abs(b[fail])) if fail.any() else np.nan)
    return out


def main():
    res = {}
    for name, cfg in PANELS.items():
        with C.Timer(name):
            res[name] = run_panel(cfg)
    pickle.dump({k: {kk: vv for kk, vv in v.items() if kk != "S"} for k, v in res.items()},
                open(C.CACHE / "panel_results.pkl", "wb"))
    rows = {
        "Deployment units G / records n": lambda r, c: f"{r['G']} states / {r['n']:,}",
        "Years; split for LOGO + future": lambda r, c: f"{c['years'][0]}–{c['years'][1]}; {c['split'] + c['yoff']}",
        "Random 5-fold R² (MAPE)": lambda r, c: f"{C.fmt(r['rand_r2'])} ({C.fmt_pct(r['rand_mape'])})",
        "LOGO R²: pooled / mean of units": lambda r, c: f"{C.fmt(r['pooled_r2'])} / {C.fmt(r['mean_r2'])}",
        "Failing units (full-period LOGO)": lambda r, c: f"{r['n_fail']}/{r['G']}",
        "Median MAE reduction by oracle level correction": lambda r, c: C.fmt_pct(r["mae_red"]),
        "Median within-unit Spearman ρ": lambda r, c: C.fmt(r["spearman"]),
        "Probe vs later bias: r": lambda r, c: C.fmt(r["r_probe"]),
        "AUROC for failure: probe / AOA": lambda r, c: f"{C.fmt(r['auroc_probe'])} / {C.fmt(r['auroc_aoa'])}",
        "Gate at Phase-A τ: correct / missed / false alarm":
            lambda r, c: f"τ = {int(round(100 * r['tau']))}%: {r['gate'][0]} / {r['gate'][1]} / {r['gate'][2]}",
        "MAPE, k = 10: uncalibrated → level / EB / weighted":
            lambda r, c: f"{C.fmt_pct(r['mape']['Uncalibrated'])} → {C.fmt_pct(r['mape']['Level shift'])} / "
                         f"{C.fmt_pct(r['mape']['EB shrinkage'])} / {C.fmt_pct(r['mape']['Weighted retraining'])}",
        "Method selected in Phase A (nested LOGO)": lambda r, c: f"{r['chosen'][0]} ({r['chosen'][1]}/{r['G']})",
        "DMVA Phase A time (s)": lambda r, c: f"{r['phaseA_time']:.1f}",
    }
    tab = pd.DataFrame({"Metric": list(rows)})
    for name, cfg in PANELS.items():
        tab[name] = [f(res[name], cfg) for f in rows.values()]
    C.save_table(tab, "Table5_state_panels",
                 "Table 5. DMVA on two non-housing US state panels (deployment unit = state).",
                 "LightGBM (300 trees, 31 leaves, minimum leaf size 10). Failure: R²_g ≤ 0 or MAPE ≥ MAPE⁰_g under "
                 "full-period LOGO. Probe: the 10 most recent pre-split observations of the held-out state; calibration "
                 "MAPE is evaluated on the post-split years. Oracle level correction removes each state's mean error. "
                 "τ chosen by nested LOGO from 10%–50% (miss cost = 2 × false-alarm cost); the modal τ is shown. "
                 "Median |probe bias| of failing states: " +
                 ", ".join(f"{n.split(':')[0]} {C.fmt_pct(r['median_probe_fail'])}" for n, r in res.items()) + ".")
    for name, r in res.items():
        r["S"].round(4).to_csv(C.TAB / f"Table5_support_{name.split(':')[0].lower()}_by_state.csv")


if __name__ == "__main__":
    main()
