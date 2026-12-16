"""Table 4 (Section 4.7): summary of robustness and sensitivity analyses.

Taiwan rows: Phase B gate, spatially explicit features, split date, calibration weight w,
failure definition, probe threshold tau.  California rows (from engine_california):
nested selection, probe design / k_eff, kNNDM, second learner.
"""
import pickle
import sys

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
import common as C  # noqa: E402
import engine_california  # noqa: E402
import engine_taiwan  # noqa: E402
import table3_calibration  # noqa: E402

CACHE_FILE = C.CACHE / "table4_extra.pkl"


def km_xy(d):
    return np.column_stack([d["lon"].values * 111.32 * np.cos(np.radians(23.7)), d["lat"].values * 110.57])


def morans_i(xy, r, k=10, n=20000, seed=0):
    rng = np.random.default_rng(seed)
    ix = rng.choice(len(r), min(n, len(r)), replace=False)
    P, z = xy[ix], r[ix] - r[ix].mean()
    nb = cKDTree(P).query(P, k=k + 1)[1][:, 1:]
    return float((z * z[nb].mean(1)).sum() / (z ** 2).sum())


def within_station_resid(y, p, st):
    r = (y - p).astype(float)
    s = pd.Series(r).groupby(st).transform("mean").values
    return r - s


# ------------------------------------------------------------------ spatial-feature variants
def spatial_variant(d, X0, y, st, xy, kind, seeds=(0,)):
    def feats(tr_idx, te_idx):
        Xtr, Xte = X0.iloc[tr_idx].copy(), X0.iloc[te_idx].copy()
        if kind == "XY":
            Xtr["sx"], Xtr["sy"] = xy[tr_idx, 0], xy[tr_idx, 1]
            Xte["sx"], Xte["sy"] = xy[te_idx, 0], xy[te_idx, 1]
        elif kind == "Oblique coordinates":
            for j, ang in enumerate(np.linspace(0, np.pi, 6, endpoint=False)):
                Xtr[f"oc{j}"] = xy[tr_idx] @ [np.cos(ang), np.sin(ang)]
                Xte[f"oc{j}"] = xy[te_idx] @ [np.cos(ang), np.sin(ang)]
        elif kind == "Spatial lag":
            tree = cKDTree(xy[tr_idx])
            nb_tr = tree.query(xy[tr_idx], k=11)[1][:, 1:]
            nb_te = tree.query(xy[te_idx], k=10)[1]
            Xtr["lag"] = y[tr_idx][nb_tr].mean(1)
            Xte["lag"] = y[tr_idx][nb_te].mean(1)
        return Xtr, Xte

    n = len(y)
    p_rand = np.empty(n)
    fold = np.random.default_rng(0).integers(0, 5, n)
    for f in range(5):
        tr, te = np.where(fold != f)[0], np.where(fold == f)[0]
        a, b = feats(tr, te)
        p_rand[te] = C.fit_lgb(a, y[tr]).predict(b)
    fails = 0
    for g in np.unique(st):
        tr, te = np.where(st != g)[0], np.where(st == g)[0]
        a, b = feats(tr, te)
        p = C.fit_lgb(a, y[tr]).predict(b)
        fails += C.group_stats(y[te], p, y[tr].mean())["fail"]
    return morans_i(xy, within_station_resid(y, p_rand, st)), int(fails)


def split_date_run(d, X, y, st, split, w=C.W_RETRAIN, k=30):
    pre = (d["date"] < split).values
    stations = np.unique(st)
    pf = np.full(len(y), np.nan)
    for g in stations:
        tr, te = np.where((st != g) & pre)[0], np.where(st == g)[0]
        if len(te) == 0:
            continue
        pf[te] = C.fit_lgb(X.iloc[tr], y[tr]).predict(X.iloc[te])
    res_pre = {g: y[(st == g) & pre] - pf[(st == g) & pre] for g in stations}
    out = []
    for g in stations:
        ig = st == g
        gpre, gpost = np.where(ig & pre)[0], np.where(ig & ~pre)[0]
        if len(gpre) < 5 or len(gpost) < 5:
            continue
        probe = gpre[-k:]
        yt = y[gpost]
        others = [h for h in stations if h != g and len(res_pre[h]) > 1]
        s_a2 = np.var([res_pre[h].mean() for h in others], ddof=1)
        sig2 = np.mean([res_pre[h].var() for h in others])
        c_hat = np.mean(y[probe] - pf[probe])
        tr = np.r_[np.where(~ig & pre)[0], probe]
        wt = np.r_[np.ones(len(tr) - len(probe)), np.full(len(probe), w)]
        pw = C.fit_lgb(X.iloc[tr], y[tr], weight=wt).predict(X.iloc[gpost])
        out.append(dict(station=g, probe_bias=np.mean((pf[probe] - y[probe]) / y[probe]),
                        post_bias=np.mean((pf[gpost] - yt) / yt),
                        **{"Level shift": C.mape(yt, pf[gpost] + c_hat),
                           "EB shrinkage": C.mape(yt, pf[gpost] + C.eb_factor(s_a2, sig2, len(probe)) * c_hat),
                           "Weighted retraining": C.mape(yt, pw)}))
    return pd.DataFrame(out)


def weight_sweep(d, X, y, st, pre, ws, k=30):
    out = {}
    for w in ws:
        m = []
        for g in np.unique(st):
            ig = st == g
            gpre, gpost = np.where(ig & pre)[0], np.where(ig & ~pre)[0]
            probe = gpre[-k:]
            tr = np.r_[np.where(~ig & pre)[0], probe]
            wt = np.r_[np.ones(len(tr) - len(probe)), np.full(len(probe), w)]
            m.append(C.mape(y[gpost], C.fit_lgb(X.iloc[tr], y[tr], weight=wt).predict(X.iloc[gpost])))
        out[w] = float(np.mean(m))
        print(f"    w = {w}: MAPE {100 * out[w]:.2f}%")
    return out


def run_extra(force=False):
    if CACHE_FILE.exists() and not force:
        return pickle.load(open(CACHE_FILE, "rb"))
    d = C.load_taiwan()
    X = d[C.FEATURE_SETS["F0"]]
    y, st = d["y"].values, d["Station"].astype(str).values
    pre = (d["date"] < C.SPLIT_DATE).values
    xy = km_xy(d)
    eng = engine_taiwan.run()
    out = {}
    p_rand = eng["designs"][eng["seeds"][0]]["Random five-fold"]
    out["moran_base"] = morans_i(xy, within_station_resid(y, p_rand, st))
    out["spatial"] = {}
    kinds = ["XY"] if C.QUICK else ["XY", "Oblique coordinates", "Spatial lag"]
    for kind in kinds:
        with C.Timer(f"T4 spatial features: {kind}"):
            out["spatial"][kind] = spatial_variant(d, X, y, st, xy, kind)
    out["split"] = {}
    dates = ["2022-04-11", "2023-04-11"] if C.QUICK else ["2021-04-11", "2022-04-11", "2023-04-11", "2024-04-11"]
    for sd in dates:
        with C.Timer(f"T4 split date {sd}"):
            out["split"][sd] = split_date_run(d, X, y, st, pd.Timestamp(sd))
    ws = [1, 100] if C.QUICK else [1, 3, 30, 100]
    with C.Timer("T4 weight sweep"):
        out["w"] = weight_sweep(d, X, y, st, pre, ws)
    pickle.dump(out, open(CACHE_FILE, "wb"))
    return out


def main():
    eng = engine_taiwan.run()
    ca = engine_california.run()
    t3 = table3_calibration.run()
    ex = run_extra()
    S = eng["stations"]
    fail = S["fail"].values
    rows = []

    # 1 gate
    flag = (S["probe_aoa"] < 0.90) | (S["probe_r_out"] > 0.20)
    dec = [C.gate(b, flag=f) for b, f in zip(S["probe_bias"], flag)]
    cal = np.array([x == "Calibrate" for x in dec])
    miss, fa = int((~cal & fail).sum()), int((cal & ~fail).sum())
    unc = t3[(t3.method == "Level shift") & (t3.k == 0)].set_index("station")["MAPE"].reindex(S.index)
    wr = t3[(t3.method == "Weighted retraining (w = 10)") & (t3.k == 30)].set_index("station")["MAPE"].reindex(S.index)
    better = (wr < unc)[cal & (~fail | flag.values)]
    rows.append(["Deployment gate (Phase B, τ = 20%, k = 30)", "Taiwan",
                 f"{miss} missed failures; {fa} false alarms and {int(flag.sum())} B2-flagged station areas; "
                 f"{int(better.sum())}/{len(better)} false-alarm/B2 areas with lower MAPE after calibration; "
                 f"correct {int((cal == fail).sum())}/{len(S)}",
                 "No missed failures; 4 false alarms and 3 B2-flagged station areas, all with lower MAPE after calibration",
                 "S8.6"])
    # 2 spatial features
    sp = ex["spatial"]
    rows.append(["Spatially explicit features (XY, oblique coordinates, spatial lags)", "Taiwan",
                 f"Residual Moran's I {ex['moran_base']:.3f} → " +
                 ", ".join(f"{v[0]:.3f} ({k})" for k, v in sp.items()) +
                 f"; failing station areas {min(v[1] for v in sp.values())}–{max(v[1] for v in sp.values())}",
                 "Residual Moran's I falls from 0.166 to 0.038–0.108, but 10–15 station areas still fail", "Table S3c"])
    # 3 split date
    drift, best = [], []
    for sd, df in ex["split"].items():
        drift.append((sd[:4], 100 * (df["post_bias"] - df["probe_bias"]).mean()))
        best.append(df[["Level shift", "EB shrinkage", "Weighted retraining"]].mean().idxmin())
    rows.append([f"Split date ({drift[0][0]}–{drift[-1][0]})", "Taiwan",
                 "Mean post-split minus probe bias: " + ", ".join(f"{y_}: {v:+.1f} pp" for y_, v in drift) +
                 "; best method by date: " + ", ".join(best),
                 "Mean post-split minus probe bias from −15.3 to +0.6 pp; weighted retraining best at all four dates",
                 "Table S8a"])
    # 4 weight
    wm = dict(ex["w"])
    wm[10] = float(wr.mean())
    rows.append(["Calibration weight w (1–100)", "Taiwan",
                 "MAPE " + ", ".join(f"{100 * wm[w]:.1f}% (w = {w})" for w in sorted(wm)),
                 "MAPE 21.7% (w = 1) to 19.7% (w ≥ 10); differences below 0.1 pp for w ≥ 10", "S8.6"])
    # 5 failure definitions
    defs = {"main (R² ≤ 0 or MAPE ≥ MAPE⁰)": lambda s: s["fail"], "R² ≤ 0": lambda s: s["R2"] <= 0,
            "R² ≤ 0.10": lambda s: s["R2"] <= 0.10, "R² ≤ 0.25": lambda s: s["R2"] <= 0.25,
            "|bias| > 10%": lambda s: s["bias"].abs() > 0.10, "|bias| > 20%": lambda s: s["bias"].abs() > 0.20,
            "|bias| > 30%": lambda s: s["bias"].abs() > 0.30, "MAPE only": lambda s: s["MAPE"] >= s["MAPE0"]}
    cs = ca["stations"]
    txt, aucs = [], []
    for name, fn in defs.items():
        ft, fc = fn(S).astype(bool), fn(cs).astype(bool)
        a = C.auroc(ft, S["probe_bias"].abs())
        aucs.append((name, a))
        txt.append(f"{name}: {int(ft.sum())}/{len(S)}, {int(fc.sum())}/{len(cs)}, AUROC {C.fmt(a)}")
    rows.append(["Failure definition (R² ≤ 0, 0.10, 0.25; |bias| > 10%–30%; MAPE only)", "Taiwan, California",
                 "; ".join(txt),
                 "R² ≤ 0 alone gives the main failure sets (14/26, 17/29); Taiwan probe AUROC 0.91–0.98 for R²- and "
                 "bias-based definitions (0.80 under the MAPE-only criterion)", "Table S8b"])
    # 6 tau
    tt = []
    for t in (0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40):
        tt.append(f"τ = {int(100 * t)}%: {int(((S['probe_bias'].abs() <= t) & S['fail']).sum())} missed")
    rows.append(["Probe threshold τ (10%–40%)", "Taiwan", "; ".join(tt),
                 "No missed failures for τ ≤ 25%; 3–6 missed for τ ≥ 30%", "Table S14d"])
    # California rows
    ne = ca["nested"]
    meth = {}
    for n_ in ne:
        for k, v in n_["method_counts"].items():
            meth[k] = meth.get(k, 0) + v
    rows.append(["Nested selection of τ and calibration method", "California",
                 f"Gate accuracy {min(n_['nested_correct'] for n_ in ne)}–{max(n_['nested_correct'] for n_ in ne)}/"
                 f"{len(cs)} (nested) vs {min(n_['nonnested_correct'] for n_ in ne)}–"
                 f"{max(n_['nonnested_correct'] for n_ in ne)}/{len(cs)} (non-nested); methods chosen over outer folds "
                 f"(two draws): " + ", ".join(f"{k} {v}" for k, v in meth.items()),
                 "Gate accuracy 23–24/29 (nested) vs 26/29 (non-nested); weighted retraining chosen in all 29 outer folds",
                 "Table S10a"])
    pdg = ca["probe_design"]
    rows.append(["Probe design and effective sample size", "California",
                 "; ".join(f"{k}: k_eff {v['keff']:.1f}, n {v['n']:.0f}, miss rate {C.fmt_pct(v['miss'])}" for k, v in pdg.items()),
                 "Realized k_eff 33.2 (random 30) vs 6.8 (one spatial cluster); miss rate 6.6% vs 12.7%; "
                 "k_eff-driven design 8.3%", "Table S10b"])
    kn = ca["knndm"]
    rows.append(["kNNDM cross-validation", "California",
                 f"Mean MAPE {C.fmt_pct(kn['mean_est'])} vs actual {C.fmt_pct(kn['mean_actual'])}; Spearman ρ with "
                 f"county MAPE {C.fmt(kn['spearman'])}; AUROC for failure {C.fmt(kn['auroc'])}",
                 "Mean MAPE 24.6% vs actual 32.7%; Spearman ρ with county MAPE −0.05; AUROC for failure 0.52",
                 "Table S10c"])
    rf = ca["rf_stations"]
    shared = int((rf["fail"] & cs["fail"]).sum())
    rf_auc = [C.auroc(rf["fail"], rf[f"probe_bias_k{k}_d{d_}"].abs()) for k in (10, 30) for d_ in (0, 1)]
    rf_best = pd.Series({m: rf[[f"MAPE_{m}_k30_d{d_}" for d_ in (0, 1)]].values.mean()
                         for m in ("Level shift", "EB shrinkage", "Weighted retraining")}).idxmin()
    rows.append(["Second learner (random forest)", "California",
                 f"Failing counties {int(cs['fail'].sum())} → {int(rf['fail'].sum())} ({shared} shared); probe AUROC "
                 f"{C.fmt(np.nanmin(rf_auc))}–{C.fmt(np.nanmax(rf_auc))}; {rf_best} best for this learner",
                 "Failing counties 17 → 5 (2 shared); probe AUROC 0.88–0.93; EB shrinkage best for this learner",
                 "Table S10d"])
    df = pd.DataFrame(rows, columns=["Analysis", "Case", "Key result (this run)", "Key result (paper)", "Details"])
    C.save_table(df, "Table4_robustness", "Table 4. Summary of robustness and sensitivity analyses.",
                 "Taiwan analyses use LightGBM F0 and the 26 station areas; B2 flag = probe AOA share < 90% or > 20% of "
                 "probe prices above the training 99th percentile. California analyses use the LOCO audit of this run; "
                 "California has no time stamps, so its probe results are an upper bound with no drift. "
                 "Miss rates in the probe-design row are over 100 replicate probes per failing county with |bias| > τ. "
                 "pp = percentage points.")


if __name__ == "__main__":
    main()
