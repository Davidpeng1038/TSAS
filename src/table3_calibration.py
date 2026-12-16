"""Table 3 (Section 4.5): few-shot local calibration under leave-one-station-area-out +
future holdout (Taiwan; MAPE / R², macro-average across the 26 station areas).

Models are trained on the other 25 station areas' pre-split transactions, calibrated with
the k most recent pre-split local transactions and evaluated on all post-split local
transactions.  Per-station results are cached for Table 4.
"""
import pickle
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
import common as C  # noqa: E402
import engine_taiwan  # noqa: E402

KS = [0, 10, 30, 100, 300]
METHODS = ["Level shift", "EB shrinkage", "Weighted retraining (w = 10)", "GPBoost (untuned)^a",
           "F3 multiplicative correction", "Local mean"]
CACHE_FILE = C.CACHE / "table3_results.pkl"


def gpboost_predict(Xtr, ytr, gtr, Xte, gte, seed=0):
    import gpboost as gpb
    mu, sd = ytr.mean(), ytr.std()
    gp = gpb.GPModel(group_data=gtr, likelihood="gaussian")
    ds = gpb.Dataset(Xtr, (ytr - mu) / sd, categorical_feature=["City", "District"])
    params = dict(learning_rate=0.1, num_leaves=31, min_data_in_leaf=20, verbose=-1,
                  num_threads=C.N_JOBS, seed=seed)
    b = gpb.train(params=params, train_set=ds, gp_model=gp, num_boost_round=300)
    p = b.predict(data=Xte, group_data_pred=gte, predict_var=False, pred_latent=False)["response_mean"]
    return np.asarray(p) * sd + mu


def run(force=False):
    if CACHE_FILE.exists() and not force:
        return pickle.load(open(CACHE_FILE, "rb"))
    eng = engine_taiwan.run()
    d = C.load_taiwan()
    X = d[C.FEATURE_SETS["F0"]]
    Xgp = X.drop(columns=["Station"])
    y, st, pre = eng["y"], eng["station"], eng["pre"]
    pf, pf3 = eng["logo_future"], eng["f3_future"]
    stations = list(eng["stations"].index)
    gcode = d["Station"].cat.codes.values
    ks_gp = [0, 30] if C.QUICK else KS
    # pre-split out-of-group residuals of every station (original scale) for EB
    res_pre = {g: (y[(st == g) & pre] - pf[(st == g) & pre]) for g in stations}
    rec = []
    for gi, g in enumerate(stations):
        ig = st == g
        gpre, gpost = np.where(ig & pre)[0], np.where(ig & ~pre)[0]
        others = [h for h in stations if h != g]
        s_a2 = np.var([res_pre[h].mean() for h in others], ddof=1)
        sig2 = np.mean([res_pre[h].var() for h in others])
        tr_base = np.where(~ig & pre)[0]
        yt = y[gpost]
        base_mean = y[tr_base].mean()
        a = pf[gpost] - yt
        rec.append(dict(station=g, method="Oracle level correction", k=-1,
                        MAPE=C.mape(yt, pf[gpost] - a.mean()), R2=C.r2(yt, pf[gpost] - a.mean())))
        with C.Timer(f"T3 {g} ({gi + 1}/{len(stations)})"):
            for k in KS:
                probe = gpre[-k:] if k > 0 else np.array([], int)
                kk = len(probe)
                c_hat = np.mean(y[probe] - pf[probe]) if kk else 0.0
                preds = {
                    "Level shift": pf[gpost] + c_hat,
                    "EB shrinkage": pf[gpost] + C.eb_factor(s_a2, sig2, kk) * c_hat,
                    "F3 multiplicative correction": pf3[gpost] * (np.exp(np.mean(np.log(y[probe]) - np.log(pf3[probe]))) if kk else 1.0),
                    "Local mean": np.full(len(gpost), y[probe].mean() if kk else base_mean),
                }
                if kk:
                    tr = np.r_[tr_base, probe]
                    w = np.r_[np.ones(len(tr_base)), np.full(kk, C.W_RETRAIN)]
                    preds["Weighted retraining (w = 10)"] = C.fit_lgb(X.iloc[tr], y[tr], weight=w).predict(X.iloc[gpost])
                else:
                    preds["Weighted retraining (w = 10)"] = pf[gpost]
                if k in ks_gp:
                    tr = np.r_[tr_base, probe]
                    preds["GPBoost (untuned)^a"] = gpboost_predict(Xgp.iloc[tr], y[tr], gcode[tr],
                                                                   Xgp.iloc[gpost], gcode[gpost])
                for mth, pp in preds.items():
                    rec.append(dict(station=g, method=mth, k=k, k_used=kk, MAPE=C.mape(yt, pp), R2=C.r2(yt, pp),
                                    bias=float(np.mean((pp - yt) / yt))))
    res = pd.DataFrame(rec)
    pickle.dump(res, open(CACHE_FILE, "wb"))
    return res


def main():
    res = run()
    eng = engine_taiwan.run()
    agg = res[res.k >= 0].groupby(["method", "k"])[["MAPE", "R2"]].mean()
    rows = []
    for m in METHODS:
        row = [m]
        for k in KS:
            if (m, k) in agg.index:
                v = agg.loc[(m, k)]
                row.append(f"{100 * v.MAPE:.1f} / {C.fmt(v.R2)}")
            else:
                row.append("—")
        rows.append(row)
    df = pd.DataFrame(rows, columns=["Method"] + [f"k = {k}" for k in KS])
    orc = res[res.k == -1][["MAPE", "R2"]].mean()
    # paired bootstrap of the weighted-retraining gain at k = 30
    unc = res[(res.method == "Level shift") & (res.k == 0)].set_index("station")["MAPE"]
    wr = res[(res.method == "Weighted retraining (w = 10)") & (res.k == 30)].set_index("station")["MAPE"]
    diff = (unc - wr.reindex(unc.index)).values
    lo, hi = C.boot_ci(diff)
    fail = eng["stations"]["fail"]
    fu, fw = unc[fail[fail].index], wr[fail[fail].index]
    keel = int(eng["stations"].loc["Keelung Station", "n_pre"]) if "Keelung Station" in eng["stations"].index else None
    note = (f"Models trained on the other 25 station areas' pre-split transactions (before {C.SPLIT_DATE.date()}), "
            f"calibrated with the k most recent pre-split local transactions (stations with fewer pre-split "
            f"transactions use all of them; Keelung has {keel}) and evaluated on all post-split local transactions. "
            f"Oracle level correction: {100 * orc.MAPE:.1f} / {C.fmt(orc.R2)}. Local mean at k = 0: mean unit price of "
            f"the training station areas. Weighted retraining at k = 30 lowers macro MAPE by "
            f"{100 * diff.mean():.1f} pp [{100 * lo:.1f}, {100 * hi:.1f}] (station-level bootstrap, 10,000 resamples); "
            f"MAPE of the {int(fail.sum())} failing station areas: {100 * fu.min():.1f}%–{100 * fu.max():.1f}% → "
            f"{100 * fw.min():.1f}%–{100 * fw.max():.1f}%. ^a GPBoost reuses the LightGBM hyperparameters with a "
            f"standardized target and the station as random intercept.")
    if C.QUICK:
        note += " Quick mode: GPBoost run only for k = 0 and 30."
    C.save_table(df, "Table3_few_shot_calibration",
                 "Table 3. Few-shot local calibration under leave-one-station-area-out + future holdout "
                 "(Taiwan; MAPE / R², macro-average across 26 station areas).", note)
    res.round(5).to_csv(C.TAB / "Table3_support_by_station.csv", index=False)


if __name__ == "__main__":
    main()
