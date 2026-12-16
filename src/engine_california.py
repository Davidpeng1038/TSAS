"""California engine (cached in output/cache/ca_engine.pkl).

Table 2: random 5-fold, spatial-block (0.1 deg) 5-fold, leave-one-county-out (LOCO).
Per county: failure, decomposition, AOA, adversarial AUC, random probes (k = 10, 30;
two draws), level / EB / weighted-retraining calibration.
Table 4 (California-only rows): nested selection of tau and method, probe design and
effective sample size, kNNDM, second learner (random forest).
"""
import pickle
import sys

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.model_selection import GroupKFold, KFold

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
import common as C  # noqa: E402

CACHE_FILE = C.CACHE / "ca_engine.pkl"
TAUS = np.round(np.arange(0.10, 0.501, 0.05), 2)


def xy_km(d):
    lat0 = np.radians(d["latitude"].mean())
    return np.column_stack([d["longitude"].values * 111.32 * np.cos(lat0), d["latitude"].values * 110.57])


# ----------------------------------------------------------------------------- learners
class LGBLearner:
    name = "LightGBM"

    def fit(self, X, y, w=None):
        self.m = C.fit_lgb(X, y, weight=w)
        return self

    def predict(self, X):
        return self.m.predict(X)

    def importance(self, cols):
        return dict(zip(cols, self.m.booster_.feature_importance("gain")))


class RFLearner:
    """Random forest: 200 trees, min leaf 5, half the features per split; identifiers as
    dummies (all zero for an unseen county)."""
    name = "Random forest"

    def __init__(self, cats):
        self.cats = cats

    def _X(self, X):
        Z = X.drop(columns=["county", "ocean_proximity"]).copy()
        for c in ("county", "ocean_proximity"):
            dm = pd.get_dummies(X[c].astype(str), prefix=c).reindex(
                columns=[f"{c}_{v}" for v in self.cats[c]], fill_value=0)
            Z = pd.concat([Z, dm.astype(float)], axis=1)
        return Z.values

    def fit(self, X, y, w=None):
        from sklearn.ensemble import RandomForestRegressor
        self.m = RandomForestRegressor(n_estimators=200, min_samples_leaf=5, max_features=0.5,
                                       n_jobs=C.N_JOBS, random_state=0)
        self.m.fit(self._X(X), y, sample_weight=w)
        return self

    def predict(self, X):
        return self.m.predict(self._X(X))

    def importance(self, cols):
        return {c: 1.0 for c in cols}


# ----------------------------------------------------------------------------- LOCO audit
def loco_audit(d, learner_factory, counties, ks=(10, 30), draws=(0, 1), label=""):
    X, y = d[C.CA_FEATS], d["y"].values
    cty = d["county"].astype(str).values
    num = C.CA_NUM
    p = np.full(len(d), np.nan)
    rows, resid = [], {}
    models = {}
    with C.Timer(f"CA LOCO {label}"):
        for g in counties:
            ir, ig = cty != g, cty == g
            m = learner_factory().fit(X[ir], y[ir])
            models[g] = m
            p[ig] = m.predict(X[ig])
    # group residual summaries for EB (original scale)
    for g in counties:
        a = p[cty == g] - y[cty == g]
        resid[g] = a
    rng_master = np.random.default_rng(2026)
    for g in counties:
        ir, ig = cty != g, cty == g
        s = C.group_stats(y[ig], p[ig], y[ir].mean())
        imp = models[g].importance(num)
        w = np.array([imp.get(c, 0.0) for c in num]) + 1e-9
        s["aoa"] = C.aoa_share(d.loc[ir, num].values, d.loc[ig, num].values, w)
        s["adv_auc"] = C.adversarial_auc(d.loc[ir, num].values, d.loc[ig, num].values)
        s["county"] = g
        others = [h for h in counties if h != g]
        s_a2 = np.var([resid[h].mean() for h in others], ddof=1)
        sig2 = np.mean([resid[h].var() for h in others])
        idx = np.where(ig)[0]
        for k in ks:
            for dr in draws:
                rng = np.random.default_rng(1000 * dr + k + sum(map(ord, g)) % 997)
                pr = rng.choice(idx, k, replace=False)
                ev = np.setdiff1d(idx, pr)
                e_pr = (p[pr] - y[pr]) / y[pr]
                ev_stats = C.group_stats(y[ev], p[ev], y[ir].mean())
                c_hat = np.mean(y[pr] - p[pr])
                Bk = C.eb_factor(s_a2, sig2, k)
                cal = {"Uncalibrated": p[ev], "Level shift": p[ev] + c_hat, "EB shrinkage": p[ev] + Bk * c_hat}
                if k == 30:
                    tr = np.r_[np.where(ir)[0], pr]
                    wt = np.r_[np.ones(ir.sum()), np.full(k, C.W_RETRAIN)]
                    mw = learner_factory().fit(X.iloc[tr], y[tr], w=wt)
                    cal["Weighted retraining"] = mw.predict(X.iloc[ev])
                for mname, pe in cal.items():
                    s[f"MAPE_{mname}_k{k}_d{dr}"] = C.mape(y[ev], pe)
                s[f"probe_bias_k{k}_d{dr}"] = e_pr.mean()
                s[f"eval_bias_k{k}_d{dr}"] = ev_stats["bias"]
        rows.append(s)
    return pd.DataFrame(rows).set_index("county"), p


def gate_counts(bhat, fail, tau):
    flag = np.abs(bhat) > tau
    return dict(correct=int((flag == fail).sum()), missed=int((~flag & fail).sum()),
                false_alarm=int((flag & ~fail).sum()))


def select_tau(bhat, fail):
    cost = [2 * ((np.abs(bhat) <= t) & fail).sum() + ((np.abs(bhat) > t) & ~fail).sum() for t in TAUS]
    return TAUS[int(np.argmin(cost))]


# ----------------------------------------------------------------------------- run
def run(force=False):
    if CACHE_FILE.exists() and not force:
        return pickle.load(open(CACHE_FILE, "rb"))
    d = C.load_california()
    X, y = d[C.CA_FEATS], d["y"].values
    vc = d["county"].value_counts()
    counties = sorted(vc[vc >= 120].index.astype(str))
    held = d["county"].astype(str).isin(counties).values
    out = dict(counties=counties, n=len(d))

    # Table 2 designs
    xy = xy_km(d)
    blk = ((d["longitude"] // 0.1).astype(int).astype(str) + "_" + (d["latitude"] // 0.1).astype(int).astype(str)).values
    des = {}
    with C.Timer("CA random/spatial 5-fold"):
        for name, sp in [("Random five-fold", KFold(5, shuffle=True, random_state=0).split(X)),
                         ("Spatial-block five-fold", __import__("engine_taiwan").group_folds(blk, 5, 0))]:
            p = np.full(len(d), np.nan)
            for tr, te in sp:
                p[te] = C.fit_lgb(X.iloc[tr], y[tr]).predict(X.iloc[te])
            des[name] = (C.r2(y, p), C.mape(y, p))
    st_lgb, p_loco = loco_audit(d, LGBLearner, counties, label="LightGBM")
    des["Leave-one-group-out (station area / county)"] = (C.r2(y[held], p_loco[held]), C.mape(y[held], p_loco[held]))
    out["designs"], out["stations"], out["p_loco"] = des, st_lgb, p_loco

    fail = st_lgb["fail"].values
    # ---------------- nested selection of tau and calibration method (k = 30)
    nested = []
    for dr in (0, 1):
        b = st_lgb[f"probe_bias_k30_d{dr}"].values
        methods = ["Level shift", "EB shrinkage", "Weighted retraining"]
        M = np.column_stack([st_lgb[f"MAPE_{m}_k30_d{dr}"].values for m in methods])
        correct, chosen = 0, []
        for i in range(len(counties)):
            inn = np.arange(len(counties)) != i
            t = select_tau(b[inn], fail[inn])
            correct += int((abs(b[i]) > t) == fail[i])
            chosen.append(methods[int(np.argmin(M[inn].mean(0)))])
        t_all = select_tau(b, fail)
        nested.append(dict(draw=dr, nested_correct=correct, nonnested_correct=gate_counts(b, fail, t_all)["correct"],
                           tau_nonnested=t_all, method_counts=pd.Series(chosen).value_counts().to_dict()))
    out["nested"] = nested

    # ---------------- probe design and effective sample size
    out["probe_design"] = probe_design(d, p_loco, counties, fail, st_lgb)

    # ---------------- kNNDM
    out["knndm"] = knndm(d, counties, st_lgb)

    # ---------------- second learner
    cats = {c: list(d[c].cat.categories.astype(str)) for c in ("county", "ocean_proximity")}
    st_rf, p_rf = loco_audit(d, lambda: RFLearner(cats), counties, ks=(10, 30), draws=(0, 1), label="random forest")
    out["rf_stations"] = st_rf
    pickle.dump(out, open(CACHE_FILE, "wb"))
    return out


def probe_design(d, p, counties, fail, st, reps=100, k=30):
    """Random 30 vs one spatial cluster vs three clusters vs k_eff-driven batches of 10."""
    y = d["y"].values
    cty = d["county"].astype(str).values
    xy = xy_km(d)
    e_all = (p - y) / y
    res = {m: dict(keff=[], miss=[], n=[]) for m in ("Random 30", "One spatial cluster (30)",
                                                    "Three clusters (3 x 10)", "k_eff-driven clusters")}
    sw_all = []
    with C.Timer("CA probe design"):
        for gi, g in enumerate(counties):
            idx = np.where(cty == g)[0]
            e, P = e_all[idx], xy[idx]
            sw_all.append(e.std())
            # empirical correlogram of relative errors (within county, 1-km bins)
            ec = e - e.mean()
            rng = np.random.default_rng(gi)
            a = rng.integers(0, len(idx), 20000)
            b = rng.integers(0, len(idx), 20000)
            dist = np.linalg.norm(P[a] - P[b], axis=1)
            bins = np.r_[0, 1, 2, 4, 8, 16, 1e9]
            rho_bin = []
            for lo, hi in zip(bins[:-1], bins[1:]):
                m = (dist >= lo) & (dist < hi) & (a != b)
                rho_bin.append(np.mean(ec[a[m]] * ec[b[m]]) / ec.var() if m.sum() > 30 else 0.0)
            rho_bin = np.clip(rho_bin, 0, 1)
            tree = cKDTree(P)

            def rho_bar(sel):
                q = P[sel]
                dd = np.linalg.norm(q[:, None] - q[None], axis=2)[np.triu_indices(len(sel), 1)]
                return float(np.mean(rho_bin[np.digitize(dd, bins[1:-1])]))

            sw = e.std()
            need = (1.645 * sw / 0.10) ** 2
            for r in range(reps):
                rr = np.random.default_rng(10000 * gi + r)
                designs = {}
                designs["Random 30"] = rr.choice(len(idx), k, replace=False)
                c0 = rr.integers(len(idx))
                designs["One spatial cluster (30)"] = tree.query(P[c0], k=min(k, len(idx)))[1]
                cl = []
                for c in rr.choice(len(idx), 3, replace=False):
                    cl.extend(tree.query(P[c], k=10)[1])
                designs["Three clusters (3 x 10)"] = np.unique(cl)
                sel = []
                while True:
                    c = rr.integers(len(idx))
                    sel = list(np.unique(np.r_[sel, tree.query(P[c], k=10)[1]]).astype(int))
                    if C.k_eff(len(sel), rho_bar(np.array(sel))) >= need or len(sel) >= min(120, len(idx)):
                        break
                designs["k_eff-driven clusters"] = np.array(sel)
                for mname, s in designs.items():
                    res[mname]["keff"].append(C.k_eff(len(s), rho_bar(s)))
                    res[mname]["n"].append(len(s))
                    if fail[gi] and abs(st.loc[g, "bias"]) > C.TAU:
                        res[mname]["miss"].append(abs(e[s].mean()) <= C.TAU)
    return {m: dict(keff=np.mean(v["keff"]), n=np.mean(v["n"]), miss=np.mean(v["miss"]) if v["miss"] else np.nan)
            for m, v in res.items()}


def knndm(d, counties, st, n_folds=10):
    """kNNDM (Linnenbrink et al. 2024): choose the k-means partition whose CV
    NN-distance ECDF is closest (Wasserstein) to the held-out-county-to-training ECDF."""
    from scipy.stats import wasserstein_distance
    from sklearn.cluster import KMeans
    X, y = d[C.CA_FEATS], d["y"].values
    cty = d["county"].astype(str).values
    xy = xy_km(d)
    est = {}
    with C.Timer("CA kNNDM"):
        for g in counties:
            tr = np.where(cty != g)[0]
            te = np.where(cty == g)[0]
            tree = cKDTree(xy[tr])
            g_pred = tree.query(xy[te])[0]
            best, best_w = None, np.inf
            for q in (10, 20, 50, 100, 200, 500):
                lab = KMeans(q, n_init=1, random_state=0).fit_predict(xy[tr]) % n_folds
                cvd = np.empty(len(tr))
                for f in range(n_folds):
                    m = lab == f
                    if m.all() or (~m).sum() == 0:
                        continue
                    cvd[m] = cKDTree(xy[tr][~m]).query(xy[tr][m])[0]
                wd = wasserstein_distance(cvd, g_pred)
                if wd < best_w:
                    best, best_w = lab, wd
            p = np.empty(len(tr))
            Xt = X.iloc[tr]
            for f in range(n_folds):
                m = best == f
                p[m] = C.fit_lgb(Xt[~m], y[tr][~m]).predict(Xt[m])
            est[g] = C.mape(y[tr], p)
    from scipy.stats import spearmanr
    e = pd.Series(est)
    return dict(est=e, mean_est=e.mean(), mean_actual=st["MAPE"].mean(),
                spearman=spearmanr(e.values, st.loc[e.index, "MAPE"].values).correlation,
                auroc=C.auroc(st.loc[e.index, "fail"].values, e.values))


if __name__ == "__main__":
    r = run(force=True)
    print(r["designs"]); print(r["stations"][["n", "R2", "MAPE", "fail", "aoa", "adv_auc"]])
    print(r["nested"], r["probe_design"], {k: v for k, v in r["knndm"].items() if k != "est"})
