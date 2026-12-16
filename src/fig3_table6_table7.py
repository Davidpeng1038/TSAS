"""Section 4.9: Figure 3, Table 6 (theoretical cost) and Table 7 (measured cost).

Every (cell, procedure) runs in a fresh process (bench_cell.py) so that the peak resident
memory belongs to that procedure alone.  Results are appended to
output/cache/benchmark_results.jsonl; delete it to re-measure.
"""
import json
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
import common as C  # noqa: E402

RES = C.CACHE / "benchmark_results.jsonl"
PROCS = ["random", "block", "logo", "phaseA", "phaseB"]
LABEL = {"random": "Random 5-fold", "block": "Spatial-block 5-fold", "logo": "LOGO",
         "phaseA": "DMVA Phase A", "phaseB": "DMVA Phase B (per unit)"}
STYLE = {"random": ("#888888", "o"), "block": ("#2E6DB4", "s"), "logo": ("#6A4C9C", "^"),
         "phaseA": ("#2E8B57", "D"), "phaseB": ("#B03A2E", "v")}


def grid():
    if C.QUICK:
        cells = [("lgb", n, 26, False) for n in (10000, 30000, 100000)] + \
                [("lgb", 100000, G, False) for G in (10, 50)]
    else:
        cells = [("lgb", n, 26, False) for n in (10000, 30000, 100000, 300000)] + \
                [("lgb", 100000, G, False) for G in (10, 50, 100)] + \
                [("rf", 30000, 26, False), ("lgb", 299093, 26, True)]
    return cells


def measure():
    done = set()
    if RES.exists():
        for line in RES.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            done.add((r["learner"], r["n_req"], r["G_req"], r["taiwan"], r["proc"]))
    for learner, n, G, tw in grid():
        for proc in PROCS:
            key = (learner, n, G, tw, proc)
            if key in done:
                continue
            cmd = [sys.executable, str(C.ROOT / "src" / "bench_cell.py"), "--proc", proc, "--n", str(n),
                   "--G", str(G), "--learner", learner] + (["--taiwan"] if tw else [])
            proc_ = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace",
                                   cwd=str(C.ROOT))
            if proc_.returncode != 0:
                raise RuntimeError(f"benchmark cell failed: {' '.join(cmd)}\n{proc_.stderr[-3000:]}")
            out = proc_.stdout.strip().splitlines()[-1]
            r = json.loads(out)
            r.update(n_req=n, G_req=G)
            print(f"    {learner:3s} n={r['n']:>7,} G={r['G']:>3} {proc:7s} {r['time']:8.2f}s "
                  f"fits={r['fits']:>3} rss={r['rss_mb']:.0f} MB")
            with open(RES, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(r) + "\n")


def load():
    rows = [json.loads(x) for x in RES.read_text(encoding="utf-8").splitlines()]
    keep = {(c[0], c[1], c[2], c[3]) for c in grid()}
    return pd.DataFrame([r for r in rows if (r["learner"], r["n_req"], r["G_req"], r["taiwan"]) in keep])


def table6():
    rows = [
        ["Random K-fold CV", "K", "O(KTnd)", "O(nd + TL)", "Interpolation within the sampled distribution"],
        ["Spatial-block K-fold CV", "K", "O(KTnd + n)", "O(nd + TL)", "Interpolation beyond the autocorrelation range"],
        ["kNNDM [35]", "K", "O(KTnd + n log n)", "O(nd + TL)", "Map accuracy matched to prediction distances"],
        ["NNDM [44]", "n", "O(n²Td)", "O(nd + TL)", "Same, leave-one-out"],
        ["LOGO", "G", "O(GTnd)", "O(nd + TL)", "Transfer to unseen units"],
        ["DMVA Phase A", "(1 + |M_r|)G + 1", "O((1 + |M_r|)GTnd + Gnd log n)", "O(nd + TL)",
         "Transfer, failure mode and frozen gate rule Θ"],
        ["DMVA Phase B (per unit)", "0 or 1", "O(kT log L + kd log n) + C_cal", "O(nd + TL)",
         "Release / Observe / Calibrate for unit h"],
        ["Monitoring (per check)", "0", "O(n_mon T log L)", "O(n_mon)", "Level drift and structural shift"],
    ]
    C.save_table(pd.DataFrame(rows, columns=["Procedure", "Learner fits", "Time", "Peak memory", "Question answered"]),
                 "Table6_theoretical_cost",
                 "Table 6. Theoretical cost of validation procedures (histogram gradient boosting learner).",
                 "n = records, d = features, G = groups, K = folds, T = trees, L = leaves per tree, k = probe size, "
                 "|M_r| = candidate calibration methods that refit the learner (weighted retraining, GPBoost); "
                 "C_cal = O(k) for level shift and EB shrinkage, O(Tnd) for weighted retraining. AOA uses a k-d tree [4]. "
                 "For a random forest replace Tnd by Tnd log n.")


def table7(df):
    rows = []
    for (lr, nq, Gq, tw), sub in df.groupby(["learner", "n_req", "G_req", "taiwan"], sort=False):
        s = sub.set_index("proc")
        name = "LightGBM, Taiwan data" if tw else ("Random forest" if lr == "rf" else "LightGBM")
        row = [name, f"{int(s['n'].iloc[0]):,}", int(s["G"].iloc[0])]
        for p in PROCS:
            row.append(f"{s.loc[p, 'time']:.2f} ({int(s.loc[p, 'fits'])})" if p == "phaseB"
                       else f"{s.loc[p, 'time']:.1f} ({int(s.loc[p, 'fits'])})")
        row.append(f"{s['rss_mb'].min():.0f}–{s['rss_mb'].max():.0f}")
        rows.append((tw, lr == "rf", Gq != 26, nq, row))
    rows.sort(key=lambda r: (r[0], r[1], r[2], r[3]))
    t = pd.DataFrame([r[-1] for r in rows], columns=["Learner", "n", "G", "Random 5-fold", "Spatial-block 5-fold",
                                                     "LOGO", "DMVA Phase A", "DMVA Phase B (per unit)", "Peak RSS (MB)"])
    C.save_table(t, "Table7_measured_cost",
                 "Table 7. Measured cost of validation procedures: wall-clock seconds (learner fits in parentheses) "
                 "and peak resident memory.",
                 "Synthetic grouped data from Eq. (3) (10 features, Friedman #1 mechanism, group intercepts σ_α = 1.3 "
                 "SD(f), Dirichlet group sizes); LightGBM with 300 trees and 31 leaves; random forest with 200 trees, "
                 "minimum leaf size 5, half of the features per split. DMVA Phase A = LOGO, error decomposition, AOA "
                 "(k-d tree, 5,000 reference points), three calibration methods (level shift, EB shrinkage, weighted "
                 "retraining), probe design and the final model. Phase B = gate, weighted retraining and validation for "
                 "one unseen unit. Peak RSS = range across the five procedures (fresh process each). Taiwan row: F0; LOGO "
                 "full period, Phase A with LOGO + future, Phase B deploys Yilan with the rule frozen on the other 25 "
                 f"areas. One run per cell on {__import__('os').cpu_count()} CPU cores.")


def figure3(df):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})
    syn = df[(df.learner == "lgb") & (~df.taiwan)]
    a_ = syn[syn.G_req == 26].sort_values("n")
    b_ = syn[syn.n_req == 100000].sort_values("G")
    fig = plt.figure(figsize=(17, 5.6))
    gs = fig.add_gridspec(1, 3, wspace=0.28)
    ax1, ax2, ax3 = (fig.add_subplot(gs[0, i]) for i in range(3))
    stats = []
    for p in PROCS:
        c, mk = STYLE[p]
        s = a_[a_.proc == p]
        ax1.plot(s["n"], s["time"], color=c, marker=mk, lw=2, ms=7, label=LABEL[p])
        slope = np.polyfit(np.log(s["n"]), np.log(s["time"]), 1)[0]
        s2 = b_[b_.proc == p]
        ax2.plot(s2["G"], s2["time"], color=c, marker=mk, lw=2, ms=7)
        lin = np.polyfit(s2["G"], s2["time"], 1)
        r2 = 1 - np.var(s2["time"] - np.polyval(lin, s2["G"])) / np.var(s2["time"])
        stats.append(dict(procedure=LABEL[p], loglog_exponent_n=round(slope, 3), linear_R2_vs_G=round(r2, 4)))
    ax1.set(xscale="log", yscale="log", xlabel="Records $n$ ($G$ = 26)", ylabel="Wall-clock time (s)")
    ax1.set_title("(a) Scaling with data size", loc="left", weight="bold")
    ax2.set(xlabel=r"Groups $G$ ($n \approx$ 100,000)", ylabel="Wall-clock time (s)")
    ax2.set_ylim(bottom=0)
    ax2.set_title("(b) Scaling with number of units", loc="left", weight="bold")
    pa = a_[a_.proc == "phaseA"]
    shares = pd.DataFrame([r for r in pa["steps"]], index=pa["n"].values)
    shares = shares.div(shares.sum(1), axis=0) * 100
    cols = {"A1 LOGO fits": "#6A4C9C", "A2 AOA": "#C9A227", "A3 calibration": "#2E8B57",
            "A2 decomposition, A4, final fit": "#AAAAAA"}
    bottom = np.zeros(len(shares))
    xl = [f"{int(round(v / 1000))}k" for v in shares.index]
    for k, c in cols.items():
        ax3.bar(xl, shares[k].values, bottom=bottom, color=c, width=0.62, label=k)
        bottom += shares[k].values
    ax3.set(ylim=(0, 100), xlabel="Records $n$ ($G$ = 26)", ylabel="Share of Phase A time (%)")
    ax3.set_title("(c) DMVA Phase A by step", loc="left", weight="bold")
    ax3.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False, fontsize=10)
    for ax in (ax1, ax2):
        ax.grid(alpha=0.3, which="both")
    for ax in (ax1, ax2, ax3):
        ax.spines[["top", "right"]].set_visible(False)
    fig.legend(*ax1.get_legend_handles_labels(), loc="lower left", bbox_to_anchor=(0.06, -0.08), ncol=5, frameon=False)
    C.save_fig(fig, "Figure3_computational_cost")
    plt.close(fig)
    st = pd.DataFrame(stats)
    ratio = (b_[b_.proc == "phaseA"].set_index("G")["time"] / b_[b_.proc == "logo"].set_index("G")["time"])
    ratio_n = (a_[a_.proc == "phaseA"].set_index("n")["time"] / a_[a_.proc == "logo"].set_index("n")["time"])
    aoa_share = shares["A2 AOA"]
    st.to_csv(C.TAB / "Figure3_scaling_stats.csv", index=False)
    (C.TAB / "Figure3_scaling_stats.md").write_text(
        "**Figure 3 scaling statistics (this run)**\n\n" + st.to_markdown(index=False) +
        f"\n\nPhase A / LOGO time ratio: {min(ratio.min(), ratio_n.min()):.1f}–{max(ratio.max(), ratio_n.max()):.1f}. "
        f"AOA share of Phase A time: {aoa_share.iloc[0]:.0f}% (n = {aoa_share.index[0]:,}) → "
        f"{aoa_share.iloc[-1]:.0f}% (n = {aoa_share.index[-1]:,}).\n", encoding="utf-8")


def main():
    measure()
    df = load()
    figure3(df)
    table6()
    table7(df)


if __name__ == "__main__":
    main()
