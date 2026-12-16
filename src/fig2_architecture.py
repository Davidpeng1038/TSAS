"""Figure 2 (Section 3.8): four-layer system architecture of DMVA."""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
import common as C  # noqa: E402

LAYERS = [
    ("Spatial Data\nLayer", "What is deployed,\nwhat is labelled", "Layer 1", "#2E6DB4", "#EDF2F9", [
        ("Geographic units", r"groups $g=1,\ldots,G$;" + "\n" + r"deployment unit $h$"),
        ("Features", r"$x_{ig}$: object, unit-level," + "\nspatial-explicit"),
        ("Labels", r"source $y_{ig}$; local probe $P_h$;" + "\n" + r"validation $V_h$ ($V_h \cap P_h=\emptyset$)"),
        ("Time index", r"split date $t_s$; most-recent" + "\nlabels first")]),
    ("Validation\nEngine", "Phase A: once per\nmodel version", "Layer 2", "#6A4C9C", "#F1EEF7", [
        ("LOGO (+ future)", "A1: hold out whole units;\n" + r"$R^2_g \leq 0$ or MAPE $\geq$ MAPE$^0$"),
        ("Error decomposition", r"A2: $e_{ig} = b_g + u_{ig}$" + "\n(Eqs. 1–2)"),
        ("AOA / range flags", "A2: label-free covariate\nshift signal (flag only)"),
        ("Probe design", r"A3–A4: method $m^*$, $\tau$, $k_{min}$" + "\n" + r"from $\sigma_w, \bar\rho, d$ (Eqs. 4–5)")]),
    ("Deployment\nDecision Engine", "Phase B: once per\nunseen unit $h$", "Layer 3", "#2E8B57", "#EDF5EF", [
        ("Release", r"$|\hat b_h| \leq c\tau$ and no flag"),
        ("Observe", r"$c\tau < |\hat b_h| \leq \tau$ and no flag;" + "\n" + r"or $|P_h| < k_{min}$ (provisional)"),
        ("Calibrate", r"$|\hat b_h| > \tau$ or any flag;" + "\n" + r"$m^*$ on $C_h = P_h$ (B5)")]),
    ("Monitoring and\nAdaptation", "B6–B7: after calibration\nand in service", "Layer 4", "#B03A2E", "#F9EDEC", [
        ("Independent validation", r"B6: $m$ new labels $V_h$;" + "\n" + r"$|\hat b_V| \leq \tau$ to release"),
        ("Drift detection", r"B7: rolling bias every $n_{mon}$" + "\nlabels or each quarter"),
        ("Retraining", "persistent bias or low rank\ncorrelation: new model version")]),
]
FLOWS = ["labelled source groups, unit identifiers",
         r"frozen deployment rule  $\Theta=\{\tau, c, k_{min}, a_{min}, r_{max}, m^*, w, m, n_{mon}\}$",
         r"calibrated predictor $\hat f_h$ and audit log $L_h$"]


def main():
    plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans"})
    fig, ax = plt.subplots(figsize=(17.5, 13.2))
    ax.set_xlim(0, 12.4)
    ax.set_ylim(0, 9.4)
    ax.axis("off")
    H, gap = 1.8, 0.55
    tops = [9.15 - i * (H + gap) for i in range(4)]
    x0, x1 = 0.35, 10.15
    for (title, sub, lay, ec, fc, cells), top in zip(LAYERS, tops):
        ax.add_patch(FancyBboxPatch((x0, top - H), x1 - x0, H, boxstyle="round,pad=0,rounding_size=0.1",
                                    ec=ec, fc=fc, lw=2.6, zorder=1))
        ax.text(0.55, top - 0.2, title, ha="left", va="top", fontsize=15, weight="bold", color=ec)
        ax.text(0.55, top - 1.0, sub, ha="left", va="center", fontsize=11, style="italic", color="#444444")
        ax.text(0.55, top - 1.55, lay, ha="left", va="center", fontsize=11, color=ec)
        cx0, cx1 = 3.0, 9.98
        n = len(cells)
        cw = (cx1 - cx0 - 0.15 * (n - 1)) / n
        for i, (ct, cb) in enumerate(cells):
            cx = cx0 + i * (cw + 0.15)
            ax.add_patch(FancyBboxPatch((cx, top - H + 0.17), cw, H - 0.34, boxstyle="round,pad=0,rounding_size=0.06",
                                        ec="#BBBBBB", fc="white", lw=1.4, zorder=2))
            ax.text(cx + cw / 2, top - 0.45, ct, ha="center", va="center", fontsize=11.5, weight="bold", color=ec, zorder=3)
            ax.text(cx + cw / 2, top - 1.05, cb, ha="center", va="center", fontsize=9.6, zorder=3, linespacing=1.5)
    for i, txt in enumerate(FLOWS):
        yt, yb = tops[i] - H - 0.03, tops[i + 1] + 0.03
        ax.annotate("", xy=(5.8, yb), xytext=(5.8, yt),
                    arrowprops=dict(arrowstyle="-|>", color="#333333", lw=2.2, mutation_scale=18))
        ax.text(5.98, (yt + yb) / 2, txt, ha="left", va="center", fontsize=11, color="#333333")
    # feedback loops
    y4 = tops[3] - H / 2
    red, grey = "#B03A2E", "#444444"
    ax.plot([x1, 10.5, 10.5], [y4 - 0.15, y4 - 0.15, tops[2] - H / 2], ls="--", color=red, lw=2)
    ax.annotate("", xy=(x1 + 0.05, tops[2] - H / 2), xytext=(10.5, tops[2] - H / 2),
                arrowprops=dict(arrowstyle="-|>", color=red, lw=2, ls="--", mutation_scale=16))
    ax.text(10.58, tops[3] + 0.3, r"$|\hat b_{roll}| > \tau$:" + "\nre-probe,\nrecalibrate", ha="left", va="center",
            fontsize=10, color=red)
    ax.plot([x1, 11.55, 11.55], [y4 - 0.6, y4 - 0.6, tops[1] - H / 2], ls="--", color=grey, lw=2)
    ax.annotate("", xy=(x1 + 0.05, tops[1] - H / 2), xytext=(11.55, tops[1] - H / 2),
                arrowprops=dict(arrowstyle="-|>", color=grey, lw=2, ls="--", mutation_scale=16))
    ax.text(11.63, tops[1] - H / 2 - 0.75, "new model\nversion:\nre-audit", ha="left", va="center", fontsize=10, color=grey)
    C.save_fig(fig, "Figure2_architecture")
    plt.close(fig)


if __name__ == "__main__":
    main()
