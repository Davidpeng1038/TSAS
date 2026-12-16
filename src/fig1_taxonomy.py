"""Figure 1 (Section 3.2): taxonomy of geographic transfer failures under DMVA."""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
import common as C  # noqa: E402

BLUE, RED, ORANGE, DARK, GREY = "#3A6DB5", "#C9403A", "#D98A2B", "#222222", "#555555"
FILL = {BLUE: "#EDF2F9", RED: "#FBECEB", ORANGE: "#FBF3E8"}


def box(ax, x, y, w, h, ec, fc="white", lw=2.2):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.12",
                                ec=ec, fc=fc, lw=lw, zorder=3))


def arrow(ax, x0, y0, x1, y1, c, lw=1.8):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", color=c, lw=lw, mutation_scale=16), zorder=2)


def main():
    plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans"})
    fig, ax = plt.subplots(figsize=(15, 11.2))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 8.2)
    ax.axis("off")
    xs = [2.85, 6.05, 9.25]
    cols = [BLUE, RED, ORANGE]

    box(ax, 6.05, 7.4, 4.8, 0.75, DARK, lw=2.4)
    ax.text(6.05, 7.4, "Geographic transfer failure", ha="center", va="center", fontsize=17, weight="bold")
    ax.plot([6.05, 6.05], [7.02, 6.57], color=GREY, lw=1.8)
    ax.plot([xs[0], xs[2]], [6.57, 6.57], color=GREY, lw=1.8)

    src = [("Covariate shift", r"$P(x)$ changes", r"$P_g(x) \neq P_{train}(x)$"),
           ("Level shift", r"$\alpha_g$ changes", r"$\alpha_g \neq 0$"),
           ("Structural shift", "slopes change", r"$f_g \neq f$")]
    det = [("AOA / adversarial validation", "label-free flag (B2)", "forces calibration"),
           ("Local probe → calibration", r"$k_{eff} \geq k_{min}$ labels (B3–B4)", "level shift / EB (B5–B6)"),
           ("Monitoring → retraining", "within-group rank correlation (B7)", "weighted retraining / new model")]
    path = ["observable before deployment", "needs local labels", "needs labels and time"]
    for x, c, (t, l1, l2), (dt, d1, d2), pl in zip(xs, cols, src, det, path):
        arrow(ax, x, 6.57, x, 5.92, c)
        box(ax, x, 5.35, 2.7, 1.15, c, FILL[c])
        ax.text(x, 5.7, t, ha="center", va="center", fontsize=14.5, weight="bold", color=c)
        ax.text(x, 5.32, l1, ha="center", va="center", fontsize=12.5)
        ax.text(x, 5.02, l2, ha="center", va="center", fontsize=12.5)
        arrow(ax, x, 4.77, x, 3.67, c)
        ax.text(x + 0.08, 4.22, pl, ha="left", va="center", fontsize=11, style="italic", color=c)
        box(ax, x, 3.1, 2.9, 1.15, c)
        ax.text(x, 3.43, dt, ha="center", va="center", fontsize=13.5, weight="bold", color=c)
        ax.text(x, 3.06, d1, ha="center", va="center", fontsize=12)
        ax.text(x, 2.78, d2, ha="center", va="center", fontsize=12)
        ax.plot([x, x], [2.52, 1.95], color=c, lw=1.8)
    ax.plot([xs[0], xs[2]], [1.95, 1.95], color=GREY, lw=1.8)
    arrow(ax, 6.05, 1.95, 6.05, 1.43, GREY)
    box(ax, 6.05, 0.95, 5.2, 0.95, DARK, fc="#F2F2F2", lw=2.4)
    ax.text(6.05, 1.16, "Deployment decision", ha="center", va="center", fontsize=16, weight="bold")
    ax.text(6.05, 0.75, "Release  /  Observe  /  Calibrate", ha="center", va="center", fontsize=13.5)
    for yy, t in [(5.35, "Source of\nfailure"), (3.1, "Detection and\nresponse"), (0.95, "Gate\noutcome")]:
        ax.text(0.05, yy, t, ha="left", va="center", fontsize=12.5, style="italic", color="#666666")
    C.save_fig(fig, "Figure1_taxonomy")
    plt.close(fig)


if __name__ == "__main__":
    main()
