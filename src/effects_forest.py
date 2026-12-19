"""Forest plot of every scalar feature effect (report Fig. 3), from report/results_train.json.

Effects come from Ridge on the scalar features (A-D, D'), standardized, with 95% month-block bootstrap
CIs computed in src/report_train.py (training period only). Per-number effects (group E) are in Fig. 1b.

Usage:
    python src/effects_forest.py --res report/results_train.json --out report/figs
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BLUE, GRAY, INK, LIGHT = "#257de0", "#8a8a8a", "#191919", "#e6e6e6"
LABELS = [  # (feature, group, label)
    ("low12", "A", "count $\\leq$ 12 (H1)"), ("low31", "A", "count $\\leq$ 31 (H1)"), ("num_sum", "A", "sum*"),
    ("end8", "B", "last digit 8 (H2)"), ("n_4_14_44", "B", "4, 14 or 44 (H2)"), ("end4", "B", "last digit 4"),
    ("end6", "B", "last digit 6"), ("end9", "B", "last digit 9"),
    ("consec", "C", "consecutive pairs"), ("same_tail", "C", "repeated last digits"),
    ("n_ap3", "C", "3-term progressions"), ("n_odd_extreme", "C", "all odd / all even"),
    ("day_drawn", "D", "day of date drawn"), ("month_drawn", "D", "month of date drawn"),
    ("log_bets", "D", "log tickets (H4)"),
    ("in_last1", "D'", "in previous draw (H3)"), ("in_last2", "D'", "in last 2 draws"),
    ("in_last3", "D'", "in last 3 draws"), ("in_last5", "D'", "in last 5 draws"),
    ("in_last10", "D'", "in last 10 draws"), ("prev_special", "D'", "prev. special drawn (H3)"),
    ("freq50", "D'", "freq. in last 50"), ("gap_mean", "D'", "mean gap*"), ("gap_max", "D'", "max gap"),
    ("n_cold20", "D'", "count gap > 20"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="report/results_train.json")
    ap.add_argument("--out", default="report/figs")
    a = ap.parse_args()
    eff = {e["feature"]: e for e in json.load(open(a.res, encoding="utf-8"))["effects"]}

    plt.rcParams.update({"font.size": 6.5, "axes.edgecolor": GRAY, "axes.labelcolor": INK, "xtick.color": GRAY,
                         "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.spines.left": False, "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(3.1, 3.05))
    n = len(LABELS)
    prev = None
    for i, (f, g, lab) in enumerate(LABELS):
        y = n - 1 - i
        e = eff[f]
        lo, hi = e["ci"][0] * 100, e["ci"][1] * 100
        sig = lo > 0 or hi < 0
        if g != prev and prev is not None:
            ax.axhline(y + 0.5, color=LIGHT, lw=0.6)
        if g != prev:
            ax.text(4.5, y, g, ha="right", va="center", color=GRAY,
                    fontsize=6.5, fontweight="bold")
        prev = g
        ax.plot([lo, hi], [y, y], color=BLUE if sig else GRAY, lw=1.2, solid_capstyle="round")
        ax.plot(e["per_sd"] * 100, y, "o", ms=3.2, mfc=BLUE if sig else "white", mec=BLUE if sig else GRAY, mew=0.9)
    ax.axvline(0, color=GRAY, lw=0.7, ls="--")
    ax.set_yticks(range(n))
    ax.set_yticklabels([lab for _, _, lab in LABELS][::-1])
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(-0.6, n - 0.4)
    ax.set_xlim(-4.2, 4.6)
    ax.set_xlabel("Effect per SD (% winners, 95% CI)")
    fig.tight_layout(pad=0.3)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    fig.savefig(Path(a.out) / "effects.pdf")
    fig.savefig(Path(a.out) / "effects.png", dpi=200)


if __name__ == "__main__":
    main()
