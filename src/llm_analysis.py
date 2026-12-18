"""Compare LLM-simulated players with real players (H6) and test the LLM feature (group F).

Real players' per-number choice rates are implied by the additive model: if pop ~= sum_i theta_i over
the six drawn numbers, and choice weights are log-linear (log rate_i = b_i), then to first order
pop ~= (3/7) * sum_i b_i, so b_i = (7/3) * theta_i. The Poisson calibration in src/next_draw_demo.py
(k = 2.39 +- 0.59 vs 7/3) supports this scaling.

Training period only.

Usage:
    python src/llm_analysis.py --tickets data/llm/qwen05b_tickets.jsonl --draws data/processed/draws_lotto649.csv --out report
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import r2_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pilot_train_cv import HIST_WARMUP, NUM, history_features, onehot  # noqa: E402
from report_train import A, B, C, CV_YEARS, D, DH, cv_predict, engineer, metrics, month_bootstrap_r2_gap, ridge  # noqa: E402

GRAY, INK, BLUE, ORANGE = "#666666", "#191919", "#257de0", "#f47230"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tickets", default="data/llm/qwen05b_tickets.jsonl")
    ap.add_argument("--draws", default="data/processed/draws_lotto649.csv")
    ap.add_argument("--out", default="report")
    ap.add_argument("--tag", default="qwen05b")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    res = {}

    tk = pd.read_json(a.tickets, lines=True)
    res["attempts"] = {k: int(v) for k, v in tk.kind.value_counts().items()}
    tk = tk[tk.numbers.notna()].reset_index(drop=True)
    res["valid"] = {k: int(v) for k, v in tk.kind.value_counts().items()}
    st = tk[tk.kind == "static"]
    hi = tk[tk.kind == "history"]
    L = np.array(st.numbers.tolist())

    # ---- real players (training period, additive model) ----
    d = pd.read_csv(a.draws)
    d = pd.concat([d, history_features(d), engineer(d)], axis=1)
    t = d[d.split == "train"].iloc[HIST_WARMUP:].reset_index(drop=True)
    y, yr = t["pop"].values, t.year.values
    month = t.date.str[:7].values
    E = onehot(t)
    theta = Ridge(alpha=10).fit(E, y).coef_
    b_h = 7 / 3 * (theta - theta.mean())
    w_h = np.exp(b_h) / np.exp(b_h).sum() * 6  # implied P(number in a human ticket)

    # ---- LLM per-number rates (static prompts) ----
    cnt = np.bincount(L.ravel() - 1, minlength=49)
    w_l = (cnt + 1) / (cnt.sum() + 49) * 6
    b_l = np.log(w_l / (6 / 49))
    b_l -= b_l.mean()

    def shares(w):
        n = np.arange(1, 50)
        return dict(le31=w[n <= 31].sum() / 6, le12=w[n <= 12].sum() / 6, end8=w[n % 10 == 8].sum() / 6,
                    n4_14_44=w[np.isin(n, [4, 14, 44])].sum() / 6)

    res["shares"] = dict(uniform=shares(np.full(49, 6 / 49)), human=shares(w_h), llm=shares(w_l))
    res["per_number_spearman"] = spearmanr(b_h, b_l).correlation
    res["llm_top"] = [int(i + 1) for i in np.argsort(-cnt)[:8]]
    res["llm_bottom"] = [int(i + 1) for i in np.argsort(cnt)[:8]]
    res["human_top"] = [int(i + 1) for i in np.argsort(-b_h)[:8]]
    res["human_bottom"] = [int(i + 1) for i in np.argsort(b_h)[:8]]
    tickets = Counter(tuple(x) for x in L.tolist())
    res["distinct_ticket_share"] = len(tickets) / len(L)
    res["most_common_tickets"] = [(list(k), v) for k, v in tickets.most_common(5)]
    res["consec_mean"] = dict(llm=float(np.mean((np.diff(L, axis=1) == 1).sum(1))), uniform=5 * 6 / 49 * 1.0)
    # birthdays of the persona
    res["own_birthday"] = dict(
        month_in_ticket=float(np.mean([m in n for m, n in zip(st.m, st.numbers)])),
        day_in_ticket=float(np.mean([dd in n for dd, n in zip(st.d, st.numbers)])),
        random=6 / 49)
    # previous-draw avoidance
    if len(hi):
        ov = np.array([len(set(n) & set(p["nums"])) for n, p in zip(hi.numbers, hi.prev)])
        res["prev_overlap"] = dict(llm=float(ov.mean()), random=36 / 49, llm_ratio=float(ov.mean() / (36 / 49)),
                                   llm_copy_3plus=float(np.mean(ov >= 3)))
    # human avoidance of previous-draw numbers, from the Ridge Set C coefficient on in_last1 (per number)
    cols = [f"num{i}" for i in range(1, 50)] + A + B + C + D + DH
    t[cols[:49]] = E
    pipe = ridge(10)().fit(t[cols].values.astype(float), y)
    j = cols.index("in_last1")
    coef_unit = pipe[-1].coef_[j] / pipe[0].scale_[j]
    res["human_prev_ratio"] = float(np.exp(7 / 3 * coef_unit))

    # ---- group F feature ----
    F_static = 3 / 7 * (E @ b_l)
    F = F_static.copy()
    if len(hi):
        F = F + 3 / 7 * np.log(res["prev_overlap"]["llm_ratio"]) * t.in_last1.values
    cv = yr >= CV_YEARS[0]
    res["F_spearman"] = dict(static=spearmanr(F_static[cv], y[cv]).correlation, full=spearmanr(F[cv], y[cv]).correlation,
                             birthday_count=spearmanr(t.low31[cv], y[cv]).correlation)
    lr = lambda: LinearRegression()
    sets = {
        "OLS on F": F[:, None],
        "OLS on count<=31": t[["low31"]].values,
        "Ridge A-D + D'": t[A + B + C + D + DH].values,
        "Ridge A-D + D' + F": np.c_[t[A + B + C + D + DH].values, F],
        "Ridge A-E + D'": t[cols].values,
        "Ridge A-E + D' + F": np.c_[t[cols].values, F],
    }
    oofs = {k: cv_predict(lr if k.startswith("OLS") else ridge(10), v.astype(float), y, yr) for k, v in sets.items()}
    res["F_models"] = {k: metrics(y, v, yr) for k, v in oofs.items()}
    res["F_gain_noE_ci"] = month_bootstrap_r2_gap(y[cv], oofs["Ridge A-D + D' + F"][cv], oofs["Ridge A-D + D'"][cv], month[cv])
    res["F_gain_full_ci"] = month_bootstrap_r2_gap(y[cv], oofs["Ridge A-E + D' + F"][cv], oofs["Ridge A-E + D'"][cv], month[cv])

    # ---- figure: per-number preference, human vs LLM ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.edgecolor": GRAY, "axes.labelcolor": INK, "xtick.color": GRAY,
                         "ytick.color": GRAY, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(3.1, 2.4))
    n = np.arange(1, 50)
    for lo, col, lab in [(n <= 31, BLUE, "1-31"), (n > 31, ORANGE, "32-49")]:
        ax.scatter(b_h[lo] * 100, b_l[lo] * 100, s=14, color=col, label=lab, edgecolor="white", linewidth=0.5)
    for i in [4, 8, 14, 44, 1, 7, 49]:
        ax.annotate(str(i), (b_h[i - 1] * 100, b_l[i - 1] * 100), textcoords="offset points", xytext=(3, 3),
                    fontsize=6, color=INK)
    ax.axhline(0, color=GRAY, lw=0.6, ls="--")
    ax.axvline(0, color=GRAY, lw=0.6, ls="--")
    ax.set_xlabel("Real players: choice rate vs. random (%, log)")
    ax.set_ylabel("LLM players (%, log)")
    ax.legend(frameon=False, fontsize=7, loc="upper left")
    fig.tight_layout()
    (Path(a.out) / "figs").mkdir(parents=True, exist_ok=True)
    fig.savefig(Path(a.out) / "figs" / f"llm_vs_human_{a.tag}.pdf")
    fig.savefig(Path(a.out) / "figs" / f"llm_vs_human_{a.tag}.png", dpi=200)

    with open(Path(a.out) / f"results_llm_{a.tag}.json", "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1, default=float, ensure_ascii=False)
    show = {k: v for k, v in res.items() if k != "F_models"}
    print(json.dumps(show, indent=1, default=float, ensure_ascii=False))
    for k, m in res["F_models"].items():
        print(f"  {k:22s} R2 {m['r2']:.3f} ({m['r2_fold_mean']:.3f}±{m['r2_fold_std']:.3f}) rho {m['spearman']:.3f}")


if __name__ == "__main__":
    main()
