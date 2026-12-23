"""Follow-up CV analyses requested by course feedback (2026-12-20). Training period only.

  1. Set B: sensitivity to k (top-k features by |Spearman| inside each fold)
  2. Ablation significance: paired t over the 8 folds + month-block bootstrap CI of the R^2 gap
  3. GBM: small hyperparameter grid (was fixed, not tuned)
  4. Hot-end under-prediction: nested calibration slope and a history x identity interaction

The test period (2023-) is never touched; the final model is not changed by these results.

Usage:
    python src/judge_followup_cv.py --draws data/processed/draws_lotto649.csv --out report
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ttest_rel
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pilot_train_cv import HIST_WARMUP, NUM, history_features, onehot  # noqa: E402
from report_train import (A, B, C, CV_YEARS, D, DH, RAW, _json_default, cv_predict, engineer,  # noqa: E402
                          gbm, metrics, month_bootstrap_r2_gap, ridge)

ALPHA = 10


def fold_r2(y, p, yr):
    return [r2_score(y[yr == y0], p[yr == y0]) for y0 in CV_YEARS]


def compare(y, pa, pb, yr, month):
    cv = yr >= CV_YEARS[0]
    fa, fb = fold_r2(y, pa, yr), fold_r2(y, pb, yr)
    t = ttest_rel(fa, fb)
    return dict(gap=float(r2_score(y[cv], pa[cv]) - r2_score(y[cv], pb[cv])),
                folds_won=int(sum(a > b for a, b in zip(fa, fb))),
                paired_t=float(t.statistic), p=float(t.pvalue),
                boot_ci=month_bootstrap_r2_gap(y[cv], pa[cv], pb[cv], month[cv]))


def hot_end(y, p, yr):
    cv = yr >= CV_YEARS[0]
    y, p = y[cv], p[cv]
    err = y - p
    top10 = np.argsort(-np.abs(err))[:10]
    dec = y >= np.quantile(y, 0.9)
    return dict(r2=float(r2_score(y, p)),
                slope_y_on_pred=float(np.polyfit(p, y, 1)[0]),
                top10_underpredicted_hot=int(((err[top10] > 0) & (y[top10] > 0)).sum()),
                mean_err_top_decile=float(err[dec].mean()))


def nested_calibrated(make, X, y, yr, inner_years=4):
    """Outer fold y0: fit on years < y0; slope/intercept from an inner expanding CV over the
    last `inner_years` training years; apply a + b * prediction to year y0."""
    out = np.full(len(y), np.nan)
    for y0 in CV_YEARS:
        tr = yr < y0
        ip, iy = [], []
        for yi in range(y0 - inner_years, y0):
            itr, ite = yr < yi, yr == yi
            ip.append(make().fit(X[itr], y[itr]).predict(X[ite]))
            iy.append(y[ite])
        lr = LinearRegression().fit(np.concatenate(ip)[:, None], np.concatenate(iy))
        p = make().fit(X[tr], y[tr]).predict(X[yr == y0])
        out[yr == y0] = lr.predict(p[:, None])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", default="data/processed/draws_lotto649.csv")
    ap.add_argument("--out", default="report")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    d = pd.read_csv(a.draws)
    d = pd.concat([d, history_features(d), engineer(d)], axis=1)
    # per-number "drawn now and also in the previous draw" (history x identity), past draws only
    N = d[NUM].values
    prev = np.vstack([np.zeros(6, int), N[:-1]])
    rep = np.zeros((len(d), 49))
    for i in range(len(d)):
        for n in set(N[i]) & set(prev[i]):
            rep[i, n - 1] = 1
    REP = [f"rep{i}" for i in range(1, 50)]
    d[REP] = rep
    t = d[d.split == "train"].iloc[HIST_WARMUP:].reset_index(drop=True)
    assert (t.split == "train").all()
    y, yr, month = t["pop"].values, t.year.values, t.date.str[:7].values
    E = [f"num{i}" for i in range(1, 50)]
    t[E] = onehot(t)
    R = ridge(ALPHA)
    res = {}
    Xc = t[E + A + B + C + D + DH].values.astype(float)

    # 1. Set B k-sensitivity
    pool = t[RAW + A + B + C + D + DH].values.astype(float)
    res["setB_k"] = {name: {k: metrics(y, cv_predict(mk, pool, y, yr, select_k=k), yr)["r2"]
                            for k in [3, 5, 10, 15, 20, pool.shape[1]]}
                     for name, mk in [("Ridge", R), ("GBM", gbm)]}

    # 2. ablation significance (Ridge and GBM)
    oof = {}
    for name, mk in [("Ridge", R), ("GBM", gbm)]:
        oof[name] = dict(A=cv_predict(mk, t[RAW].values.astype(float), y, yr),
                         B=cv_predict(mk, pool, y, yr, select_k=5),
                         C=cv_predict(mk, Xc, y, yr))
    res["ablation_sig"] = {f"{m}: C vs {s}": compare(y, oof[m]["C"], oof[m][s], yr, month)
                           for m in ["Ridge", "GBM"] for s in ["A", "B"]}
    for g, cols in [("D' history", DH), ("E one-hot", E), ("D context", D)]:
        keep = [c for c in E + A + B + C + D + DH if c not in cols]
        res["ablation_sig"][f"Ridge: C vs C minus {g}"] = compare(
            y, oof["Ridge"]["C"], cv_predict(R, t[keep].values.astype(float), y, yr), yr, month)

    # 3. GBM grid on Set C
    grid = {}
    for depth in [2, 3, 5]:
        for lr in [0.03, 0.05, 0.1]:
            for it in [300, 600]:
                mk = lambda: HistGradientBoostingRegressor(max_iter=it, learning_rate=lr, max_depth=depth,
                                                           random_state=0)
                grid[f"depth{depth}_lr{lr}_it{it}"] = metrics(y, cv_predict(mk, Xc, y, yr), yr)["r2"]
    res["gbm_grid_setC"] = dict(grid=grid, min=min(grid.values()), max=max(grid.values()),
                                default=grid["depth3_lr0.05_it300"])
    res["ridge_vs_best_gbm_note"] = "Ridge Set C pooled CV R2 = %.3f" % metrics(y, oof["Ridge"]["C"], yr)["r2"]

    # 4. hot-end under-prediction
    Xi = t[E + A + B + C + D + DH + REP].values.astype(float)
    p_inter = cv_predict(R, Xi, y, yr)
    p_cal = nested_calibrated(R, Xc, y, yr)
    res["hot_end"] = {"final (Ridge, Set C)": hot_end(y, oof["Ridge"]["C"], yr),
                      "+ nested calibration slope": hot_end(y, p_cal, yr),
                      "+ history x identity (49 rep_i)": hot_end(y, p_inter, yr)}
    res["hot_end_sig"] = {"calibration vs final": compare(y, p_cal, oof["Ridge"]["C"], yr, month),
                          "interaction vs final": compare(y, p_inter, oof["Ridge"]["C"], yr, month)}

    out = Path(a.out) / "results_judge_followup.json"
    out.write_text(json.dumps(res, indent=2, default=_json_default), encoding="utf-8")
    print(json.dumps(res, indent=2, default=_json_default))


if __name__ == "__main__":
    main()
