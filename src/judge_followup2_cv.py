"""Second round of follow-up CV analyses (course feedback, 2026-12-21). Training period only.

  1. Nested selection of the Ridge alpha and of the 18-setting GBM grid: for every outer fold,
     the setting is chosen by an inner expanding CV over the last 4 training years.
  2. Set B: finer k sweep (3..10) and which features enter the top-k.
  3. Month-block bootstrap CIs for the hot-tail claims (top-decile mean error, slope).

The test period (2023-) is never touched; the final model is not changed by these results.

Usage:
    python src/judge_followup2_cv.py --draws data/processed/draws_lotto649.csv --out report
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import r2_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pilot_train_cv import HIST_WARMUP, history_features, onehot  # noqa: E402
from report_train import (A, ALPHAS, B, C, CV_YEARS, D, DH, RAW, _json_default, cv_predict,  # noqa: E402
                          engineer, metrics, ridge)
from judge_followup_cv import compare  # noqa: E402

INNER_YEARS = 4
N_BOOT = 10000
RNG = np.random.default_rng(1)


def gbm_maker(depth, lr, it):
    return lambda: HistGradientBoostingRegressor(max_iter=it, learning_rate=lr, max_depth=depth,
                                                 random_state=0)


def nested_select(makers, X, y, yr):
    """makers: dict name -> model factory. Returns out-of-fold predictions and the chosen names."""
    out, chosen = np.full(len(y), np.nan), {}
    for y0 in CV_YEARS:
        inner = {}
        for name, mk in makers.items():
            ip, iy = [], []
            for yi in range(y0 - INNER_YEARS, y0):
                itr, ite = yr < yi, yr == yi
                ip.append(mk().fit(X[itr], y[itr]).predict(X[ite]))
                iy.append(y[ite])
            inner[name] = r2_score(np.concatenate(iy), np.concatenate(ip))
        best = max(inner, key=inner.get)
        chosen[y0] = best
        tr, te = yr < y0, yr == y0
        out[te] = makers[best]().fit(X[tr], y[tr]).predict(X[te])
    return out, chosen


def boot_hot_tail(y, p, month):
    """Month-block bootstrap of the top-decile mean error and of the slope of y on prediction."""
    months, inv = np.unique(month, return_inverse=True)
    idx = [np.where(inv == m)[0] for m in range(len(months))]
    dec, slope = [], []
    for _ in range(N_BOOT):
        rows = np.concatenate([idx[m] for m in RNG.integers(0, len(months), len(months))])
        yb, pb = y[rows], p[rows]
        top = yb >= np.quantile(yb, 0.9)
        dec.append((yb - pb)[top].mean())
        slope.append(np.polyfit(pb, yb, 1)[0])
    ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    top = y >= np.quantile(y, 0.9)
    return dict(top_decile_mean_err=float((y - p)[top].mean()), top_decile_ci=ci(dec),
                slope=float(np.polyfit(p, y, 1)[0]), slope_ci=ci(slope))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", default="data/processed/draws_lotto649.csv")
    ap.add_argument("--out", default="report")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    d = pd.read_csv(a.draws)
    d = pd.concat([d, history_features(d), engineer(d)], axis=1)
    t = d[d.split == "train"].iloc[HIST_WARMUP:].reset_index(drop=True)
    assert (t.split == "train").all()
    y, yr, month = t["pop"].values, t.year.values, t.date.str[:7].values
    E = [f"num{i}" for i in range(1, 50)]
    t[E] = onehot(t)
    Xc = t[E + A + B + C + D + DH].values.astype(float)
    cv = yr >= CV_YEARS[0]
    res = {}

    # 1. nested selection
    p_final = cv_predict(ridge(10), Xc, y, yr)
    p_rn, ch_r = nested_select({a_: ridge(a_) for a_ in ALPHAS}, Xc, y, yr)
    grid = {f"depth{dp}_lr{lr}_it{it}": gbm_maker(dp, lr, it)
            for dp in [2, 3, 5] for lr in [0.03, 0.05, 0.1] for it in [300, 600]}
    p_gn, ch_g = nested_select(grid, Xc, y, yr)
    res["nested"] = {
        "ridge_alpha10_r2": metrics(y, p_final, yr)["r2"],
        "ridge_nested": dict(r2=metrics(y, p_rn, yr)["r2"], chosen=ch_r,
                             vs_alpha10=compare(y, p_rn, p_final, yr, month)),
        "gbm_nested": dict(r2=metrics(y, p_gn, yr)["r2"], chosen=ch_g,
                           ridge_minus_gbm=compare(y, p_final, p_gn, yr, month)),
    }

    # 2. Set B finer k sweep and feature membership
    names = RAW + A + B + C + D + DH
    pool = t[names].values.astype(float)
    sweep, members = {}, {}
    for k in range(3, 11):
        for mname, mk in [("Ridge", ridge(10)), ("GBM", gbm_maker(3, 0.05, 300))]:
            keep = []
            sweep.setdefault(mname, {})[k] = metrics(y, cv_predict(mk, pool, y, yr, select_k=k, pool=keep),
                                                     yr)["r2"]
            if mname == "Ridge":
                members[k] = dict(Counter(names[j] for kk in keep for j in kk).most_common())
    res["setB_k_fine"] = dict(r2=sweep, features_selected_over_8_folds=members)

    # 3. hot-tail CIs for the final model
    res["hot_tail_ci"] = boot_hot_tail(y[cv], p_final[cv], month[cv])

    out = Path(a.out) / "results_judge_followup2.json"
    out.write_text(json.dumps(res, indent=2, default=_json_default), encoding="utf-8")
    print(json.dumps(res, indent=2, default=_json_default))


if __name__ == "__main__":
    main()
