"""Is the hot-tail under-prediction more than regression to the mean? Training CV only.

Conditioning on the top decile of the *actual* label makes the mean error positive for any model with
R^2 < 1, so we also report (a) residual skewness, (b) top-decile error + bottom-decile error (zero for
symmetric residuals), (c) mean error in the top decile of the *prediction*. Month-block bootstrap CIs.

Usage:
    python src/judge_hot_tail.py --draws data/processed/draws_lotto649.csv --out report
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import skew

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pilot_train_cv import HIST_WARMUP, history_features, onehot  # noqa: E402
from report_train import A, B, C, CV_YEARS, D, DH, cv_predict, engineer, ridge  # noqa: E402

N_BOOT = 5000


def stats(y, p):
    e = y - p
    top, bot, ptop = y >= np.quantile(y, .9), y <= np.quantile(y, .1), p >= np.quantile(p, .9)
    return dict(skew=skew(e), top_actual=e[top].mean(), bottom_actual=e[bot].mean(),
                asym=e[top].mean() + e[bot].mean(), top_pred=e[ptop].mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", default="data/processed/draws_lotto649.csv")
    ap.add_argument("--out", default="report")
    a = ap.parse_args()
    d = pd.read_csv(a.draws)
    d = pd.concat([d, history_features(d), engineer(d)], axis=1)
    t = d[d.split == "train"].iloc[HIST_WARMUP:].reset_index(drop=True)
    assert (t.split == "train").all()
    y, yr, month = t["pop"].values, t.year.values, t.date.str[:7].values
    E = [f"num{i}" for i in range(1, 50)]
    t[E] = onehot(t)
    p = cv_predict(ridge(10), t[E + A + B + C + D + DH].values.astype(float), y, yr)
    cv = yr >= CV_YEARS[0]
    y, p, month = y[cv], p[cv], month[cv]

    obs = stats(y, p)
    months, inv = np.unique(month, return_inverse=True)
    idx = [np.where(inv == m)[0] for m in range(len(months))]
    rng = np.random.default_rng(2)
    boot = {k: [] for k in obs}
    for _ in range(N_BOOT):
        r = np.concatenate([idx[m] for m in rng.integers(0, len(months), len(months))])
        for k, v in stats(y[r], p[r]).items():
            boot[k].append(v)
    res = {k: dict(value=float(obs[k]), ci=[float(x) for x in np.percentile(boot[k], [2.5, 97.5])])
           for k in obs}
    out = Path(a.out) / "results_hot_tail.json"
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
