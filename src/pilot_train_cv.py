"""Train-period-only pilot (README §4.2): yearly expanding-window CV inside 2007-2022.

Compares
  - Ridge on 49-number one-hot (additive popularity)
  - + overlap with the previous draw
  - + draw-history features
  - + interaction with sales volume
  - LightGBM-style gradient boosting (sklearn HistGradientBoosting)
  - Factorization Machine (pairwise number interactions, k = 0/2/4/8)
and reports the residual diagnostics used to motivate the sequential model.

The test period (2023-) is never read.

Usage:
    python src/pilot_train_cv.py --draws data/processed/draws_lotto649.csv
"""
import argparse
import sys
import warnings

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score

warnings.filterwarnings("ignore")
NUM = ["n1", "n2", "n3", "n4", "n5", "n6"]
CV_YEARS = range(2015, 2023)
HIST_WARMUP = 50  # first 50 draws have incomplete history


def history_features(d):
    D = d[NUM].values
    S = d.special.values
    M = np.zeros((len(d), 49))
    for i, r in enumerate(D):
        M[i, r - 1] = 1
    rows = []
    for i in range(len(d)):
        cur = D[i] - 1
        f = {}
        for k in [1, 2, 3, 5, 10]:
            f[f"in_last{k}"] = M[max(0, i - k):i][:, cur].sum() if i > 0 else 0
        f["prev_special"] = int(i > 0 and S[i - 1] in D[i])
        f["freq50"] = M[max(0, i - 50):i][:, cur].sum()
        gaps = []
        for c in cur:
            idx = np.where(M[:i, c] == 1)[0]
            gaps.append(i - idx[-1] if len(idx) else 60)
        f["gap_mean"] = np.mean(gaps)
        f["gap_max"] = max(gaps)
        f["n_cold20"] = sum(g > 20 for g in gaps)
        rows.append(f)
    return pd.DataFrame(rows)


def onehot(t):
    X = np.zeros((len(t), 49))
    for i, r in enumerate(t[NUM].values):
        X[i, r - 1] = 1
    return X


def yearly_cv(X, y, yr, make):
    pr, ys = [], []
    for y0 in CV_YEARS:
        tr, te = yr < y0, yr == y0
        m = make().fit(X[tr], y[tr])
        pr += list(m.predict(X[te]))
        ys += list(y[te])
    return r2_score(ys, pr)


class FM(torch.nn.Module):
    def __init__(self, k):
        super().__init__()
        self.b = torch.nn.Embedding(49, 1)
        self.v = torch.nn.Embedding(49, k)
        self.w0 = torch.nn.Parameter(torch.zeros(1))
        torch.nn.init.zeros_(self.b.weight)
        torch.nn.init.normal_(self.v.weight, std=0.01)

    def forward(self, n):
        v = self.v(n)
        out = self.w0 + self.b(n).sum((1, 2))
        if v.shape[2]:
            out = out + 0.5 * (v.sum(1) ** 2 - (v ** 2).sum(1)).sum(1)
        return out


def fm_cv(t, yr, k, wd, epochs=1500):
    torch.manual_seed(0)
    y = torch.tensor(t["pop"].values, dtype=torch.float32)
    N = torch.tensor(t[NUM].values - 1)
    pr, ys = [], []
    for y0 in CV_YEARS:
        tr, te = torch.tensor(yr < y0), torch.tensor(yr == y0)
        m = FM(k)
        opt = torch.optim.Adam(m.parameters(), lr=0.02)
        for _ in range(epochs):
            opt.zero_grad()
            loss = ((m(N[tr]) - y[tr]) ** 2).mean() + wd * (m.v.weight ** 2).sum() + 1e-5 * (m.b.weight ** 2).sum()
            loss.backward()
            opt.step()
        with torch.no_grad():
            pr += m(N[te]).tolist()
            ys += y[te].tolist()
    return r2_score(ys, pr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", default="data/processed/draws_lotto649.csv")
    ap.add_argument("--skip_fm", action="store_true")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    d = pd.read_csv(a.draws)  # history features need the full sequence, but only past draws are used
    H = history_features(d)
    d = pd.concat([d, H], axis=1)
    t = d[d.split == "train"].iloc[HIST_WARMUP:].reset_index(drop=True)
    y, yr = t["pop"].values, t.date.str[:4].astype(int).values
    X1, Xh = onehot(t), t[H.columns].values
    lb = np.log(t.bets.values)
    z = ((lb - lb.mean()) / lb.std())[:, None]
    ridge = lambda: RidgeCV(alphas=np.logspace(-3, 3, 20))
    print(f"train draws used: {len(t)} ({t.date.min()} ~ {t.date.max()}); CV folds = years {CV_YEARS.start}-{CV_YEARS.stop - 1}")

    print("\n[yearly CV R^2]")
    print(f"  Ridge one-hot (additive)          {yearly_cv(X1, y, yr, ridge):.3f}")
    print(f"  + previous-draw overlap           {yearly_cv(np.c_[X1, t[['in_last1']].values], y, yr, ridge):.3f}")
    print(f"  + history features                {yearly_cv(np.c_[X1, Xh], y, yr, ridge):.3f}")
    print(f"  + history + sales interaction     {yearly_cv(np.c_[X1, Xh, X1 * z, z], y, yr, ridge):.3f}")
    print(f"  Gradient boosting (one-hot+hist)  {yearly_cv(np.c_[X1, Xh], y, yr, lambda: HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05)):.3f}")
    if not a.skip_fm:
        for k, wd in [(0, 0), (2, 1e-4), (4, 1e-4), (8, 1e-4), (4, 1e-3)]:
            print(f"  FM k={k} wd={wd:<6}                {fm_cv(t, yr, k, wd):.3f}", flush=True)

    print("\n[residual diagnostics, additive Ridge fit on all used train draws]")
    m = ridge().fit(X1, y)
    base = m.predict(X1)
    res = y - base
    print(f"  in-sample R^2 = {r2_score(y, base):.3f}")
    for name, v in [("overlap with previous draw", t.in_last1.values), ("log sales", lb), ("year", yr)]:
        print(f"  Spearman(resid, {name}) = {spearmanr(v, res).correlation:+.3f}")
    q = pd.qcut(lb, 3, labels=["low", "mid", "high"])
    for g in ["low", "mid", "high"]:
        k = np.asarray(q == g)
        print(f"  sales tercile {g:4s}: slope of pop on additive prediction = {np.polyfit(base[k], y[k], 1)[0]:.2f}")

    mh = ridge().fit(np.c_[X1, Xh], y)
    print("\n[history-feature coefficients (collinear; interpret with care)]")
    print("  " + ", ".join(f"{c}={w:+.4f}" for c, w in zip(H.columns, mh.coef_[49:])))


if __name__ == "__main__":
    main()
