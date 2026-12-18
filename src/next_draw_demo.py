"""Practical use: score every 6/49 combination for the next draw after the training period.

1. Calibrate how popularity translates into jackpot sharing: Poisson regression of the number of
   jackpot winners on the popularity index, over the training draws
       J_t ~ Poisson( N_t / C(49,6) * exp(a + k * pop_t) )
2. Fit the final Ridge model (Set C, alpha = 10) on all training draws.
3. Build the information a player has before the first draw of 2023 (history up to 2022-12-30,
   the draw date, typical sales) and score all 13,983,816 combinations.
4. Report the hottest / coldest combinations and the expected jackpot share.

Uses the training period only. The date of the next draw (2023-01-03, a Tuesday) follows from the
Tuesday/Friday schedule; no 2023 result is read.

Usage:
    python src/next_draw_demo.py --draws data/processed/draws_lotto649.csv --out report
"""
import argparse
import json
import sys
from itertools import chain, combinations
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pilot_train_cv import HIST_WARMUP, NUM, history_features, onehot  # noqa: E402
from report_train import A, B, C, D, DH, engineer, ridge  # noqa: E402

C49 = comb(49, 6)
NEXT_DATE = pd.Timestamp("2023-01-03")
ALPHA = 10


def poisson_fit(J, N, pop):
    off = np.log(N / C49)

    def nll(p):
        eta = off + p[0] + p[1] * pop
        return np.sum(np.exp(eta) - J * eta)

    r = minimize(nll, x0=[0.0, 1.0], method="BFGS")
    return r.x, np.sqrt(np.diag(r.hess_inv))


def state_at(M, S, i):
    """Per-number history known before draw i (M: draws x 49 indicator, S: special numbers)."""
    st = {f"in_last{k}": M[max(0, i - k):i].sum(0) for k in [1, 2, 3, 5, 10]}
    st["freq50"] = M[max(0, i - 50):i].sum(0)
    gap = np.full(49, 60.0)
    for c in range(49):
        idx = np.where(M[:i, c] == 1)[0]
        if len(idx):
            gap[c] = i - idx[-1]
    st["gap"] = gap
    st["prev_special"] = S[i - 1]
    return st


def explicit_features(N, st, date, log_bets):
    """Full Set C feature matrix for combinations N (n x 6, sorted, 1-based), same definitions as training."""
    n = len(N)
    tails = N % 10
    f = {}
    f["low31"] = (N <= 31).sum(1)
    f["low12"] = (N <= 12).sum(1)
    f["num_sum"] = N.sum(1)
    f["end8"] = (tails == 8).sum(1)
    f["end4"] = (tails == 4).sum(1)
    f["end6"] = (tails == 6).sum(1)
    f["end9"] = (tails == 9).sum(1)
    f["n_4_14_44"] = np.isin(N, [4, 14, 44]).sum(1)
    f["consec"] = (np.diff(N, axis=1) == 1).sum(1)
    st_ = np.sort(tails, 1)
    f["same_tail"] = 6 - (1 + (np.diff(st_, axis=1) != 0).sum(1))
    ap = np.zeros(n, int)
    for i in range(6):
        for j in range(i + 1, 6):
            for k in range(j + 1, 6):
                ap += (N[:, j] - N[:, i] == N[:, k] - N[:, j])
    f["n_ap3"] = ap
    odd = (N % 2).sum(1)
    f["n_odd_extreme"] = ((odd == 0) | (odd == 6)).astype(int)
    f["month_drawn"] = (N == date.month).any(1).astype(int)
    f["day_drawn"] = (N == date.day).any(1).astype(int)
    f["log_bets"] = np.full(n, log_bets)
    idx = N - 1
    for k in [1, 2, 3, 5, 10]:
        f[f"in_last{k}"] = st[f"in_last{k}"][idx].sum(1)
    f["prev_special"] = (N == st["prev_special"]).any(1).astype(int)
    f["freq50"] = st["freq50"][idx].sum(1)
    g = st["gap"][idx]
    f["gap_mean"] = g.mean(1)
    f["gap_max"] = g.max(1)
    f["n_cold20"] = (g > 20).sum(1)
    E = np.zeros((n, 49))
    np.put_along_axis(E, idx, 1, axis=1)
    return np.c_[E, np.column_stack([f[c] for c in A + B + C + D + DH])].astype(float)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", default="data/processed/draws_lotto649.csv")
    ap.add_argument("--out", default="report")
    ap.add_argument("--chunk", type=int, default=400_000)
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    res = {}

    d = pd.read_csv(a.draws)
    d = pd.concat([d, history_features(d), engineer(d)], axis=1)
    tr = d[d.split == "train"].reset_index(drop=True)
    t = tr.iloc[HIST_WARMUP:].reset_index(drop=True)
    cols = [f"num{i}" for i in range(1, 50)] + A + B + C + D + DH
    t[cols[:49]] = onehot(t)

    # 1. jackpot calibration (all training draws)
    (a0, k), se = poisson_fit(tr.jackpot_winners.values, tr.bets.values, tr["pop"].values)
    res["poisson"] = dict(a=a0, k=k, se_a=se[0], se_k=se[1], n=len(tr),
                          mean_jackpot_winners=tr.jackpot_winners.mean(),
                          expected_if_random=(tr.bets / C49).mean())
    print(f"Poisson: log E[J] = log(N/C) + {a0:.3f} (se {se[0]:.3f}) + {k:.2f} (se {se[1]:.2f}) * pop")

    # 2. final model on all training draws
    model = ridge(ALPHA)().fit(t[cols].values.astype(float), t["pop"].values)

    # check the explicit feature builder against the training features on the last 30 training draws
    M = np.zeros((len(tr), 49))
    for i, r in enumerate(tr[NUM].values):
        M[i, r - 1] = 1
    S = tr.special.values
    tr_oh = tr.copy()
    tr_oh[cols[:49]] = onehot(tr)
    maxdiff = 0.0
    for i in range(len(tr) - 30, len(tr)):
        Xe = explicit_features(tr.loc[[i], NUM].values, state_at(M, S, i), pd.Timestamp(tr.date[i]), tr.log_bets[i])
        maxdiff = max(maxdiff, np.abs(Xe - tr_oh.loc[[i], cols].values.astype(float)).max())
    print(f"feature-builder check on 30 real draws: max abs diff = {maxdiff:.2e}")
    assert maxdiff < 1e-9

    # 3. state before the first 2023 draw
    st = state_at(M, S, len(tr))
    last22 = tr[tr.date.str[:4] == "2022"]
    log_bets = float(np.log(last22.bets.median()))
    N_next = float(last22.bets.median())
    print(f"next draw {NEXT_DATE.date()} | tickets assumed = median of 2022 = {N_next:,.0f} | "
          f"previous draw {tr[NUM].values[-1].tolist()} + {S[-1]}")

    # 4. score all combinations
    allc = np.fromiter(chain.from_iterable(combinations(range(1, 50), 6)), dtype=np.int8, count=C49 * 6).reshape(-1, 6)
    pred = np.empty(C49, dtype=np.float32)
    for s in range(0, C49, a.chunk):
        Nc = allc[s:s + a.chunk].astype(np.int64)
        pred[s:s + a.chunk] = model.predict(explicit_features(Nc, st, NEXT_DATE, log_bets))
    lam0 = N_next / C49

    def share(p):
        lam = lam0 * np.exp(a0 + k * np.asarray(p, float))
        return (1 - np.exp(-lam)) / lam, 1 - np.exp(-lam)

    qs = [0, 0.1, 1, 10, 50, 90, 99, 99.9, 100]
    pq = np.percentile(pred, qs)
    res["percentiles"] = {str(q): dict(pop=float(v), share=float(share(v)[0]), p_share=float(share(v)[1]))
                          for q, v in zip(qs, pq)}
    order = np.argsort(pred)
    pick = lambda ids: [dict(numbers=allc[i].tolist(), pop=float(pred[i]), share=float(share(pred[i])[0]),
                             p_share=float(share(pred[i])[1])) for i in ids]
    res["coldest"] = pick(order[:10])
    res["hottest"] = pick(order[::-1][:10])
    examples = {"1 2 3 4 5 6": [1, 2, 3, 4, 5, 6], "birthday-like 3 7 8 12 19 25": [3, 7, 8, 12, 19, 25],
                "high 38 41 43 44 46 49": [38, 41, 43, 44, 46, 49]}
    res["examples"] = {}
    for name, c in examples.items():
        p = float(model.predict(explicit_features(np.array([c]), st, NEXT_DATE, log_bets))[0])
        res["examples"][name] = dict(pop=p, share=float(share(p)[0]), p_share=float(share(p)[1]))
    res["n_next"] = N_next
    res["share_random"] = float(share(0.0)[0])

    print("\npercentiles of predicted pop over all combinations (pop | expected share | P(share)):")
    for q, v in res["percentiles"].items():
        print(f"  {q:>5}%  {v['pop']:+.3f} | {v['share'] * 100:.1f}% | {v['p_share'] * 100:.1f}%")
    print("\ncoldest 10:")
    for r in res["coldest"]:
        print(f"  {r['numbers']}  pop {r['pop']:+.3f}  share {r['share'] * 100:.1f}%  P(share) {r['p_share'] * 100:.1f}%")
    print("hottest 10:")
    for r in res["hottest"]:
        print(f"  {r['numbers']}  pop {r['pop']:+.3f}  share {r['share'] * 100:.1f}%  P(share) {r['p_share'] * 100:.1f}%")
    print("examples:", json.dumps(res["examples"], indent=1))
    with open(Path(a.out) / "results_next_draw.json", "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1, default=float)


if __name__ == "__main__":
    main()
