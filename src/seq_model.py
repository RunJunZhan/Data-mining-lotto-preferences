"""Sequential model (README §5.1 main method), training period only.

pop_hat(t) = static linear part (one-hot E + groups A-D)  +  sum over the six drawn numbers i of u(h_{i,t})
where h_{i,t} encodes number i's own raw history over the previous K draws (drawn as a main number?
drawn as the special number?), concatenated with a learned embedding of i, using a GRU or a one-layer
self-attention encoder (SASRec-style). The encoder is shared by all 49 numbers.

(A first version encoded the whole 98-d draw vector into one hidden state and read out 49 shifts; it
could not beat the model without history (CV R^2 0.67-0.70), because a 16-d state cannot keep track of
which of 49 numbers appeared recently. The per-number design removes that bottleneck.)

Same yearly expanding-window CV (2015-2022) as src/report_train.py. Inside each training fold the
last 15% of draws are used for early stopping. Predictions are averaged over 3 seeds.

Usage:
    python src/seq_model.py --draws data/processed/draws_lotto649.csv --out report
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pilot_train_cv import HIST_WARMUP, NUM, history_features, onehot  # noqa: E402
from report_train import (A, B, C, CV_YEARS, D, DH, cv_predict, engineer, metrics,  # noqa: E402
                          month_bootstrap_r2_gap, ridge)
from scipy.stats import ttest_rel  # noqa: E402

SEEDS = [0, 1, 2]
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class SeqPop(torch.nn.Module):
    def __init__(self, n_static, H, K, kind, emb=4):
        super().__init__()
        self.kind, self.K = kind, K
        self.static = torch.nn.Linear(n_static, 1)
        self.emb = torch.nn.Embedding(49, emb)
        if kind == "gru":
            self.enc = torch.nn.GRU(2 + emb, H, batch_first=True)
        else:
            self.inp = torch.nn.Linear(2 + emb, H)
            self.pos = torch.nn.Parameter(torch.zeros(K, H))
            self.enc = torch.nn.TransformerEncoderLayer(H, nhead=2, dim_feedforward=2 * H, dropout=0.1,
                                                        batch_first=True)
        self.drop = torch.nn.Dropout(0.1)
        self.out = torch.nn.Linear(H, 1)
        torch.nn.init.zeros_(self.out.weight)
        torch.nn.init.zeros_(self.out.bias)

    def forward(self, xs, hist, ids):
        # hist: (n, 6, K, 2) history of the six drawn numbers; ids: (n, 6) number index 0..48
        n = hist.shape[0]
        e = self.emb(ids)[:, :, None, :].expand(-1, -1, self.K, -1)
        x = torch.cat([hist, e], -1).reshape(n * 6, self.K, -1)
        if self.kind == "gru":
            h = self.enc(x)[1][-1]
        else:
            h = self.enc(self.inp(x) + self.pos)[:, -1]
        u = self.out(self.drop(h)).reshape(n, 6)
        return self.static(xs).squeeze(1) + u.sum(1)


def fit_predict(Xs_tr, S_tr, D_tr, y_tr, Xs_te, S_te, D_te, H, K, kind, seed, epochs=600, patience=60, min_epochs=100):
    torch.manual_seed(seed)
    mu, sd = Xs_tr.mean(0), Xs_tr.std(0) + 1e-8
    f = lambda X: torch.tensor((X - mu) / sd, dtype=torch.float32, device=DEV)
    T = lambda X: torch.tensor(X, dtype=torch.float32, device=DEV)
    n = len(y_tr)
    cut = int(n * 0.85)  # time-ordered early-stopping split inside the training fold
    xs, sq, dr, yy = f(Xs_tr), T(S_tr), torch.tensor(D_tr, device=DEV), T(y_tr)
    m = SeqPop(Xs_tr.shape[1], H, K, kind).to(DEV)
    r = Ridge(alpha=10).fit((Xs_tr[:cut] - mu) / sd, y_tr[:cut])  # warm start of the static part
    with torch.no_grad():
        m.static.weight.copy_(torch.tensor(r.coef_[None], dtype=torch.float32, device=DEV))
        m.static.bias.fill_(float(r.intercept_))
    hist_params = [p for n_, p in m.named_parameters() if not n_.startswith("static.")]
    opt = torch.optim.AdamW([{"params": m.static.parameters(), "lr": 1e-3, "weight_decay": 0.0},
                             {"params": hist_params, "lr": 1e-2, "weight_decay": 1e-3}])
    best, best_state, bad = np.inf, None, 0
    for ep in range(epochs):
        m.train()
        opt.zero_grad()
        loss = ((m(xs[:cut], sq[:cut], dr[:cut]) - yy[:cut]) ** 2).mean()
        loss.backward()
        opt.step()
        m.eval()
        with torch.no_grad():
            v = ((m(xs[cut:], sq[cut:], dr[cut:]) - yy[cut:]) ** 2).mean().item()
        if v < best - 1e-7:
            best, bad = v, 0
            best_state = {k: t.clone() for k, t in m.state_dict().items()}
        else:
            bad += 1
            if bad >= patience and ep >= min_epochs:
                break
    m.load_state_dict(best_state)
    m.eval()
    with torch.no_grad():
        return m(f(Xs_te), T(S_te), torch.tensor(D_te, device=DEV)).cpu().numpy(), ep + 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", default="data/processed/draws_lotto649.csv")
    ap.add_argument("--out", default="report")
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--configs", default="all", help="'all' or e.g. gru_H16_K10,attn_H32_K30")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    torch.set_num_threads(a.threads)

    d = pd.read_csv(a.draws)
    d = pd.concat([d, history_features(d), engineer(d)], axis=1)
    n_all = len(d)
    Mm = np.zeros((n_all, 49))
    Ms = np.zeros((n_all, 49))
    for i, r in enumerate(d[NUM].values):
        Mm[i, r - 1] = 1
    Ms[np.arange(n_all), d.special.values - 1] = 1

    rows = np.where(d.split.values == "train")[0][HIST_WARMUP:]  # same 1,680 draws as report_train.py
    t = d.iloc[rows].reset_index(drop=True)
    E = onehot(t)
    y, yr = t["pop"].values, t.year.values
    month = t.date.str[:7].values
    Xs = np.c_[E, t[A + B + C + D].values].astype(float)
    Xs_dh = np.c_[Xs, t[DH].values].astype(float)
    ids = t[NUM].values - 1

    def seq_windows(K):
        W = np.zeros((len(rows), 6, K, 2), dtype=np.float32)
        for j, i in enumerate(rows):
            lo = max(0, i - K)
            for c in range(6):
                W[j, c, K - (i - lo):, 0] = Mm[lo:i, ids[j, c]]  # only draws before draw i
                W[j, c, K - (i - lo):, 1] = Ms[lo:i, ids[j, c]]
        return W

    def cv_seq(H, K, kind, Xstatic):
        W = seq_windows(K)
        oof = np.full(len(y), np.nan)
        eps = []
        for y0 in CV_YEARS:
            tr, te = yr < y0, yr == y0
            ps = []
            for s in SEEDS:
                p, ep = fit_predict(Xstatic[tr], W[tr], ids[tr], y[tr], Xstatic[te], W[te], ids[te], H, K, kind, s)
                ps.append(p)
                eps.append(ep)
            oof[te] = np.mean(ps, 0)
        return oof, float(np.mean(eps))

    res = {"grid": {}}
    t0 = time.time()
    grid = [f"{k}_H{h}_K{kk}" for k in ["gru", "attn"] for h in [8, 16] for kk in [10, 30, 50]]
    if a.configs == "small":  # CPU-friendly subset
        grid = ["gru_H8_K10", "gru_H16_K10", "gru_H8_K30", "attn_H8_K10", "attn_H8_K30"]
    elif a.configs != "all":
        grid = a.configs.split(",")
    for cfg in grid:
        kind, H, K = cfg.split("_")[0], int(cfg.split("_")[1][1:]), int(cfg.split("_")[2][1:])
        oof, ep = cv_seq(H, K, kind, Xs)
        m = metrics(y, oof, yr)
        res["grid"][cfg] = dict(r2=m["r2"], mean=m["r2_fold_mean"], sd=m["r2_fold_std"], epochs=ep)
        print(f"{kind:4s} H={H:2d} K={K:2d}: CV R2 {m['r2']:.3f} ({m['r2_fold_mean']:.3f}±{m['r2_fold_std']:.3f}), "
              f"mean epochs {ep:.0f}  [{time.time() - t0:.0f}s]", flush=True)
    best = max(res["grid"], key=lambda k: res["grid"][k]["r2"])
    kind, H, K = best.split("_")[0], int(best.split("_")[1][1:]), int(best.split("_")[2][1:])
    res["best"] = best
    print(f"best config: {best}  (device {DEV})")

    oof_seq, _ = cv_seq(H, K, kind, Xs)
    oof_seq_dh, _ = cv_seq(H, K, kind, Xs_dh)
    oof_ridge = cv_predict(ridge(10), np.c_[E, t[A + B + C + D + DH].values].astype(float), y, yr)
    oof_ridge_nodh = cv_predict(ridge(10), Xs, y, yr)
    out = {"Ridge A-E (no history)": oof_ridge_nodh, "Ridge A-E + D'": oof_ridge,
           f"Seq ({best}), raw history": oof_seq, f"Seq ({best}) + D'": oof_seq_dh}
    res["main"] = {k: metrics(y, v, yr) for k, v in out.items()}
    cv = yr >= CV_YEARS[0]
    res["sig"] = {
        "seq_vs_ridge_full": dict(ci=month_bootstrap_r2_gap(y[cv], oof_seq[cv], oof_ridge[cv], month[cv]),
                                  t=ttest_rel(res["main"][f"Seq ({best}), raw history"]["r2_folds"],
                                              res["main"]["Ridge A-E + D'"]["r2_folds"]).pvalue),
        "seq_vs_ridge_nohist": dict(ci=month_bootstrap_r2_gap(y[cv], oof_seq[cv], oof_ridge_nodh[cv], month[cv])),
        "seqdh_vs_ridge_full": dict(ci=month_bootstrap_r2_gap(y[cv], oof_seq_dh[cv], oof_ridge[cv], month[cv]),
                                    t=ttest_rel(res["main"][f"Seq ({best}) + D'"]["r2_folds"],
                                                res["main"]["Ridge A-E + D'"]["r2_folds"]).pvalue),
    }
    for k, m in res["main"].items():
        print(f"  {k:36s} {m['r2']:.3f} ({m['r2_fold_mean']:.3f}±{m['r2_fold_std']:.3f}) rmse {m['rmse']:.4f} "
              f"rho {m['spearman']:.3f} P {m['precision']:.3f} R {m['recall']:.3f}")
    print("significance:", json.dumps(res["sig"], default=float))
    np.save(Path(a.out) / "oof_seq.npy", np.c_[oof_seq, oof_seq_dh, oof_ridge])
    with open(Path(a.out) / "results_seq.json", "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1, default=float)


if __name__ == "__main__":
    main()
