"""H5 (training period only) and the one-time test-set evaluation (2023-2026).

Part 1 - H5 "preferences weaken over the years", training draws only:
  (a) preference strength by year: slope of pop on the additive per-number profile (fitted on all
      training draws), per calendar year, and the interaction profile x year (controlling for
      profile x log sales, since sales also drift) with a month-block bootstrap CI;
  (b) feature x year interactions for the H1-H3 features in the scalar Ridge model, bootstrap CIs;
  (c) does adding profile x year improve the yearly CV R^2?

Part 2 - test set. Design frozen before this run: models, features, alpha = 10, decision threshold
(hot = predicted pop > 0, precision >= 0.80). Every model is refit on all training draws and
evaluated once on the 465 test draws. Nothing below is used to change any design choice.
The sequential model is not re-run here (needs a GPU / torch); it stays CV-only.

Usage:
    python src/test_eval.py --draws data/processed/draws_lotto649.csv --tickets data/llm/qwen05b_tickets.jsonl --out report
"""
import argparse
import json
import sys
import warnings
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_squared_error, r2_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pilot_train_cv import HIST_WARMUP, NUM, history_features, onehot  # noqa: E402
from report_train import A, B, C, CV_YEARS, D, DH, RAW, cv_predict, engineer, gbm, metrics, ridge  # noqa: E402

warnings.filterwarnings("ignore")
RNG = np.random.default_rng(1)
N_BOOT = 10000
THRESH_PREC = 0.80
C49 = comb(49, 6)


def test_metrics(y, p):
    hot, ph = y > 0, p > 0
    tp = (hot & ph).sum()
    return dict(r2=float(r2_score(y, p)), rmse=float(np.sqrt(mean_squared_error(y, p))),
                spearman=float(spearmanr(y, p).correlation) if np.std(p) > 0 else float("nan"),
                precision=float(tp / ph.sum()) if ph.sum() else float("nan"),
                recall=float(tp / hot.sum()), hot_rate=float(hot.mean()), pred_hot=int(ph.sum()))


def month_boot(y, preds, month, stat):
    """Month-block bootstrap: returns array (N_BOOT, ...) of stat(y_b, *preds_b)."""
    months, inv = np.unique(month, return_inverse=True)
    idx = [np.where(inv == m)[0] for m in range(len(months))]
    out = []
    for _ in range(N_BOOT):
        ii = np.concatenate([idx[m] for m in RNG.integers(0, len(months), len(months))])
        out.append(stat(y[ii], *[p[ii] for p in preds]))
    return np.array(out)


def ci(a):
    return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]


def poisson_fit(X, y, offset, iters=50):
    """Poisson GLM by IRLS; returns coef and standard errors."""
    beta = np.zeros(X.shape[1])
    beta[0] = np.log(max(y.mean(), 1e-6)) - offset.mean()
    for _ in range(iters):
        eta = offset + X @ beta
        mu = np.exp(eta)
        z = eta - offset + (y - mu) / mu
        W = mu
        XtW = X.T * W
        new = np.linalg.solve(XtW @ X, XtW @ z)
        if np.max(np.abs(new - beta)) < 1e-10:
            beta = new
            break
        beta = new
    mu = np.exp(offset + X @ beta)
    cov = np.linalg.inv((X.T * mu) @ X)
    return beta, np.sqrt(np.diag(cov))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", default="data/processed/draws_lotto649.csv")
    ap.add_argument("--tickets", default="data/llm/qwen05b_tickets.jsonl")
    ap.add_argument("--out", default="report")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    res = {"frozen_design": dict(alpha=10, threshold="hot = predicted pop > 0", precision_target=THRESH_PREC,
                                 final_model="Ridge, A-E + D'")}

    d = pd.read_csv(a.draws)
    d = pd.concat([d, history_features(d), engineer(d)], axis=1)  # history uses earlier draws only
    E = [f"num{i}" for i in range(1, 50)]
    d[E] = onehot(d)
    t = d[d.split == "train"].iloc[HIST_WARMUP:].reset_index(drop=True)
    s = d[d.split == "test"].reset_index(drop=True)
    y, yr, month = t["pop"].values, t.year.values, t.date.str[:7].values
    ys, yrs, months = s["pop"].values, s.year.values, s.date.str[:7].values

    # ================= Part 1: H5 (training draws only) =================
    h5 = {}
    theta = Ridge(alpha=10).fit(t[E].values, y).coef_
    prof = t[E].values @ (theta - theta.mean())
    prof = prof - prof.mean()
    h5["slope_by_year"] = {int(y0): float(np.polyfit(prof[yr == y0], y[yr == y0], 1)[0])
                           for y0 in sorted(set(yr))}
    yz = (yr - yr.mean()) / 10.0                      # per decade
    lb = t.log_bets.values
    lbz = (lb - lb.mean()) / lb.std()
    Xi = np.c_[np.ones_like(prof), prof, prof * yz, prof * lbz, yz, lbz]
    fit_i = lambda yy, P, YZ, LBZ: np.linalg.lstsq(np.c_[np.ones_like(P), P, P * YZ, P * LBZ, YZ, LBZ], yy,
                                                   rcond=None)[0]
    b = np.linalg.lstsq(Xi, y, rcond=None)[0]
    bb = month_boot(y, [prof, yz, lbz], month, fit_i)
    h5["profile_model"] = dict(slope=float(b[1]), slope_x_decade=float(b[2]), ci_x_decade=ci(bb[:, 2]),
                               slope_x_logsales_sd=float(b[3]), ci_x_logsales=ci(bb[:, 3]))
    # same without the sales control
    fit_n = lambda yy, P, YZ: np.linalg.lstsq(np.c_[np.ones_like(P), P, P * YZ, YZ], yy, rcond=None)[0]
    bn = np.linalg.lstsq(np.c_[np.ones_like(prof), prof, prof * yz, yz], y, rcond=None)[0]
    bbn = month_boot(y, [prof, yz], month, fit_n)
    h5["profile_model_nosales"] = dict(slope_x_decade=float(bn[2]), ci_x_decade=ci(bbn[:, 2]))

    # (b) feature x year interactions in the scalar model
    S = A + B + C + D + DH
    KEY = ["low12", "low31", "end8", "n_4_14_44", "in_last1"]
    Z = t[S].values.astype(float)
    Z = (Z - Z.mean(0)) / Z.std(0)
    kz = t[KEY].values.astype(float)
    kz = (kz - kz.mean(0)) / kz.std(0)
    XI = np.c_[Z, kz * yz[:, None], yz]
    fit_f = lambda yy, X: Ridge(alpha=1.0).fit(X, yy).coef_
    cf = fit_f(y, XI)
    months_u, inv = np.unique(month, return_inverse=True)
    idx = [np.where(inv == m)[0] for m in range(len(months_u))]
    boots = []
    for _ in range(2000):
        ii = np.concatenate([idx[m] for m in RNG.integers(0, len(months_u), len(months_u))])
        boots.append(fit_f(y[ii], XI[ii]))
    boots = np.array(boots)
    h5["feature_x_decade"] = {k: dict(main_per_sd=float(cf[S.index(k)]), x_decade=float(cf[len(S) + j]),
                                      ci=ci(boots[:, len(S) + j]))
                              for j, k in enumerate(KEY)}
    # (c) CV: does profile x year help the final model?  (profile re-fitted inside each fold)
    Xfull = t[E + A + B + C + D + DH].values.astype(float)
    oof_base = cv_predict(ridge(10), Xfull, y, yr)
    oof_int = np.full(len(y), np.nan)
    for y0 in CV_YEARS:
        tr, te = yr < y0, yr == y0
        th = Ridge(alpha=10).fit(t[E].values[tr], y[tr]).coef_
        pr = t[E].values @ (th - th.mean())
        Xa = np.c_[Xfull, pr * yz, yz]
        oof_int[te] = ridge(10)().fit(Xa[tr], y[tr]).predict(Xa[te])
    h5["cv_r2"] = dict(final=metrics(y, oof_base, yr)["r2"], final_plus_profile_x_year=metrics(y, oof_int, yr)["r2"])
    cvm = yr >= CV_YEARS[0]
    h5["resid_vs_year_rho"] = float(spearmanr(y[cvm] - oof_base[cvm], yr[cvm]).correlation)
    res["H5"] = h5

    # ================= Part 2: test set, evaluated once =================
    # group F (0.5B LLM, static prompts; built without any lottery label)
    tk = pd.read_json(a.tickets, lines=True)
    tk = tk[tk.numbers.notna() & (tk.kind == "static")]
    cnt = np.bincount(np.array(tk.numbers.tolist()).ravel() - 1, minlength=49)
    w_l = (cnt + 1) / (cnt.sum() + 49) * 6
    b_l = np.log(w_l / (6 / 49))
    b_l -= b_l.mean()
    t["F"] = 3 / 7 * (t[E].values @ b_l)
    s["F"] = 3 / 7 * (s[E].values @ b_l)

    R = ridge(10)
    lr = lambda: LinearRegression()
    specs = {  # name: (factory, columns)
        "Trivial: pop = 0": None,
        "Trivial: train mean": "mean",
        "Simple: OLS on #<=31": (lr, ["low31"]),
        "Simple: OLS on sum": (lr, ["num_sum"]),
        "Strong: GBM, raw columns": (gbm, RAW),
        "Strong: Ridge, 49 one-hot": (R, E),
        "Ours: Ridge, A-E (no history)": (R, E + A + B + C + D),
        "Ours: GBM, A-E + D'": (gbm, E + A + B + C + D + DH),
        "Ours: Ridge, A-E + D'": (R, E + A + B + C + D + DH),
        "Ridge A-D + D' (no one-hot)": (R, A + B + C + D + DH),
        "Ridge A-D + D' + F": (R, A + B + C + D + DH + ["F"]),
    }
    pred = {}
    for k, sp in specs.items():
        if sp is None:
            pred[k] = np.zeros(len(s))
        elif sp == "mean":
            pred[k] = np.full(len(s), y.mean())
        else:
            mk, cols = sp
            pred[k] = mk().fit(t[cols].values.astype(float), y).predict(s[cols].values.astype(float))
    res["test"] = {k: test_metrics(ys, p) for k, p in pred.items()}
    res["test_n"] = int(len(s))
    res["test_year_r2"] = {int(y0): float(r2_score(ys[yrs == y0], pred["Ours: Ridge, A-E + D'"][yrs == y0]))
                           for y0 in sorted(set(yrs))}

    fin = pred["Ours: Ridge, A-E + D'"]
    r2gap = lambda yy, pa, pb: (((yy - pb) ** 2).sum() - ((yy - pa) ** 2).sum()) / ((yy - yy.mean()) ** 2).sum()
    sig = {}
    for other in ["Strong: Ridge, 49 one-hot", "Strong: GBM, raw columns", "Ours: Ridge, A-E (no history)",
                  "Ours: GBM, A-E + D'"]:
        g = month_boot(ys, [fin, pred[other]], months, r2gap)
        sig[f"final_vs_{other}"] = dict(gap=float(r2gap(ys, fin, pred[other])), ci=ci(g))
    g = month_boot(ys, [pred["Ridge A-D + D' + F"], pred["Ridge A-D + D' (no one-hot)"]], months, r2gap)
    sig["F_gain_noE"] = dict(gap=float(r2gap(ys, pred["Ridge A-D + D' + F"], pred["Ridge A-D + D' (no one-hot)"])),
                             ci=ci(g))

    def prec(yy, pp):
        ph = pp > 0
        return ((yy > 0) & ph).sum() / max(ph.sum(), 1)
    sig["final_precision_ci"] = ci(month_boot(ys, [fin], months, prec))
    res["test_sig"] = sig

    # stability of the per-number profile: slope of test pop on the training-period profile
    pro_s = s[E].values @ (theta - theta.mean())
    res["test_profile_slope"] = float(np.polyfit(pro_s - pro_s.mean(), ys, 1)[0])
    res["train_profile_slope"] = float(np.polyfit(prof, y, 1)[0])

    # largest test errors (final model)
    err = ys - fin
    top = np.argsort(-np.abs(err))[:6]
    res["largest_test_errors"] = [dict(
        date=s.date[i], weekday=pd.Timestamp(s.date[i]).day_name(), numbers=s.loc[i, NUM].tolist(),
        special=int(s.special[i]), actual=float(ys[i]), pred=float(fin[i]), err=float(err[i]),
        bets=float(s.bets[i]), in_last1=int(s.in_last1[i]), low31=int(s.low31[i]), low12=int(s.low12[i]),
        num_sum=int(s.num_sum[i]), freq50=float(s.freq50[i]), end8=int(s.end8[i]),
        n_4_14_44=int(s.n_4_14_44[i]), consec=int(s.consec[i]), n_ap3=int(s.n_ap3[i]),
        month_drawn=int(s.month_drawn[i]), day_drawn=int(s.day_drawn[i]),
        jackpot_winners=int(s.jackpot_winners[i])) for i in top]
    res["test_resid_vs_bets_rho"] = float(spearmanr(err, s.log_bets).correlation)
    res["test_bias_mean_err"] = float(err.mean())
    res["test_resid_vs_time_rho"] = float(spearmanr(err, np.arange(len(err))).correlation)
    res["test_share_underpredicted_top10"] = float(np.mean(err[np.argsort(-np.abs(err))[:10]] > 0))

    # jackpot co-winners: does predicted pop (pre-draw info + sales) explain jackpot winner counts?
    off = np.log(s.bets.values / C49)
    J = s.jackpot_winners.values.astype(float)
    bp, sep = poisson_fit(np.c_[np.ones(len(s)), fin], J, off)
    ba, sea = poisson_fit(np.c_[np.ones(len(s)), ys], J, off)
    q = pd.qcut(fin, 2, labels=["cold", "hot"]).astype(str)
    jk = {}
    for g_ in ["cold", "hot"]:
        k = q == g_
        jk[g_] = dict(draws=int(k.sum()), jackpot_winners=int(J[k].sum()),
                      expected_random=float((s.bets.values[k] / C49).sum()),
                      draws_with_jackpot=int((J[k] > 0).sum()))
    res["test_jackpot"] = dict(k_pred=float(bp[1]), se_pred=float(sep[1]), k_actual=float(ba[1]),
                               se_actual=float(sea[1]), by_half=jk, total=int(J.sum()))

    with open(Path(a.out) / "results_test.json", "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1, default=float, ensure_ascii=False)

    # ---------- console ----------
    print("=== H5 (train only) ===")
    print("slope by year:", {k: round(v, 2) for k, v in h5["slope_by_year"].items()})
    print("profile model:", json.dumps(h5["profile_model"], default=float))
    print("profile model (no sales ctrl):", json.dumps(h5["profile_model_nosales"], default=float))
    for k, v in h5["feature_x_decade"].items():
        print(f"  {k:10s} main {v['main_per_sd']:+.4f}  x decade {v['x_decade']:+.4f} CI [{v['ci'][0]:+.4f},{v['ci'][1]:+.4f}]")
    print("CV R2:", h5["cv_r2"], "resid~year", round(h5["resid_vs_year_rho"], 3))
    print(f"\n=== TEST ({len(s)} draws, hot rate {res['test']['Trivial: pop = 0']['hot_rate']:.3f}) ===")
    print("R2 | RMSE | rho | P | R")
    for k, m in res["test"].items():
        print(f"  {k:32s} {m['r2']:+.3f} | {m['rmse']:.4f} | {m['spearman']:.3f} | {m['precision']:.3f} | {m['recall']:.3f}")
    print("test year R2:", {k: round(v, 3) for k, v in res["test_year_r2"].items()})
    print("sig:", json.dumps(sig, default=float, indent=0))
    print("profile slope train/test:", round(res["train_profile_slope"], 3), round(res["test_profile_slope"], 3))
    print("largest test errors:")
    for e in res["largest_test_errors"]:
        print("  ", e)
    print("resid~bets", round(res["test_resid_vs_bets_rho"], 3), "mean err", round(res["test_bias_mean_err"], 4),
          "resid~time", round(res["test_resid_vs_time_rho"], 3),
          "top10 under-pred share", res["test_share_underpredicted_top10"])
    print("jackpot:", json.dumps(res["test_jackpot"], default=float))


if __name__ == "__main__":
    main()
