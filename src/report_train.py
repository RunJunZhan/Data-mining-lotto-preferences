"""Train-period-only numbers and figures for the report draft.

Everything here uses the training period (draws before 2023-01-01) only:
  - summary statistics (Table: data)
  - exploratory analysis: Spearman of each candidate feature with pop, redundancy (Fig. 1)
  - yearly expanding-window CV (2015-2022, 8 folds) for baselines and our feature set
  - Ridge alpha tuning curve
  - Set A / B / C feature ablation (same model, same folds)
  - significance: paired t-test over folds + month-block bootstrap of the pooled R^2 gap
  - feature effects with month-block bootstrap CIs, VIF
  - slices (sales tercile, year) and the largest CV errors

The test period (2023-) is never used for anything.

Usage:
    python src/report_train.py --draws data/processed/draws_lotto649.csv --out report
"""
import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, ttest_rel
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pilot_train_cv import HIST_WARMUP, NUM, history_features, onehot  # noqa: E402

warnings.filterwarnings("ignore")
CV_YEARS = list(range(2015, 2023))
ALPHAS = [0.01, 0.1, 1, 3, 10, 30, 100, 300, 1000]
N_BOOT = 10000
RNG = np.random.default_rng(0)
BLUE, ORANGE, GRAY, INK = "#257de0", "#f47230", "#666666", "#191919"

A = ["low31", "low12", "num_sum"]
B = ["end8", "end4", "end6", "end9", "n_4_14_44"]
C = ["consec", "same_tail", "n_ap3", "n_odd_extreme"]
D = ["month_drawn", "day_drawn", "log_bets"]
DH = ["in_last1", "in_last2", "in_last3", "in_last5", "in_last10", "prev_special",
      "freq50", "gap_mean", "gap_max", "n_cold20"]
RAW = NUM + ["special", "log_bets", "year"]


def engineer(d):
    N = d[NUM].values
    tails = N % 10
    f = pd.DataFrame(index=d.index)
    f["end6"] = (tails == 6).sum(1)
    f["end9"] = (tails == 9).sum(1)
    f["n_4_14_44"] = np.isin(N, [4, 14, 44]).sum(1)
    f["same_tail"] = 6 - np.array([len(set(r)) for r in tails])
    f["n_ap3"] = [sum(1 for i in range(6) for j in range(i + 1, 6) for k in range(j + 1, 6)
                      if r[j] - r[i] == r[k] - r[j]) for r in N]
    odd = (N % 2).sum(1)
    f["n_odd_extreme"] = ((odd == 0) | (odd == 6)).astype(int)
    dt = pd.to_datetime(d.date)
    f["month_drawn"] = [int(m in r) for m, r in zip(dt.dt.month, N)]
    f["day_drawn"] = [int(x in r) for x, r in zip(dt.dt.day, N)]
    f["log_bets"] = np.log(d.bets)
    f["year"] = dt.dt.year
    return f


def ridge(alpha):
    return lambda: make_pipeline(StandardScaler(), Ridge(alpha=alpha))


def gbm():
    return HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_depth=3, random_state=0)


def cv_predict(make, X, y, yr, select_k=None, pool=None):
    """Out-of-fold predictions for the 8 yearly folds. select_k: top-k |Spearman| inside each fold."""
    oof = np.full(len(y), np.nan)
    for y0 in CV_YEARS:
        tr, te = yr < y0, yr == y0
        Xtr, Xte = X[tr], X[te]
        if select_k:
            rho = np.array([abs(spearmanr(Xtr[:, j], y[tr]).correlation) for j in range(X.shape[1])])
            keep = np.argsort(-np.nan_to_num(rho))[:select_k]
            if pool is not None:
                pool.append(keep)
            Xtr, Xte = Xtr[:, keep], Xte[:, keep]
        oof[te] = make().fit(Xtr, y[tr]).predict(Xte)
    return oof


def r2m(y, p):
    m = ~np.isnan(p)
    return r2_score(y[m], p[m])


def metrics(y, p, yr):
    mask = yr >= CV_YEARS[0]
    y, p, yr = y[mask], p[mask], yr[mask]
    fold = [r2_score(y[yr == y0], p[yr == y0]) for y0 in CV_YEARS]
    hot, pred_hot = y > 0, p > 0
    tp = (hot & pred_hot).sum()
    return dict(
        r2=r2_score(y, p), r2_fold_mean=float(np.mean(fold)), r2_fold_std=float(np.std(fold, ddof=1)),
        r2_folds=fold,
        rmse=float(np.sqrt(mean_squared_error(y, p))),
        spearman=float(spearmanr(y, p).correlation) if np.std(p) > 0 else float("nan"),
        precision=float(tp / pred_hot.sum()) if pred_hot.sum() else float("nan"),
        recall=float(tp / hot.sum()),
    )


def month_bootstrap_r2_gap(y, pa, pb, month):
    """95% CI of R2(a) - R2(b), resampling calendar months (keeps within-month dependence)."""
    months, inv = np.unique(month, return_inverse=True)
    M = len(months)
    agg = lambda v: np.bincount(inv, weights=v, minlength=M)
    n, sy, syy = agg(np.ones_like(y)), agg(y), agg(y ** 2)
    sa, sb = agg((y - pa) ** 2), agg((y - pb) ** 2)
    W = RNG.multinomial(M, np.ones(M) / M, size=N_BOOT)  # resample counts per month
    N_, SY, SYY = W @ n, W @ sy, W @ syy
    sst = SYY - SY ** 2 / N_
    gap = (W @ sb - W @ sa) / sst
    return float(np.percentile(gap, 2.5)), float(np.percentile(gap, 97.5))


def _json_default(o):
    try:
        return float(o)
    except (TypeError, ValueError):
        return str(o)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", default="data/processed/draws_lotto649.csv")
    ap.add_argument("--out", default="report")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(a.out)
    (out / "figs").mkdir(parents=True, exist_ok=True)
    res = {}

    d = pd.read_csv(a.draws)
    d = pd.concat([d, history_features(d), engineer(d)], axis=1)  # history uses past draws only
    t = d[d.split == "train"].iloc[HIST_WARMUP:].reset_index(drop=True)
    y = t["pop"].values
    yr = t.year.values
    month = t.date.str[:7].values
    E = [f"num{i}" for i in range(1, 50)]
    t[E] = onehot(t)

    # ---------- data summary (full train period, incl. warm-up draws) ----------
    tr_all = d[d.split == "train"]
    res["summary"] = dict(
        n_train=len(tr_all), n_used=len(t), first=tr_all.date.min(), last=tr_all.date.max(),
        bets_mean=tr_all.bets.mean(), bets_min=tr_all.bets.min(), bets_max=tr_all.bets.max(),
        normal_mean=tr_all.normal_winners.mean(), normal_min=int(tr_all.normal_winners.min()),
        normal_max=int(tr_all.normal_winners.max()),
        pop_mean=tr_all["pop"].mean(), pop_sd=tr_all["pop"].std(), pop_min=tr_all["pop"].min(),
        pop_max=tr_all["pop"].max(), hot_rate=float((tr_all["pop"] > 0).mean()),
        n_test=int((d.split == "test").sum()),
    )

    # ---------- EDA: Spearman with pop (train only) ----------
    cand = A + B + C + D + DH
    eda = []
    for c in cand:
        r = spearmanr(t[c], y)
        eda.append(dict(feature=c, rho=r.correlation, p=r.pvalue))
    res["eda_spearman"] = eda
    res["redundancy"] = {
        "low31~num_sum": spearmanr(t.low31, t.num_sum).correlation,
        "low31~low12": spearmanr(t.low31, t.low12).correlation,
        "in_last1~in_last2": spearmanr(t.in_last1, t.in_last2).correlation,
        "freq50~gap_mean": spearmanr(t.freq50, t.gap_mean).correlation,
    }
    res["low31_table"] = (t.assign(rate=t.normal_winners / t.bets * 1e5)
                          .groupby("low31").agg(n=("rate", "size"), rate=("rate", "mean"), pop=("pop", "mean"))
                          .reset_index().to_dict("records"))

    # ---------- feature sets ----------
    SETS = {
        "A_raw": RAW,
        "E_onehot": E,
        "ABCD": A + B + C + D,
        "C_ours_noDH": E + A + B + C + D,
        "C_ours": E + A + B + C + D + DH,
    }
    X = {k: t[v].values.astype(float) for k, v in SETS.items()}

    # ---------- Ridge alpha tuning on Set C ----------
    tune = {al: r2m(y, cv_predict(ridge(al), X["C_ours"], y, yr)) for al in ALPHAS}
    best_alpha = max(tune, key=tune.get)
    res["ridge_tuning"] = dict(curve=tune, best=best_alpha)
    R = ridge(best_alpha)

    # ---------- main comparison ----------
    zero = np.zeros_like(y)
    mean_oof = np.full(len(y), np.nan)
    for y0 in CV_YEARS:
        mean_oof[yr == y0] = y[yr < y0].mean()
    lr = lambda: LinearRegression()
    oof = {
        "Trivial: pop = 0": zero,
        "Trivial: train mean": mean_oof,
        "Simple: OLS on #<=31": cv_predict(lr, t[["low31"]].values, y, yr),
        "Simple: OLS on sum": cv_predict(lr, t[["num_sum"]].values, y, yr),
        "Strong: GBM, raw columns": cv_predict(gbm, X["A_raw"], y, yr),
        "Strong: Ridge, 49 one-hot": cv_predict(R, X["E_onehot"], y, yr),
        "Ours: Ridge, Set C w/o history": cv_predict(R, X["C_ours_noDH"], y, yr),
        "Ours: Ridge, Set C": cv_predict(R, X["C_ours"], y, yr),
        "Ours: GBM, Set C": cv_predict(gbm, X["C_ours"], y, yr),
    }
    res["main"] = {k: metrics(y, p, yr) for k, p in oof.items()}

    # significance: ours vs strongest baseline
    cv = yr >= CV_YEARS[0]
    ours, base = oof["Ours: Ridge, Set C"], oof["Strong: Ridge, 49 one-hot"]
    fa, fb = res["main"]["Ours: Ridge, Set C"]["r2_folds"], res["main"]["Strong: Ridge, 49 one-hot"]["r2_folds"]
    res["significance"] = dict(
        paired_t=dict(t=float(ttest_rel(fa, fb).statistic), p=float(ttest_rel(fa, fb).pvalue)),
        boot_ci_r2_gap=month_bootstrap_r2_gap(y[cv], ours[cv], base[cv], month[cv]),
        boot_ci_vs_noDH=month_bootstrap_r2_gap(y[cv], ours[cv], oof["Ours: Ridge, Set C w/o history"][cv], month[cv]),
        boot_ci_ridge_vs_gbm=month_bootstrap_r2_gap(y[cv], ours[cv], oof["Ours: GBM, Set C"][cv], month[cv]),
    )

    # ---------- Set A / B / C ablation (same model, same folds) ----------
    pool_cols = RAW + A + B + C + D + DH
    Xpool = t[pool_cols].values.astype(float)
    abl = {}
    for name, mk in [("Ridge", R), ("GBM", gbm)]:
        chosen = []
        abl[name] = {
            "Set A (raw)": metrics(y, cv_predict(mk, X["A_raw"], y, yr), yr),
            "Set B (top-5 Spearman)": metrics(y, cv_predict(mk, Xpool, y, yr, select_k=5, pool=chosen), yr),
            "Set C (ours)": metrics(y, cv_predict(mk, X["C_ours"], y, yr), yr),
        }
        abl[name]["setB_features_last_fold"] = [pool_cols[j] for j in chosen[-1]]
    # leave-one-group-out from Set C (Ridge)
    groups = {"A birthday": A, "B superstition": B, "C slip pattern": C, "D context": D,
              "D' history": DH, "E one-hot": E}
    full = res["main"]["Ours: Ridge, Set C"]["r2"]
    abl["drop_group"] = {}
    for g, cols in groups.items():
        keep = [c for c in SETS["C_ours"] if c not in cols]
        abl["drop_group"][g] = full - r2m(y, cv_predict(R, t[keep].values.astype(float), y, yr))
    # forward feature sequence A -> +B -> ... (Ridge)
    seq, cols = {}, []
    for g, gc in [("A", A), ("+B", B), ("+C", C), ("+D", D), ("+E", E), ("+D'", DH)]:
        cols = cols + gc
        seq[g] = r2m(y, cv_predict(R, t[cols].values.astype(float), y, yr))
    abl["forward"] = seq
    res["ablation"] = abl

    # ---------- feature effects (scalar model, no one-hot; month-block bootstrap) ----------
    S = A + B + C + D + DH
    XS = t[S].values.astype(float)
    mu, sd = XS.mean(0), XS.std(0)
    Z = (XS - mu) / sd
    fit = lambda Zb, yb: Ridge(alpha=1.0).fit(Zb, yb).coef_
    coef = fit(Z, y)
    months, inv = np.unique(month, return_inverse=True)
    idx_by_m = [np.where(inv == m)[0] for m in range(len(months))]
    boots = []
    for _ in range(1000):
        pick = RNG.integers(0, len(months), len(months))
        ii = np.concatenate([idx_by_m[m] for m in pick])
        boots.append(fit(Z[ii], y[ii]))
    boots = np.array(boots)
    # VIF
    vif = []
    for j in range(len(S)):
        others = np.delete(Z, j, 1)
        r2j = LinearRegression().fit(others, Z[:, j]).score(others, Z[:, j])
        vif.append(1 / (1 - r2j) if r2j < 1 else np.inf)
    res["effects"] = [dict(feature=f, per_sd=coef[j], ci=(np.percentile(boots[:, j], 2.5), np.percentile(boots[:, j], 97.5)),
                           per_unit=coef[j] / sd[j], pct_per_unit=(np.exp(coef[j] / sd[j]) - 1) * 100, vif=vif[j])
                      for j, f in enumerate(S)]
    res["effects_model_cv_r2"] = r2m(y, cv_predict(ridge(1.0), XS, y, yr))

    # per-number popularity (additive model, all used train draws)
    mE = Ridge(alpha=best_alpha).fit(X["E_onehot"], y)
    pop_num = mE.coef_ - mE.coef_.mean()
    res["number_popularity"] = {i + 1: float(v) for i, v in enumerate(pop_num)}

    # ---------- slices ----------
    q = pd.qcut(t.log_bets, 3, labels=["low", "mid", "high"]).astype(str).values
    sl = {}
    for g in ["low", "mid", "high"]:
        k = (q == g) & cv
        sl[f"sales_{g}"] = {m: r2_score(y[k], oof[m][k]) for m in ["Strong: Ridge, 49 one-hot", "Ours: Ridge, Set C", "Strong: GBM, raw columns"]}
        base_k = oof["Strong: Ridge, 49 one-hot"][k]
        sl[f"sales_{g}"]["slope_actual_on_additive"] = float(np.polyfit(base_k, y[k], 1)[0])
    res["slices"] = sl
    res["year_r2"] = {int(y0): {m: r2_score(y[yr == y0], oof[m][yr == y0]) for m in ["Strong: Ridge, 49 one-hot", "Ours: Ridge, Set C"]} for y0 in CV_YEARS}

    # ---------- largest CV errors ----------
    err = y - ours
    top = np.argsort(-np.nan_to_num(np.abs(err)))[:5]
    res["largest_errors"] = [dict(date=t.date[i], numbers=t.loc[i, NUM].tolist(), special=int(t.special[i]),
                                  actual=float(y[i]), pred=float(ours[i]), err=float(err[i]),
                                  in_last1=int(t.in_last1[i]), low31=int(t.low31[i]), bets=float(t.bets[i]))
                             for i in top]
    res["resid_vs_bets_rho"] = spearmanr(err[cv], t.log_bets[cv]).correlation
    res["resid_vs_year_rho"] = spearmanr(err[cv], yr[cv]).correlation

    # ---------- figures ----------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.edgecolor": GRAY, "axes.labelcolor": INK, "xtick.color": GRAY,
                         "ytick.color": GRAY, "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42})
    fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.1))
    # (a) pop by number of <=31
    groups_ = [y[t.low31 == k] for k in range(0, 7)]
    ks = [k for k in range(7) if len(groups_[k])]
    bp = ax[0].boxplot([groups_[k] for k in ks], positions=ks, widths=0.55, patch_artist=True, showfliers=False,
                       medianprops=dict(color=INK, lw=1.2), whiskerprops=dict(color=GRAY), capprops=dict(color=GRAY))
    for b in bp["boxes"]:
        b.set(facecolor="#b6d5f8", edgecolor=BLUE)
    ax[0].axhline(0, color=GRAY, lw=0.8, ls="--")
    ax[0].set_xlabel("Drawn numbers $\\leq$ 31 (count)")
    ax[0].set_ylabel("Popularity index (log ratio)")
    ax[0].set_title("(a) Birthday numbers", fontsize=8, loc="left")
    # (b) per-number popularity
    nums = np.arange(1, 50)
    cols = [BLUE if n <= 31 else ORANGE for n in nums]
    ax[1].bar(nums, pop_num * 100, color=cols, width=0.75)
    ax[1].axhline(0, color=GRAY, lw=0.8)
    ax[1].set_xlabel("Number")
    ax[1].set_ylabel("Effect on winners (%, log)")
    ax[1].set_title("(b) Per-number popularity", fontsize=8, loc="left")
    from matplotlib.patches import Patch
    ax[1].legend(handles=[Patch(color=BLUE, label="1-31"), Patch(color=ORANGE, label="32-49")], frameon=False,
                 fontsize=7, loc="upper right")
    # (c) additive-model residual by overlap with previous draw
    resid_add = y - oof["Strong: Ridge, 49 one-hot"]
    resid_add, ov = resid_add[cv], t.in_last1.values[cv]
    ks = [k for k in range(0, 7) if (ov == k).sum() >= 5]
    m_ = [resid_add[ov == k].mean() for k in ks]
    se_ = [resid_add[ov == k].std(ddof=1) / np.sqrt((ov == k).sum()) for k in ks]
    ax[2].errorbar(ks, m_, yerr=[1.96 * s for s in se_], color=BLUE, marker="o", ms=4, lw=1.5, capsize=2)
    ax[2].axhline(0, color=GRAY, lw=0.8, ls="--")
    for k, mm in zip(ks, m_):
        ax[2].annotate(f"n={(ov == k).sum()}", (k, mm), textcoords="offset points", xytext=(4, 4), fontsize=6, color=GRAY)
    ax[2].set_xlabel("Repeats from previous draw (count)")
    ax[2].set_ylabel("Residual of additive model")
    ax[2].set_title("(c) Gambler's fallacy", fontsize=8, loc="left")
    fig.tight_layout()
    fig.savefig(out / "figs" / "eda.pdf")
    fig.savefig(out / "figs" / "eda.png", dpi=200)

    with open(out / "results_train.json", "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1, default=_json_default, ensure_ascii=False)

    # ---------- console summary ----------
    print(json.dumps(res["summary"], default=_json_default, indent=1))
    print("\nEDA Spearman:", ", ".join(f"{e['feature']} {e['rho']:+.3f}" for e in eda))
    print("redundancy:", {k: round(v, 3) for k, v in res["redundancy"].items()})
    print("\nRidge tuning:", {k: round(v, 4) for k, v in tune.items()}, "best", best_alpha)
    print("\nMAIN (pooled R2 | fold mean±sd | RMSE | rho | P | R)")
    for k, m in res["main"].items():
        print(f"  {k:34s} {m['r2']:+.3f} | {m['r2_fold_mean']:+.3f}±{m['r2_fold_std']:.3f} | {m['rmse']:.4f} | "
              f"{m['spearman']:.3f} | {m['precision']:.3f} | {m['recall']:.3f}")
    print("\nsignificance:", json.dumps(res["significance"], default=_json_default))
    print("\nABLATION")
    for mname in ["Ridge", "GBM"]:
        for s, m in abl[mname].items():
            if isinstance(m, dict):
                print(f"  {mname} {s:24s} {m['r2']:.3f}  ({m['r2_fold_mean']:.3f}±{m['r2_fold_std']:.3f})")
        print(f"  {mname} Set B features (last fold): {abl[mname]['setB_features_last_fold']}")
    print("  drop group:", {k: round(v, 4) for k, v in abl["drop_group"].items()})
    print("  forward:", {k: round(v, 3) for k, v in abl["forward"].items()})
    print(f"\nEFFECTS (scalar model CV R2 = {res['effects_model_cv_r2']:.3f})")
    for e in res["effects"]:
        print(f"  {e['feature']:14s} perSD {e['per_sd']:+.4f} [{e['ci'][0]:+.4f},{e['ci'][1]:+.4f}]  "
              f"%/unit {e['pct_per_unit']:+.2f}  VIF {e['vif']:.1f}")
    print("\nSLICES:", json.dumps(sl, default=lambda v: round(float(v), 3)))
    print("YEAR R2:", {k: {m[:12]: round(v, 3) for m, v in vv.items()} for k, vv in res["year_r2"].items()})
    print("\nLARGEST ERRORS:")
    for e in res["largest_errors"]:
        print("  ", e)
    print("resid~bets", round(res["resid_vs_bets_rho"], 3), "resid~year", round(res["resid_vs_year_rho"], 3))
    top_pop = sorted(res["number_popularity"].items(), key=lambda kv: -kv[1])
    print("most popular:", [(k, round(v * 100, 1)) for k, v in top_pop[:6]],
          "least:", [(k, round(v * 100, 1)) for k, v in top_pop[-6:]])


if __name__ == "__main__":
    main()
