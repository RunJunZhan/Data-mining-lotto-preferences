"""Build the per-draw table for 大樂透 and reproduce the sanity checks / pilot numbers in README_lotto.md.

popularity index  pop = log( 普獎 winners / (bets * P_theory) )
  - 普獎 = exactly 3 of the 6 main numbers (special number not matched), fixed NT$400
  - bets = sellAmount / 50 (NT$50 per bet)
  - If every ticket were a uniformly random combination, E[pop] ~= 0 for every draw regardless of
    which numbers were drawn. pop > 0 means the drawn numbers were *popular* with players.

Usage:
    python src/pilot_eda.py --raw data/raw --out data/processed/draws_lotto649.csv
"""
import argparse
import json
import sys
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

TEST_START = "2023-01-01"  # pre-registered time split (README §5.2)
P_NORMAL = comb(6, 3) * comb(42, 3) / comb(49, 6)  # 3 main hits, special not hit
P_FOUR = comb(6, 4) * comb(42, 2) / comb(49, 6)    # 4 main hits, special not hit (伍獎)


def build(raw):
    r = json.loads((Path(raw) / "lotto649.json").read_text(encoding="utf-8"))
    rows = []
    for d in r:
        main = sorted(d["drawNumberSize"][:6])
        bets = d["sellAmount"] / 50
        rows.append(dict(
            period=d["period"], date=d["lotteryDate"][:10], bets=bets,
            jackpot_winners=d["jackpotAssign"]["winnerCount"],
            normal_winners=d["normalAssign"]["winnerCount"],
            four_winners=d["fifthAssign"]["winnerCount"],
            n1=main[0], n2=main[1], n3=main[2], n4=main[3], n5=main[4], n6=main[5],
            special=d["drawNumberSize"][6],
            low31=sum(x <= 31 for x in main), low12=sum(x <= 12 for x in main),
            consec=sum(b - a == 1 for a, b in zip(main, main[1:])),
            end8=sum(x % 10 == 8 for x in main), end4=sum(x % 10 == 4 for x in main),
            num_sum=sum(main),
        ))
    df = pd.DataFrame(rows).drop_duplicates("period").sort_values("date").reset_index(drop=True)
    df["pop"] = np.log(df.normal_winners / (df.bets * P_NORMAL))
    df["split"] = np.where(df.date < TEST_START, "train", "test")
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", default="data/processed/draws_lotto649.csv")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    df = build(a.raw)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)

    print(f"draws: {len(df)}  ({df.date.min()} ~ {df.date.max()})")
    print(df.split.value_counts().to_dict())

    print("\n[sanity] winners per 100k bets, observed mean vs theory")
    print(f"  普獎 (3 hits): {(df.normal_winners / df.bets).mean() * 1e5:.1f} vs {P_NORMAL * 1e5:.1f}")
    print(f"  伍獎 (4 hits): {(df.four_winners / df.bets).mean() * 1e5:.2f} vs {P_FOUR * 1e5:.2f}")

    print("\n[pilot, ALL draws -- already seen before the split was fixed] Spearman rho with pop")
    for c in ["num_sum", "low31", "low12", "end8", "end4", "consec"]:
        rho, p = spearmanr(df[c], df["pop"])
        print(f"  {c:8s} rho={rho:+.3f}  p={p:.1e}")
    t = df.assign(per100k=df.normal_winners / df.bets * 1e5).groupby("low31").agg(
        draws=("pop", "size"), normal_per_100k=("per100k", "mean"),
        any_jackpot=("jackpot_winners", lambda s: (s > 0).mean()))
    print(t.round(3).to_string())

    tr = df[df.split == "train"]
    noise = (1 / tr.normal_winners).mean()  # Poisson variance of log count ~ 1/count
    print(f"\n[train] var(pop)={tr['pop'].var():.5f}  Poisson noise var~{noise:.5f}  "
          f"=> best achievable R^2 ~ {1 - noise / tr['pop'].var():.3f}")


if __name__ == "__main__":
    main()
