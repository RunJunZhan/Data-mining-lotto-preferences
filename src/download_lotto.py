"""Download Taiwan Lottery draw history (大樂透 Lotto 6/49, 威力彩 Super Lotto 6/38) from the
official public API used by www.taiwanlottery.com.

Usage:
    python src/download_lotto.py --out_dir data/raw
    python src/download_lotto.py --out_dir data/raw --game lotto649 --start 2007-01 --end 2026-12
"""
import argparse
import json
import time
import urllib.request
from pathlib import Path

API = "https://api.taiwanlottery.com/TLCAPIWeB/Lottery/{endpoint}?period&month={ym}&pageNum=1&pageSize=50"
GAMES = {
    # name: (endpoint, json key, first month with data)
    "lotto649": ("Lotto649Result", "lotto649Res", "2007-01"),
    "super638": ("SuperLotto638Result", "superLotto638Res", "2008-01"),
}


def months(start, end):
    y, m = map(int, start.split("-"))
    ey, em = map(int, end.split("-"))
    while (y, m) <= (ey, em):
        yield f"{y}-{m:02d}"
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)


def download(game, start, end, sleep):
    endpoint, key, first = GAMES[game]
    rows, failed = [], []
    for ym in months(max(start or first, first), end):
        url = API.format(endpoint=endpoint, ym=ym)
        try:
            with urllib.request.urlopen(url, timeout=30) as r:
                d = json.load(r)
            rows += (d.get("content") or {}).get(key) or []
        except Exception as e:  # keep going; report at the end
            failed.append((ym, str(e)))
        time.sleep(sleep)
    # de-duplicate by period and sort by date
    rows = sorted({d["period"]: d for d in rows}.values(), key=lambda d: d["lotteryDate"])
    return rows, failed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="data/raw")
    ap.add_argument("--game", choices=list(GAMES) + ["all"], default="all")
    ap.add_argument("--start", default=None, help="YYYY-MM (default: first month of the game)")
    ap.add_argument("--end", default=time.strftime("%Y-%m"))
    ap.add_argument("--sleep", type=float, default=0.3)
    a = ap.parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for g in (GAMES if a.game == "all" else [a.game]):
        rows, failed = download(g, a.start, a.end, a.sleep)
        (out / f"{g}.json").write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
        print(f"{g}: {len(rows)} draws, {rows[0]['lotteryDate'][:10]} ~ {rows[-1]['lotteryDate'][:10]}; failed months: {failed}")


if __name__ == "__main__":
    main()
