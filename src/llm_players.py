"""Simulate Taiwanese lotto players with a small instruction-tuned LLM (README group F, H6).

Each prompt gives a persona (age, gender, birthday) and asks for one 6/49 ticket.
Half of the prompts also show a previous draw (a random TRAINING-period draw), so we can
measure whether the LLM avoids recently drawn numbers.

Output: one JSON line per generated ticket (appended; the script resumes where it stopped).

--model_dir accepts a local folder or a Hugging Face id (e.g. Qwen/Qwen2.5-3B-Instruct on Kaggle).
On a GPU the model runs in float16; with several GPUs it is split across them (device_map="auto").

Usage:
    python src/llm_players.py --model_dir ~/.cache/hf_local/Qwen2.5-0.5B-Instruct \
        --draws data/processed/draws_lotto649.csv --out data/llm/qwen05b_tickets.jsonl \
        --n_static 3000 --n_history 3000
"""
import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

SYSTEM = "你是一位住在台灣、常買大樂透的玩家。"
USER = ("你是{age}歲的{gender}性，生日是{m}月{d}日。{prev}"
        "現在你要買一張大樂透，從 1 到 49 選 6 個不重複的號碼。"
        "請用你平常選號的方式，只回答 6 個號碼，用逗號分隔，不要解釋。")
PREV = "上一期開出的號碼是 {nums}，特別號 {sp}。"
DAYS = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]


def parse(text):
    seen = []
    for x in re.findall(r"\d+", text):
        v = int(x)
        if 1 <= v <= 49 and v not in seen:
            seen.append(v)
    return sorted(seen[:6]) if len(seen) >= 6 else None


def make_persona(rng, train, with_prev):
    m = int(rng.integers(1, 13))
    p = dict(age=int(rng.integers(20, 70)), gender=str(rng.choice(["男", "女"])), m=m,
             d=int(rng.integers(1, DAYS[m - 1] + 1)), prev=None)
    if with_prev:
        r = train.iloc[int(rng.integers(0, len(train)))]
        p["prev"] = dict(period=int(r.period), nums=[int(r[f"n{i}"]) for i in range(1, 7)], sp=int(r.special))
    return p


def prompt_text(tok, p):
    prev = PREV.format(nums="、".join(map(str, p["prev"]["nums"])), sp=p["prev"]["sp"]) if p["prev"] else ""
    msgs = [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": USER.format(age=p["age"], gender=p["gender"], m=p["m"], d=p["d"], prev=prev)}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", default=os.path.expanduser("~/.cache/hf_local/Qwen2.5-0.5B-Instruct"))
    ap.add_argument("--draws", default="data/processed/draws_lotto649.csv")
    ap.add_argument("--out", default="data/llm/qwen05b_tickets.jsonl")
    ap.add_argument("--n_static", type=int, default=3000)
    ap.add_argument("--n_history", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dtype", default="auto", choices=["auto", "float32", "bfloat16", "float16"])
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    torch.set_num_threads(a.threads)

    d = pd.read_csv(a.draws)
    train = d[d.split == "train"].reset_index(drop=True)  # previous draws shown to the LLM: training period only
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {"static": 0, "history": 0}
    if out.exists():
        for line in out.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            done[r["kind"]] += r["numbers"] is not None
    todo = [("static", a.n_static - done["static"]), ("history", a.n_history - done["history"])]
    print(f"already have {done}; model {a.model_dir}", flush=True)

    tok = AutoTokenizer.from_pretrained(a.model_dir)
    tok.padding_side = "left"
    device = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    dtype = a.dtype if a.dtype != "auto" else ("float16" if device == "cuda" else "float32")
    kw = dict(torch_dtype=getattr(torch, dtype))
    if device == "cuda":
        kw["device_map"] = "auto"
    model = AutoModelForCausalLM.from_pretrained(a.model_dir, **kw)
    model.eval()
    print(f"device {device}, dtype {dtype}, GPUs {torch.cuda.device_count()}", flush=True)
    rng = np.random.default_rng(a.seed + sum(done.values()))
    torch.manual_seed(a.seed + sum(done.values()))

    t0, made = time.time(), 0
    with open(out, "a", encoding="utf-8") as fh:
        for kind, need in todo:
            while need > 0:
                ps = [make_persona(rng, train, kind == "history") for _ in range(a.batch)]
                enc = tok([prompt_text(tok, p) for p in ps], return_tensors="pt", padding=True).to(model.device)
                with torch.no_grad():
                    gen = model.generate(**enc, do_sample=True, temperature=a.temperature, top_p=1.0, top_k=0,
                                         max_new_tokens=32, pad_token_id=tok.eos_token_id)
                texts = tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
                for p, txt in zip(ps, texts):
                    nums = parse(txt)
                    fh.write(json.dumps(dict(kind=kind, **p, text=txt, numbers=nums), ensure_ascii=False) + "\n")
                    if nums is not None:
                        need -= 1
                        made += 1
                fh.flush()
                el = time.time() - t0
                print(f"{kind}: {need} left | {made} valid in {el:.0f}s ({made / el:.2f}/s) | e.g. {texts[0]!r}", flush=True)


if __name__ == "__main__":
    main()
