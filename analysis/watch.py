"""看训练进度：python analysis/watch.py <tag> [每几步平均一次]。只读日志，不占显卡。"""

import json
import os
import sys

import numpy as np

tag = sys.argv[1]
k = int(sys.argv[2]) if len(sys.argv) > 2 else 5
d = f"{os.environ['SA']}/runs/{tag}"
L = [json.loads(l) for l in open(f"{d}/train_log.jsonl")]
V = [json.loads(l) for l in open(f"{d}/val_log.jsonl")]
C = [
    "strict",
    "exec",
    "zero_signal",
    "any_err",
    "err_fixed",
    "err_repeat",
    "calls",
    "n_tool",
    "n_broken",
    "n_direct",
    "gated",
    "gain_tool",
    "gain_broken",
    "gen_tok",
    "clipfrac",
    "approx_kl",
    "grad_norm",
    "sync_gap",
    "branch_fixed",
    "branch_signal",
    "t_gen",
    "t_train",
    "peak_gb",
]
C = [c for c in C if any(x.get(c) is not None for x in L)]
fmt = lambda v: "-" if v is None else f"{v:.4f}" if abs(v) < 0.05 else f"{v:.3f}" if abs(v) < 10 else f"{v:.0f}"
print("train  step | " + " | ".join(C))
for i in range(0, len(L), k):
    B = L[i : i + k]
    print(
        f"{B[0]['step']:>4}-{B[-1]['step']:<4} | "
        + " | ".join(fmt(np.mean(v)) if (v := [x[c] for x in B if x.get(c) is not None]) else "-" for c in C)
    )
W = [
    "strict",
    "exec",
    "first_strict",
    "wrong2right",
    "right2wrong",
    "any_err",
    "err_fixed",
    "err_repeat",
    "calls",
    "used_tool",
    "gen_tok",
    "fix_rate",
    "fix_repeat",
    "truncated",
    "sec",
]
W = [c for c in W if any(x.get(c) is not None for x in V)]
print("val step | " + " | ".join(W))
for x in V:
    print(f"{x['step']:>4} | " + " | ".join(fmt(x.get(c)) for c in W))
if L:
    n = json.load(open(f"{d}/args.json"))["steps"]
    s = np.mean([x["t_gen"] + x["t_train"] for x in L[-10:]])
    print(
        f"进度 {L[-1]['step'] + 1}/{n}，最近每步 {s:.0f} 秒，剩余约 {(n - L[-1]['step'] - 1) * s / 60:.0f} 分钟（不含评测）"
    )
