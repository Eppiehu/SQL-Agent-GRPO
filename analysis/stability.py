"""每次强化学习有没有把起点已有的习惯练坏：python analysis/stability.py > results/stability.md。只用 CPU。
读 results/logs/ 里训练中每 25 步一次的验证集评测（300 题，贪心解码）。

看四条习惯，每次评测都要过线才算保住：
  用工具 ≥ 90%          真的执行过 SQL 的题
  格式正确              写坏格式的题 ≤ 10%；另外用标准解析器查一遍训练完的模型，读得出来的调用 ≥ 90%
  交答案 ≥ 90%          最后明确给出 SQL 的题
  平均查询次数 ≤ 2.0    上限 3，起点 1.2
训练中用的解析器比标准的宽松，JSON 后面多写括号也照样执行，看不见这种毛病，所以格式要查两遍。

每格两个数：六次评测里最差的一次 / 最后三次的平均。加粗 = 没保住。起点自己就不过线的（原始模型很少在最后重写 SQL）不判。
正确率、改对率：训练前 → 最后三次评测的平均。
"""

import glob
import json
import os
import re
from collections import defaultdict

import numpy as np
from stats import RES, Scores

START = {"sft": "SFT", "sft_fix": "SFT + 纠错样本"}
ORDER = ["SFT + 纠错样本", "SFT", "原始模型"]
GATE = {0: "", 1: "有效调用才给分", 2: "完整流程才给分"}
HABITS = [  # 表头，字段，怎样算最差，过线标准
    ("用工具", "used_tool", min, lambda v: v >= 0.9),
    ("写坏格式", "bad", max, lambda v: v <= 0.1),
    ("交答案", "explicit", min, lambda v: v >= 0.9),
    ("平均查询次数", "calls", max, lambda v: v <= 2),
]
COLS = ["用工具", "写坏格式", "标准格式", "交答案", "平均查询次数"]
VAL = Scores("val")


def way_of(a):
    """从训练参数还原做法的名字。"""
    parts = [
        GATE[int(a.get("gate") or 0)],
        "KL" if a.get("kl") else "",
        "优势投影" if a.get("proj") else "",
        "按 token 平均" if a.get("agg") == "token" else "",
        "标准解析器" if a.get("parser") == "hermes" else "",
    ]
    parts = [x for x in parts if x]
    if not a.get("gate"):
        parts = ["只看答案"] + parts
    return " + ".join(parts) + ("（exec）" if a["reward"] == "exec" else "")


def readable(tag):
    """训练完的模型，标准解析器读得出来的调用占多少（%）；没有调用过工具返回 None。"""
    if f"{tag}.multi" not in VAL.models:
        return None
    n = sum(VAL.digits(f"{tag}.multi", "tried"))
    return 100 * sum(VAL.digits(f"{tag}.multi", "readable")) / n if n else None


def judge(tag, V):
    """返回每条习惯的一格，和没保住的习惯。V：每次评测的汇总，V[0] 是训练前。"""
    cells, broken = [], []

    def add(name, text, bad):
        cells.append(f"**{text}**" if bad else text)
        if bad:
            broken.append(name)

    for name, key, worst, ok in HABITS:
        w = worst(v[key] for v in V[1:])
        end = np.mean([v[key] for v in V[-3:]])
        fmt = (lambda x: f"{x:.1f}") if key == "calls" else (lambda x: f"{100 * x:.0f}")
        add(name, f"{fmt(w)} / {fmt(end)}", ok(V[0][key]) and not ok(w))
        if key == "bad":
            r = readable(tag)
            add("标准格式", "–" if r is None else f"{r:.0f}", ok(V[0][key]) and r is not None and r < 90)
    return cells, broken


def table(head, rows):
    print("| " + " | ".join(head) + " |\n|" + "---|" * len(head))
    print("\n".join("| " + " | ".join(r) + " |" for r in rows) + "\n")


rows, count = [], defaultdict(list)
for f in glob.glob(f"{RES}/logs/*/val_log.jsonl"):
    d = os.path.dirname(f)
    tag = os.path.basename(d)
    a = json.load(open(d + "/args.json", encoding="utf-8"))
    V = [json.loads(x) for x in open(f, encoding="utf-8")]
    if not V or V[-1]["step"] != a["steps"]:  # 只列跑完的训练
        continue
    multi = a["mode"] == "multi"
    init = re.search(r"runs/(.+?)_s\d+/adapter", a.get("init") or "")
    start = START[init[1]] if init else "原始模型"
    way = way_of(a)
    cells, broken = judge(tag, V) if multi else (["–"] * 5, [])
    if start == ORDER[0] and multi and a["steps"] <= 150:
        count[a["lr"], way].append(broken)
    trend = lambda k: f"{100 * V[0][k]:.1f} → {100 * np.mean([v[k] for v in V[-3:]]):.1f}"
    rows.append(
        (
            (ORDER.index(start), -a["lr"], way, tag),
            [start, f"{a['lr']:g}", way, tag, str(a["steps"])]
            + cells
            + ["、".join(broken) or ("没有" if multi else "–"), trend("strict"), trend("fix_rate") if multi else "–"],
        )
    )

print("## 从 SFT + 纠错样本出发：每种做法有几次训练把习惯练坏了\n")
summary = []
for (lr, way), runs in sorted(count.items(), key=lambda x: (-x[0][0], x[0][1])):
    n_bad = [sum(h in b for b in runs) for h in COLS]
    summary.append(
        [f"{lr:g}", way, str(len(runs))]
        + [f"{n} 次" if n else "0" for n in n_bad]
        + [f"{sum(not b for b in runs)} / {len(runs)}"]
    )
table(["学习率", "做法", "训练次数"] + COLS + ["四条都保住"], summary)
print("## 每次训练（每格：最差的一次 / 最后三次平均，%；平均查询次数是次；标准格式只看训练完的模型）\n")
table(
    ["起点", "学习率", "做法", "训练", "步数"] + COLS + ["没保住", "正确率", "改对率"],
    [r for _, r in sorted(rows, key=lambda x: x[0])],
)
