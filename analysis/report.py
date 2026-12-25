"""所有结果汇总成表：python analysis/report.py test > results/tables_test.md（验证集换成 val）。只用 CPU，几秒钟。
每个数字都来自 results/scores_<数据集>.json，它由 pack_scores.py 从逐题评测压缩而来。
"""

import re
import sys
from collections import defaultdict

import numpy as np
from stats import Scores

SPLIT = sys.argv[1] if len(sys.argv) > 1 else "test"
S = Scores(SPLIT)

# (组, 评测方式) -> {种子: 模型名}。_a33 是把改动收回到 0.33 的模型；_a67 只在验证集上看过，不进表
runs = defaultdict(dict)
for name in S.models:
    m = re.fullmatch(r"(.+?)(?:_s(\d+))?(?:_a33)?\.(multi|single|errset)", name)
    if m:
        runs[m[1], m[3]][int(m[2]) if m[2] else None] = name


def models(arm, mode):
    return [name for _, name in sorted(runs[arm, mode].items(), key=lambda x: str(x[0]))]


# ---------- 表格里的一格 ----------
def pp(x):
    return f"{x * 100:+.1f}"


def percent(x):
    return f"{x * 100:.1f}"


def each(values, fmt=percent):
    """平均（种子 0 / 种子 1）"""
    if not values or values[0] is None:
        return "–"
    s = fmt(np.mean(values))
    return s + f"（{' / '.join(map(fmt, values))}）" if len(values) > 1 else s


def value(name, key):
    """优先从逐题成绩算；汇总里的数已经四舍五入过，再舍入一次会差 0.1。"""
    return np.mean(S.digits(name, key)) if key in S.models[name] else S.summary(name).get(key)


def cell(arm, mode, key, fmt=percent):
    return each([value(name, key) for name in models(arm, mode)], fmt)


def again(arm):
    """第一次查成功之后没有交答案、又继续查的题占多少。"""
    return each([np.mean(S.digits(name, "again")) for name in models(arm, "multi")])


def readable(arm):
    """标准解析器读得出来的工具调用占多少。一次工具都没调用的记 –。"""
    share = []
    for name in models(arm, "multi"):
        n = sum(S.digits(name, "tried"))
        share.append(sum(S.digits(name, "readable")) / n if n else None)
    some = [x for x in share if x is not None]
    show = [percent(x) if x is not None else "–" for x in share]
    if not some:
        return "–"
    if len(show) == 1:
        return show[0]
    return (percent(np.mean(some)) if len(some) == len(show) else "–") + f"（{' / '.join(show)}）"


def versus(x, y, key="strict", key_b=None):
    """配对比较 y - x。两边种子不全时只用共同的种子；原始模型没有种子，和谁都能比。"""
    X, Y = runs[x], runs[y]
    if None in X or None in Y:
        return S.compare(models(*x), models(*y), key, key_b)
    both = sorted(X.keys() & Y.keys())
    return S.compare([X[s] for s in both], [Y[s] for s in both], key, key_b) if both else None


def span(r):
    return "–" if r is None else f"{pp(r['diff'])} [{pp(r['lo'])}, {pp(r['hi'])}]"


def table(head, rows):
    print("| " + " | ".join(head) + " |\n|" + "---|" * len(head))
    print("\n".join("| " + " | ".join(r) + " |" for r in rows) + "\n")


# ---------- 模型名单 ----------
WAYS = [
    ("只看答案", "fix_branch", "fix_lr"),
    ("完整流程才给分", "fix_full", "fix_full_lr"),
    ("只看答案 + KL", "fix_kl", "fix_kl_lr"),
]
GRID = [
    (way, lr, arm)
    for way, big, small in WAYS
    for lr, arm in (("1e-4", big), ("1e-4，收回到 0.33", "mix_" + big), ("3e-5", small))
    if runs[arm, "multi"]
]
NAME = dict(
    base="原始模型",
    single="单轮 GRPO",
    multi="多轮 GRPO",
    branch="多轮 GRPO + 报错处重新采样",
    multi_exec="多轮 GRPO，宽松奖励",
    sft="SFT",
    sft_fix="SFT + 纠错样本",
    sft_fix3="SFT + 纠错样本，多训一轮",
    sft_branch="从 SFT 出发，只看答案，1e-4",
    **{arm: f"{way}，{lr}" for way, lr, arm in GRID},
    fix_gate="有效调用才给分，1e-4",
    mix_fix_gate="有效调用才给分，1e-4，收回到 0.33",
    fix_tok="只看答案，按 token 平均，1e-4",
    fix_long="只看答案，3e-5，300 步",
    fix_full_std="完整流程才给分，训练时用标准解析器，1e-4",
)
ARMS = [a for a in NAME if runs[a, "multi"] or runs[a, "single"]]
START = "sft_fix"
MULTI, SINGLE, ERR = "multi", "single", "errset"
MODE = {MULTI: "多轮", SINGLE: "单轮", ERR: "报错现场"}

# ---------- 1. 主表 ----------
n_items = len(S.items["all"]["id"])
print(
    f"## 从 SFT + 纠错样本出发：三种做法 × 三种步子（{SPLIT}，{n_items} 题，贪心解码；括号里是种子 0 / 种子 1；"
    "差值是和各自起点配对比较，方括号是 95% 区间，单位是百分点）\n"
)


def main_row(arm):
    change = lambda mode: "" if arm == START else span(versus((START, mode), (arm, mode)))
    return [
        cell(arm, MULTI, "strict"),
        change(MULTI),
        cell(arm, SINGLE, "strict"),
        change(SINGLE),
        cell(arm, ERR, "strict"),
        cell(arm, MULTI, "used_tool"),
        readable(arm),
        cell(arm, MULTI, "explicit"),
        cell(arm, MULTI, "calls", "{:.2f}".format),
    ]


table(
    [
        "做法",
        "学习率",
        "多轮正确率",
        "和起点比",
        "单轮正确率",
        "和起点比",
        "改对率",
        "用工具",
        "调用格式标准",
        "交答案",
        "平均查询次数",
    ],
    [["起点", "–"] + main_row(START)] + [[way, lr] + main_row(arm) for way, lr, arm in GRID],
)

# ---------- 2. 选最终方案 ----------
# 规则事先写在 PLAN.md 里：两个种子都跑了，工具使用率和交答案的比例都 ≥ 90%，再比两个种子平均的多轮正确率。只看验证集
if SPLIT == "val":
    C = []
    for way, lr, arm in GRID:
        T = [S.summary(name) for name in models(arm, MULTI)]
        ok = all(t[h] >= 0.9 for t in T for h in ("used_tool", "explicit"))
        C.append((np.mean([t["strict"] for t in T]), way, lr, ok, len(T)))
    print("## 按事先写好的规则选最终方案（只看验证集）\n")
    table(
        ["做法", "学习率", "两个种子平均", "种子数", "习惯都保住"],
        [[way, lr, percent(x), str(n), "是" if ok else "否"] for x, way, lr, ok, n in sorted(C, reverse=True)],
    )
    best = max(c for c in C if c[3] and c[4] == 2)
    print(f"选中：{best[1]}，{best[2]}\n")

# ---------- 3. 所有模型 ----------
print("## 所有模型\n")
whole = "{:.0f}".format
table(
    [
        "模型",
        "多轮 strict",
        "多轮 exec",
        "多轮：只交第一条 SQL",
        "单轮 strict",
        "用工具",
        "交答案",
        "用完次数也不交答案",
        "查成功后又继续查",
        "平均查询次数",
        "多轮平均生成 token",
        "单轮平均生成 token",
    ],
    [
        [
            NAME[a],
            cell(a, MULTI, "strict"),
            cell(a, MULTI, "exec"),
            cell(a, MULTI, "first_strict"),
            cell(a, SINGLE, "strict"),
            cell(a, MULTI, "used_tool"),
            cell(a, MULTI, "explicit"),
            cell(a, MULTI, "over_budget"),
            again(a),
            cell(a, MULTI, "calls", "{:.2f}".format),
            cell(a, MULTI, "gen_tok", whole),
            cell(a, SINGLE, "gen_tok", whole),
        ]
        for a in ARMS
    ],
)
if "base_n4.vote" in S.models:
    v = S.summary("base_n4.vote")
    print(
        f"不训练的投票基线（原始模型单轮采样 4 次，按执行结果投票）：strict {percent(v['strict'])}，"
        f"exec {percent(v['exec'])}，平均生成 {v['gen_tok']:.0f} token\n"
    )

# ---------- 4. 改错能力、反馈的价值 ----------
print("## 改错能力：同一批报错现场（来自原始模型）接着做\n")
table(
    ["模型", "现场数", "最终答对", "报错后原样重复"],
    [
        [NAME[a], str(len(S.items[ERR]["id"])), cell(a, ERR, "strict"), cell(a, ERR, "err_repeat")]
        for a in ARMS
        if runs[a, ERR]
    ],
)
print("## 反馈的价值：最终 SQL 和自己写的第一条 SQL 相比\n")
table(
    ["模型", "出现过报错的题", "错改对", "对改错", "净增和 95% 区间"],
    [
        [
            NAME[a],
            cell(a, MULTI, "any_err"),
            cell(a, MULTI, "wrong2right"),
            cell(a, MULTI, "right2wrong"),
            span(versus((a, MULTI), (a, MULTI), "first_strict", "strict")),
        ]
        for a in ARMS
        if runs[a, MULTI]
    ],
)

# ---------- 5. 两两比较 ----------
BOTH = (SINGLE, MULTI)  # 左边单轮、右边多轮
between = [
    ("fix_branch", "fix_full"),
    ("fix_branch", "fix_kl"),
    ("fix_full", "fix_kl"),
    ("mix_fix_branch", "mix_fix_kl"),
    ("mix_fix_full", "mix_fix_kl"),
    ("fix_lr", "fix_full_lr"),
    ("fix_lr", "fix_kl_lr"),
    ("fix_full_lr", "fix_kl_lr"),
]
steps = [
    ("fix_branch", "fix_lr"),
    ("fix_branch", "mix_fix_branch"),
    ("fix_full", "fix_full_lr"),
    ("fix_full", "mix_fix_full"),
    ("fix_kl", "fix_kl_lr"),
    ("fix_kl", "mix_fix_kl"),
    ("mix_fix_kl", "fix_kl_lr"),
    ("fix_lr", "fix_long"),
]
PAIRS = {
    "从原始模型出发，强化学习能学到什么": [
        ("base", "single", SINGLE),
        ("base", "multi", MULTI),
        ("base", "branch", MULTI),
        ("multi", "branch", MULTI),
        ("multi_exec", "multi", MULTI),
        ("base", "single", ERR),
        ("single", "multi", ERR),
        ("base", "multi", ERR),
        ("multi", "branch", ERR),
    ],
    "SFT 能做到多少": [
        ("base", "sft", MULTI),
        ("base", "sft_fix", MULTI),
        ("sft", "sft_fix", MULTI),
        ("sft_fix", "sft_fix3", MULTI),
        ("sft_fix", "sft_fix3", SINGLE),
        ("base", "sft", ERR),
        ("sft", "sft_fix", ERR),
        ("sft_fix", "sft_fix3", ERR),
    ],
    "原始模型 → 各种做法：多轮": [("base", arm, MULTI) for _, _, arm in GRID],
    "起点 → 各种做法：改对率": [("sft_fix", arm, ERR) for _, _, arm in GRID],
    "三种做法之间": [(x, y, m) for m in (MULTI, SINGLE) for x, y in between],
    "步子大小": [(x, y, m) for m in (MULTI, SINGLE) for x, y in steps],
    "同样的时间，接着做 SFT 还是做强化学习": [
        ("sft_fix3", arm, m)
        for m in (MULTI, SINGLE)
        for arm in ("fix_lr", "fix_kl_lr", "mix_fix_kl", "fix_full_lr", "mix_fix_full")
    ],
    "其他": [
        ("sft", "sft_branch", MULTI),
        ("sft", "sft_branch", SINGLE),
        ("sft", "sft_branch", ERR),
        ("sft_fix", "fix_gate", MULTI),
        ("sft_fix", "mix_fix_gate", MULTI),
        ("sft_fix", "fix_tok", MULTI),
        ("sft_fix", "fix_full_std", MULTI),
        ("fix_full", "fix_full_std", MULTI),
        ("sft_fix", "fix_full_std", ERR),
        ("single", "multi", BOTH),
        ("single", "branch", BOTH),
        ("single", "fix_lr", BOTH),
        ("single", "fix_kl_lr", BOTH),
        ("single", "mix_fix_kl", BOTH),
    ],
    "同一个模型，不用工具 → 用工具": [
        (arm, arm, BOTH) for arm in ["base", "multi", "branch", "sft", "sft_fix"] + [arm for _, _, arm in GRID]
    ],
}
print("## 两两比较（strict，按数据库整组重采样的配对 95% 区间，单位：百分点）\n")
for title, pairs in PAIRS.items():
    rows = []
    for x, y, m in pairs:
        a, b = m if isinstance(m, tuple) else (m, m)
        r = versus((x, a), (y, b)) if runs[x, a] and runs[y, b] else None
        if r:
            rows.append(
                [
                    MODE[a] if a == b else f"{MODE[a]} / {MODE[b]}",
                    NAME[x] if x == y else f"{NAME[x]} → {NAME[y]}",
                    f"{percent(r['a'])} → {percent(r['b'])}",
                    pp(r["diff"]),
                    f"[{pp(r['lo'])}, {pp(r['hi'])}]",
                ]
            )
    if rows:
        print(f"### {title}\n")
        table(["评测", "比较", "strict", "差", "95% 区间"], rows)

# ---------- 6. 奖励误判 ----------
print("## 奖励误判：exec 判对但 strict 判错，占 exec 判对的比例（%）\n")
wrong = lambda name: 1 - S.summary(name)["strict"] / S.summary(name)["exec"]
table(
    ["模型", "多轮", "单轮"],
    [[NAME[a]] + [each([wrong(x) for x in models(a, m)]) for m in (MULTI, SINGLE)] for a in ARMS],
)
