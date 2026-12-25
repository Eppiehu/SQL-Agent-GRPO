"""画图：python analysis/plot.py [zh|en]。需要 matplotlib；只读 results/ 里的日志，不需要显卡和数据。英文版的文件名带 _en。

fig_habits.png    从“SFT + 纠错样本”出发，每列一种训练设置，每条线是一次训练（一个种子）。前四行是训练时的采样，5 步滑动平均：
                  1 真的执行过 SQL 的轨迹；2 标准解析器读得出来的调用（format_check.py）；3 最后明确交出 SQL 的轨迹；
                  4 平均查询次数（起点约 1.2，上限 3）；5 验证集正确率和训练前相差多少。
                  早先的训练只存了前 20 步的原文，第 2 行就只画前 20 步，末尾的圆点是训练完的模型在验证集上的数。
                  不再调用工具以后，第 2 行没有东西可画。
fig_training.png  从原始模型出发。左：验证集正确率；右：同一批报错现场的改对率。细线是各个种子，粗线是平均。
"""

import glob
import json
import os
import re
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

LANG = sys.argv[1] if len(sys.argv) > 1 else "zh"
RES = os.environ.get("RES", "results")
SUFFIX = "" if LANG == "zh" else "_en"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, GREEN = "#257de0", "#f47230", "#00b894"
SEED = {0: BLUE, 1: ORANGE}  # 颜色跟着种子走，所有小图一致

TEXT = dict(
    zh=dict(
        ways=["只看答案", "完整流程才给分", "只看答案 + KL"],
        lr="学习率 ",
        rows=["用了\n工具", "格式\n标准", "交了\n答案", "平均\n查询\n次数", "正确率\n变化\n（点）"],
        step="训练步",
        seed="种子 ",
        arms=["单轮 GRPO", "多轮 GRPO", "多轮 GRPO + 报错处重新采样"],
        acc="正确率（验证集 300 题，严格判分）",
        fix="改对率（同一批 165 个报错现场）",
        step_long="训练步（每步 128 条轨迹）",
    ),
    en=dict(
        ways=["Answer only", "Full-process gate", "Answer only + KL"],
        lr="lr ",
        rows=[
            "Used\nthe tool",
            "Standard\ncall\nformat",
            "Submitted\nan answer",
            "Queries\nper\nquestion",
            "Accuracy\nchange\n(points)",
        ],
        step="Training step",
        seed="Seed ",
        arms=["Single-turn GRPO", "Multi-turn GRPO", "Multi-turn GRPO + error branching"],
        acc="Accuracy (300 validation questions, strict)",
        fix="Repair rate (same 165 error states)",
        step_long="Training step (128 trajectories each)",
    ),
)[LANG]
plt.rcParams.update(
    {
        "font.sans-serif": ["Microsoft YaHei", "DejaVu Sans"] if LANG == "zh" else ["Arial", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "font.size": 11,
    }
)


def read(path):
    return [json.loads(x) for x in open(path, encoding="utf-8")]


def runs(tag, name):
    """{种子: 日志}，只要跑完 150 步的训练。"""
    out = {}
    for d in sorted(glob.glob(f"{RES}/logs/{tag}_s*/")):
        m = re.fullmatch(re.escape(tag) + r"_s(\d+)", os.path.basename(os.path.normpath(d)))
        if m and len(read(d + "train_log.jsonl")) >= 150:
            out[int(m[1])] = [x for x in read(f"{d}{name}_log.jsonl") if x["step"] <= 150]
    return out


def smooth(u, w=5):
    return [np.mean(u[max(0, i - w + 1) : i + 1]) for i in range(len(u))]


def clean(a):
    a.grid(axis="y", color=GRID, lw=1)
    a.set_axisbelow(True)
    a.tick_params(colors=INK2, length=0)
    for s in ("top", "right", "left"):
        a.spines[s].set_visible(False)
    a.spines["bottom"].set_color(GRID)


LINE = dict(lw=2, solid_capstyle="round", solid_joinstyle="round")


# ---------- 图 1：四条习惯和正确率 ----------
def habits():
    setups = [
        (tag, f"{way}\n{TEXT['lr']}{lr}")
        for lr, tags in (
            ("1e-4", ("fix_branch", "fix_full", "fix_kl")),
            ("3e-5", ("fix_lr", "fix_full_lr", "fix_kl_lr")),
        )
        for tag, way in zip(tags, TEXT["ways"])
    ]
    fmt = json.load(open(f"{RES}/format_steps.json", encoding="utf-8"))
    fig, ax = plt.subplots(
        5, len(setups), figsize=(1.75 * len(setups) + 1.1, 8.7), dpi=200, facecolor="white", sharex=True, sharey="row"
    )
    for j, (tag, title) in enumerate(setups):
        train, val = runs(tag, "train"), runs(tag, "val")
        for i, key, scale in ((0, "used_tool", 100), (2, "explicit", 100), (3, "calls", 1)):
            for s, L in train.items():
                ax[i][j].plot(range(len(L)), smooth([x[key] * scale for x in L]), color=SEED[s], **LINE)
        for s in train:  # 第 2 行：每步的调用数不一样，按调用次数加权平均
            F = {int(k): v for k, v in fmt["steps"].get(f"{tag}_s{s}", {}).items()}
            xs, ys = [], []
            for k in F:
                w = [F[i] for i in range(k - 4, k + 1) if i in F]
                n = sum(c for c, _ in w)
                if n >= 50:
                    xs.append(k)
                    ys.append(sum(c * p for c, p in w) / n)
            ax[1][j].plot(xs, ys, color=SEED[s], **LINE)
            n, p = fmt["final"].get(f"{tag}_s{s}", (0, None))
            if n and len(F) < 150:
                ax[1][j].plot(150, p, "o", ms=6, color=SEED[s], clip_on=False, zorder=5 - s)
        for s, V in val.items():
            ax[4][j].plot(
                [v["step"] for v in V], [(v["strict"] - V[0]["strict"]) * 100 for v in V], color=SEED[s], **LINE
            )
        ax[4][j].axhline(0, color=INK2, lw=1, zorder=1)
        ax[0][j].set_title(title, loc="left", color=INK, fontsize=10.5, pad=8, linespacing=1.35)
    for a in ax.flat:
        clean(a)
        a.tick_params(labelsize=9.5)
        a.set_xlim(-3, 153)
        a.set_xticks([0, 75, 150])
    for j in range(len(setups)):
        for i in (0, 1, 2):
            ax[i][j].set_ylim(-5, 105)
            ax[i][j].set_yticks([0, 50, 100])
            ax[i][j].yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
        ax[3][j].set_ylim(-0.15, 3.15)
        ax[3][j].set_yticks([0, 1, 2, 3])
        ax[3][j].yaxis.set_major_formatter(lambda v, _: f"{v:.0f}")
        ax[4][j].yaxis.set_major_formatter(lambda v, _: f"{v:+.0f}" if v else "0")
    for i, t in enumerate(TEXT["rows"]):
        ax[i][0].set_ylabel(
            t, color=INK, fontsize=10.5, labelpad=10, rotation=0, ha="right", va="center", linespacing=1.4
        )
    ax[4][0].set_xlabel(TEXT["step"], color=INK2, fontsize=10)
    fig.legend(
        [plt.Line2D([], [], color=c, lw=2) for c in SEED.values()],
        [f"{TEXT['seed']}{k}" for k in SEED],
        loc="upper right", bbox_to_anchor=(0.995, 1.0), ncol=2, frameon=False,
        fontsize=10, labelcolor=INK, handlelength=1.6, columnspacing=1.6,
    )  # fmt: skip
    fig.align_ylabels(ax[:, 0])
    fig.tight_layout(w_pad=1.2, h_pad=1.4, rect=(0, 0, 1, 0.965))
    fig.savefig(f"{RES}/fig_habits{SUFFIX}.png", facecolor="white")


# ---------- 图 2：从原始模型出发 ----------
def from_base():
    arms = [("single", TEXT["arms"][0], GREEN), ("multi", TEXT["arms"][1], BLUE), ("branch", TEXT["arms"][2], ORANGE)]
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.3), dpi=200, facecolor="white")
    for a, key, title, use in ((ax[0], "strict", TEXT["acc"], arms), (ax[1], "fix_rate", TEXT["fix"], arms[1:])):
        ends = []
        for tag, name, color in use:
            S = [{v["step"]: v[key] * 100 for v in V} for V in runs(tag, "val").values()]
            xs = sorted(set.intersection(*map(set, S)))
            for s in S:
                a.plot(xs, [s[x] for x in xs], color=color, lw=1, alpha=0.35, solid_capstyle="round")
            y = [np.mean([s[x] for s in S]) for x in xs]
            a.plot(xs, y, color=color, label=name, **LINE)
            a.plot(xs[-1], y[-1], "o", ms=8, color=color, mec="white", mew=2, clip_on=False, zorder=5)
            ends.append(y[-1])
        lo, hi = a.get_ylim()
        last = -1e9
        for y in sorted(ends):  # 终点数值，太近时错开
            last = max(y, last + (hi - lo) * 0.06)
            a.annotate(
                f"{y:.1f}", (150, last), xytext=(9, 0), textcoords="offset points", va="center", color=INK, fontsize=11
            )
        clean(a)
        a.set_title(title, loc="left", color=INK, fontsize=12.5, pad=34)
        a.set_xlabel(TEXT["step_long"], color=INK2)
        a.yaxis.set_major_locator(plt.MultipleLocator(5))
        a.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
        a.legend(
            loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=3, frameon=False, fontsize=9.5,
            labelcolor=INK2, handlelength=1.4, columnspacing=1.2, borderaxespad=0.2,
        )  # fmt: skip
    fig.tight_layout(w_pad=3)
    fig.savefig(f"{RES}/fig_training{SUFFIX}.png", facecolor="white")


habits()
from_base()
print(f"{RES}/fig_habits{SUFFIX}.png {RES}/fig_training{SUFFIX}.png")
