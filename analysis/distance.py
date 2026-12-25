"""每次训练离起点走了多远、方向像不像：python analysis/distance.py > results/distance.md。只用 CPU，几秒钟。
距离 = ‖训练后的 LoRA - 起点的 LoRA‖，按等效的权重改动 (alpha/r)·B·A 算，不受 A、B 各自缩放的影响。余弦 = 同一个起点出发的两次训练，改动方向有多像（1 = 同向，0 = 互不相关）。"""

import os

import torch
from safetensors.torch import load_file

torch.set_num_threads(2)
R = os.environ["SA"] + "/runs/"
S = 2.0  # alpha/r = 2


def lora(tag):
    w = load_file(f"{R}{tag}/adapter/adapter_model.safetensors")
    return [(w[k].float(), w[k.replace("lora_A", "lora_B")].float()) for k in sorted(w) if "lora_A" in k]


def dot(x, y):  # <Bx·Ax, By·Ay>，只需要 r×r 的小矩阵
    return S * S * sum(float(((bx.T @ by) * (ax @ ay.T)).sum()) for (ax, bx), (ay, by) in zip(x, y))


ARMS = [
    ("fix_branch", "只看答案，1e-4"),
    ("fix_full", "完整流程才给分，1e-4"),
    ("fix_kl", "只看答案 + KL，1e-4"),
    ("fix_lr", "只看答案，3e-5"),
    ("fix_full_lr", "完整流程才给分，3e-5"),
    ("fix_kl_lr", "只看答案 + KL，3e-5"),
    ("mix_fix_kl", "只看答案 + KL，1e-4，收回到 0.33"),
]
for s in (0, 1):
    b = lora(f"sft_fix_s{s}")
    bb = dot(b, b)
    W = {}
    for a, name in ARMS:
        t = f"{a}_s{s}" + ("_a33" if a.startswith("mix_") else "")
        if os.path.exists(f"{R}{t}/adapter/adapter_model.safetensors"):
            w = lora(t)
            W[name] = (w, dot(w, b))
    d = lambda x, y: dot(W[x][0], W[y][0]) - W[x][1] - W[y][1] + bb
    n = {x: d(x, x) ** 0.5 for x in W}
    T = [x for x in W if "收回" not in x]
    print(
        f"## 种子 {s}（SFT + 纠错样本本身离原始模型 {bb**0.5:.2f}）\n\n| 训练 | 离起点的距离 | "
        + " | ".join(f"和“{x}”的余弦" for x in T)
        + " |\n|"
        + "---|" * (len(T) + 2)
    )
    for x in W:
        print(
            f"| {x} | {n[x]:.2f} | "
            + " | ".join("–" if x == y or "收回" in x else f"{d(x, y) / n[x] / n[y]:.2f}" for y in T)
            + " |"
        )
    print()
