"""把强化学习的改动缩小：参数 = 起点 + α ×（训练后 - 起点）。检验掉分是“走太远”还是“方向错”，不用重新训练。
  python mix.py fix_gate_s0 0.33      起点从该训练的 args.json 里读；输出 runs/mix_fix_gate_s0_a33/adapter，再用 job.sh 的 val: 评测
训练改的是 LoRA 的 A、B 两个矩阵，所以直接在 A、B 上做插值，α=1 就是训练后的模型，α=0 就是起点。"""

import json
import os
import shutil
import sys

import torch
from safetensors.torch import load_file, save_file


def mix(a, b, w):
    assert a.keys() == b.keys()
    return {k: ((1 - w) * a[k].double() + w * b[k].double()).to(b[k].dtype).contiguous() for k in b}


if __name__ == "__main__":
    tag, w = sys.argv[1], float(sys.argv[2])
    R = os.environ["SA"] + "/runs"
    src = f"{R}/{tag}/adapter"
    F = "adapter_model.safetensors"
    init = json.load(open(f"{R}/{tag}/args.json"))["init"]
    out = f"{R}/mix_{tag}_a{round(w * 100)}/adapter"
    os.makedirs(out, exist_ok=True)
    c0, c1 = (json.load(open(f"{d}/adapter_config.json")) for d in (init, src))
    assert all(c0[k] == c1[k] for k in ("r", "lora_alpha")) and set(c0["target_modules"]) == set(c1["target_modules"])
    A, B = load_file(f"{init}/{F}"), load_file(f"{src}/{F}")
    one, zero, M = (mix(A, B, x) for x in (1.0, 0.0, w))
    assert all(torch.equal(one[k], B[k]) and torch.equal(zero[k], A[k]) for k in B)  # 两端必须分别等于训练后和起点
    save_file(M, f"{out}/{F}", metadata={"format": "pt"})
    shutil.copy(f"{src}/adapter_config.json", out)
    print("ok", out.split("/runs/")[1], len(B), "个张量")
