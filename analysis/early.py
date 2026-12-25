"""看训练头几步里工具是怎么被丢掉（或留住）的。python analysis/early.py <tag> [最多几步] [--show 步数 类别]
类别：tool 正常调用；broken 写坏格式或被截断；direct 直接作答。只读日志，不占显卡。"""

import json
import os
import sys

tag = sys.argv[1]
d = f"{os.environ['SA']}/runs/{tag}"
f = lambda v: "   –  " if v is None else f"{v:6.2f}"
if "--show" in sys.argv:
    i = sys.argv.index("--show")
    st, want = int(sys.argv[i + 1]), sys.argv[i + 2]
    kind = (
        lambda t: "broken"
        if t["status"] == "truncated"
        or any(x.startswith("Error: ") and "tool call" in x.lower() for x in t["turns"][1::2])
        else "tool"
        if len(t["turns"]) > 1 or t["status"] == "over_budget"
        else "direct"
    )
    R = [t for t in map(json.loads, open(f"{d}/samples.jsonl")) if t["step"] == st and not t["branch"]]
    H = sorted((t for t in R if kind(t) == want), key=lambda t: -t["r"])  # 得满分的排前面
    print(f"第 {st} 步：{len(R)} 条普通轨迹，{want} {len(H)} 条")
    for t in H[:3]:
        print(f"--- 题 {t['g']} 奖励 {t['r']} 结束方式 {t['status']}")
        print("\n".join(f"  [{'模型' if k % 2 == 0 else '工具'}] {x[:500]}" for k, x in enumerate(t["turns"])))
else:
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 20
    print(
        "步 | 用工具 坏掉 直接作答（条数）| 平均奖励：用工具 坏掉 直接 | 同题内减直接作答：用工具（组数） 坏掉（组数）| token 梯度 KL"
    )
    for x in map(json.loads, open(f"{d}/train_log.jsonl")):
        if x["step"] < n:
            print(
                f"{x['step']:>2} | {x['n_tool']:>3} {x['n_broken']:>3} {x['n_direct']:>3} | {f(x['r_tool'])} {f(x['r_broken'])} {f(x['r_direct'])} | {f(x['gain_tool'])}({x['mix_tool']}) {f(x['gain_broken'])}({x['mix_broken']}) | {x['gen_tok']:.0f} {f(x.get('grad_norm'))} {x.get('approx_kl') or 0:.4f}"
            )
