"""对照组：直接用标准 SQL 做 SFT（工具调用格式，和多轮强化学习在同一套评测里比）。
  sft      每题一条轨迹：调用 run_sql（标准 SQL）-> 数据库返回结果 -> 给出最终 SQL
  sft_fix  再加纠错样本（--fix 1）：原始模型第一条 SQL 报错的现场（给定条件，不算损失）-> 标准 SQL -> 结果 -> 最终 SQL
只在模型该说的话上算交叉熵，题目、工具返回、报错现场都不算。
同一个库的几道题拼成一条序列，表结构前缀只算一次（shared.pack_logps），省一半左右的计算。
用法：python sft.py --tag sft_s0 --seed 0 [--fix 1]
"""

import argparse
import json
import math
import os
import random
import time
from collections import defaultdict

import torch

from rollout import OBS
from sqlenv import render


def trajectory(roller, it, state=None):
    """返回 (p, c, m)；标准 SQL 跑不通时返回 None。state：报错现场，来自 rollout 的 err_state。"""
    q = " ".join(it["query"].split()).rstrip("; ")  # 标准答案里空格很乱，压成一个；万一改变了含义就用原文
    if not roller.J.score(it, q)["strict"]:
        q = it["query"].strip().rstrip("; ")
    txt, err = render(roller.J.db(it["db_id"]), q)
    if err:
        return None
    c, m = (list(state["c"]), [0] * len(state["c"])) if state else ([], [])
    left = roller.max_calls - (state["used"] if state else 0) - 1
    assert left >= 0

    def add(text, on):
        ids = roller.tok(text, add_special_tokens=False)["input_ids"]
        c.extend(ids)
        m.extend([on] * len(ids))

    add(
        '<tool_call>\n{"name": "run_sql", "arguments": {"query": '
        + json.dumps(q, ensure_ascii=False)
        + "}}\n</tool_call><|im_end|>",
        1,
    )
    add(
        OBS.format(
            txt.replace("<|", "< |") + ("" if left else "\n(no run_sql calls left; reply with the final query)")
        ),
        0,
    )  # 与采样器的格式一致
    add(f"```sql\n{q}\n```<|im_end|>", 1)
    return roller.prompt_ids(it), c, m


def batches(D, bs, chunk, rng):
    """每批约 bs 条，由若干小块组成；每块最多 chunk 条，来自同一个库。每轮每条恰好用一次。"""
    by = defaultdict(list)
    for i, d in enumerate(D):
        by[d["db"]].append(i)
    C = []
    for v in by.values():
        rng.shuffle(v)
        C += [v[i : i + chunk] for i in range(0, len(v), chunk)]
    rng.shuffle(C)
    out, cur = [], []
    for c in C:
        cur.append(c)
        if sum(map(len, cur)) >= bs:
            out.append(cur)
            cur = []
    return out + [cur] if cur else out


def pack(D, idx):
    """同一个库的几条拼在一起：公共前缀是系统提示、工具说明和表结构，后面从问题开始各自独立。"""
    ps = [D[i]["p"] for i in idx]
    n = min(map(len, ps)) - 1
    k = next((j for j in range(n) if any(p[j] != ps[0][j] for p in ps)), n)
    return (
        ps[0][:k],
        [p[k:] + D[i]["c"] for p, i in zip(ps, idx)],
        [[0] * (len(p) - k) + D[i]["m"] for p, i in zip(ps, idx)],
    )


def main():
    ap = argparse.ArgumentParser()
    S = os.environ.get("SA", "")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fix", type=int, default=0)
    ap.add_argument("--data", default=S + "/spider")
    ap.add_argument("--model", default=S + "/models/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--errset", default="errset_train.json")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--chunk", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--max_prompt", type=int, default=1200)
    ap.add_argument("--ckpt_over", type=int, default=500, help="拼接后超过这个长度就用重算省显存")
    ap.add_argument("--max_steps", type=int, default=0)
    a = ap.parse_args()
    out = f"{S}/runs/{a.tag}"
    os.makedirs(out, exist_ok=True)
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    torch.cuda.set_per_process_memory_fraction(
        0.88
    )  # 设上限，缓存到顶时先回收；否则 Windows 会悄悄借用内存，速度慢很多倍
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from rollout import Roller
    from shared import add_lora, pack_logps
    from sqlenv import Judge

    tok = AutoTokenizer.from_pretrained(a.model)
    R = Roller(None, tok, Judge(a.data), True)
    D, skip = [], 0
    src = [(x, None) for x in json.load(open(f"{a.data}/train.json"))]
    if a.fix:
        src += [(x["item"], x["state"]) for x in json.load(open(f"{a.data}/{a.errset}"))]
    for it, st in src:
        if len(R.prompt_ids(it)) > a.max_prompt:
            continue
        t = trajectory(R, it, st)
        if t is None:
            skip += 1
            continue
        D.append(dict(db=it["db_id"], p=t[0], c=t[1], m=t[2], fix=st is not None))
    plan = [b for _ in range(a.epochs) for b in batches(D, a.bs, a.chunk, random)]
    N = len(plan)
    json.dump(
        dict(vars(a), n=len(D), n_fix=sum(d["fix"] for d in D), skipped=skip, steps=N),
        open(f"{out}/args.json", "w"),
        indent=1,
    )
    print(f"样本 {len(D)}（纠错 {sum(d['fix'] for d in D)}），跳过 {skip}，共 {N} 步", flush=True)
    model = add_lora(
        AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation="sdpa").cuda(),
        a.rank,
        a.seed,
    )
    model.train()
    model.enable_input_require_grads()
    P = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(P, lr=a.lr, weight_decay=0.0)
    t0 = time.time()
    log = open(f"{out}/train_log.jsonl", "w")
    hist = []
    for step, B in enumerate(plan[: a.max_steps or None]):
        for g in opt.param_groups:
            g["lr"] = a.lr * min(1, (step + 1) / a.warmup) * 0.5 * (1 + math.cos(math.pi * step / N))
        n = sum(sum(D[i]["m"]) for c in B for i in c)
        tot = 0.0
        for idx in B:
            pre, cs, ms = pack(D, idx)
            long = len(pre) + sum(map(len, cs)) > a.ckpt_over
            model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            ) if long else model.gradient_checkpointing_disable()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = -pack_logps(model, pre, cs, ms).sum() / n
            loss.backward()
            tot += loss.item()
        torch.nn.utils.clip_grad_norm_(P, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        hist.append(tot)
        if (step + 1) % 20 == 0 or step + 1 == N:
            d = dict(
                step=step + 1,
                loss=round(sum(hist) / len(hist), 4),
                elapsed=round(time.time() - t0),
                peak_gb=round(torch.cuda.max_memory_reserved() / 2**30, 2),
            )
            hist = []
            log.write(json.dumps(d) + "\n")
            log.flush()
            print("STEP", json.dumps(d), f"/{N}", flush=True)
    if not a.max_steps:
        model.save_pretrained(f"{out}/adapter")
        print("DONE", round(time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
