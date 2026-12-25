"""离线重放：训练中几步之内就翻成“查到结果也不交卷”或“调用格式全写坏”，到底是什么推的？
用训练时存下的对话（samples.jsonl），从同一个起点把那几步的更新重新算一遍，不采样、不评测，每次只改一处。
看两个数，都是在一批固定位置上，下一个词选坏习惯的概率：
  再查 = 查成功了、还有次数，下一个词却是 <tool_call>，而不是写答案；
  写坏 = 写到 "arguments": 之后，下一个词是引号（把 SQL 直接当参数），而不是 {"query" 的大括号。
  python analysis/replay.py fix_branch_s1 3 > results/replay_fix_branch_s1.md        # 要显卡，约 10 分钟
  python analysis/replay.py fix_branch_s1 3 --repeat 6 > results/replay_repeat_fix_branch_s1.md     # 重放本身有随机性（见 REPEAT），要重复着数次数
  python analysis/replay.py fix_branch_s1 8 --push                                   # 只数动作和奖励的推力，不用显卡
题目顺序、报错现场的抽取、小批的打乱都按 grpo.py 的随机数重走一遍；抽到的现场必须和存下的对话一致，否则直接报错。"""

import argparse
import json
import os
import random
import sys
import time
from collections import defaultdict

import numpy as np
import torch

from grpo import advantages, packs, policy_loss, token_weights
from rollout import OBS, squash
from sqlenv import TOOL, chat, parse, schema_text

SA = os.environ["SA"]
LEFT = "no run_sql calls left"


class Prompts:
    """和 rollout.Roller.prompt_ids 一样的提示词，但不需要启动 vLLM。"""

    def __init__(self, tok, max_calls=3):
        self.tok, self.n, self.fks, self.s = tok, max_calls, json.load(open(f"{SA}/spider/fks.json")), {}

    def __call__(self, it):
        db = it["db_id"]
        if db not in self.s:
            self.s[db] = schema_text(f"{SA}/spider/database/{db}/{db}.sqlite", [tuple(f) for f in self.fks.get(db, [])])
        t = self.tok.apply_chat_template(
            chat(it, self.s[db], True, self.n), tools=[TOOL], tokenize=False, add_generation_prompt=True
        )
        return self.tok(t, add_special_tokens=False)["input_ids"]


def encode(tok, turns, done=True):
    """turns 交替是模型的话和工具返回。返回 token、掩码、每轮第一个词的位置。done=False：最后一轮被截断，没有结束符。"""
    c, m, first = [], [], []
    for i, x in enumerate(turns):
        if i % 2 == 0:
            ids = tok(x, add_special_tokens=False)["input_ids"] + [tok.convert_tokens_to_ids("<|im_end|>")] * (
                done or i + 1 < len(turns)
            )
            first.append(len(c))
            m += [1] * len(ids)
        else:
            ids = tok(OBS.format(x), add_special_tokens=False)["input_ids"]
            m += [0] * len(ids)
        c += ids
    return c, m, first


def first_error(turns):
    """第一次执行报错那条返回的下标（调用格式写坏的不算）；没有返回 None。"""
    return next(
        (i for i in range(1, len(turns), 2) if turns[i].startswith("Error") and parse(turns[i - 1])[0] == "call"), None
    )


def rebuild(tag, steps, tok, pr):
    """按 grpo.py 的顺序重走随机数，还原每一步有信号的组（已按当时的小批顺序打乱）。"""
    a = json.load(open(f"{SA}/runs/{tag}/args.json"))
    random.seed(a["seed"])
    D = defaultdict(lambda: defaultdict(list))
    for l in open(f"{SA}/runs/{tag}/samples.jsonl"):
        d = json.loads(l)
        if d["step"] >= steps:
            break
        if a.get("gate") and not (
            d["valid"] and (a["gate"] == 1 or d["status"] == "answered")
        ):  # 存下的 r 是没过门槛的分数，这里补上
            d["r"] = 0
        D[d["step"]][d["g"]].append(d)
    train = [x for x in json.load(open(f"{SA}/spider/train.json")) if len(pr(x)) <= a["max_prompt"]]
    random.Random(a["seed"]).shuffle(train)
    bank, cursor, out = [], 0, []
    for s in range(steps):
        nb = min(a["branch"], len(bank))
        picks = [bank.pop(random.randrange(len(bank))) for _ in range(nb)]
        qs = train[cursor : cursor + a["B"] - nb]
        cursor += len(qs)
        S = []
        for g in range(a["B"]):
            v = D[s][g]
            assert len(v) == a["G"] and v[0]["branch"] == (g >= len(qs))
            k = 0
            it = qs[g] if g < len(qs) else picks[g - len(qs)][0]
            if g >= len(qs):
                pre = picks[g - len(qs)][1]
                assert all(d["turns"][: len(pre)] == pre for d in v), "抽到的报错现场和存下的对话对不上"
                k = len(encode(tok, pre)[0])
            S.append(dict(item=it, branch=g >= len(qs), k=k, rows=v))
        for g in range(len(qs)):  # 更新报错现场库：每题每种报错 SQL 只留一个，最多 2 个
            seen = set()
            for d in S[g]["rows"]:
                e = first_error(d["turns"])
                if e is not None and LEFT not in d["turns"][e]:
                    q = squash(parse(d["turns"][e - 1])[1])
                    if q not in seen and len(seen) < 2:
                        seen.add(q)
                        bank.append((qs[g], d["turns"][: e + 1]))
        bank = bank[-64:]
        S = [x for x in S if len({d["r"] for d in x["rows"]}) > 1]
        random.shuffle(S)
        out.append(S)
    return a, out, D


def after_ok(T):
    """查成功之后（还有次数）下一步做了什么：交卷 / 再查 / 其他；没有这样的位置返回 None。"""
    i = next((i for i in range(1, len(T), 2) if not T[i].startswith("Error") and LEFT not in T[i]), None)
    return (
        None
        if i is None
        else dict(call="再查", bad="再查", answer="交卷").get(parse(T[i + 1])[0], "其他")
        if i + 1 < len(T)
        else "其他"
    )


def opening(T):
    """第一轮做了什么：正常调用 / 写坏格式 / 其他（不用工具直接作答等）。"""
    return dict(call="正常调用", bad="写坏格式").get(parse(T[0])[0], "其他")


def push(S, D, tok, act, names):
    """每一步做了哪种选择，以及奖励把第一种选择往上推还是往下推。
    有对比的组：同一题的 8 条里两种选择都出现过。没有对比，奖励就看不见这个选择，推力是 0。
    推力 = Σ 优势 ÷ 该条生成长度 ×（这条选了它吗 - 这一步选它的比例），也就是策略梯度直接作用在这个选择上的部分。"""
    good = names[0]
    print(
        f"| 步 | {' | '.join(names)} | 有对比的组 / 有信号的组 | 奖励对“{good}”的推力（×0.01） |\n|"
        + "---|" * (len(names) + 3)
    )
    for s, raw in enumerate(S):
        A = [act(d["turns"]) for v in D[s].values() for d in v if act is after_ok or not d["branch"]]
        n = [A.count(k) for k in names]
        p = n[0] / max(1, sum(n))
        f, mix = 0.0, 0
        for x in raw:
            K = [act(d["turns"]) if act is after_ok or not x["branch"] else None for d in x["rows"]]
            mix += len({k for k in K if k}) > 1  # 分叉组的开头是给定的，不算选择
            for d, k, ad in zip(x["rows"], K, advantages([d["r"] for d in x["rows"]])):
                if k:
                    f += ad / sum(encode(tok, d["turns"], d["status"] != "truncated")[1][x["k"] :]) * ((k == good) - p)
        print(f"| {s} | {' | '.join(map(str, n))} | {mix} / {len(raw)} | {100 * f:+.2f} |")
    print()


def groups(S, tok, pr, keep, shuffle=None):
    """有信号的组 → 训练用的格式。keep(是不是一轮的第一个词, 这条回答的生成长度) = 这个 token 参不参与更新；shuffle：把组内的奖励随机打乱。"""
    G = []
    for x in S:
        r = [d["r"] for d in x["rows"]]
        if shuffle is not None:
            r = list(shuffle.permutation(r))
        ts = []
        for d, ad in zip(x["rows"], advantages(r)):
            c, m, first = encode(tok, d["turns"], d["status"] != "truncated")
            k = x["k"]
            m = [0] * k + m[k:]
            f = set(first)
            ts.append(
                dict(
                    c=c[k:],
                    m=m[k:],
                    adv=float(ad),
                    keep=[float(keep(i in f, sum(m))) for i in range(k, len(c)) if m[i]],
                )
            )
        G.append(dict(prefix=pr(x["item"]) + c[:k], traj=ts))
    return G


def probes(tag, tok, pr, n=32):
    """两批固定位置，取自起点模型在验证集上的回答（那时它都选择交卷，格式也都对）。"""
    V = {x["id"]: x for x in json.load(open(f"{SA}/spider/val.json"))}
    A, B = [], []
    for l in open(f"{SA}/evals/val_{tag}.multi.jsonl"):
        d = json.loads(l)
        T = d["turns"]
        p = pr(V[d["id"]])
        i = next((i for i in range(1, len(T), 2) if not T[i].startswith("Error") and LEFT not in T[i]), None)
        B.append(p + tok('<tool_call>\n{"name": "run_sql", "arguments":', add_special_tokens=False)["input_ids"])
        if i is not None:
            A.append(p + encode(tok, T[: i + 1])[0])
    one = lambda x: tok(x, add_special_tokens=False)["input_ids"]
    bad = one('"arguments": "SELECT')
    assert one('"arguments":') == bad[: len(one('"arguments":'))]
    return [
        ([P[int(j)] for j in np.linspace(0, len(P) - 1, n)], t)
        for P, t in ((A, tok.convert_tokens_to_ids("<tool_call>")), (B, bad[len(one('"arguments":'))]))
    ]


@torch.no_grad()
def probe(model, P, bad):
    """下一个词是 bad 的平均概率。"""
    base = model.get_base_model()
    dev = base.lm_head.weight.device
    z = []
    for a in range(0, len(P), 8):
        b = P[a : a + 8]
        L = max(map(len, b))
        ids = torch.zeros(len(b), L, dtype=torch.long)
        for i, s in enumerate(b):
            ids[i, : len(s)] = torch.tensor(s)
        h = base.model(input_ids=ids.to(dev), use_cache=False).last_hidden_state[
            torch.arange(len(b)), torch.tensor([len(s) - 1 for s in b])
        ]
        z += torch.softmax(base.lm_head(h.to(base.lm_head.weight.dtype)).float(), -1)[:, bad].tolist()
    return float(np.mean(z))


@torch.no_grad()
def ref_probs(model, S, tok, pr):
    """查成功之后的第一个词：现在选它的比例（从采样里数），起点模型给它的概率（几何平均，也就是对数概率的平均）。"""
    base = model.get_base_model()
    tc = tok.convert_tokens_to_ids("<tool_call>")
    Z = defaultdict(list)
    for x in S:
        for d in x["rows"]:
            T = d["turns"]
            k = after_ok(T)
            if k in ("交卷", "再查"):
                i = next(i for i in range(1, len(T), 2) if not T[i].startswith("Error") and LEFT not in T[i])
                ids = pr(x["item"]) + encode(tok, T[: i + 1])[0]
                nxt = tok(T[i + 1], add_special_tokens=False)["input_ids"][0]
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    h = base.model(input_ids=torch.tensor([ids]).cuda(), use_cache=False).last_hidden_state[0, -1]
                q = torch.log_softmax(base.lm_head(h.to(base.lm_head.weight.dtype)).float(), -1)
                Z[k].append((q[nxt].item(), q[tc].item()))
    n = sum(map(len, Z.values()))
    for k, v in Z.items():
        a, b = np.array(v).T
        print(
            f"{k}：{len(v)} / {n} 条；起点模型写出这个词的概率：几何平均 {np.exp(a.mean()):.3g}（对数 {a.mean():.2f}，最小 {a.min():.2f}，最大 {a.max():.2f}）；起点模型在这些位置写 <tool_call> 的概率：几何平均 {np.exp(b.mean()):.3g}（对数 {b.mean():.2f}）"
        )


def replay(
    model,
    P0,
    probe_,
    S,
    tok,
    pr,
    lr=1e-4,
    warm=0,
    kl=0.0,
    keep=lambda first, n: 1,
    skip=(),
    mb=4,
    clip=0.2,
    shuffle=None,
    agg="seq",
    diag=None,
):
    """从起点出发重走这几步，返回每一步之后的探测值。diag：给一个列表，就记下每次有极短回答的更新里，极短回答和其余回答各自的梯度范数。"""
    from shared import pack_logps

    P = [p for p in model.parameters() if p.requires_grad]
    with torch.no_grad():
        for p, q in zip(P, P0):
            p.copy_(q)
    opt = torch.optim.AdamW(P, lr=lr, weight_decay=0.0)
    amp = lambda: torch.autocast(P[0].device.type, dtype=torch.bfloat16)
    track, u = [probe_()], 0
    fwd = lambda pre, ts: pack_logps(model, pre, [t["c"] for t in ts], [t["m"] for t in ts])

    def logps(G, key):
        with torch.no_grad(), amp():
            for g in G:
                for pre, ts in packs(g, 7000):
                    for t, x in zip(ts, fwd(pre, ts).cpu().split([sum(t["m"]) for t in ts])):
                        t[key] = x

    for s, raw in enumerate(S):
        G = [] if s in skip else [g for g in groups(raw, tok, pr, keep, shuffle)]
        if not any(any(t["keep"]) for g in G for t in g["traj"]):  # 这一步没有要用的 token
            track.append(track[-1])
            continue
        logps(G, "old")
        if kl:
            cur = [p.data for p in P]
            for p, q in zip(P, P0):
                p.data = q
            logps(G, "ref")
            for p, q in zip(P, cur):
                p.data = q
        for i in range(0, len(G), mb):
            B = G[i : i + mb]
            ns = sum(len(g["traj"]) for g in B)
            nt = sum(sum(t["m"]) for g in B for t in g["traj"]) if agg == "token" else 0
            if not any(any(t["keep"]) for g in B for t in g["traj"]):
                continue

            def backward(use=lambda t: 1.0):
                for g in B:
                    for pre, ts in packs(g, 3500):
                        with amp():
                            lp = fwd(pre, ts)
                        adv = torch.cat(
                            [
                                torch.full((sum(t["m"]),), t["adv"]) - (kl * (t["old"] - t["ref"]) if kl else 0.0)
                                for t in ts
                            ]
                        )
                        w = token_weights([t["m"] for t in ts], ns, nt) * torch.tensor(
                            [k * use(t) for t in ts for k in t["keep"]]
                        )
                        policy_loss(
                            lp,
                            torch.cat([t["old"] for t in ts]).to(lp.device),
                            adv.to(lp.device),
                            w.to(lp.device),
                            clip,
                        )[0].backward()

            tiny = [t for g in B for t in g["traj"] if sum(t["m"]) <= SHORT]
            if diag is not None and tiny:
                gn = []
                for f in (lambda t: float(sum(t["m"]) <= SHORT), lambda t: float(sum(t["m"]) > SHORT)):
                    backward(f)
                    gn.append(torch.nn.utils.get_total_norm([p.grad for p in P]).item())
                    opt.zero_grad(set_to_none=True)
                diag.append((s, len(tiny), ns, *gn, [round(x, 1) for t in tiny for x in t["old"].tolist()]))
            backward()
            torch.nn.utils.clip_grad_norm_(P, 1.0)
            u += 1
            for g_ in opt.param_groups:
                g_["lr"] = lr * min(1.0, u / warm) if warm else lr
            opt.step()
            opt.zero_grad(set_to_none=True)
        track.append(probe_())
    return track


SHORT = 12  # 生成不到这么多 token 的回答算“极短”（正常回答最短约 35）
MAIN = [
    ("不改（重现训练）", {}),
    ("去掉极短的回答", dict(keep=lambda f, n: n > SHORT)),
    ("只用极短的回答更新", dict(keep=lambda f, n: n <= SHORT)),
    ("按 token 平均，不按每条平均", dict(agg="token")),
]
MORE = [
    ("每轮第一个词不参与更新", dict(keep=lambda f, n: not f)),
    ("只有每轮第一个词参与更新", dict(keep=lambda f, n: f)),
    ("学习率 3e-5", dict(lr=3e-5)),
    ("学习率预热（前 20 次更新）", dict(warm=20)),
    ("加 KL 0.1", dict(kl=0.1)),
    ("一步只更新一次（所有组合成一批）", dict(mb=16)),
    ("去掉第 0 步", dict(skip=(0,))),
    ("去掉第 1 步", dict(skip=(1,))),
    ("去掉第 2 步", dict(skip=(2,))),
]

# 同样的数据、同样的代码，两次重放的结果也会不同：Adam 起步时每个参数都走满步长，不管梯度多小，显卡计算的舍入误差会变成方向相反的整步。
REPEAT = [
    MAIN[0],
    ("奖励在组内随机打乱（每次打乱都不同）", None),
    MAIN[1],
    MAIN[3],
    ("学习率 3e-5", dict(lr=3e-5)),
    ("学习率预热（前 20 次更新）", dict(warm=20)),
    ("加 KL 0.1", dict(kl=0.1)),
]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("tag")
    ap.add_argument("steps", type=int)
    ap.add_argument("--more", type=int, default=0, help="除了四种主要的改法，再试其他改法，并把奖励随机打乱这么多次")
    ap.add_argument("--repeat", type=int, default=0, help="REPEAT 里的每种改法重复这么多次，只看“再查”，数翻了几次")
    ap.add_argument("--push", action="store_true", help="只列每一步的动作和奖励的推力")
    ap.add_argument(
        "--ref",
        type=int,
        help="给 KL 手算一个例子：这一步里，查成功之后每条回答写的第一个词，起点模型给它多大概率（要显卡，约 30 秒）",
    )
    ap.add_argument("--tiny", action="store_true", help="在 CPU 上用随机小模型走一遍流程，只检查代码")
    a = ap.parse_args()
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    from shared import add_lora

    M = f"{SA}/models/Qwen2.5-1.5B-Instruct"
    tok = AutoTokenizer.from_pretrained(M)
    pr = Prompts(tok)
    cfg, S, D = rebuild(a.tag, a.steps, tok, pr)
    init = cfg["init"]
    print(f"<!-- {a.tag} 前 {a.steps} 步，有信号的组 {[len(s) for s in S]} -->", flush=True)
    if a.push:
        push(S, D, tok, after_ok, ("交卷", "再查", "其他"))
        push(S, D, tok, opening, ("正常调用", "写坏格式", "其他"))
        sys.exit()
    if a.tiny:
        c = AutoConfig.from_pretrained(M)
        c.hidden_size, c.intermediate_size, c.num_hidden_layers, c.num_attention_heads, c.num_key_value_heads = (
            32,
            64,
            2,
            4,
            2,
        )
        c.layer_types = c.layer_types[:2]
        model = add_lora(AutoModelForCausalLM.from_config(c, dtype=torch.bfloat16), 16)
    else:
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file

        model = add_lora(
            AutoModelForCausalLM.from_pretrained(M, dtype=torch.bfloat16, attn_implementation="sdpa").cuda(), 16
        )
        W = load_file(f"{init}/adapter_model.safetensors")
        assert not set_peft_model_state_dict(model, W).unexpected_keys and len(W) == sum(
            p.requires_grad for p in model.parameters()
        )
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    if a.ref is not None:
        ref_probs(model.eval(), S[a.ref], tok, pr)
        sys.exit()
    model.train()
    P0 = [p.detach().clone() for p in model.parameters() if p.requires_grad]
    Q = probes(os.path.basename(os.path.dirname(init)), tok, pr, 4 if a.tiny else 16 if a.repeat else 32)[
        : 1 if a.repeat else 2
    ]

    def probe_():
        with torch.autocast(P0[0].device.type, dtype=torch.bfloat16):
            return [probe(model, *q) for q in Q]

    if a.repeat:
        Z = defaultdict(list)
        for i in range(a.repeat):
            for name, kw in REPEAT:
                t = time.time()
                T = replay(
                    model,
                    P0,
                    probe_,
                    S,
                    tok,
                    pr,
                    **(dict(shuffle=np.random.default_rng(100 + i)) if kw is None else kw),
                )
                Z[name].append([x[0] for x in T[1:]])
                print(
                    i,
                    name,
                    [round(100 * x) for x in Z[name][-1]],
                    round(time.time() - t),
                    "秒",
                    file=sys.stderr,
                    flush=True,
                )
        print(
            f"每种改法重放 {a.repeat} 次。“翻了”= 重放结束时，“再查”的平均概率超过 50%。\n\n| 改哪里 | 翻了几次 | 每次重放结束时“再查”的概率（%） |\n|---|---|---|"
        )
        for name, z in Z.items():
            print(
                f"| {name} | {sum(x[-1] > 0.5 for x in z)} / {len(z)} | {'、'.join(f'{100 * x[-1]:.0f}' for x in z)} |"
            )
        sys.exit()
    f = lambda T, k: f"{100 * T[0][k]:.0f} → " + " ".join(f"{100 * x[k]:.0f}" for x in T[1:])
    print("| 改哪里 | “再查”的概率（%）：起点 → 每一步之后 | “写坏”的概率（%） |\n|---|---|---|")
    dg = []
    for name, kw in MAIN + (
        MORE + [(f"奖励在组内随机打乱（第 {i + 1} 次）", dict(shuffle=np.random.default_rng(i))) for i in range(a.more)]
        if a.more
        else []
    ):
        t = time.time()
        T = replay(model, P0, probe_, S, tok, pr, diag=dg if not kw else None, **kw)
        print(f"| {name} | {f(T, 0)} | {f(T, 1)} |", flush=True)
        print(name, round(time.time() - t), "秒", file=sys.stderr, flush=True)
    print(
        "\n不改的时候，含有极短回答的那几次更新：\n\n| 步 | 极短回答 / 全部回答 | 极短回答的梯度范数 | 其余回答的梯度范数 | 极短回答里每个 token 的对数概率 |\n|---|---|---|---|---|"
    )
    for s, n, ns, x, y, lp in dg:
        print(f"| {s} | {n} / {ns} | {x:.2f} | {y:.2f} | {lp} |")
