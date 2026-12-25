"""多轮工具调用的 GRPO（自己实现，不依赖 trl / verl）。
每个训练步：
  1. 取 B 道题，每题用当前策略采 G 条完整轨迹（可多次调用 run_sql）。
  2. 整条轨迹一个奖励：最终 SQL 判对得 1，否则 0（--reward strict 或 exec）。
  3. 组内归一化优势 A_i = (r_i - mean) / (std + eps)，轨迹里模型生成的所有 token 共用 A_i。
     8 条全对或全错的组优势全为 0，没有梯度，直接跳过，省训练算力。
  4. 用更新前的参数算 old_logp，再切成 minibatch 依次更新：
       ratio = exp(logp - old_logp)，surr = min(ratio*A, clip(ratio, 1-eps, 1+eps)*A)
       loss  = -对轨迹取平均( 轨迹内生成 token 的 surr 平均 )
     工具返回的 token 不参与：它们是环境给的，不是策略的动作。
--branch K（从报错处分叉）：
  整条轨迹一个奖励，分不清功劳属于“第一条 SQL 写对了”还是“报错后改对了”。原始模型报错后几乎从不改对，
  一组 8 条里很难出现“改对”的样本，改错这一步基本拿不到正反馈。
  做法：把当前策略自己轨迹里第一次报错的现场存下来，下一步拿 K 个现场当起点，每个重新采 G 条后续。
  现场之前的内容是给定条件（不算损失），组内奖励的差别只来自“看到报错之后怎么做”。
  总轨迹数不变：K 组分叉 + (B-K) 组正常题目，现场不够时用正常题目补。
--gate 1（有效调用才给分）：
  只看最终答案的奖励，分不出“真的用了工具”“调用格式写坏了”“没用工具直接作答”这三种情况，工具可能在十几步内丢掉。
  加上门槛：没有真的执行过 SQL，或者写坏过调用格式，答案对了也记 0 分。只改训练奖励，评测口径不变。
--gate 2（完整流程才给分）：
  gate 1 只堵住“不用工具”这一头。没有明确交出 SQL 的轨迹，按最后一条能跑通的查询计分，所以“一直调用、从不交卷”也照样得分。
  gate 2 再加一条：最后必须明确交出 SQL。
--kl β（往训练前拉）：
  每个 token 的优势减去 β ×（现在的对数概率 - 训练前的对数概率）：比训练前更爱说的，按比例扣分。
  门槛要想到一条堵一条；KL 不用想，所有偏离都往回拉，代价是可能连该学的也拉住。只加在有信号的组上，省算力。
--agg token（按 token 平均）：
  默认按每条回答自己的长度取平均，极短的废回答会独占一次更新；改成所有 token 权重相同。见 token_weights。
用法：python grpo.py --tag multi_s0 --mode multi --seed 0 [--branch 4]
"""

import argparse
import json
import os
import random
import time

import numpy as np
import torch


def advantages(r, eps=1e-4):
    r = np.asarray(r, float)
    return (r - r.mean()) / (r.std(ddof=1) + eps)


def policy_loss(logp, old, adv, w, clip):
    """逐 token 输入：logp、old、adv（所在轨迹的优势）、w（权重，见 token_weights）。返回标量损失和被裁剪的比例。"""
    ratio = torch.exp(logp - old)
    surr = torch.minimum(ratio * adv, torch.clamp(ratio, 1 - clip, 1 + clip) * adv)
    return -(w * surr).sum(), ((ratio - 1).abs() > clip).float().mean()


def token_weights(masks, n_seq, n_tok=0):
    """每条轨迹先在自己的生成 token 上平均，再对 n_seq 条轨迹平均（GRPO 论文的写法）。
    这样 1 个 token 的废回答，每个 token 的权重是 100 个 token 的正常回答的 100 倍。
    给了 n_tok（--agg token）：所有 token 权重相同，都是 1 / n_tok，长回答不吃亏，短回答不占便宜（verl 的默认）。"""
    return torch.cat([torch.full((sum(m),), 1.0 / n_tok if n_tok else 1.0 / sum(m) / n_seq) for m in masks])


def project_offset(ts, advs, k, call_id):
    """--proj 1：TACA（arXiv 2611.11330）的 Advantage Projection，只实现三个部件中的这一个。
    一组内所有工具调用 token 的平均优势若为负，就整体加一个常数抬到 0；其他 token 不变。返回每条轨迹 c[k:] 中生成 token 的加数。
    工具调用从 <tool_call> 算起；漏写标签时整轮都算。"""
    Z = []
    for t in ts:
        z = set()
        for a, b in t["call_spans"]:
            if a >= k:
                z |= set(range(t["c"].index(call_id, a, b) if call_id in t["c"][a:b] else a, b))
        Z.append(z)
    n = sum(map(len, Z))
    off = max(-sum(ad * len(z) for ad, z in zip(advs, Z)) / n, 0.0) if n else 0.0
    return [[off if i in z else 0.0 for i in range(k, len(t["c"])) if t["m"][i]] for t, z in zip(ts, Z)]


def valid_call(t):
    """--gate 1 的门槛：真的执行过 SQL，而且没写坏过调用格式。从报错现场接着采样的轨迹，现场里已经执行过一次。"""
    return not t["bad"] and (t["calls"] > 0 or t["start"] is not None)


def passed(t, gate):
    """训练奖励的门槛。0：不设；1：见 valid_call；2：在 1 之上，最后还要明确交出 SQL。"""
    return gate == 0 or bool(valid_call(t) and (gate == 1 or t["explicit"]))


def token_adv(t, kl=0.0):
    """每个生成 token 的优势 = 轨迹的优势 + 加数（--proj）- β × 偏离训练前的程度（--kl）。都不开时，整条轨迹共用一个数。"""
    A = torch.full((sum(t["m"]),), t["adv"])
    A = A + torch.tensor(t["off"]) if t.get("off") else A
    return A - kl * (t["old"] - t["ref"]) if kl else A


def tool_stats(N, G, key="strict"):
    """只用于日志：看训练在把工具往上推还是往下压。轨迹分三类：
      tool = 正常调用过工具；broken = 调用格式写坏或被截断；direct = 没调用工具直接作答。
    gain_* 只在同一道题内比较（那 8 条里两类都有才算），排除题目难易的影响：
      gain_tool = tool 减 direct 的平均奖励；gain_broken = broken 减 direct 的平均奖励。"""
    kind = lambda t: "broken" if t["bad"] or t["status"] == "truncated" else "tool" if t["calls"] else "direct"
    d, K = {}, [kind(t) for t in N]
    for k in ("tool", "broken", "direct"):
        r = [t[key] for t, x in zip(N, K) if x == k]
        d.update({"n_" + k: len(r), "r_" + k: round(float(np.mean(r)), 4) if r else None})
    for k in ("tool", "broken"):
        z = []
        for i in range(0, len(N), G):
            u, v = ([t[key] for t, x in zip(N[i : i + G], K[i : i + G]) if x == y] for y in (k, "direct"))
            if u and v:
                z.append(np.mean(u) - np.mean(v))
        d.update({"mix_" + k: len(z), "gain_" + k: round(float(np.mean(z)), 4) if z else None})
    return d


def packs(group, budget):
    """一组轨迹共享前缀，拼成一条序列计算（见 shared.pack_logps）。总长超过 budget 时拆成几条，每条都带前缀。"""
    pre, out, cur, n = group["prefix"], [], [], 0
    for t in sorted(group["traj"], key=lambda t: len(t["c"])):
        if cur and len(pre) + n + len(t["c"]) > budget:
            out.append(cur)
            cur, n = [], 0
        cur.append(t)
        n += len(t["c"])
    return [(pre, ts) for ts in out + [cur]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--mode", choices=["multi", "single"], required=True)
    ap.add_argument("--reward", choices=["strict", "exec"], default="strict")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data", default=os.environ.get("SA", "") + "/spider")
    ap.add_argument("--model", default=os.environ.get("SA", "") + "/models/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--B", type=int, default=16)
    ap.add_argument("--G", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--mb", type=int, default=4, help="每次更新用几组（每组 G 条）")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--max_calls", type=int, default=3)
    ap.add_argument("--pack_tokens", type=int, default=3500)
    ap.add_argument("--eval_every", type=int, default=25)
    ap.add_argument("--kv_gb", type=float, default=0.8)
    ap.add_argument("--max_prompt", type=int, default=1200)
    ap.add_argument("--branch", type=int, default=0, help="每步最多几组从报错现场分叉")
    ap.add_argument("--errset", default="errset_dev.json")
    ap.add_argument("--mask_obs", type=int, default=1, help="0 = 工具返回的 token 也算损失（消融用，正式实验没有跑）")
    ap.add_argument("--proj", type=int, default=0, help="1 = TACA 的 Advantage Projection（对照）")
    ap.add_argument(
        "--gate", type=int, default=0, help="1 = 真的执行过 SQL 且没写坏调用格式，答案对了才给分；2 = 还要明确交出 SQL"
    )
    ap.add_argument(
        "--parser",
        choices=["loose", "hermes"],
        default="loose",
        help="loose = 自己写的宽松解析；hermes = 标准解析器读不出来的调用不执行，返回报错",
    )
    ap.add_argument("--kl", type=float, default=0.0, help="KL 约束的系数 β，把策略往训练前拉；0 = 不加")
    ap.add_argument(
        "--agg",
        choices=["seq", "token"],
        default="seq",
        help="seq = 每条轨迹先按自己的长度平均；token = 所有 token 权重相同",
    )
    ap.add_argument("--init", help="从已经训练好的 LoRA 出发（例如 SFT 的 adapter 目录），不给就从原始模型出发")
    ap.add_argument("--snap", type=int, default=0, help="跑到这一步时另存一份 adapter_<步数>（须是 eval_every 的倍数）")
    ap.add_argument(
        "--dump", type=int, default=10**6, help="前几步把采样到的完整对话存进 samples.jsonl，供事后查原因；不影响训练"
    )
    a = ap.parse_args()
    assert a.mask_obs or not a.proj
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    out = os.path.join(os.environ["SA"], "runs", a.tag)
    os.makedirs(out, exist_ok=True)
    ck = f"{out}/ckpt.pt"

    from transformers import AutoTokenizer

    from rollout import Roller, load_llm, squash, summary
    from shared import SamplerLora, add_lora, build_hf_on_vllm, pack_logps
    from sqlenv import Judge

    llm = load_llm(a.model, rank=a.rank, seed=a.seed, kv_gb=a.kv_gb)
    tok = AutoTokenizer.from_pretrained(a.model)
    model = add_lora(build_hf_on_vllm(llm, a.model), a.rank, a.seed)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.train()
    if a.init:
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file

        W = load_file(f"{a.init}/adapter_model.safetensors")
        assert not set_peft_model_state_dict(model, W).unexpected_keys and len(W) == sum(
            p.requires_grad for p in model.parameters()
        )
    sampler = SamplerLora(llm, model)
    P = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(P, lr=a.lr, weight_decay=0.0)
    call_id = tok.convert_tokens_to_ids("<tool_call>")
    judge = Judge(a.data)
    roller = Roller(llm, tok, judge, a.mode == "multi", a.max_calls, parser=a.parser)
    train = [x for x in json.load(open(f"{a.data}/train.json")) if len(roller.prompt_ids(x)) <= a.max_prompt]
    val = json.load(open(f"{a.data}/val.json"))
    random.Random(a.seed).shuffle(train)
    assert a.steps * a.B <= len(train)
    ef = f"{a.data}/{a.errset}"
    errset = [(x["item"], x["state"]) for x in json.load(open(ef))] if a.mode == "multi" and os.path.exists(ef) else []
    ref = [p.detach().clone() for p in P] if a.kl else []  # 训练前的 LoRA。必须在断点续跑载入权重之前复制
    start, cursor, bank = 0, 0, []
    if os.path.exists(ck):  # 断点续跑
        c = torch.load(ck, weights_only=False)
        start, cursor, bank = c["step"], c["cursor"], c["bank"]
        with torch.no_grad():
            for p, q in zip(P, c["lora"]):
                p.copy_(q.cuda())
        opt.load_state_dict(c["opt"])
        random.setstate(c["rng"])
        print("RESUME", start, flush=True)
        for f in ("train_log", "val_log"):  # 去掉断点之后写的日志行
            L = [l for l in open(f"{out}/{f}.jsonl") if json.loads(l)["step"] < start]
            open(f"{out}/{f}.jsonl", "w").writelines(L)
    else:
        json.dump(dict(vars(a), n_train=len(train)), open(f"{out}/args.json", "w"), indent=1)
        for f in ("train_log", "val_log"):
            open(f"{out}/{f}.jsonl", "w").close()
    log = lambda f, d: open(f"{out}/{f}.jsonl", "a").write(json.dumps(d) + "\n")

    def evaluate(step):
        torch.cuda.empty_cache()
        t = time.time()
        sampler.sync()
        T = roller.run(val, 1, 0.0, full=True)
        s = dict(step=step, **summary(T))
        if errset:  # 固定的一批报错现场（来自原始模型），所有模型面对同样的现场，比较改错能力
            E = summary(roller.run(errset, 1, 0.0))
            s.update(fix_n=E["n"], fix_rate=E["strict"], fix_repeat=E["err_repeat"])
        s["sec"] = round(time.time() - t)
        log("val_log", s)
        print("VAL", json.dumps(s), flush=True)

    amp = lambda: torch.autocast("cuda", dtype=torch.bfloat16)
    t0 = time.time()
    for step in range(start, a.steps):
        if step % a.eval_every == 0:
            if step > start or step == 0:
                torch.save(
                    dict(
                        step=step,
                        lora=[p.detach().cpu() for p in P],
                        opt=opt.state_dict(),
                        rng=random.getstate(),
                        cursor=cursor,
                        bank=bank,
                    ),
                    ck + ".tmp",
                )
                os.replace(ck + ".tmp", ck)
            evaluate(step)
            if step and step == a.snap:
                model.save_pretrained(f"{out}/adapter_{step}")
        # ---- 1. 采样 ----
        torch.cuda.empty_cache()
        tg = time.time()
        sampler.sync()
        nb = min(a.branch, len(bank))
        picks = [bank.pop(random.randrange(len(bank))) for _ in range(nb)]
        qs = train[cursor : cursor + a.B - nb]
        cursor += len(qs)
        T = roller.run(qs + picks, a.G, 1.0, seed=(a.seed + 1) * 10_000_000 + step * 1000)
        if a.branch:
            seen = set()
            for t in T[: len(qs) * a.G]:  # 每题每种报错 SQL 只留一个现场；只保留最近的，避免现场太旧
                e = t["err_state"]
                if (
                    e
                    and e["used"] < a.max_calls
                    and (t["g"], squash(e["sqls"][-1][0])) not in seen
                    and sum(g == t["g"] for g, _ in seen) < 2
                ):
                    seen.add((t["g"], squash(e["sqls"][-1][0])))
                    bank.append((t["item"], e))
            bank = bank[-64:]
        t_gen = time.time() - tg
        tt = time.time()
        # ---- 2-3. 奖励与优势 ----
        S, zero, bzero = [], 0, 0
        for g in range(a.B):
            grp = T[g * a.G : (g + 1) * a.G]
            r = [t[a.reward] * passed(t, a.gate) for t in grp]
            if len(set(r)) == 1:
                zero += g < len(qs)
                bzero += g >= len(qs)
                continue
            k = len(picks[g - len(qs)][1]["c"]) if g >= len(qs) else 0  # 分叉组：报错现场也是共享前缀
            S.append(
                dict(
                    prefix=grp[0]["p"] + grp[0]["c"][:k],
                    traj=[
                        dict(
                            c=t["c"][k:],
                            m=t["m"][k:] if a.mask_obs else [1] * (len(t["m"]) - k),
                            adv=float(ad),
                            vlp=t["lp"],
                        )
                        for t, ad in zip(grp, advantages(r))
                    ],
                )
            )
            if a.proj:
                for tr, o in zip(S[-1]["traj"], project_offset(grp, [tr["adv"] for tr in S[-1]["traj"]], k, call_id)):
                    tr["off"] = o
        N = T[: len(qs) * a.G]
        Bt = T[len(qs) * a.G :]
        st = dict(
            step=step,
            zero_signal=zero / len(qs),
            all_right=float(np.mean([all(t[a.reward] for t in N[g * a.G : (g + 1) * a.G]) for g in range(len(qs))])),
            **summary(N),
            **tool_stats(N, a.G, a.reward),
            gated=round(float(np.mean([t[a.reward] and not passed(t, a.gate or 1) for t in T])), 4),
        )
        if step < a.dump:
            for i, t in enumerate(T):
                log(
                    "samples",
                    dict(
                        step=step,
                        g=t["g"],
                        branch=i >= len(N),
                        turns=t["turns"],
                        status=t["status"],
                        r=t[a.reward],
                        valid=valid_call(t),
                    ),
                )
        if Bt:
            st.update(
                branch=nb,
                branch_fixed=float(np.mean([t["strict"] for t in Bt])),
                branch_signal=1 - bzero / nb,
                bank=len(bank),
            )
        # ---- 4. old_logp ----
        fwd = lambda pre, ts: pack_logps(model, pre, [t["c"] for t in ts], [t["m"] for t in ts])

        def logps(key):  # 用 P 里现在的权重算每个生成 token 的对数概率，存进 t[key]
            with torch.no_grad(), amp():  # 每次都重新进 autocast：它会缓存权重的低精度副本，不退出就还是旧权重
                for g in S:
                    for pre, ts in packs(g, a.pack_tokens * 2):
                        for t, x in zip(ts, fwd(pre, ts).cpu().split([sum(t["m"]) for t in ts])):
                            t[key] = x

        logps("old")
        tr = [t for g in S for t in g["traj"]]
        gap = (
            [(t["old"] - torch.tensor(t["vlp"])).abs().mean().item() for t in tr] if a.mask_obs else []
        )  # 与 vLLM 采样时的概率对照，监控两边是否同步
        if a.kl and S:  # 临时换回训练前的 LoRA，算同样这些 token 在训练前的概率
            cur = [p.data for p in P]
            for p, q in zip(P, ref):
                p.data = q
            logps("ref")
            for p, q in zip(P, cur):
                p.data = q
            st["kl_ref"] = torch.cat([t["old"] - t["ref"] for t in tr]).mean().item()
        # ---- 5. 更新 ----
        random.shuffle(S)
        L, C, K, GN = [], [], [], []
        for i in range(0, len(S), a.mb):
            B_ = S[i : i + a.mb]
            tot, ns = 0.0, sum(len(g["traj"]) for g in B_)
            nt = sum(sum(t["m"]) for g in B_ for t in g["traj"]) if a.agg == "token" else 0
            for g in B_:
                for pre, ts in packs(g, a.pack_tokens):
                    with amp():
                        lp = fwd(pre, ts)
                    old = torch.cat([t["old"] for t in ts]).cuda()
                    adv = torch.cat([token_adv(t, a.kl) for t in ts]).cuda()
                    loss, cf = policy_loss(lp, old, adv, token_weights([t["m"] for t in ts], ns, nt).cuda(), a.clip)
                    loss.backward()
                    tot += loss.item()
                    C.append(cf.item())
                    K.append((old - lp.detach()).mean().item())
            GN.append(torch.nn.utils.clip_grad_norm_(P, 1.0).item())
            opt.step()
            opt.zero_grad(set_to_none=True)
            L.append(tot)
        if S:
            st.update(
                loss=float(np.mean(L)),
                clipfrac=float(np.mean(C)),
                approx_kl=float(np.mean(K)),
                grad_norm=float(np.mean(GN)),
                sync_gap=float(np.mean(gap)) if gap else None,
                updates=len(L),
                min_len=min(sum(t["m"]) for t in tr),
            )
        st.update(
            t_gen=round(t_gen, 1),
            t_train=round(time.time() - tt, 1),
            elapsed=round(time.time() - t0),
            peak_gb=round(torch.cuda.max_memory_reserved() / 2**30, 2),
        )
        log("train_log", st)
        print("STEP", json.dumps(st), flush=True)
    evaluate(a.steps)
    model.save_pretrained(f"{out}/adapter")
    if os.path.exists(ck):
        os.remove(ck)
    print("DONE", round(time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
