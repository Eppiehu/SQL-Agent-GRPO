"""多轮采样。每条轨迹保存完整 token 序列 c 和掩码 m：模型自己生成的 token 记 1，工具返回的 token 记 0。
训练只在 m=1 的位置算损失；否则等于让模型去模仿数据库的输出。
全程直接拼 token id，不做“解码再编码”，训练看到的 token 和采样时完全一致。

计分口径（所有对照组、训练奖励和评测都一样）：最后一条 SQL 就是答案。
  回复里给出 SQL 的用它；没给的（例如只说“平均值是 61.1”）用最后一条能跑通的 run_sql 查询。
  如果要求必须在最后重写一遍 SQL，原始模型只有 6%，那只是格式问题，会把训练的提升夸大。

调度：一条轨迹说完一轮就立刻执行 SQL 并提交下一轮，不等其他轨迹，避免每轮都被最慢的一条拖住。
"""

import json
import os
from concurrent.futures import ThreadPoolExecutor

from sqlenv import BAD, TOOL, chat, hermes, parse, render, schema_text

OBS = "\n<|im_start|>user\n<tool_response>\n{}\n</tool_response><|im_end|>\n<|im_start|>assistant\n"  # 与 Qwen 模板一致
_pool = ThreadPoolExecutor(12)


class Roller:
    def __init__(self, llm, tok, judge, multi, max_calls=3, turn_tokens=256, max_len=2560, parser="loose"):
        self.llm, self.tok, self.J, self.strict_call = llm, tok, judge, parser == "hermes"
        self.multi, self.max_calls, self.turn_tokens, self.max_len = multi, max_calls, turn_tokens, max_len
        f = f"{judge.data}/fks.json"
        self.fks = json.load(open(f)) if os.path.exists(f) else {}
        self._schema, self.eos, self._rid, self.coalesce = {}, tok.convert_tokens_to_ids("<|im_end|>"), 0, 8

    def prompt_ids(self, it):
        db = it["db_id"]
        if db not in self._schema:
            self._schema[db] = schema_text(self.J.db(db), [tuple(f) for f in self.fks.get(db, [])])
        t = self.tok.apply_chat_template(
            chat(it, self._schema[db], self.multi, self.max_calls),
            tools=[TOOL] if self.multi else None,
            tokenize=False,
            add_generation_prompt=True,
        )
        return self.tok(t, add_special_tokens=False)["input_ids"]

    def run(self, items, n=1, temperature=1.0, seed=None, full=False):
        """items 的元素是题目，或 (题目, 中间状态)。中间状态来自某条轨迹的 err_state：从那次报错之后接着采样，
        之前的内容全部当作给定条件（掩码为 0）。返回 len(items)*n 条轨迹，同一个 item 的 n 条相邻。"""
        T = []
        for gi, x in enumerate(items):
            it, st = x if isinstance(x, tuple) else (x, None)
            p = self.prompt_ids(it)
            for _ in range(n):
                t = dict(
                    g=gi,
                    item=it,
                    p=p,
                    c=[],
                    m=[],
                    lp=[],
                    used=0,
                    calls=0,
                    errs=0,
                    bad=0,
                    sqls=[],
                    sql=None,
                    status=None,
                    turns=[],
                    err_state=None,
                    start=None,
                    last=None,
                    call_spans=[],
                )
                if st:
                    t.update(
                        c=list(st["c"]),
                        m=[0] * len(st["c"]),
                        used=st["used"],
                        sqls=[tuple(q) for q in st["sqls"]],
                        turns=list(st["turns"]),
                        start=st["sqls"][-1][0],
                    )
                T.append(t)
        self._generate(T, temperature, seed)
        for t in T:
            t["explicit"] = t["sql"] is not None
            ran = [q for q, _ in t["sqls"]]
            good = [q for q, ok in t["sqls"] if ok]
            t["first"] = ran[0] if ran else t["sql"]
            t["sql"] = t["sql"] or (good[-1] if good else ran[-1] if ran else None)
        for t, s in zip(T, _pool.map(lambda t: self.J.score(t["item"], t["sql"]), T)):
            t.update(s)
        if full:  # 只交第一次写出的 SQL 会得几分：用来衡量看到反馈后的修改值多少
            for t, s in zip(T, _pool.map(lambda t: self.J.score(t["item"], t["first"]), T)):
                t.update(first_exec=s["exec"], first_strict=s["strict"])
        return T

    def _generate(self, T, temperature, seed):
        from vllm import SamplingParams
        from vllm.sampling_params import RequestOutputKind

        eng = self.llm.llm_engine
        live, waiting = {}, []

        def submit(i):
            t = T[i]
            if len(t["p"]) + len(t["c"]) + self.turn_tokens > self.max_len:
                t["status"] = "too_long"
                return
            self._rid += 1
            rid = f"r{self._rid}"
            live[rid] = i
            sp = SamplingParams(
                temperature=temperature,
                max_tokens=self.turn_tokens,
                stop_token_ids=[self.eos],
                logprobs=0,
                detokenize=False,
                output_kind=RequestOutputKind.FINAL_ONLY,
                seed=None if seed is None else seed + 100003 * len(t["turns"]) + i,
            )
            eng.add_request(rid, dict(prompt_token_ids=t["p"] + t["c"]), sp)

        def finish_turn(i, g):
            t = T[i]
            ids = list(g.token_ids)
            t["last"] = (len(t["c"]), len(t["c"]) + len(ids))
            t["c"] += ids
            t["m"] += [1] * len(ids)
            t["lp"] += [d[k].logprob for k, d in zip(ids, g.logprobs)]
            text = self.tok.decode(ids).replace("<|im_end|>", "").strip()
            t["turns"].append(text)
            if not ids or ids[-1] != self.eos:
                t["status"] = "truncated"
                return
            kind, val = parse(text)
            if self.strict_call and kind == "call" and not hermes(text):
                kind, val = "bad", BAD  # 只有标准解析器读得出来的调用才执行
            if kind == "answer":
                t["status"], t["sql"] = "answered", val
            elif kind == "none" or not self.multi:
                t["status"] = "no_sql"
            elif t["used"] >= self.max_calls:
                t["status"] = "over_budget"
            else:
                t["used"] += 1
                t["call_spans"].append(t["last"])
                job = _pool.submit(render, self.J.db(t["item"]["db_id"]), val) if kind == "call" else None
                waiting.append((i, kind, val, job))

        def observe(i, kind, val, job):
            t = T[i]
            txt, err = job.result() if job else ("Error: " + val, True)
            left = self.max_calls - t["used"]
            if kind == "call":
                t["calls"] += 1
                t["errs"] += bool(err)
                t["sqls"].append((val, not err))
            else:
                t["bad"] += 1
            txt = txt.replace("<|", "< |") + ("" if left else "\n(no run_sql calls left; reply with the final query)")
            t["turns"].append(txt)
            obs = self.tok(OBS.format(txt), add_special_tokens=False)["input_ids"]
            t["c"] += obs
            t["m"] += [0] * len(obs)
            if (
                kind == "call" and err and t["err_state"] is None and t["start"] is None
            ):  # 第一次报错时的现场，供分叉重采样和固定错误集评测
                t["err_state"] = dict(c=list(t["c"]), sqls=list(t["sqls"]), turns=list(t["turns"]), used=t["used"])

        for i in range(len(T)):
            submit(i)
        while live or waiting:
            for o in eng.step() if live else []:
                if o.finished:
                    finish_turn(live.pop(o.request_id), o.outputs[0])
            ready = [w for w in waiting if w[3] is None or w[3].done() or not live]
            if len(ready) < self.coalesce and len(live) > self.coalesce:
                continue  # 攒几条一起提交：预填充步不走 CUDA 图，次数越少越快
            for w in ready:
                waiting.remove(w)
                observe(*w)
                submit(w[0])


def squash(q):
    return " ".join(q.lower().replace(";", " ").split())


def summary(T):
    n = len(T)
    f = lambda g: round(sum(g(t) for t in T) / n, 4)
    err = [t for t in T if t["errs"]]
    d = dict(n=n, exec=f(lambda t: t["exec"]), strict=f(lambda t: t["strict"]))
    if "first_strict" in T[0]:
        d.update(
            first_exec=f(lambda t: t["first_exec"]),
            first_strict=f(lambda t: t["first_strict"]),
            wrong2right=f(lambda t: t["strict"] and not t["first_strict"]),
            right2wrong=f(lambda t: t["first_strict"] and not t["strict"]),
        )
    after, same = 0, 0  # 报错之后写的下一条 SQL，有多少和报错的那条一模一样
    for t in T:
        seq = t["sqls"] + ([(t["sql"], True)] if t["explicit"] else [])
        for (q, ok), (q2, _) in zip(seq, seq[1:]):
            if not ok:
                after += 1
                same += squash(q) == squash(q2)
    d.update(
        n_err=len(err),
        err_fixed=round(sum(t["strict"] for t in err) / len(err), 4) if err else None,
        err_repeat=round(same / after, 4) if after else None,
        calls=f(lambda t: t["calls"]),
        used_tool=f(lambda t: t["calls"] > 0),
        any_err=f(lambda t: t["errs"] > 0),
        bad=f(lambda t: t["bad"] > 0),
        explicit=f(lambda t: t["explicit"]),
        gen_tok=f(lambda t: sum(t["m"])),
        all_tok=f(lambda t: len(t["p"]) + len(t["c"])),
    )
    for k in ("no_sql", "over_budget", "truncated", "too_long"):
        d[k] = f(lambda t: t["status"] == k)
    return d


def load_llm(path, rank=0, max_len=2560, seed=0, graph=True, seqs=96, kv_gb=1.0):
    """rank > 0 时挂上自己的采样侧 LoRA（见 shared.py）。
    缓存大小写死，不按“显存占比”算：占比会把其他程序占用的显存也算进去，显卡被别人用一点就启动失败。
    关掉 extensible KV cache：它会给整个进程的 PyTorch 设显存上限，同进程的训练部分也被限制。
    graph=True：纯解码步用 CUDA 图；不用 torch.compile，它会绕过钩子。"""
    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    from vllm import LLM

    if rank:
        from shared import hook_before_capture

        hook_before_capture(rank)
    kw = (
        dict(
            compilation_config=dict(
                mode=0,
                cudagraph_mode="FULL_DECODE_ONLY",
                cudagraph_capture_sizes=[1, 2, 4, 8] + list(range(16, seqs + 1, 8)),
            )
        )
        if graph
        else dict(enforce_eager=True)
    )
    return LLM(
        path,
        kv_cache_memory_bytes=int(kv_gb * 2**30),
        enable_extensible_kv_cache=False,
        gpu_memory_utilization=0.5,
        max_model_len=max_len,
        seed=seed,
        max_num_seqs=seqs,
        enable_prefix_caching=True,
        dtype="bfloat16",
        max_num_batched_tokens=4096,
        **kw,
    )
