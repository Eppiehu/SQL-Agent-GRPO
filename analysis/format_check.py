"""工具调用写得标不标准。python analysis/format_check.py [val|test] > results/format_val.md。只用 CPU，几秒钟；--official 用官方的类逐条核对 sqlenv.hermes，约半分钟。
sqlenv.parse 故意写得宽松：漏标签、JSON 后面多出一截都照样执行，免得把格式问题算成能力差距。代价是奖励和“写坏格式”这个指标都看不见这些毛病。
这里换成 vLLM 自带的 Hermes 解析器（部署 Qwen2.5 的工具调用一般用它）重读一遍同样的输出：它读不出来的调用，换个地方部署就不会被执行。"""

import glob
import json
import os
import re
import sys
from multiprocessing import Pool

from sqlenv import hermes, parse

SA = os.environ["SA"]
FENCE = re.compile(r"```sql\s*\n.*?\n?```", re.S)


SPLIT = "test" if "test" in sys.argv else "val"


def look(turns):
    """一条轨迹：[(标准解析器能不能读, <tool_call> 前后有没有多余的文字)]，和最后明确给出的答案是不是标准的 ```sql 代码块（没给是 None）。"""
    calls, ans = [], None
    for t in turns[::2]:  # 偶数位是模型写的，奇数位是数据库返回的
        k = parse(t)[0]
        if k in ("call", "bad"):
            calls.append((hermes(t), bool(re.sub(r"<tool_call>.*?</tool_call>", "", t, flags=re.S).strip())))
        elif k == "answer":
            ans = bool(FENCE.search(t))
    return calls, ans


def tally(R):
    c = [x for r in R for x in r[0]]
    a = [r[1] for r in R if r[1] is not None]
    p = lambda v: 100 * sum(v) / len(v) if v else float("nan")
    return dict(n=len(c), std=p([x[0] for x in c]), extra=p([x[1] for x in c]), ans=p(a), n_ans=len(a))


def one_eval(f):
    return os.path.basename(f)[len(SPLIT) + 1 : -12], tally([look(json.loads(l)["turns"]) for l in open(f)])


def one_run(f):
    S = {}
    for l in open(f):
        d = json.loads(l)
        if not d["branch"]:
            S.setdefault(d["step"], []).append(look(d["turns"]))  # 重新采样的那些和原轨迹共用开头，不重复算
    return os.path.basename(os.path.dirname(f)), {s: tally(r) for s, r in S.items()}


if __name__ == "__main__":
    E = sorted(glob.glob(f"{SA}/evals/{SPLIT}_*.multi.jsonl"), key=os.path.getsize)
    F = sorted(glob.glob(SA + "/runs/*fix*/samples.jsonl"), key=os.path.getsize)
    if "--official" in sys.argv:  # 用官方的类逐条核对 hermes()
        from transformers import AutoTokenizer
        from vllm.tool_parsers.hermes_tool_parser import Hermes2ProToolParser, logger

        logger.disabled = True
        P = Hermes2ProToolParser(AutoTokenizer.from_pretrained(SA + "/models/Qwen2.5-1.5B-Instruct"))
        n = bad = 0
        for f in E:
            for l in open(f):
                for t in json.loads(l)["turns"][::2]:
                    r = P.extract_tool_calls(t, None)
                    g = [(c.function.name, json.loads(c.function.arguments)) for c in r.tool_calls]
                    q = r.tools_called and all(
                        m == "run_sql" and isinstance(v, dict) and isinstance(v.get("query"), str) for m, v in g
                    )
                    n += 1
                    bad += bool(q) != hermes(t)
        print(f"和官方解析器逐条核对：{n} 段输出，{bad} 段不一致")
        sys.exit(bad > 0)
    with Pool(4) as p:
        A, B = p.map_async(one_eval, E, 1), p.map_async(one_run, F, 1)
        A, B = dict(A.get()), dict(B.get())
    print(
        f"## 训练完的模型（{'测试集 2147' if SPLIT == 'test' else '验证集 300'} 题，贪心解码）\n\n| 模型 | 工具调用次数 | 标准解析器能读 | 调用前后有多余文字 | 明确给出答案的题 | 答案是标准代码块 |\n|---|---|---|---|---|---|"
    )
    for t in sorted(A):
        r = A[t]
        print(
            f"| {t} | {r['n']} | "
            + (f"{r['std']:.1f}% | {r['extra']:.1f}%" if r["n"] else "– | –")
            + f" | {r['n_ans']} | "
            + (f"{r['ans']:.1f}% |" if r["n_ans"] else "– |")
        )
    if SPLIT == "test":
        sys.exit()
    json.dump(
        dict(
            final={t: [r["n"], r["std"]] if r["n"] else [0, None] for t, r in A.items()},
            steps={t: {s: [r["n"], r["std"]] for s, r in sorted(S.items()) if r["n"]} for t, S in B.items()},
        ),
        open(os.environ.get("RES", "results") + "/format_steps.json", "w"),
    )  # 给 plot.py 用
    print(
        "\n## 训练过程中（每步采样的回答，标准解析器能读的调用占比，%）\n\n| 训练 | 存了多少步 | 最低的一步 | 从哪一步起再没回到 90% | 每 10 步平均 |\n|---|---|---|---|---|"
    )
    for t in sorted(B):
        S = {s: r["std"] for s, r in sorted(B[t].items()) if r["n"]}
        if not S:
            continue
        last = [s for s in S if S[s] >= 90]
        low = min(S, key=S.get)
        T = {}
        for s in S:
            T.setdefault(s // 10, []).append(S[s])
        end = (
            "一直没有掉下去"
            if last and last[-1] == max(S)
            else f"第 {min((s for s in S if s > (last[-1] if last else -1)))} 步"
        )
        print(
            f"| {t} | {len(S)} | {S[low]:.0f}%（第 {low} 步） | {end} | "
            + " ".join(f"{sum(v) / len(v):.0f}" for v in T.values())
            + " |"
        )
