"""错误构成：最终答案错在哪一类、哪种难度的题提升多。只用 CPU。
用法：python analysis/breakdown.py 名称1=a.jsonl[,b.jsonl] 名称2=c.jsonl ...（同一名称的多个文件是不同种子，取平均）"""

import json
import os
import re
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

from sqlenv import execute

SA = os.environ["SA"] + "/spider"
KIND = ["正确", "碰巧对（exec 对，strict 错）", "执行报错", "结果为空（标准答案非空）", "结果不对", "没有 SQL"]


def kind(t):
    if t["strict"]:
        return "正确", None
    if t["exec"]:
        return "碰巧对（exec 对，strict 错）", None
    if not t["sql"]:
        return "没有 SQL", None
    r, _, e = execute(f"{SA}/database/{t['db_id']}/{t['db_id']}.sqlite", t["sql"])
    if e is not None:
        for k, p in (
            ("列名不存在", "no such column"),
            ("表名不存在", "no such table"),
            ("列名有歧义", "ambiguous"),
            ("语法错误", "syntax error|incomplete|unrecognized"),
            ("聚合函数用错", "misuse"),
            ("函数不存在", "no such function"),
        ):
            if re.search(p, e):
                return "执行报错", k
        return "执行报错", "其他"
    return ("结果为空（标准答案非空）" if not r else "结果不对"), None


def level(q):
    """按标准答案的写法粗分难度（不是 Spider 官方的分级）。"""
    s = q.lower()
    j = len(re.findall(r"\bjoin\b", s))
    nest = len(re.findall(r"\bselect\b", s)) > 1
    return (
        "子查询或集合运算"
        if nest
        else "两次以上联表"
        if j >= 2
        else "一次联表"
        if j == 1
        else "分组"
        if "group by" in s
        else "单表"
    )


if __name__ == "__main__":
    R, D, L = {}, {}, {}
    for a in sys.argv[1:]:
        name, fs = a.split("=", 1)
        K, sub, lv, n = Counter(), Counter(), defaultdict(list), 0
        for f in fs.split(","):
            T = [json.loads(l) for l in open(f)]
            n += len(T)
            for t, (k, s) in zip(T, ThreadPoolExecutor(6).map(kind, T)):
                K[k] += 1
                sub[s] += s is not None
                lv[level(t["gold"])].append(t["strict"])
        R[name] = {k: K[k] / n for k in KIND}
        D[name] = {k: v / n for k, v in sub.items() if k}
        L[name] = {k: (sum(v) / len(v), len(v) // len(fs.split(","))) for k, v in lv.items()}
    N = list(R)
    row = lambda c: "| " + " | ".join(c) + " |"
    print(row(["最终答案"] + N))
    print(row(["---"] * (len(N) + 1)))
    for k in KIND:
        print(row([k] + [f"{R[n][k] * 100:.1f}%" for n in N]))
    print()
    print(row(["执行报错的原因"] + N))
    print(row(["---"] * (len(N) + 1)))
    for k in sorted({k for n in N for k in D[n]}, key=lambda k: -D[N[0]].get(k, 0)):
        print(row([k] + [f"{D[n].get(k, 0) * 100:.1f}%" for n in N]))
    print()
    print(row(["题型（按标准答案）", "题数"] + N))
    print(row(["---"] * (len(N) + 2)))
    for k in ("单表", "分组", "一次联表", "两次以上联表", "子查询或集合运算"):
        if k in L[N[0]]:
            print(row([k, str(L[N[0]][k][1])] + [f"{L[n][k][0] * 100:.1f}%" for n in N]))
