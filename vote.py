"""单轮多次采样再投票的基线：同样多花几次生成，不用工具反馈，能到多少分？
每题 n 个候选 SQL，先去掉执行报错的，按执行结果分组，取最大的一组（并列取最先出现的）。
用法：python vote.py x.jsonl（eval.py --mode single --n 4 --temperature 0.8 的输出）"""

import json
import os
import sys
from collections import defaultdict

from sqlenv import Judge, _cell, execute

J = Judge(os.environ["SA"] + "/spider")
items = {}
for s in ("dev", "test"):
    items.update({x["id"]: x for x in json.load(open(f"{J.data}/{s}.json"))})
G = defaultdict(list)
for l in open(sys.argv[1]):
    t = json.loads(l)
    G[t["id"]].append(t)
res = []
for qid, ts in G.items():
    groups = {}
    for t in ts:
        r, _, e = execute(J.db(t["db_id"]), t["sql"] or "")
        if e is None:
            k = tuple(sorted((tuple(map(_cell, x)) for x in r), key=str))
            groups.setdefault(k, []).append(t["sql"])
    pick = max(groups.values(), key=len)[0] if groups else ts[0]["sql"]
    s = J.score(items[qid], pick)
    res.append(dict(id=qid, db_id=ts[0]["db_id"], sql=pick, **s, n_gen=sum(t["n_gen"] for t in ts)))
out = sys.argv[1].replace(".jsonl", ".vote.jsonl")
open(out, "w").writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in res)
n = len(res)
print(
    "VOTE",
    json.dumps(
        dict(
            n=n,
            exec=sum(r["exec"] for r in res) / n,
            strict=sum(r["strict"] for r in res) / n,
            gen_tok=sum(r["n_gen"] for r in res) / n,
        )
    ),
)
