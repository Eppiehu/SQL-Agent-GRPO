"""列出 exec=1 但 strict=0 的样本，供逐条人工核对。python analysis/audit.py x.jsonl [最多几条]"""

import json
import os
import random
import sys

from sqlenv import Judge, execute, same_result

J = Judge(os.environ["SA"] + "/spider")
items = {}
for s in ("dev", "test", "train"):
    items.update({x["id"]: x for x in json.load(open(f"{J.data}/{s}.json"))})
T = [json.loads(l) for l in open(sys.argv[1])]
F = [t for t in T if (t["exec"] and not t["strict"])]
print(f"exec 对 {sum(t['exec'] for t in T)}，其中 strict 不过 {len(F)}")
if len(sys.argv) > 2 and len(F) > int(sys.argv[2]):
    F = random.Random(0).sample(F, int(sys.argv[2]))
sh = lambda r: "ERR" if r is None else str(r[:3])[:110] + f" ({len(r)}行)"
for i, t in enumerate(F):
    x = items[t["id"]]
    print(
        f"[{i}] {t['db_id']} | {t['question']}\n  标准: {' '.join(t['gold'].split())}\n  模型: {' '.join(t['sql'].split())}"
    )
    for kk, od in x["inst"].items():
        p = J.pert(t["db_id"], kk)
        g, r = execute(p, t["gold"], 20)[0], execute(p, t["sql"])[0]
        if r is None or not same_result(r, g, od):
            print(f"  改动库{kk}: 标准 {sh(g)} | 模型 {sh(r)}")
            break
