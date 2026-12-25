"""从 spider_data.zip 只取题目 json 和 sqlite 库（不解压其余文件）。用法：python -I extract.py <zip> <输出目录>"""

import json
import os
import re
import sys
import zipfile

z = zipfile.ZipFile(sys.argv[1])
out = sys.argv[2]
os.makedirs(out, exist_ok=False)
J = {n: json.loads(z.read(f"spider_data/{n}.json")) for n in ("train_spider", "dev", "test", "tables", "test_tables")}
for n, v in J.items():
    if n in ("train_spider", "dev", "test"):
        v = [dict(id=f"{n}-{i}", db_id=x["db_id"], question=x["question"], query=x["query"]) for i, x in enumerate(v)]
    json.dump(v, open(f"{out}/raw_{n}.json", "w"))
use = {s: {x["db_id"] for x in J[s]} for s in ("train_spider", "dev", "test")}
print(
    {s: (len(J[s]), len(d)) for s, d in use.items()},
    "交集",
    {f"{a}&{b}": len(use[a] & use[b]) for a, b in (("train_spider", "dev"), ("train_spider", "test"), ("dev", "test"))},
)
names = set(z.namelist())
tot = 0
for db in sorted(set().union(*use.values())):
    assert re.fullmatch(r"[\w\-]+", db), db
    folder = "test_database" if db in use["test"] else "database"
    src = f"spider_data/{folder}/{db}/{db}.sqlite"
    assert src in names, src
    os.makedirs(f"{out}/database/{db}")
    b = z.read(src)
    tot += len(b)
    open(f"{out}/database/{db}/{db}.sqlite", "wb").write(b)
print("sqlite MB", tot / 1e6)
