"""数据准备：python prepare.py <data>。生成改动库、每题可用的改动库、固定划分，并输出统计。"""

import json
import os
import random
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

from perturb import build_db
from sqlenv import execute, is_ordered, random_ties, same_result

D = sys.argv[1]
K = 6
N_VAL = 300


def check(x):
    """标准答案在每个库上的情况。返回 (题目, 原库报错, 原库结果为空, 原库并列不定, inst, 有信息量的改动库数)"""
    q = x["query"]
    od = is_ordered(q)
    rt = random_ties(q) if od else None
    r0, _, e0 = execute(f"{D}/database/{x['db_id']}/{x['db_id']}.sqlite", q, 30.0, 200000)
    if e0:
        return x["id"], e0, None, None, {}, 0
    ties = (
        lambda path, base: any(
            (lambda r: r[2] is None and not same_result(r[0], base, od))(execute(path, rt, 10.0)) for _ in range(4)
        )
        if rt
        else False
    )
    amb0 = ties(f"{D}/database/{x['db_id']}/{x['db_id']}.sqlite", r0) if len(r0) < 5000 else False
    lim = " limit " in " " + q.lower().replace("\n", " ") + " "
    inst, info = {}, 0
    for k in range(K):
        p = f"{D}/perturbed/{x['db_id']}/{k}.sqlite"
        r, _, e = execute(p, q, 10.0)
        if e:
            continue
        a = ties(p, r)
        if a and lim:
            continue  # 取前几名且有并列：答案本来就不唯一，这份库不用来判这题
        inst[str(k)] = od and not a  # 只是排序有并列：改为不要求行顺序
        info += bool(r) and r != r0 and any(v not in (None, 0) for row in r for v in row)
    return x["id"], None, not r0, amb0, inst, info


if __name__ == "__main__":
    raw = {s: json.load(open(f"{D}/raw_{s}.json")) for s in ("train_spider", "dev", "test")}
    tabs = {t["db_id"]: t for f in ("raw_test_tables", "raw_tables") for t in json.load(open(f"{D}/{f}.json"))}
    allq = [x for v in raw.values() for x in v]
    dbs = sorted({x["db_id"] for x in allq})
    fks = {}
    for db in dbs:
        t = tabs[db]
        c = t["column_names_original"]
        n = t["table_names_original"]
        fks[db] = [(n[c[a][0]], c[a][1], n[c[b][0]], c[b][1]) for a, b in t["foreign_keys"]]
    json.dump(fks, open(f"{D}/fks.json", "w"))
    t0 = time.time()
    with ProcessPoolExecutor(12) as ex:
        list(ex.map(build_db, [(D, db, fks[db], [x["query"] for x in allq if x["db_id"] == db], K) for db in dbs]))
        print("改动库", len(dbs) * K, "份，秒", round(time.time() - t0))
        t0 = time.time()
        R = {r[0]: r[1:] for r in ex.map(check, allq, chunksize=32)}
    print("标准答案检查，秒", round(time.time() - t0))
    big = {db for db in dbs if os.path.getsize(f"{D}/database/{db}/{db}.sqlite") > 20e6}
    for s, v in raw.items():
        e = [R[x["id"]] for x in v]
        n = len(v)
        print(
            f"{s}: {n} 题 | 标准答案报错 {sum(r[0] is not None for r in e)} | 原库结果为空 {sum(bool(r[1]) for r in e)} | 原库并列不定 {sum(bool(r[2]) for r in e)}"
            f" | 可用改动库数分布 {dict(sorted(Counter(len(r[3]) for r in e).items()))} | 没有一份有信息量 {sum(r[4] == 0 for r in e)}"
        )
        print("  报错示例", [r[0] for r in e if r[0]][:3])
        for x in v:
            x["inst"] = R[x["id"]][3]
            x["info"] = R[x["id"]][4]
    # 训练集：去掉标准答案报错/并列不定、没有有效改动库、以及超大库（查询慢，超时会让奖励依赖机器负载）
    tr = [
        x
        for x in raw["train_spider"]
        if R[x["id"]][0] is None and not R[x["id"]][2] and x["info"] >= 1 and x["db_id"] not in big
    ]
    rng = random.Random(0)
    rng.shuffle(tr)
    val = sorted(rng.sample(range(len(raw["dev"])), N_VAL))
    out = dict(train=tr, val=[raw["dev"][i] for i in val], dev=raw["dev"], test=raw["test"])
    for s, v in out.items():
        json.dump(v, open(f"{D}/{s}.json", "w"))
        print(s, len(v), "题", len({x["db_id"] for x in v}), "库")
    print("训练集排除的大库", sorted(big & {x["db_id"] for x in raw["train_spider"]}))
