"""生成改动过内容的数据库。表结构不变，保持外键完整，用来识别“碰巧结果相同”的错误 SQL。
每个库 6 份（STYLE），都会把非主键/外键/编号的数值列在表内打乱，此外：
  0、1  随机保留 50%–90% 的行，文本不动；按“父表先、子表后”处理，父行被删时引用它的子行也删掉
  2、3  保留 60%–95% 的行，文本列也在表内打乱，并把题目条件里出现的取值写回数据
  4、5  保留全部行（每表最多 MAX_ROWS），其余同 2、3
写回取值的规则：数值写 v-1、v、v+1（能区分 > 和 >=）；文本写进本来就有重复值的列时写多行，
取值唯一的列（如人名）最多一行，避免凭空造出重名；外键列只写父表里存在的值。
外键大面积悬空的列（原始数据有多余空格等问题，联表永远为空）改为指向随机父行，让联表有结果。
"""

import os
import random
import re
import sqlite3
import zlib
from collections import defaultdict

from sqlenv import connect

MAX_ROWS = 4000
STYLE = [(0.5, 0.9, False), (0.5, 0.9, False), (0.6, 0.95, True), (0.6, 0.95, True), (1.0, 1.0, True), (1.0, 1.0, True)]

qi = lambda x: '"' + x.replace('"', '""') + '"'


def norm(v):
    """外键两边类型可能不同（子表存文本 '2'，父表存整数 2），SQLite 比较时会自动转换，这里也按数值比较。"""
    try:
        return float(v) if v is not None else None
    except ValueError:
        return v


def literals(sqls):
    """从 SQL 里收集 列名 -> 出现过的取值。"""
    L = defaultdict(set)
    for s in sqls:
        for m in re.finditer(
            r"(?i)(?:\w+\.)?(\w+)\s*(?:=|!=|<>|>=|<=|>|<|like)\s*(\"[^\"]*\"|'[^']*'|-?\d+(?:\.\d+)?)", s
        ):
            v = m.group(2)
            if v[0] in "\"'":
                v = v[1:-1].replace("%", "")
            else:
                v = float(v) if "." in v else int(v)
            L[m.group(1).lower()].add(v)
        for m in re.finditer(r"(?i)(?:\w+\.)?(\w+)\s+between\s+(-?\d+)\s+and\s+(-?\d+)", s):
            L[m.group(1).lower()] |= {int(m.group(2)), int(m.group(3))}
    return {k: sorted(v, key=str) for k, v in L.items()}


def load(src, fks, limit=60000):
    con = connect(src)
    T = {}
    for name, ddl in con.execute(
        "select name, sql from sqlite_master where type='table' and name not like 'sqlite_%'"
    ).fetchall():
        info = con.execute(f"pragma table_info({qi(name)})").fetchall()
        rows = [list(r) for r in con.execute(f"select * from {qi(name)} limit {limit}")]
        T[name] = dict(ddl=ddl, cols=[c[1] for c in info], pk={c[1].lower() for c in info if c[5]}, rows=rows)
    low = {n.lower(): n for n in T}
    F = set()
    for name in T:
        for f in con.execute(f"pragma foreign_key_list({qi(name)})").fetchall():
            F.add((name.lower(), f[3].lower(), f[2].lower(), (f[4] or f[3]).lower()))
    con.close()
    F |= {tuple(x.lower() for x in f) for f in fks}
    F = {
        f
        for f in F
        if f[0] in low
        and f[2] in low
        and f[0] != f[2]
        and f[1] in [c.lower() for c in T[low[f[0]]]["cols"]]
        and f[3] in [c.lower() for c in T[low[f[2]]]["cols"]]
    }
    return T, [(low[a], b, low[c], d) for a, b, c, d in sorted(F)]


def make(T, F, lits, dst, seed, lo, hi, inject):
    rng = random.Random(seed)
    col = lambda t, c: [x.lower() for x in T[t]["cols"]].index(c)
    keycol = {t: set(T[t]["pk"]) for t in T}
    for a, b, c, d in F:
        keycol[a].add(b)
        keycol[c].add(d)
    order, left = [], set(T)  # 父表先于子表；有环时按名字断开
    while left:
        free = sorted(t for t in left if not any(a == t and c in left for a, _, c, _ in F)) or [min(left)]
        order += free
        left -= set(free)
    kept = {}
    for t in order:
        rows = T[t]["rows"]
        for a, b, c, d in F:
            if a == t and c in kept:  # 子行引用的父行被删掉了，就跟着删；原本就悬空的引用保留
                i, j = col(a, b), col(c, d)
                gone = {norm(r[j]) for r in T[c]["rows"]} - {norm(r[j]) for r in kept[c]}
                rows = [r for r in rows if norm(r[i]) not in gone]
        n = len(rows)
        if n > 3:
            rows = [rows[i] for i in sorted(rng.sample(range(n), max(3, min(MAX_ROWS, int(n * rng.uniform(lo, hi))))))]
        rows = [list(r) for r in rows]
        for j, c in enumerate(T[t]["cols"]):
            lc = c.lower()
            orig = [r[j] for r in T[t]["rows"] if r[j] is not None]
            if len(rows) < 2 or not orig:
                continue
            vals = [r[j] for r in rows]
            num = any(isinstance(v, (int, float)) for v in vals)
            put = lambda v, times: [vals.__setitem__(rng.randrange(len(vals)), v) for _ in range(times)]
            parent = [(cc, d) for a, b, cc, d in F if a == t and b == lc and cc in kept]
            if inject and parent and lc not in T[t]["pk"]:
                ok = sorted({r[col(*parent[0])] for r in kept[parent[0][0]]} - {None}, key=str)
                has = {norm(v) for v in ok}
                if ok and sum(norm(v) in has for v in orig) < 0.5 * len(orig):
                    vals = [rng.choice(ok) for _ in vals]
                for v in lits.get(lc, []):
                    if norm(v) in has:
                        put(v, max(1, len(vals) // 12))
            elif lc not in keycol[t] and not re.search(r"(?i)(^|_)(id|code|no)$|id$", c):
                if num or inject:
                    rng.shuffle(vals)
                for v in lits.get(lc, []) if inject else []:
                    if num and isinstance(v, (int, float)):
                        for x in (v - 1, v, v + 1):
                            put(x, 1)
                    elif not num and isinstance(v, str):
                        dup = len(set(orig)) < 0.9 * len(orig)
                        if dup or v not in vals:
                            put(v, max(1, len(vals) // 12) if dup else 1)
            for r, v in zip(rows, vals):
                r[j] = v
        kept[t] = rows
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    tmp = dst + ".tmp"
    if os.path.exists(tmp):
        os.remove(tmp)
    d = sqlite3.connect(tmp)
    d.execute("pragma foreign_keys=0")
    d.execute("pragma synchronous=0")
    d.text_factory = str
    for t in T:
        d.execute(T[t]["ddl"])
        if kept[t]:
            d.executemany(f"insert or ignore into {qi(t)} values ({','.join('?' * len(T[t]['cols']))})", kept[t])
    d.commit()
    d.close()
    os.replace(tmp, dst)
    return {t: len(r) for t, r in kept.items()}


def build_db(args):
    """单个数据库的全部改动版本（供多进程调用）。"""
    data, db, fks, sqls, K = args
    T, F = load(f"{data}/database/{db}/{db}.sqlite", fks)
    L = literals(sqls)
    for k in range(K):
        make(T, F, L, f"{data}/perturbed/{db}/{k}.sqlite", zlib.crc32(f"{db}/{k}".encode()), *STYLE[k])
    return db
