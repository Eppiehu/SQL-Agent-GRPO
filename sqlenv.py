"""SQL 环境：只读执行、结果比对、工具协议。不依赖 GPU。

目录：<data>/database/<db>/<db>.sqlite      原始库
      <data>/perturbed/<db>/<k>.sqlite      改动过内容的库（perturb.py 生成）
      <data>/{train,val,dev,test}.json      题目；每题带 inst：哪些改动库可用来判分
两种判分：
  exec    只在原始库上比较执行结果（常用的 execution accuracy，会放过“碰巧结果相同”的错 SQL）
  strict  原始库和所有可用的改动库上结果都一致
"""

import itertools
import json
import re
import sqlite3
import time
from collections import Counter

ROW_CAP = 20000
MAX_COLS_PERM = 6  # 列数不超过它时允许列顺序不同

TOOL = {
    "type": "function",
    "function": {
        "name": "run_sql",
        "description": "Run one read-only SQLite query on the database and return the first rows or the error message.",
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string", "description": "a single SQLite SELECT statement"}},
            "required": ["query"],
        },
    },
}
SYS_SINGLE = (
    "You are a SQLite expert. Given a database schema and a question, write one SQLite query that answers the question. "
    "Put the final query in a ```sql code block."
)
SYS_MULTI = (
    "You are a SQLite expert. Given a database schema and a question, write one SQLite query that answers the question. "
    "Work in steps: 1. call run_sql to test your query; 2. read the result or the error message; "
    "3. if there is a problem, call run_sql again with a corrected query (at most {n} calls); "
    "4. finish by replying with the final query in a ```sql code block, without a tool call."
)


# ---------- 执行 ----------
def connect(path):
    con = sqlite3.connect(f"file:{path}?mode=ro&immutable=1", uri=True, check_same_thread=False)
    con.execute("PRAGMA query_only=1")
    con.execute("PRAGMA trusted_schema=0")
    con.text_factory = lambda b: b.decode("utf-8", "replace")
    return con


def execute(path, sql, timeout=3.0, cap=ROW_CAP):
    """返回 (rows, cols, err)。只允许单条 SELECT / WITH；超时和行数超限都算错误。"""
    s = (sql or "").strip().rstrip(";").strip()
    if not re.match(r"(?is)^(select|with)\b", s):
        return None, None, "only a single SELECT statement is allowed"
    con = None
    try:
        con = connect(path)
        t0 = time.monotonic()
        con.set_progress_handler(lambda: 1 if time.monotonic() - t0 > timeout else 0, 20000)
        cur = con.execute(s)
        rows = cur.fetchmany(cap + 1)
        cols = [d[0] for d in cur.description]
        return (None, cols, f"too many rows (> {cap})") if len(rows) > cap else (rows, cols, None)
    except (sqlite3.Error, sqlite3.Warning, ValueError, OverflowError, MemoryError) as e:
        return None, None, "query timed out" if "interrupted" in str(e) else str(e)
    finally:
        if con is not None:
            con.close()


# ---------- 比对 ----------
def _cell(v):
    if isinstance(v, float) and abs(v) < 1e15:
        return int(v) if v == int(v) else round(v, 6)
    return v


def strip_nested(sql):
    """把字符串和括号里的内容抹成空格，长度不变，用来只看最外层子句。"""
    s = re.sub(r"'[^']*'|\"[^\"]*\"", lambda m: "x" * len(m.group()), sql)
    d, out = 0, []
    for ch in s:
        d += ch == "("
        out.append(ch if d == 0 else " ")
        d -= ch == ")"
    return "".join(out)


def is_ordered(sql):
    return re.search(r"(?i)\border\s+by\b", strip_nested(sql)) is not None


def same_result(pred, gold, ordered):
    if len(pred) != len(gold):
        return False
    if not gold:
        return True
    n = len(gold[0])
    if len(pred[0]) != n:
        return False
    P = [tuple(map(_cell, r)) for r in pred]
    G = [tuple(map(_cell, r)) for r in gold]
    eq = (lambda a, b: a == b) if ordered else (lambda a, b: Counter(a) == Counter(b))
    if eq(P, G):
        return True
    if n == 1 or n > MAX_COLS_PERM:
        return False
    gc = [Counter(c) for c in zip(*G)]
    pc = [Counter(c) for c in zip(*P)]
    cand = [[j for j in range(n) if pc[j] == gc[i]] for i in range(n)]  # 先按列内容剪枝
    return any(
        len(set(p)) == n and eq([tuple(r[j] for j in p) for r in P], G)
        for p in itertools.islice(itertools.product(*cand), 720)
    )


def random_ties(sql):
    """在最外层 ORDER BY 的末尾加 random()：结果随之变化，说明标准答案依赖并列时的偶然顺序。"""
    flat = strip_nested(sql.rstrip().rstrip(";"))
    s = sql.rstrip().rstrip(";")
    m = list(re.finditer(r"(?i)\border\s+by\b", flat))
    if not m:
        return None
    lim = re.search(r"(?i)\blimit\b", flat[m[-1].end() :])
    cut = m[-1].end() + lim.start() if lim else len(s)
    return s[:cut].rstrip() + " , random() " + s[cut:]


class Judge:
    def __init__(self, data, timeout=3.0):
        self.data, self.timeout, self._gold = data, timeout, {}

    def db(self, db_id):
        return f"{self.data}/database/{db_id}/{db_id}.sqlite"

    def pert(self, db_id, k):
        return f"{self.data}/perturbed/{db_id}/{k}.sqlite"

    def match(self, path, pred, gold_sql, ordered):
        k = (path, gold_sql)
        if k not in self._gold:
            self._gold[k] = execute(path, gold_sql, 30.0, cap=200000)
        g, _, ge = self._gold[k]
        if ge is not None:
            return False
        p, _, pe = execute(path, pred, self.timeout, cap=max(ROW_CAP, len(g)))
        return pe is None and same_result(p, g, ordered)

    def score(self, it, pred):
        """it["inst"]：{"k": 是否要求行顺序}，由 prepare.py 预先算好。"""
        if not pred or not self.match(self.db(it["db_id"]), pred, it["query"], is_ordered(it["query"])):
            return dict(exec=0, strict=0)
        for k, od in it["inst"].items():
            if not self.match(self.pert(it["db_id"], k), pred, it["query"], od):
                return dict(exec=1, strict=0)
        return dict(exec=1, strict=1)


# ---------- 提示 ----------
def schema_text(path, fks=(), max_cols=60):
    """fks：[(子表, 子列, 父表, 父列)]，来自 Spider 的 tables.json 标注（比建表语句里的更全）。"""
    con = connect(path)
    out = []
    seen = set()
    for (name,) in con.execute(
        "select name from sqlite_master where type='table' and name not like 'sqlite_%'"
    ).fetchall():
        q = '"' + name.replace('"', '""') + '"'
        info = con.execute(f"pragma table_info({q})").fetchall()
        lines = [f"  {quote(c[1])} {(c[2] or 'text').lower()}{' primary key' if c[5] else ''}" for c in info[:max_cols]]
        F = [(name, f[3], f[2], f[4] or f[3]) for f in con.execute(f"pragma foreign_key_list({q})")] + [
            f for f in fks if f[0].lower() == name.lower()
        ]
        for f in F:
            key = tuple(x.lower() for x in f)
            if key not in seen:
                seen.add(key)
                lines.append(f"  foreign key ({quote(f[1])}) references {quote(f[2])}({quote(f[3])})")
        out.append(f"create table {quote(name)} (\n" + ",\n".join(lines) + "\n)")
    con.close()
    return "\n".join(out)


def quote(x):
    return x if re.fullmatch(r"[A-Za-z_]\w*", x) else '"' + x + '"'


def chat(it, schema, multi, max_calls):
    return [
        {"role": "system", "content": SYS_MULTI.format(n=max_calls) if multi else SYS_SINGLE},
        {"role": "user", "content": f"Database schema:\n{schema}\n\nQuestion: {it['question']}"},
    ]


# ---------- 协议解析 ----------
def _call_sql(s):
    try:
        o = json.JSONDecoder(strict=False).raw_decode(s.strip())[0]
        q = o["arguments"]["query"]
        return q if o.get("name") == "run_sql" and isinstance(q, str) and q.strip() else None
    except (ValueError, KeyError, TypeError, AttributeError):
        return None


BAD = 'invalid tool call; expected {"name": "run_sql", "arguments": {"query": "..."}}'


def parse(text):
    """("call", sql) 调工具；("answer", sql) 给出最终 SQL；("bad", 原因) 工具调用写坏了；("none", "") 结束但没给 SQL。
    宽松处理漏写标签的情况（裸 JSON 算工具调用，裸 SQL 算答案），所有对照组用同一套规则，避免把格式问题算成能力差距。"""
    c = re.search(r"<tool_call>(.*?)(</tool_call>|$)", text, re.S)
    j = re.search(r"\{\s*\"name\"\s*:\s*\"run_sql\"", text)
    if c or j:
        q = _call_sql(c.group(1) if c else text[j.start() :])
        return ("call", q) if q else ("bad", BAD)
    b = re.findall(r"```(?:sql|sqlite)?[ \t]*\n?(.*?)(?:```|$)", text, re.S | re.I)
    b = [x.strip() for x in b if re.match(r"(?i)\s*(select|with)\b", x)]
    if b:
        return "answer", b[-1]  # 多个代码块时取最后一个
    m = re.match(r"(?is)\s*((select|with)\b.*)", text)
    return ("answer", m.group(1).strip()) if m else ("none", "")


HERMES = re.compile(r"<tool_call>(.*?)</tool_call>|<tool_call>(.*)", re.S)


def hermes(text):
    """vLLM 自带的 Hermes 解析器（Qwen2.5 工具调用的标准解析器）能不能读出这次调用。规则照抄官方代码，format_check.py --official 用官方的类逐条核对过。
    parse 比它宽松：JSON 后面多写括号、结束标记写歪都照样执行。奖励如果只用 parse 检查格式，就看不见这些毛病。"""
    try:
        c = [json.loads(a or b) for a, b in HERMES.findall(text)]
        return bool(c) and all(x["name"] == "run_sql" and isinstance(x["arguments"].get("query"), str) for x in c)
    except Exception:
        return False


def render(path, sql, max_rows=6, max_chars=420):
    rows, cols, err = execute(path, sql, timeout=2.0)
    if err:
        return "Error: " + err[:200], True
    body = "\n".join(" | ".join("NULL" if v is None else str(v)[:50] for v in r) for r in rows[:max_rows])
    s = " | ".join(cols)[:200] + "\n" + body
    s = s[:max_chars] + ("..." if len(s) > max_chars else "")
    return s + f"\n({len(rows)} rows{', first %d shown' % max_rows if len(rows) > max_rows else ''})", False
