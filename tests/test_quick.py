"""最快的自检：python tests/test_quick.py。只用标准库，不需要显卡、Spider 数据和模型，几秒钟。
1. 建一个很小的数据库，检查只读执行、解析工具调用、两种判分（严格判分要抓住“碰巧对”的 SQL）。
2. 检查仓库里存的逐题成绩和汇总数对得上。
"""

import json
import os
import sqlite3
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from sqlenv import Judge, execute, hermes, parse, render

# ---------- 1. 判分 ----------
# 问题：20 岁以上的学生一共养了多少只宠物？原始库里每人恰好养一只，数学生和数宠物都是 3；改动库里两个人各养两只
GOLD = "SELECT count(*) FROM has_pet JOIN student ON has_pet.sid = student.id WHERE age > 20"
LUCKY = "SELECT count(DISTINCT student.id) FROM has_pet JOIN student ON has_pet.sid = student.id WHERE age > 20"
SAME = "SELECT count(*) FROM has_pet WHERE sid IN (SELECT id FROM student WHERE age > 20)"
STUDENTS = [(1, 22), (2, 25), (3, 30), (4, 18)]


def build(path, pets):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE student (id INTEGER PRIMARY KEY, age INTEGER)")
    con.execute("CREATE TABLE has_pet (pid INTEGER PRIMARY KEY, sid INTEGER REFERENCES student(id))")
    con.executemany("INSERT INTO student VALUES (?, ?)", STUDENTS)
    con.executemany("INSERT INTO has_pet VALUES (?, ?)", pets)
    con.commit()
    con.close()


with tempfile.TemporaryDirectory() as d:
    db = f"{d}/database/pets/pets.sqlite"
    build(db, [(1, 1), (2, 2), (3, 3)])
    build(f"{d}/perturbed/pets/0.sqlite", [(1, 1), (2, 1), (3, 3), (4, 3)])  # 4 只宠物，2 个主人
    judge, item = Judge(d), dict(db_id="pets", query=GOLD, inst={"0": False})
    score = lambda sql: tuple(judge.score(item, sql).values())
    assert score(GOLD) == score(SAME) == (1, 1), "写法不同但等价的 SQL 不能误判"
    assert score(LUCKY) == (1, 0), "碰巧对的 SQL：原始库上判对，改动库上露馅"
    assert score("SELECT 3") == (1, 0), "写死答案也要抓住"
    assert score("SELECT count(*) FROM student") == (0, 0)
    assert render(db, "SELECT name FROM student") == ("Error: no such column: name", True)
    for bad in ("DROP TABLE student", "SELECT 1; DELETE FROM student", "PRAGMA user_version = 3", ""):
        assert execute(db, bad)[2], f"不是单条查询的语句必须拒绝：{bad!r}"
print("判分：通过")

# ---------- 2. 工具调用 ----------
call = '{"name": "run_sql", "arguments": {"query": "SELECT 1"}}'
good = f"<tool_call>\n{call}\n</tool_call>"
odd = f"<tool_call>\n{call}\n}}\n</AllWindows>\n\n<tool_call>"  # 训练中真实出现过的写法：多一个括号，结束标记写歪
as_str = '<tool_call>\n{"name": "run_sql", "arguments": "SELECT 1"}\n</tool_call>'
assert parse(good) == ("call", "SELECT 1") and hermes(good)
assert parse(odd) == ("call", "SELECT 1") and not hermes(odd), "宽松的解析器照样执行，标准解析器读不出来"
assert parse(as_str)[0] == "bad" and not hermes(as_str)
assert parse("Here it is:\n```sql\nSELECT 1\n```") == ("answer", "SELECT 1")
assert parse("There are 6 singers.")[0] == "none"
print("工具调用：通过")

# ---------- 3. 存下来的逐题成绩 ----------
FIELDS = dict(strict="strict", exec="exec", first_strict="first_strict", explicit="explicit", calls="calls")
for split in ("val", "test"):
    d = json.load(open(f"{ROOT}/results/scores_{split}.json", encoding="utf-8"))
    n = 0
    for name, m in d["models"].items():
        ids = d["items"]["errset" if name.endswith(".errset") else "all"]["id"]
        assert m["summary"]["n"] == len(ids), name
        for key, total in FIELDS.items():
            if key in m:
                assert len(m[key]) == len(ids), (name, key)
                assert abs(sum(map(int, m[key])) / len(ids) - m["summary"][total]) < 1e-4, (name, key)
                n += 1
    print(f"scores_{split}.json：{len(d['models'])} 份评测，{n} 项逐题成绩和汇总数一致")
print("ALL OK")
