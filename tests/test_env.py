"""环境与判分的单元测试：python tests/test_env.py <spider 数据目录>"""

import json
import sys

from sqlenv import (
    Judge,
    execute,
    hermes,
    is_ordered,
    parse,
    random_ties,
    render,
    same_result,
    schema_text,
)

d = sys.argv[1]
J = Judge(d)
p = J.db("concert_singer")
dev = json.load(open(f"{d}/dev.json"))
by = {}
for x in dev:
    by.setdefault((x["db_id"], x["query"]), x)


def S(db, gold, pred):
    return tuple(J.score(by[(db, gold)], pred).values())


# 1. 标准答案对自己必须全对
for s in ("train", "dev", "test"):
    bad = [x["id"] for x in json.load(open(f"{d}/{s}.json")) if J.score(x, x["query"]) != dict(exec=1, strict=1)]
    print(s, "标准答案自检不通过", len(bad), bad[:5])
    assert not bad
# 2. 写法不同但等价的 SQL 不能误判；碰巧对的必须抓到
g = "SELECT count(*) FROM singer"
n = execute(p, g)[0][0][0]
assert S("concert_singer", g, "select count(singer_id) from singer") == (1, 1)
assert S("concert_singer", g, f"select {n}") == (1, 0), "写死答案必须被抓到"
assert S("concert_singer", g, "select count(*) from stadium")[1] == 0
g = "SELECT T2.name ,  count(*) FROM concert AS T1 JOIN stadium AS T2 ON T1.stadium_id  =  T2.stadium_id GROUP BY T1.stadium_id"
assert S(
    "concert_singer",
    g,
    "select count(*), s.name from stadium s join concert c on c.stadium_id=s.stadium_id group by s.stadium_id",
) == (1, 1)
g = "SELECT name FROM stadium WHERE stadium_id NOT IN (SELECT stadium_id FROM concert)"
assert S(
    "concert_singer",
    g,
    "select s.name from stadium s left join concert c on s.stadium_id=c.stadium_id where c.stadium_id is null",
) == (1, 1)
assert S(
    "concert_singer",
    g,
    "select name from stadium where not exists(select 1 from concert c where c.stadium_id=stadium.stadium_id)",
) == (1, 1)
g = next(q for (db, q) in by if db == "flight_2" and "count" in q.lower() and execute(J.db(db), q)[0] == [(0,)])
print("flight_2 空结果题:", g, "->", S("flight_2", g, "select count(*) from airlines where airline='nothing'"))
assert S("flight_2", g, "select 0")[0] == 1
# 3. 只读和资源限制
for bad in [
    "drop table singer",
    "select 1; drop table singer",
    "insert into singer values(1)",
    "pragma user_version=3",
    "attach 'x' as y",
    "",
    None,
]:
    assert execute(p, bad)[2], bad
loop = "with recursive t(x) as (select 1 union all select x+1 from t) select {} from t"
assert execute(p, loop.format("count(*)"), timeout=0.5)[2] == "query timed out" and execute(p, loop.format("x"))[
    2
].startswith("too many")
# 4. 结果比对
assert same_result([(1, "a"), (2, "b")], [("b", 2), ("a", 1)], False) and not same_result(
    [(1, "a"), (2, "b")], [("b", 1), ("a", 2)], False
)
assert same_result([(1,), (2,)], [(2,), (1,)], False) and not same_result([(1,), (2,)], [(2,), (1,)], True)
assert (
    not same_result([(1,), (1,)], [(1,)], False)
    and same_result([(2.0,)], [(2,)], True)
    and not same_result([], [(1,)], False)
)
assert (
    is_ordered("select a from t order by a")
    and not is_ordered("select a from (select a from t order by a limit 3)")
    and not is_ordered("select 'order by'")
)
assert random_ties("select a from t order by b desc limit 3") == "select a from t order by b desc , random() limit 3"
# 5. 协议解析
c = '{"name": "run_sql", "arguments": {"query": "select 1"}}'
assert (
    parse(f"<tool_call>\n{c}\n</tool_call>")
    == ("call", "select 1")
    == parse("```json\n" + c + "\n```")
    == parse("Let me check.\n" + c)
)
assert (
    parse("The answer:\n```sql\nselect 1\n```\nDone")
    == ("answer", "select 1")
    == parse("```\nselect 1\n```")
    == parse("select 1")
)
assert parse("```sql\nselect 0\n```\nno, better:\n```sql\nselect 1\n```") == ("answer", "select 1")
assert (
    parse("<tool_call>{bad</tool_call>")[0] == "bad"
    and parse("<tool_call>[]</tool_call>")[0] == "bad"
    and parse("It is 85.")[0] == "none"
)
#    标准解析器：正常的、只漏结束标记的读得出；漏括号、多括号、JSON 后面多出一截的读不出，而 parse 除了漏括号都照样执行
ok = f"<tool_call>\n{c}\n</tool_call>"
odd = [
    f"<tool_call>\n{c}}}\n</tool_call>",
    f"<tool_call>\n{c}\n}}\n</tools>\n<tool_call>",
    f"<tool_call>\n{c}\n```sql\nselect 1\n```",
]
assert (
    hermes(ok)
    and hermes(ok[:-12])
    and hermes("junk\n" + ok)
    and not any(map(hermes, odd))
    and all(parse(x) == ("call", "select 1") for x in odd)
)
short = ok.replace("}}", "}")
assert not hermes(short) and parse(short)[0] == "bad" and not hermes(c) and not hermes("select 1")
assert render(p, "select nope from singer")[1] and not render(p, "select * from singer")[1]
print(schema_text(p)[:600])
print(render(p, "select * from singer")[0])
print("ALL OK")
