"""采样器的单元测试，用脚本化的假引擎，不占显卡。python tests/test_rollout.py"""

import json
import os
import random
import sys
import types
from types import SimpleNamespace as NS

from transformers import AutoTokenizer

sys.modules.setdefault("vllm", types.SimpleNamespace(SamplingParams=lambda **k: NS(**k)))
sys.modules.setdefault("vllm.sampling_params", types.SimpleNamespace(RequestOutputKind=NS(FINAL_ONLY=2)))
from rollout import Roller, summary
from sqlenv import TOOL, Judge, chat

S = os.environ["SA"]
tok = AutoTokenizer.from_pretrained(S + "/models/Qwen2.5-1.5B-Instruct")
J = Judge(S + "/spider")
item = next(x for x in json.load(open(S + "/spider/dev.json")) if x["query"] == "SELECT count(*) FROM singer")
call = lambda q: "<tool_call>\n" + json.dumps({"name": "run_sql", "arguments": {"query": q}}) + "\n</tool_call>"
BAD, GOOD = call("SELECT count(nope) FROM singer"), call("SELECT count(*) FROM singer")


class Fake:
    """按“已经看到几次工具返回”决定说什么；故意乱序完成，检验轨迹之间不串。"""

    def __init__(self, script):
        self.script, self.q, self.llm_engine = script, [], self

    def add_request(self, rid, prompt, sp, lora_request=None):
        self.q.append((rid, prompt["prompt_token_ids"]))

    def step(self):
        rid, ids = self.q.pop(random.randrange(len(self.q)))
        k = tok.decode(ids).count("<tool_response>")
        text = self.script[min(k, len(self.script) - 1)]
        out = tok(text, add_special_tokens=False)["input_ids"]
        out = out + [tok.convert_tokens_to_ids("<|im_end|>")] if not text.endswith("<CUT>") else out
        return [
            NS(
                finished=True,
                request_id=rid,
                outputs=[NS(token_ids=out, logprobs=[{i: NS(logprob=-1.0)} for i in out])],
            )
        ]


def run(script, x=item, n=3, multi=True, **k):
    return Roller(Fake(script), tok, J, multi, **k).run([x], n, full=True)


mine = lambda t: tok.decode([i for i, m in zip(t["c"], t["m"]) if m])
# 1. 先报错、再改对、最后只说一句话：用最后一条能跑通的 SQL 计分
T = run([BAD, GOOD, "There are 6 singers."])
for t in T:
    assert (t["strict"], t["first_strict"], t["explicit"], t["calls"], t["errs"], t["status"]) == (
        1,
        0,
        False,
        2,
        1,
        "no_sql",
    ), t
    assert mine(t) == BAD + "<|im_end|>" + GOOD + "<|im_end|>" + "There are 6 singers.<|im_end|>", (
        "掩码只能盖住模型自己说的话"
    )
    assert len(t["c"]) == len(t["m"]) and sum(t["m"]) == len(t["lp"])
# 2. 与 Qwen 官方模板逐字一致
from sqlenv import render

schema = Roller(None, tok, J, True)
schema.prompt_ids(item)
sc = schema._schema[item["db_id"]]
q = lambda s: {"role": "assistant", "content": s}
r = lambda s: {"role": "tool", "content": render(J.db(item["db_id"]), s)[0]}
msgs = chat(item, sc, True, 3) + [
    q(BAD),
    r("SELECT count(nope) FROM singer"),
    q(GOOD),
    r("SELECT count(*) FROM singer"),
    q("There are 6 singers."),
]
assert tok.decode(T[0]["p"] + T[0]["c"]) + "\n" == tok.apply_chat_template(msgs, tools=[TOOL], tokenize=False), (
    "拼接格式与官方模板不一致"
)
# 3. 从报错现场分叉：现场内容掩码全为 0，新生成的为 1，预算继续累计
st = T[0]["err_state"]
assert (
    st["used"] == 1
    and tok.decode(st["c"]).endswith("<|im_start|>assistant\n")
    and "no such column" in tok.decode(st["c"])
)
B = run([BAD, GOOD, "ok"], (item, json.loads(json.dumps(st))), n=4)
for t in B:
    k = len(st["c"])
    assert (
        t["c"][:k] == st["c"]
        and not any(t["m"][:k])
        and mine(t) == GOOD + "<|im_end|>ok<|im_end|>"
        and t["strict"] == 1
        and t["err_state"] is None
    )
    assert len(t["lp"]) == sum(t["m"])
# 4. 报错后原样重复：重复率 100%，改对率 0；用完次数后仍要调用则结束
T = run([BAD])
s = summary(T)
assert (s["err_repeat"], s["err_fixed"], s["over_budget"], s["calls"]) == (1.0, 0.0, 1.0, 3.0), s
assert "no run_sql calls left" in T[0]["turns"][-2]
# 5. 最后明确给出的 SQL 优先于之前跑过的；单轮；截断；写坏的调用
T = run([GOOD, "```sql\nSELECT 1\n```"])
assert T[0]["explicit"] and T[0]["sql"] == "SELECT 1" and T[0]["strict"] == 0 and T[0]["first_strict"] == 1
assert run(["```sql\nSELECT count(*) FROM singer\n```"], multi=False)[0]["strict"] == 1
t = run(["SELECT count(*) <CUT>"], multi=False)[0]
assert t["status"] == "truncated" and t["strict"] == 0
t = run(["<tool_call>{oops</tool_call>", GOOD, "done"])[0]
assert t["bad"] == 1 and t["strict"] == 1 and t["calls"] == 1
# --parser hermes：括号多写、结束标记写歪的调用，宽松解析照样执行；标准解析器读不出来，不执行、记一次写坏，模型可以重写
ODD = GOOD.replace("</tool_call>", "}\n</tools>\n<tool_call>")
ANS0 = "```sql\nSELECT count(*) FROM singer\n```"
for p, want in (("loose", (0, 2)), ("hermes", (1, 1))):
    t = run([ODD, GOOD, ANS0], n=1, parser=p)[0]
    assert (
        (t["bad"], t["calls"]) == want
        and t["strict"] == 1
        and ("invalid tool call" in t["turns"][1]) == (p == "hermes")
    ), t["turns"]
# TACA 的优势投影：工具调用 token 的平均优势为负时抬到恰好 0，为正时不动，其他 token 不受影响
from grpo import project_offset

A, B = run([GOOD, "ok"])[0], run([BAD, BAD, BAD, "no"])[0]
cid = tok.convert_tokens_to_ids("<tool_call>")
O = project_offset([A, B], [0.7, -0.7], 0, cid)
z = [(0.7 if t is A else -0.7) + x for t, o in ((A, O[0]), (B, O[1])) for x in o if x]
assert abs(sum(z)) < 1e-6 and len(z) == sum(b - a for t in (A, B) for a, b in t["call_spans"])
assert all(len(o) == sum(t["m"]) for t, o in ((A, O[0]), (B, O[1]))) and O[0][-1] == O[1][-1] == 0.0
assert not any(x for o in project_offset([A, B], [-0.7, 0.7], 0, cid) for x in o) and len(B["call_spans"]) == 3
# 主循环里实际用的逐 token 优势：形状、不开选项时的取值、--proj 的效果；从报错现场分叉（k > 0）时也对
import torch

from grpo import advantages, token_adv

st = run([BAD, GOOD, "ok"], n=1)[0]["err_state"]
H = run([BAD, GOOD, "ok"], (item, st), n=1) + run([BAD, BAD, BAD, "no"], (item, st), n=1)
k = len(st["c"])
ad = advantages([t["strict"] for t in H])
rows = [dict(m=t["m"][k:], adv=float(x)) for t, x in zip(H, ad)]
assert ad[0] > 0 > ad[1]
for r, x in zip(rows, ad):
    v = token_adv(r)
    assert v.dtype == torch.float32 and len(v) == sum(r["m"]) and torch.allclose(v, torch.full_like(v, float(x)))
off = project_offset(H, [r["adv"] for r in rows], k, cid)
ncall = [sum(b - a for a, b in t["call_spans"] if a >= k) for t in H]
W = [token_adv(dict(r, off=o)) for r, o in zip(rows, off)]
z = sum(float(w[:0].sum()) + sum(float(y) for y, o in zip(w, oo) if o) for w, oo in zip(W, off))
assert abs(z) < 1e-4 and [sum(map(bool, o)) for o in off] == ncall, (z, ncall)
assert all(float(w[-1]) == float(token_adv(r)[-1]) for w, r in zip(W, rows))  # 最后的回答不是工具调用，不变
# 日志用的工具统计：分三类；gain 只在同一题内、两类都有时比较
from grpo import tool_stats

D0, D1 = run(["```sql\nSELECT 1\n```"], n=1)[0], run(["```sql\nSELECT count(*) FROM singer\n```"], n=1)[0]
C1, X = run([GOOD, "ok"], n=1)[0], run(["<tool_call>{oops</tool_call>", "no"], n=1)[0]
U = run(["SELECT <CUT>"], n=1)[0]
s = tool_stats([C1, D0, C1, C1, X, D1, U, D1], 2)
assert (s["n_tool"], s["n_broken"], s["n_direct"], s["r_tool"], s["r_broken"]) == (3, 2, 3, 1.0, 0.0), s
assert (s["mix_tool"], s["gain_tool"], s["mix_broken"], s["gain_broken"]) == (1, 1.0, 2, -1.0) and tool_stats(
    [D0, D1], 2
)["gain_tool"] is None, s
# --gate 的门槛：正常调用算数；直接作答、写坏过格式（哪怕后来写对）不算；从报错现场接着答算数，接着写坏不算
from grpo import valid_call

OOPS, ANS = "<tool_call>{oops</tool_call>", "```sql\nSELECT count(*) FROM singer\n```"
STR = '<tool_call>\n{"name": "run_sql", "arguments": "SELECT count(*) FROM singer"}\n</tool_call>'
for script, x, want in (
    ([GOOD, "ok"], item, 1),
    ([BAD, GOOD, ANS], item, 1),
    ([ANS], item, 0),
    ([OOPS, GOOD, ANS], item, 0),
    ([STR, ANS], item, 0),
    ([STR, STR, STR, ANS], item, 0),
    ([None, ANS], (item, st), 1),
    ([None, STR, ANS], (item, st), 0),
):
    t = run([q or BAD for q in script], x, 1)[0]
    assert t["strict"] == 1 and bool(valid_call(t)) == bool(want), (script, t["turns"])
# --gate 2 还要明确交出 SQL：一直调用到次数用完、或者只报结果不交 SQL，gate 1 给分，gate 2 不给。三个数依次是 gate 0、1、2 给不给分
from grpo import passed

for script, x, want in (
    ([GOOD, ANS], item, (1, 1, 1)),
    ([GOOD, GOOD, GOOD, ANS], item, (1, 1, 1)),
    ([GOOD, GOOD, GOOD, GOOD], item, (1, 1, 0)),
    ([GOOD, "There are 6 singers."], item, (1, 1, 0)),
    ([ANS], item, (1, 0, 0)),
    ([OOPS, GOOD, ANS], item, (1, 0, 0)),
    ([None, ANS], (item, st), (1, 1, 1)),
    ([None, GOOD, GOOD, GOOD], (item, st), (1, 1, 0)),
):
    t = run([q or BAD for q in script], x, 1)[0]
    assert t["strict"] == 1 and tuple(int(passed(t, g)) for g in (0, 1, 2)) == want, (script, t["status"])
# --kl：比训练前更爱说的 token 扣分，更不爱说的加分；不开时不变
t = dict(m=[1, 0, 1, 1], adv=0.5, old=torch.tensor([-0.1, -0.2, -3.0]), ref=torch.tensor([-9.1, -0.2, -1.0]))
assert torch.allclose(token_adv(t, 0.1), torch.tensor([-0.4, 0.5, 0.7])) and torch.allclose(
    token_adv(t), torch.full((3,), 0.5)
)
json.dumps(dict(s, turns=X["turns"], status=X["status"], r=X["strict"]))
print("ALL OK")
