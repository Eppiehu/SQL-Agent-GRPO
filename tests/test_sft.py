"""SFT 数据和批次的测试，CPU，不占显卡。python tests/test_sft.py"""

import json
import os
import random
import sys
import types
from types import SimpleNamespace as NS

import torch
from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM

sys.modules.setdefault("vllm", types.SimpleNamespace(SamplingParams=lambda **k: NS(**k)))
sys.modules.setdefault("vllm.sampling_params", types.SimpleNamespace(RequestOutputKind=NS(FINAL_ONLY=2)))
from rollout import Roller
from sft import batches, pack, trajectory
from shared import pack_logps, token_logps
from sqlenv import Judge

S = os.environ["SA"]
tok = AutoTokenizer.from_pretrained(S + "/models/Qwen2.5-1.5B-Instruct")
J = Judge(S + "/spider")
eos = tok.convert_tokens_to_ids("<|im_end|>")
items = random.Random(0).sample(json.load(open(S + "/spider/train.json")), 60)
R = Roller(None, tok, J, True)


class Say:  # 假引擎：第 k 轮照念 script[k]
    def __init__(self, script):
        self.s, self.q, self.llm_engine = script, [], self

    def add_request(self, rid, prompt, sp):
        self.q.append((rid, prompt["prompt_token_ids"]))

    def step(self):
        rid, ids = self.q.pop(0)
        k = tok.decode(ids).count("<tool_response>")
        out = tok(self.s[min(k, len(self.s) - 1)], add_special_tokens=False)["input_ids"] + [eos]
        return [
            NS(finished=True, request_id=rid, outputs=[NS(token_ids=out, logprobs=[{i: NS(logprob=0.0)} for i in out])])
        ]


call = (
    lambda q: "<tool_call>\n"
    + json.dumps({"name": "run_sql", "arguments": {"query": q}}, ensure_ascii=False)
    + "\n</tool_call>"
)
bad = call("SELECT nope_col FROM sqlite_master")
D, n_strict = [], 0
for it in items:
    p, c, m = trajectory(R, it)
    q = tok.decode(c[-sum(1 for _ in c) :]).split("```sql\n")[-1].split("\n```")[0]
    t = Roller(Say([call(q), f"```sql\n{q}\n```"]), tok, J, True).run([it], full=True)[
        0
    ]  # 让真正的采样器走一遍同样的对话
    assert (t["p"], t["c"], t["m"]) == (p, c, m), "SFT 轨迹与采样器产生的 token 或掩码不一致"
    n_strict += t["strict"]
    st = Roller(Say([bad, "x"]), tok, J, True).run([it])[0]["err_state"]
    p2, c2, m2 = trajectory(R, it, st)
    t2 = Roller(Say([bad, call(q), f"```sql\n{q}\n```"]), tok, J, True).run([(it, st)])[0]  # 从报错现场接着走
    assert (
        (t2["c"], t2["m"]) == (c2, m2)
        and not any(m2[: len(st["c"])])
        and c2[len(st["c"]) :] == c
        and t2["strict"] == t["strict"]
    )
    st = dict(st, used=2)
    c3, m3 = trajectory(R, it, st)[1:]  # 只剩最后一次调用：工具返回里多一句提示
    t3 = Roller(Say([bad, call(q), f"```sql\n{q}\n```"]), tok, J, True).run([(it, st)])[0]
    assert (t3["c"], t3["m"]) == (c3, m3) and len(c3) > len(c2)
    D.append(dict(db=it["db_id"], p=p, c=c, m=m))
print("标准 SQL 走一遍的正确率", n_strict / len(items))
assert n_strict == len(items)
B = batches(D, 16, 4, random.Random(1))
flat = sorted(i for b in B for c in b for i in c)
assert flat == list(range(len(D))) and all(len({D[i]["db"] for i in c}) == 1 and len(c) <= 4 for b in B for c in b)
# 不同题目共享表结构前缀拼接，概率和梯度与逐条计算一致
torch.manual_seed(0)
net = Qwen2ForCausalLM(
    Qwen2Config(
        vocab_size=151936,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        tie_word_embeddings=True,
        attn_implementation="sdpa",
    )
).float()
idx = max((c for b in B for c in b), key=len)
pre, cs, ms = pack(D, idx)
ps = list(net.parameters())
print(f"拼了 {len(idx)} 题，公共前缀 {len(pre)} token，提示词长度 {[len(D[i]['p']) for i in idx]}")
assert len(idx) > 1 and len(pre) > 100


def run(f):
    y = f()
    g = torch.autograd.grad(y.sum(), ps)
    return y.detach(), torch.cat([x.flatten() for x in g])


y1, g1 = run(
    lambda: token_logps(net, [D[i]["p"] + D[i]["c"] for i in idx], [[0] * len(D[i]["p"]) + D[i]["m"] for i in idx])
)
y2, g2 = run(lambda: pack_logps(net, pre, cs, ms))
print("概率最大差", (y1 - y2).abs().max().item(), "梯度相对差", ((g1 - g2).norm() / g1.norm()).item())
assert (y1 - y2).abs().max() < 1e-4 and (g1 - g2).norm() < 1e-4 * g1.norm()
print("ALL OK")
