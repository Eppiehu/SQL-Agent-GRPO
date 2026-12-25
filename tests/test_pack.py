"""共享前缀拼接算法的等价性测试：CPU、单精度、随机小模型，不占显卡。python tests/test_pack.py"""

import random

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from grpo import packs, policy_loss, token_weights
from shared import pack_logps, token_logps

torch.manual_seed(0)
random.seed(0)
cfg = Qwen2Config(
    vocab_size=500,
    hidden_size=64,
    intermediate_size=128,
    num_hidden_layers=3,
    num_attention_heads=4,
    num_key_value_heads=2,
    tie_word_embeddings=True,
    attn_implementation="sdpa",
)
m = Qwen2ForCausalLM(cfg).float().train()
ps = [p for p in m.parameters()]
pre = [random.randrange(500) for _ in range(37)]
T = [dict(c=[random.randrange(500) for _ in range(n)]) for n in (20, 3, 41, 1, 12)]
for t in T:
    t["m"] = [int(random.random() < 0.6) for _ in t["c"]]
T[0]["m"][0] = T[3]["m"][0] = 1
T[1]["m"] = [0, 1, 1]


def run(f):
    y = f()
    g = torch.autograd.grad((y * torch.linspace(-1, 1, len(y))).sum(), ps, retain_graph=False)
    return y.detach(), torch.cat([x.flatten() for x in g])


y1, g1 = run(lambda: token_logps(m, [pre + t["c"] for t in T], [[0] * len(pre) + t["m"] for t in T]))
y2, g2 = run(lambda: pack_logps(m, pre, [t["c"] for t in T], [t["m"] for t in T]))
print("概率最大差", (y1 - y2).abs().max().item(), "梯度最大差", (g1 - g2).abs().max().item(), "token", len(y1))
assert (y1 - y2).abs().max() < 1e-5 and (g1 - g2).abs().max() < 1e-5
y3 = token_logps(m, [pre + sum((t["c"] for t in T), [])], [[0] * len(pre) + sum((t["m"] for t in T), [])]).detach()
print("故意不隔离轨迹时的最大差", (y1 - y3).abs().max().item())
assert (y1 - y3).abs().max() > 1e-3
# 拆成多条拼接序列、分批累加梯度，结果与整组一次算相同；损失权重之和为 1
for t in T:
    t["adv"] = random.random() - 0.5
ns = len(T)


def total(budget):
    for p in ps:
        p.grad = None
    s, w_sum, n = 0.0, 0.0, 0
    for pr, ts in packs(dict(prefix=pre, traj=T), budget):
        lp = pack_logps(m, pr, [t["c"] for t in ts], [t["m"] for t in ts])
        w = token_weights([t["m"] for t in ts], ns)
        w_sum += w.sum().item()
        n += 1
        loss, _ = policy_loss(
            lp, lp.detach() + 0.05, torch.cat([torch.full((sum(t["m"]),), t["adv"]) for t in ts]), w, 0.2
        )
        loss.backward()
        s += loss.item()
    return s, torch.cat([p.grad.flatten() for p in ps]).clone(), w_sum, n


a, b = total(10**9), total(60)
print("整组", a[0], "拆成", b[3], "条", b[0], "梯度最大差", (a[1] - b[1]).abs().max().item(), "权重和", a[2], b[2])
assert abs(a[0] - b[0]) < 1e-6 and (a[1] - b[1]).abs().max() < 1e-6 and b[3] > 1 and abs(a[2] - 1) < 1e-5
print("ALL OK")
