"""检查共享权重是否正确：
1) HF 侧每个参数与 safetensors 原文件逐元素相等，且确实指向 vLLM 的显存（没有复制）；
2) 同一段文本，HF 算的逐 token log 概率与 vLLM 采样时报告的一致；
3) 挂上随机 LoRA 后仍一致，改动 LoRA 再同步后也一致（验证同步和前缀缓存清空），反向传播能得到梯度。"""

import sys
import time

import torch
from safetensors import safe_open

from rollout import load_llm
from shared import (
    SamplerLora,
    _vllm_params,
    add_lora,
    build_hf_on_vllm,
    pack_logps,
    token_logps,
)

path = sys.argv[1]
gpu_mem = float(sys.argv[2]) if len(sys.argv) > 2 else 0.6
G = (
    lambda: f"{torch.cuda.memory_allocated() / 2**30:.2f}GB allocated, free {torch.cuda.mem_get_info()[0] / 2**30:.2f}GB"
)
print("start", G())
llm = load_llm(path, rank=16, kv_gb=gpu_mem)
print("vllm loaded", G())
m0 = torch.cuda.memory_allocated()
hf = build_hf_on_vllm(llm, path)
print("hf attached", G(), "extra MB", (torch.cuda.memory_allocated() - m0) / 2**20)
bad = 0
n = 0
with safe_open(f"{path}/model.safetensors", "pt") as f:
    P = dict(hf.named_parameters())
    for k in f.keys():
        n += 1
        bad += not torch.equal(f.get_tensor(k).to(torch.bfloat16), P[k].data.cpu())
print(f"tensors compared {n}, mismatched {bad}")
assert n > 300 and bad == 0
base = {p.untyped_storage().data_ptr() for p in _vllm_params(llm).values()}
assert all(p.untyped_storage().data_ptr() in base for p in hf.parameters()), "有参数被复制了"
from transformers import AutoTokenizer
from vllm import SamplingParams

tok = AutoTokenizer.from_pretrained(path)
qs = [
    "Write a SQL query that counts users per country.",
    "Explain what a foreign key is.",
    "List three fruits.",
    "What is 17*23? Think step by step.",
]
P = [
    tok(tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True))[
        "input_ids"
    ]
    for q in qs
]
sp = SamplingParams(temperature=1.0, max_tokens=120, logprobs=0, seed=1)


def compare(model, tag):
    outs = llm.generate([dict(prompt_token_ids=p) for p in P], sp, use_tqdm=False)
    seqs = [p + list(o.outputs[0].token_ids) for p, o in zip(P, outs)]
    masks = [[0] * len(p) + [1] * len(o.outputs[0].token_ids) for p, o in zip(P, outs)]
    v = torch.tensor([lp[t].logprob for o in outs for t, lp in zip(o.outputs[0].token_ids, o.outputs[0].logprobs)])
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        h = token_logps(model, seqs, masks).cpu()
    d = (v - h).abs()
    print(
        f"{tag}: tokens {len(v)}, |diff| mean {d.mean():.4f} max {d.max():.4f}, mean logp vllm {v.mean():.4f} hf {h.mean():.4f}"
    )
    return seqs, masks, d.mean().item()


_, _, d0 = compare(hf, "base")
model = add_lora(hf, 16)
SL = SamplerLora(llm, model)
_, _, d1 = compare(model, "lora 初始（B=0，应与底座相同）")
D = []
for k in range(2):
    for n_, p in model.named_parameters():
        if "lora_B" in n_:
            torch.nn.init.normal_(p, std=0.01)  # 随机非零 LoRA，明显改变模型；第二次换一组，检验重新同步
    t = time.time()
    SL.sync()
    torch.cuda.synchronize()
    dt = time.time() - t
    seqs, masks, d = compare(model, f"随机 LoRA {k}（同步 {dt * 1000:.0f}ms）")
    D.append(d)
with torch.no_grad(), model.disable_adapter():
    b = token_logps(model, seqs, masks)
with torch.no_grad():
    l = token_logps(model, seqs, masks)
print("LoRA 改变了多少:", (b - l).abs().mean().item())
# 4) 共享前缀的拼接算法与逐条计算一致。用模型真实生成的文本；bf16 本身有舍入噪声，
#    所以拿“同一个算法、一起算 vs 一条一条算”的差当基准：拼接算法的差不应明显超过它。
pre = P[3]
o = llm.generate(
    [dict(prompt_token_ids=pre)], SamplingParams(temperature=1.0, max_tokens=120, n=6, seed=3), use_tqdm=False
)[0]
comps = [list(x.token_ids) for x in o.outputs]
ms = [[int(i % 7 != 3) for i in range(len(x))] for x in comps]
ps = [p for p in model.parameters() if p.requires_grad]


def grads(f):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        y = f()
    w = torch.linspace(-1, 1, len(y), device="cuda")
    g = torch.autograd.grad((y * w).sum(), ps)
    return y.detach(), torch.cat([x.flatten() for x in g])


one = lambda c, m: token_logps(model, [pre + c], [[0] * len(pre) + m])
y1, g1 = grads(lambda: token_logps(model, [pre + x for x in comps], [[0] * len(pre) + m for m in ms]))
y0, g0 = grads(lambda: torch.cat([one(c, m) for c, m in zip(comps, ms)]))
y2, g2 = grads(lambda: pack_logps(model, pre, comps, ms))
cmp = lambda ya, ga, yb, gb: (
    (ya - yb).abs().mean().item(),
    torch.nn.functional.cosine_similarity(ga, gb, dim=0).item(),
)
n0, p1 = cmp(y0, g0, y1, g1), cmp(y0, g0, y2, g2)
y3 = token_logps(model, [pre + sum(comps, [])], [[0] * len(pre) + sum(ms, [])]).detach()
bad = (y0 - y3).abs().mean().item()
print(
    f"{len(y0)} 个 token | 噪声基准（一起算 vs 逐条）: 概率差 {n0[0]:.4f} 梯度余弦 {n0[1]:.5f} | 拼接 vs 逐条: 概率差 {p1[0]:.4f} 梯度余弦 {p1[1]:.5f} | 故意不隔离: 概率差 {bad:.3f}"
)
assert p1[0] < 1.5 * n0[0] + 0.002 and p1[1] > n0[1] - 0.01 and bad > 5 * p1[0]
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
model.enable_input_require_grads()
model.train()
token_logps(model, seqs, masks).mean().backward()
g = [p.grad.norm().item() for p in model.parameters() if p.requires_grad]
print("grad tensors", len(g), "all finite", all(x == x and x < 1e9 for x in g), "nonzero", sum(x > 0 for x in g), G())
assert max([d0, d1] + D) < 0.05 and sum(x > 0 for x in g) == len(g)
print("ALL OK")
