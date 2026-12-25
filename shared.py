"""一份底座权重，两边共用：vLLM 负责采样，HF 模型负责算梯度。

8GB 显存放不下两份 1.5B 权重（每份 3.1GB）。这里让 vLLM 在当前进程内运行，
再把 HF 模型的底座参数直接指向 vLLM 已加载的显存：
  vLLM 把 q/k/v 拼成 qkv_proj、gate/up 拼成 gate_up_proj，拼接都在第 0 维，
  所以 HF 的 q_proj.weight 等可以是大张量的切片视图，不需要复制。
底座全程冻结，只有 HF 侧的 LoRA 参与训练。

LoRA 也不走 vLLM 自带的多 LoRA 通路（存盘、换编号、重新加载）。这里只有一个 LoRA，
所以在 vLLM 的线性层后面挂一个钩子，直接算 x·A·B，A、B 是预先分配好的显存。
每次更新后把训练侧的 LoRA 拷进去（SamplerLora.sync，几毫秒）；前缀缓存里是旧策略算的结果，必须同时清空。
钩子在 vLLM 录制 CUDA 图之前就挂好，图里读的是 A、B 的固定地址，之后原地更新数值即可生效，不用重新录制。
"""

import os

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint


def _vllm_params(llm):
    box = {}
    llm.apply_model(lambda m: box.update({k.replace(".base_layer", ""): p for k, p in m.named_parameters()}))
    return box


def build_hf_on_vllm(llm, path):
    """返回与 vLLM 共享底座权重的 HF 模型（底座参数 requires_grad=False）。"""
    from transformers import AutoConfig, AutoModelForCausalLM

    cfg = AutoConfig.from_pretrained(path)
    src = _vllm_params(llm)
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(cfg, dtype=torch.bfloat16, attn_implementation="sdpa")
    hd = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    nq, nk, ff = cfg.num_attention_heads * hd, cfg.num_key_value_heads * hd, cfg.intermediate_size
    cut = {
        "q_proj": ("qkv_proj", 0, nq),
        "k_proj": ("qkv_proj", nq, nq + nk),
        "v_proj": ("qkv_proj", nq + nk, nq + 2 * nk),
        "gate_proj": ("gate_up_proj", 0, ff),
        "up_proj": ("gate_up_proj", ff, 2 * ff),
    }
    shared = 0
    for name, p in list(model.named_parameters()):
        mod, leaf = name.rsplit(".", 1)
        parent, short = mod.rsplit(".", 1) if "." in mod else ("", mod)
        if short in cut and name not in src:
            big, a, b = cut[short]
            t = src[f"{parent}.{big}.{leaf}"].data[a:b]
        elif name == "lm_head.weight" and name not in src:
            t = src["model.embed_tokens.weight"].data[: cfg.vocab_size]
        else:
            t = src[name].data[: p.shape[0]]
        assert t.shape == p.shape and t.dtype == torch.bfloat16, (name, t.shape, p.shape, t.dtype)
        setattr(model.get_submodule(mod), leaf, nn.Parameter(t, requires_grad=False))
        shared += t.numel()
    if cfg.tie_word_embeddings:
        model.lm_head.weight = model.model.embed_tokens.weight
    # 旋转位置编码是缓冲区，不在权重里，重新在显卡上算一份
    model.model.rotary_emb = type(model.model.rotary_emb)(config=cfg).cuda()
    left = [n for n, t in list(model.named_parameters()) + list(model.named_buffers()) if t.is_meta]
    assert not left, left
    return model


GROUPS = [
    ("self_attn", "qkv_proj", ["q_proj", "k_proj", "v_proj"]),
    ("self_attn", "o_proj", ["o_proj"]),
    ("mlp", "gate_up_proj", ["gate_proj", "up_proj"]),
    ("mlp", "down_proj", ["down_proj"]),
]
_slots = []  # [(层号, 所属子模块, HF 层名列表, A, B)]，挂钩子时填写


def _hook(A, B):
    def f(module, args, out):
        y = out[0] if isinstance(out, tuple) else out
        y = y + torch.nn.functional.linear(torch.nn.functional.linear(args[0], A), B)
        return (y, *out[1:]) if isinstance(out, tuple) else y

    return f


def install_hooks(vllm_model, rank):
    """q/k/v 和 gate/up 在 vLLM 里是拼在一起的一层，对应的 A 上下拼接、B 拼成分块对角。初始全 0，等于不带 LoRA。"""
    _slots.clear()
    for i, layer in enumerate(vllm_model.model.layers):
        for part, big, names in GROUPS:
            m = getattr(getattr(layer, part), big)
            no, ni = m.weight.shape
            A = torch.zeros(rank * len(names), ni, dtype=torch.bfloat16, device="cuda")
            B = torch.zeros(no, rank * len(names), dtype=torch.bfloat16, device="cuda")
            m.register_forward_hook(_hook(A, B))
            _slots.append((i, part, names, A, B))


def hook_before_capture(rank):
    """让 vLLM 在加载权重之后、录制 CUDA 图之前挂上钩子。必须在创建 LLM 之前调用。"""
    from vllm.v1.worker.gpu_worker import Worker

    if not hasattr(Worker, "_orig_warm"):
        Worker._orig_warm = Worker.compile_or_warm_up_model

    def warm(self):
        install_hooks(self.get_model(), rank)
        return Worker._orig_warm(self)

    Worker.compile_or_warm_up_model = warm


class SamplerLora:
    """把训练侧的 LoRA 同步给采样侧。"""

    def __init__(self, llm, peft_model):
        hf = peft_model.get_base_model().model.layers
        assert _slots, "先调用 hook_before_capture 再创建 LLM"
        self.llm, self.items = (
            llm,
            [(A, B, [getattr(getattr(hf[i], part), n) for n in names]) for i, part, names, A, B in _slots],
        )
        self.sync()

    @torch.no_grad()
    def sync(self):
        for A, B, mods in self.items:
            r, o = mods[0].r["default"], 0
            assert A.shape[0] == r * len(mods), "LoRA 的秩不一致"
            for k, m in enumerate(mods):
                w = m.lora_B["default"].weight
                A[k * r : (k + 1) * r].copy_(m.lora_A["default"].weight)
                B[o : o + w.shape[0], k * r : (k + 1) * r].copy_(w * m.scaling["default"])
                o += w.shape[0]
            assert o == B.shape[0]
        assert self.llm.reset_prefix_cache(), "前缀缓存没有清空"

    @torch.no_grad()
    def clear(self):
        """采样侧恢复成原始模型。"""
        for A, B, _ in self.items:
            B.zero_()
        assert self.llm.reset_prefix_cache()


def add_lora(model, rank, seed=0):
    from peft import LoraConfig, get_peft_model

    torch.manual_seed(seed)
    model = get_peft_model(
        model,
        LoraConfig(
            r=rank,
            lora_alpha=2 * rank,
            lora_dropout=0.0,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        ),
    )
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()  # LoRA 用 fp32 更新，否则小学习率在 bf16 下会被舍掉
    return model


def _head_logps(base, h, tgt):
    """词表 15 万，若整条序列都过 lm_head，2500 token 就要 1.5GB。只算需要的位置，并分块、反向时重算。"""

    def head(h, tgt):
        with torch.autocast("cuda", enabled=False):
            return (
                torch.log_softmax(base.lm_head(h.to(base.lm_head.weight.dtype)).float(), -1)
                .gather(-1, tgt[:, None])
                .squeeze(-1)
            )

    out = []
    for a in range(0, h.size(0), 384):
        x, y = h[a : a + 384], tgt[a : a + 384]
        out.append(checkpoint(head, x, y, use_reentrant=False) if torch.is_grad_enabled() else head(x, y))
    return torch.cat(out)


def _base(model):
    return model.get_base_model() if hasattr(model, "get_base_model") else model


def token_logps(model, seqs, masks):
    """直接的写法：每条序列单独占一行。只在 mask=1 的位置算 log 概率，按顺序拼成一维。
    右填充 + 因果注意力：真实 token 看不到右边的填充，不需要 attention mask。训练用下面更省的 pack_logps，这个用来核对。"""
    L = max(map(len, seqs))
    ids = torch.zeros(len(seqs), L, dtype=torch.long)
    sel = torch.zeros(len(seqs), L, dtype=torch.bool)
    for i, (s, m) in enumerate(zip(seqs, masks)):
        ids[i, : len(s)] = torch.tensor(s)
        sel[i, : len(m)] = torch.tensor(m, dtype=torch.bool)
    assert not sel[:, 0].any()
    base = _base(model)
    dev = base.lm_head.weight.device
    ids, sel = ids.to(dev), sel.to(dev)
    h = base.model(input_ids=ids, use_cache=False).last_hidden_state
    return _head_logps(base, h[:, :-1][sel[:, 1:]], ids[:, 1:][sel[:, 1:]])  # 位置 t 的隐状态预测 t+1


def pack_logps(model, prefix, comps, masks):
    """同一题的多条轨迹共享前缀（题目、表结构、分叉前的内容），拼成一条序列，前缀只算一次：
        [前缀][轨迹1][轨迹2]...  每条轨迹只能看到前缀和自己，位置编号都从前缀末尾接着数。
    与 token_logps 逐条计算在数学上等价（check_shared.py 有核对）。返回所有 mask=1 位置的 log 概率，按轨迹顺序拼接。"""
    P = len(prefix)
    ids, pos, seg, src, tgt = list(prefix), list(range(P)), [0] * P, [], []
    for k, (c, m) in enumerate(zip(comps, masks), 1):
        o = len(ids)
        ids += c
        pos += range(P, P + len(c))
        seg += [k] * len(c)
        for i, on in enumerate(m):
            if on:
                src.append(o + i - 1 if i else P - 1)
                tgt.append(c[i])  # 每条轨迹的第一个 token 由前缀的最后一个位置预测
    base = _base(model)
    dev = base.lm_head.weight.device
    x = torch.tensor([ids], device=dev)
    sg = torch.tensor(seg, device=dev)
    L = len(ids)
    att = torch.ones(L, L, dtype=torch.bool, device=dev).tril_() & ((sg[None, :] == 0) | (sg[None, :] == sg[:, None]))
    h = base.model(
        input_ids=x,
        position_ids=torch.tensor([pos], device=dev),
        attention_mask={"full_attention": att[None, None]},
        use_cache=False,
    ).last_hidden_state[0]
    return _head_logps(base, h[torch.tensor(src, device=dev)], torch.tensor(tgt, device=dev))
