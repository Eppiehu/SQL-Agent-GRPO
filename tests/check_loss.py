"""把自己写的损失、优势和梯度与 verl 官方实现对数值；并检查掩码：工具返回的 token 对损失没有影响。"""

import torch
from verl.trainer.ppo import core_algos as C

from grpo import advantages, policy_loss, token_weights

torch.manual_seed(0)
ok = True
b, L = 8, 40
mask = torch.zeros(b, L)
for i in range(b):  # 多轮掩码：生成段和工具返回段交替
    p = 0
    while p < L - 6:
        n = int(torch.randint(2, 8, (1,)))
        mask[i, p : p + n] = 1
        p += n + int(torch.randint(1, 6, (1,)))
r = [1, 0, 0, 1, 1, 0, 0, 0]
adv = torch.tensor(advantages(r), dtype=torch.float32)
old = -torch.rand(b, L) * 3
base = old + 0.3 * torch.randn(b, L)
cfg = C.ActorConfig if hasattr(C, "ActorConfig") else None
import inspect

from verl.workers.config import ActorConfig

fields = inspect.signature(ActorConfig).parameters
kw = dict(strategy="fsdp", rollout_n=8, ppo_micro_batch_size_per_gpu=1, clip_ratio=0.2)
if "clip_ratio_c" in fields:
    kw["clip_ratio_c"] = 1e6  # 关掉 verl 额外的 dual clip，其余一致
if "policy_loss" in fields:
    try:
        from verl.workers.config import PolicyLossConfig

        kw["policy_loss"] = (
            PolicyLossConfig(clip_ratio_c=1e6)
            if "clip_ratio_c" in inspect.signature(PolicyLossConfig).parameters
            else PolicyLossConfig()
        )
    except ImportError:
        pass
conf = ActorConfig(**{k: v for k, v in kw.items() if k in fields})
a1 = base.clone().requires_grad_()
a2 = base.clone().requires_grad_()
theirs, m = C.compute_policy_loss_vanilla(
    old_log_prob=old,
    log_prob=a1,
    advantages=adv[:, None].expand(b, L),
    response_mask=mask,
    loss_agg_mode="seq-mean-token-mean",
    config=conf,
)
theirs.backward()
sel = mask.bool()
ml = [row.int().tolist() for row in mask]
mine, cf = policy_loss(a2[sel], old[sel], adv[:, None].expand(b, L)[sel], token_weights(ml, b), 0.2)
mine.backward()
dl = abs(mine.item() - theirs.item())
dg = (a1.grad - a2.grad).abs().max().item()
print(f"loss mine {mine.item():.7f} verl {theirs.item():.7f} diff {dl:.1e} | grad diff {dg:.1e} | 被裁剪 {cf:.2f}")
ok &= dl < 1e-6 and dg < 1e-6 and cf > 0.05
print("工具返回位置的梯度最大值", a2.grad[~sel].abs().max().item())
ok &= a2.grad[~sel].abs().max().item() == 0
a3 = base.clone().requires_grad_()
a4 = base.clone().requires_grad_()  # --agg token：和 verl 的默认写法 token-mean 比
t2, _ = C.compute_policy_loss_vanilla(
    old_log_prob=old,
    log_prob=a3,
    advantages=adv[:, None].expand(b, L),
    response_mask=mask,
    loss_agg_mode="token-mean",
    config=conf,
)
t2.backward()
m2, _ = policy_loss(a4[sel], old[sel], adv[:, None].expand(b, L)[sel], token_weights(ml, b, int(mask.sum())), 0.2)
m2.backward()
dl, dg = abs(m2.item() - t2.item()), (a3.grad - a4.grad).abs().max().item()
print(f"按 token 平均：loss diff {dl:.1e} | grad diff {dg:.1e}")
ok &= dl < 1e-6 and dg < 1e-6
g = C.compute_grpo_outcome_advantage(
    token_level_rewards=torch.tensor(r, dtype=torch.float32)[:, None],
    response_mask=torch.ones(b, 1),
    index=__import__("numpy").array([0] * 8),
    epsilon=1e-4,
)[0][:, 0]
da = (g - adv).abs().max().item()
print("优势 diff", da)
ok &= da < 1e-4
# --kl：优势取 -β(logp - ref)，按概率取期望，梯度应等于 β·KL(π‖训练前) 的梯度
z = torch.randn(50, dtype=torch.float64, requires_grad=True)
ref = torch.randn(50, dtype=torch.float64).log_softmax(0)
lp = z.log_softmax(0)
(g1,) = torch.autograd.grad(0.1 * (lp.exp() * (lp - ref)).sum(), z, retain_graph=True)
(g2,) = torch.autograd.grad(policy_loss(lp, lp.detach(), -0.1 * (lp.detach() - ref), lp.detach().exp(), 0.2)[0], z)
dk = (g1 - g2).abs().max().item()
print(f"KL 梯度 diff {dk:.1e}，梯度本身最大 {g1.abs().max().item():.1e}")
ok &= dk < 1e-12
print("ALL OK" if ok else "MISMATCH")
