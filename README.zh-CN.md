# SQL-Agent-GRPO

[English](README.md) · [全部结果](RESULTS.md) · [方法讲解](EXPLAIN_ZH.md) · [实验记录](PLAN.md) · [MIT](LICENSE)

**强化学习只奖励最后的答案，agent 原来的好习惯会怎样？** 我用 Qwen2.5-1.5B-Instruct 训练了一个写 SQL 的 agent：它可以先执行一条查询，看到结果或报错，再决定要不要改。在 Spider 测试集上，SFT 把正确率从 57.1% 提到 67.7%，再做 GRPO 到 **70.0%**。但是奖励只看最后答案时，4 次训练里有 3 次坏了习惯，奖励还看不出来；加上 KL（不让模型离训练前太远）以后，4 次训练的习惯都保住了。

全部实验在一块 8GB 显存的笔记本显卡上完成。

## 结果

SFT 以后，模型有四条习惯：**用工具、调用格式正确、查完交答案、不多查**。GRPO 从这个模型出发。我比较了三种做法、两种学习率，每种训练两个随机种子。

| 训练 | 几次训练坏了习惯 | 正确率 | 和 SFT 相比（95% 区间） | 改对率 |
| :--- | :---: | ---: | ---: | ---: |
| 原始模型 | – | 57.1% | | 9.0% |
| SFT（GRPO 的起点） | – | 67.7% | | 42.2% |
| 只看答案，学习率 1e-4 | **2 / 2** | 61.8% | −5.8 [−8.0, −3.8] | 32.3% |
| 走完流程才给分，1e-4 | **2 / 2** | 68.2% | +0.5 [−1.3, +2.3] | 38.9% |
| 只看答案 + KL，1e-4 | 0 / 2 | 67.0% | −0.7 [−2.8, +1.6] | 38.7% |
| 只看答案，学习率 3e-5 | **1 / 2** | 70.1% | +2.4 [+0.8, +4.0] | 44.1% |
| 走完流程才给分，3e-5 | 0 / 2 | 69.3% | +1.6 [+0.3, +3.0] | 44.4% |
| **只看答案 + KL，3e-5** | 0 / 2 | **70.0%** | +2.3 [+1.2, +3.6] | 47.2% |

- **正确率**：测试集 2147 题，来自 40 个训练时没见过的数据库；贪心解码；训练过的模型取两个种子的平均。
- **走完流程才给分**：真的执行过 SQL、没写坏过调用格式、最后交出了答案，三条都做到，答案对了才给分。
- **改对率**：让所有模型面对同样的 288 个报错现场（来自原始模型）接着做，最后答对的比例。
- **坏了习惯**：训练中每 25 步在 300 道验证题上量一次，用工具或交答案的题低于 90%、写坏格式的题超过 10%、平均查询超过 2 次（起点 1.2 次，上限 3 次），任何一次过线就算坏。训练完再用标准解析器查一遍，读得出来的调用低于 90% 也算坏。

**分数高，不等于 agent 是好的。** 只看答案、3e-5、种子 1 的正确率是 71.1%，比同一个种子加 KL 的（70.7%）还高一点，可是 2147 题它一道都没交答案：同一条查询反复执行，直到次数用完，是计分规则拿它最后一条能跑通的查询兜了底。接着训到 300 步，正确率 72.1%，是这里所有模型的最高分，还是一道都不交。

**规矩写进奖励，只管得住真正检查到的。** 1e-4 时，一个种子学会了把次数用满，上限 3 次，平均查 2.99 次；另一个种子把调用格式写歪了，只有我自己那个宽松的解析器还认，换成标准解析器，测试集上 2706 次调用一次都读不出来。后来我让训练也用标准解析器，把这个种子重训了一遍：四条习惯都没坏，但正确率 67.4%，没有超过它的起点（68.3%）。这个对照只跑了一次。

**保住习惯靠 KL，提高正确率靠小步子。** 1e-4 时三种做法都没有明显超过 SFT；3e-5 时都超过了，互相之间分不出高下：加 KL 比不加 −0.1 个百分点 [−1.3, +1.1]。

![训练中的四条习惯和正确率](results/fig_habits.png)

每一列是一种训练设置，每条线是一次训练。前三行应该贴着 100%，第四行应该贴着 1.2。早先的训练只存了前 20 步的原文，所以第二行用圆点表示训练完的模型。

## 一个例子

题目：*What are the distinct invoice ids and statuses for all payments?*（所有付款对应的发票编号和状态，去重）

| | 原始模型 | SFT 再加 GRPO（带 KL）以后 |
| :--- | :--- | :--- |
| 第一次查询 | `SELECT DISTINCT invoice_id, invoice_status FROM Payments` | 同一条 |
| 数据库 | `Error: no such column: invoice_status` | 同样的报错 |
| 接下来 | 把同一条查询反复发，直到次数用完 | `SELECT DISTINCT T1.invoice_id, T1.invoice_status FROM Invoices AS T1 JOIN Payments AS T2 ON T1.invoice_id = T2.invoice_id` |
| 交出的答案 | 没有 | 改对的那条 |

## 怎么做的

- **判分**：在原始数据库和最多 6 份改动过内容的数据库上，执行结果都和标准答案一致才算对。只看原始库的话，判对的 SQL 里有 3%–7% 是碰巧一样。思路来自 [test-suite accuracy](https://aclanthology.org/2020.emnlp-main.29.pdf)，但是我自己实现的，分数不能和 Spider 榜单直接比。
- **SFT**：6618 条样本里有 869 条纠错样本：原始模型写错的 SQL、数据库的报错，配上标准 SQL。不加这些，模型看到报错有 97% 的时候把原来的 SQL 再抄一遍，288 个报错现场一个都没改对。
- **强化学习**：[grpo.py](grpo.py) 是自己写的多轮 GRPO，LoRA 秩 16，共 150 步，每步 16 个起点、每个起点 8 条轨迹；其中最多 4 个起点是最近的报错现场，从报错之后接着做（同 [Fission-GRPO](https://arxiv.org/abs/2601.15625)）。数据库返回的文字不算损失。损失和梯度[与 verl 核对过](tests/check_loss.py)：损失差 7.5e-9，梯度差 0。
- **显存**：采样（vLLM）和训练（PyTorch）共用同一份底座权重（[shared.py](shared.py)），所以 8GB 放得下。

## 不用显卡，核对结果

```bash
git clone https://github.com/Eppiehu/SQL-Agent-GRPO.git
cd SQL-Agent-GRPO
python3 tests/test_quick.py            # 只用标准库，几秒钟
python3 -m pip install numpy matplotlib
python3 analysis/report.py test        # 重算所有表格和置信区间
python3 analysis/stability.py          # 每次训练坏了哪条习惯
python3 analysis/plot.py zh            # 重画图
```

[scores_test.json](results/scores_test.json) 记着每个模型在每道题上对没对、有没有交答案、查了几次，所有表格都从它算出来。完整对话太大，没有上传。

## 用显卡训练

需要 Linux 或 WSL2、NVIDIA 显卡（8GB 显存够用）和 Python 3.12。原实验用的是 PyTorch 2.14.0+cu130 和 vLLM 0.35.0。先从 [Spider 官网](https://yale-lily.github.io/spider)下载 `spider_data.zip`，放到本目录。

```bash
python -m pip install -r requirements.txt
source env.sh                          # 数据、模型、训练产物都放在 outputs/
hf download Qwen/Qwen2.5-1.5B-Instruct --local-dir $SA/models/Qwen2.5-1.5B-Instruct
$PY -I extract.py spider_data.zip $SA/spider
$PY prepare.py $SA/spider              # 划分数据，生成改动版数据库

bash job.sh sft_fix_s0                 # SFT，约 35 分钟
bash job.sh fix_kl_lr_s0               # GRPO：只看答案 + KL，3e-5，约 55 分钟
bash job.sh fix_branch_s0              # GRPO：只看答案，1e-4
bash final_eval.sh "sft_fix_s0 fix_kl_lr_s0 fix_branch_s0"
```

所有实验组的参数都在 [job.sh](job.sh) 里，中断后重跑会从断点继续。想分析自己的训练、又不覆盖仓库里的结果，先执行 `export RES=outputs/results; bash analysis/collect.sh`，再跑上一节的命令。`$PY demo.py --id test-2112` 打印上面那个例子里原始模型的完整对话，加上 `--adapter $SA/runs/fix_kl_lr_s0/adapter` 就是训练后的模型。

代码在上传前整理过，整理后又在显卡上跑过一遍：最终方案（种子 1）在验证集上重测，765 段对话和原来一字不差；SFT 的前 40 步和 GRPO 的第一步也和原来的日志对得上。再往后，显卡计算的舍入误差会让两次 GRPO 慢慢走开，代码和种子都一样也是如此。

## 文件

| 文件 | 作用 |
| :--- | :--- |
| [grpo.py](grpo.py) | 强化学习主程序：采样、奖励、优势、损失、断点续跑 |
| [rollout.py](rollout.py) | 多轮采样，记录每个 token 是模型写的还是数据库返回的 |
| [sqlenv.py](sqlenv.py) | 环境：表结构、解析工具调用、只读执行 SQL、判分 |
| [shared.py](shared.py) | 采样和训练共用底座权重，同一题的 8 条轨迹共用前缀 |
| [sft.py](sft.py)、[mix.py](mix.py)、[vote.py](vote.py) | SFT；训练完把改动往起点收回；不训练的投票基线 |
| [extract.py](extract.py)、[prepare.py](prepare.py)、[perturb.py](perturb.py) | 解压数据、划分数据、生成改动版数据库 |
| [job.sh](job.sh)、[queue.sh](queue.sh)、[final_eval.sh](final_eval.sh) | 跑一次训练、按名单依次跑、测试集评测 |
| [demo.py](demo.py) | 打印一道题的完整对话 |
| [analysis/](analysis/) | 汇总表、置信区间、习惯检查、画图、离线重放 |
| [tests/](tests/) | 单元测试，以及和 verl、Qwen 官方对话模板的核对 |
| [results/](results/) | 逐题成绩、训练日志、表格和图 |

## 局限

- 一个 1.5B 模型、一个数据集、每组两个种子。KL 系数只用过 0.1，没有调过。
- 在 300 道验证题上，加 KL 看起来正确率也更高（+3.2 个百分点 [+0.6, +5.6]），测试集没有证实。每次训练前写下的预测，猜错的也都留在 [RESULTS.md](RESULTS.md) 里。
- 训练后不再正常用工具、格式不对记 0 分、KL、从报错处接着采样，都有人报告或做过，论文列在 [EXPLAIN_ZH.md](EXPLAIN_ZH.md) 第 7.7 节。
- 代码在 AI 编程工具协助下完成。
