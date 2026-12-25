# SQL-Agent-GRPO

[中文](README.zh-CN.md) · [All results (中文)](RESULTS.md) · [Method (中文)](EXPLAIN_ZH.md) · [Lab notebook (中文)](PLAN.md) · [MIT](LICENSE)

**If RL only rewards the final answer, what happens to an agent's other good habits?** I trained Qwen2.5-1.5B-Instruct as a text-to-SQL agent that can run a query, read the result or the error, and try again. On Spider's test set, SFT raised accuracy from 57.1% to 67.7%, and GRPO raised it to **70.0%**. But when the reward looked only at the final answer, 3 of 4 runs broke a habit the reward couldn't see. A KL penalty toward the pre-RL model kept every habit in all 4 runs.

Everything ran on one laptop GPU with 8 GB of memory.

## Results

After SFT, the agent has four habits: it uses the tool, writes valid tool calls, submits an answer, and doesn't run more queries than it needs. GRPO starts from this model. I compared three ways to train and two learning rates, with two seeds each.

| Training | Runs that broke a habit | Accuracy | Change from SFT (95% CI) | Errors repaired |
| :--- | :---: | ---: | ---: | ---: |
| Base model | – | 57.1% | | 9.0% |
| SFT (start of GRPO) | – | 67.7% | | 42.2% |
| Answer-only reward, lr 1e-4 | **2 of 2** | 61.8% | −5.8 [−8.0, −3.8] | 32.3% |
| Full-process gate, lr 1e-4 | **2 of 2** | 68.2% | +0.5 [−1.3, +2.3] | 38.9% |
| Answer-only + KL, lr 1e-4 | 0 of 2 | 67.0% | −0.7 [−2.8, +1.6] | 38.7% |
| Answer-only reward, lr 3e-5 | **1 of 2** | 70.1% | +2.4 [+0.8, +4.0] | 44.1% |
| Full-process gate, lr 3e-5 | 0 of 2 | 69.3% | +1.6 [+0.3, +3.0] | 44.4% |
| **Answer-only + KL, lr 3e-5** | 0 of 2 | **70.0%** | +2.3 [+1.2, +3.6] | 47.2% |

- **Accuracy** covers 2,147 test questions on 40 databases that never appear in training. Decoding is greedy, and trained rows average two seeds.
- **Full-process gate** pays the reward only if the agent also ran a query, wrote no malformed call and submitted an answer.
- **Errors repaired** starts every model from the same 288 failed queries, which come from the base model.
- **A habit is broken** if, at any check during training, fewer than 90% of questions use the tool or end with a submitted answer, more than 10% contain a malformed call, or the agent averages more than 2 queries (the SFT model averages 1.2, and the limit is 3). After training, a standard parser must also be able to read at least 90% of the calls.

**A good score can hide a broken agent.** With the answer-only reward at lr 3e-5, seed 1 scored 71.1%, slightly above the KL model with the same seed (70.7%). Yet it never submitted an answer to any of the 2,147 questions. It repeated queries until it ran out, and the grader fell back on its last working one. Training it for 300 steps gave 72.1%, the best score of any model here, and it still never submitted an answer.

**Rules in the reward protect only what they check.** At lr 1e-4, one gated run learned to use up its queries, averaging 2.99 of the 3 allowed. The other drifted to a malformed call format that my lenient parser still accepted. A standard parser could read none of its 2,706 test-set calls. When I retrained that seed with the standard parser in the loop, all four habits held, but accuracy (67.4%) didn't beat its SFT starting point (68.3%). I ran that check only once.

**KL keeps the habits, and smaller steps raise accuracy.** At lr 1e-4, none of the three methods clearly beats SFT. At lr 3e-5, all three do, and they're within noise of each other: adding KL changes accuracy by −0.1 points [−1.3, +1.1].

![Four habits and accuracy during training](results/fig_habits_en.png)

Each column is one training setup, and each line is one run. The first three rows should stay at 100% and the fourth near 1.2. Early runs saved full text for only the first 20 steps, so in row 2 a dot marks their final model.

## An example

*What are the distinct invoice ids and statuses for all payments?*

| | Base model | After SFT and GRPO with KL |
| :--- | :--- | :--- |
| First query | `SELECT DISTINCT invoice_id, invoice_status FROM Payments` | the same query |
| Database | `Error: no such column: invoice_status` | the same error |
| What it does next | sends the same query until it runs out of calls | `SELECT DISTINCT T1.invoice_id, T1.invoice_status FROM Invoices AS T1 JOIN Payments AS T2 ON T1.invoice_id = T2.invoice_id` |
| Answer | none | the corrected query |

## How it works

- **Grading.** A query must return the same result as the reference on the original database and on up to six altered copies. This catches queries that match only by coincidence, about 3 to 7% of those a single database would accept. The idea comes from [test-suite accuracy](https://aclanthology.org/2020.emnlp-main.29.pdf), but this is my own version, so scores aren't comparable with the Spider leaderboard.
- **SFT.** 869 of the 6,618 examples are repairs: a query that failed for the base model, its error message, and the reference SQL. SFT without them left the model copying its failed query 97% of the time, and it repaired none of the 288.
- **GRPO.** [grpo.py](grpo.py) is a GRPO loop in PyTorch with rank-16 LoRA. Each of the 150 steps samples 8 trajectories from each of 16 starting points. Up to 4 of these resume right after a recent SQL error, as in [Fission-GRPO](https://arxiv.org/abs/2601.15625). Text returned by the database is masked out of the loss. The loss and gradients [match verl](tests/check_loss.py): the loss differs by 7.5e-9 and the gradient by 0.
- **Memory.** vLLM samples and PyTorch trains on one shared copy of the base weights ([shared.py](shared.py)), so both fit in 8 GB.

## Check the results on CPU

```bash
git clone https://github.com/Eppiehu/SQL-Agent-GRPO.git
cd SQL-Agent-GRPO
python3 tests/test_quick.py            # standard library only, a few seconds
python3 -m pip install numpy matplotlib
python3 analysis/report.py test        # all tables, with confidence intervals
python3 analysis/stability.py          # which run broke which habit
python3 analysis/plot.py en            # redraws the figures
```

[scores_test.json](results/scores_test.json) records, for every model and question, whether the answer was right, whether it was submitted, and how many queries it took. The tables are computed from that file. The full conversations are too large to include.

## Run training on a GPU

Use Linux or WSL2 with an NVIDIA GPU (8 GB is enough) and Python 3.12. The original runs used PyTorch 2.14.0+cu130 and vLLM 0.35.0. Download `spider_data.zip` from the [Spider website](https://yale-lily.github.io/spider) into this folder first.

```bash
python -m pip install -r requirements.txt
source env.sh                          # data, models and runs go to outputs/
hf download Qwen/Qwen2.5-1.5B-Instruct --local-dir $SA/models/Qwen2.5-1.5B-Instruct
$PY -I extract.py spider_data.zip $SA/spider
$PY prepare.py $SA/spider              # splits and altered databases

bash job.sh sft_fix_s0                 # SFT, about 35 minutes
bash job.sh fix_kl_lr_s0               # GRPO: answer-only + KL, lr 3e-5, about 55 minutes
bash job.sh fix_branch_s0              # GRPO: answer-only, lr 1e-4
bash final_eval.sh "sft_fix_s0 fix_kl_lr_s0 fix_branch_s0"
```

[job.sh](job.sh) lists every setup and resumes interrupted runs. To analyse your own runs without overwriting the archived results, run `export RES=outputs/results; bash analysis/collect.sh` before the commands in the previous section. `$PY demo.py --id test-2112` prints the base model's side of the example above; add `--adapter $SA/runs/fix_kl_lr_s0/adapter` for a trained model. Code comments are in Chinese.

I tidied the code before publishing it, then ran it on the GPU again. Evaluation reproduced all 765 validation conversations of the chosen setup (seed 1) exactly. The first 40 SFT steps and the first GRPO step match the original logs. After that, GPU rounding makes GRPO runs drift apart, even with the same code and seed.

## Limits

- This is one 1.5B model on one benchmark with two seeds per setup. The KL coefficient is 0.1 in every run; I didn't tune it.
- On the 300 validation questions, KL also seemed to raise accuracy (+3.2 points [+0.6, +5.6]). The test set didn't confirm it. [RESULTS.md](RESULTS.md) lists the predictions I wrote before each run, including the wrong ones.
- Collapsing tool use, format gates, KL penalties and resuming from failed queries have all been reported before. [EXPLAIN_ZH.md](EXPLAIN_ZH.md) cites the papers.
- I wrote the code with the help of AI coding tools.
