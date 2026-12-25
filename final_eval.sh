#!/bin/bash
# 全部训练结束后，在测试集上评测一次。用法：bash final_eval.sh "sft_fix_s0 fix_kl_lr_s0 ...
# 所有模型都测三样：多轮、单轮、同一批报错现场（来自原始模型）。单轮训练的模型也测报错现场：
# 用来分清“改对率提高”是学会了看报错，还是只因为更会写 SQL。
D=$SA/spider; O=$SA/evals; mkdir -p $O; set -o pipefail
EV() { $PY eval.py --data $D --split test --kv_gb 1.8 --seqs 128 "$@" || $PY eval.py --data $D --split test "$@"; }      # 先用稍大的批量（约快一成），显存不够就退回默认
[ -f $D/errset_test.json ] || EV --mode multi,single --out "$O/test_base.{mode}.jsonl" --save_errset $D/errset_test.json 2>&1 | grep -E "SUMMARY|报错现场|Error" | cut -c1-300
if [ ! -f $O/test_base.errset.jsonl ]; then                  # 原始模型自己在报错现场上的成绩（重新采一次，和其他模型走同样的流程）
  EV --mode multi --limit 1 --out "$O/tmp_base.{mode}.jsonl" --errset $D/errset_test.json 2>&1 | grep -E "SUMMARY errset|Error" | cut -c1-300
  mv $O/tmp_base.errset.jsonl $O/test_base.errset.jsonl; mv $O/tmp_base.errset.summary.json $O/test_base.errset.summary.json; rm -f $O/tmp_base.*
fi
if [ ! -f $O/test_base_n4.single.vote.jsonl ]; then          # 不训练的基线：单轮采样 4 次，按执行结果投票
  EV --mode single --n 4 --temperature 0.8 --out "$O/test_base_n4.{mode}.jsonl" 2>&1 | grep -E "SUMMARY|Error" | cut -c1-300; $PY vote.py $O/test_base_n4.single.jsonl
fi
for t in $1; do
  [ -f $O/test_$t.errset.jsonl ] && { echo "SKIP $t"; continue; }; [ -f $SA/runs/$t/adapter/adapter_model.safetensors ] || { echo "没有 $t"; continue; }
  echo "EVAL $t $(date +%H:%M:%S)"; EV --mode multi,single --adapter $SA/runs/$t/adapter --out "$O/test_$t.{mode}.jsonl" --errset $D/errset_test.json 2>&1 | grep -E "SUMMARY|Error" | cut -c1-230
done
echo EVAL_FINISHED
