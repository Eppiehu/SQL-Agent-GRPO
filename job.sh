#!/bin/bash
# 跑一次训练、评测或重放。先 source env.sh。已完成的跳过；训练中断后重跑，会从断点继续。
#
#   bash job.sh fix_kl_lr_s0                训练。名称 = 组_s种子，各组的参数见下面的 case
#   bash job.sh val:fix_kl_s0               在验证集上逐题评测训练好的模型
#   bash job.sh std:fix_full_s0             同上，但换成标准解析器：读不出来的调用不执行，返回报错
#   bash job.sh mix:fix_kl_s0:0.33          把这次训练的改动往起点收回到 0.33 倍（mix.py），再在验证集上评测
#   bash job.sh final                       在测试集上评测所有训练好的模型，没有的自动跳过
#   bash job.sh replay:fix_branch_s1:3      离线重放这次训练的开头 3 步，查习惯为什么翻转（analysis/replay.py）
#   bash job.sh replay:fix_branch_s1:3:rep6 几种主要的改法各重复 6 次，数翻了几次
#   bash job.sh ref:fix_kl_s1:3             用第 3 步的真实数据，给 KL 手算一个例子
D=$SA/spider
O=$SA/evals
RES=${RES:-results}
mkdir -p "$SA/runs" "$O" "$RES"

last_error() { grep -E 'Error' "$1" | tail -1 | cut -c1-200; }

# 原始模型第一次报错的现场，存成固定的一批：dev 上的用来比较各个模型的改错能力，train 上的用作 SFT 的纠错样本
errset() {
  [ -f $D/errset_$1.json ] && return
  $PY eval.py --data $D --split $1 --mode multi --out "$O/base_$1.{mode}.jsonl" --save_errset $D/errset_$1.json \
    > $SA/runs/errset_$1.log 2>&1 || { echo "FAILED errset_$1"; exit 1; }
}

# 在验证集上逐题评测，附带同一批报错现场
eval_val() {
  errset dev
  $PY eval.py --data $D --split val --mode multi,single --adapter $SA/runs/$1/adapter \
    --out "$O/val_$1.{mode}.jsonl" --errset $D/errset_dev.json > $SA/runs/$1.val.log 2>&1
}

case $1 in
  replay:*)
    IFS=: read -r _ t k m <<< "$1"
    if [[ $m == rep* ]]; then
      out=$RES/replay_repeat_$t.md; opt="--repeat ${m#rep}"
    else
      out=$RES/replay_$t.md; opt="--more ${m:-0}"
    fi
    log=$SA/runs/replay_$t.log
    $PY analysis/replay.py $t $k $opt > $out 2> $log && echo "REPLAY $t $(date +%H:%M:%S)" || echo "FAILED $1 $(last_error $log)"
    exit ;;
  ref:*)
    IFS=: read -r _ t k <<< "$1"
    $PY analysis/replay.py $t $((k + 1)) --ref $k 2> $SA/runs/ref_$t.log > $RES/ref_$t.md && echo "REF $t" && cat $RES/ref_$t.md || echo "FAILED $1"
    exit ;;
  final)                                                       # 重要的排前面
    names=""
    for a in sft_fix fix_branch fix_full fix_kl fix_lr fix_full_lr fix_kl_lr single multi branch sft; do
      names="$names ${a}_s0 ${a}_s1"
      case $a in fix_branch | fix_full | fix_kl) names="$names mix_${a}_s0_a33 mix_${a}_s1_a33" ;; esac
    done
    bash final_eval.sh "$names fix_gate_s0 mix_fix_gate_s0_a33 sft_fix3_s0 fix_tok_s1 sft_branch_s0 sft_branch_s1 multi_exec_s0 fix_long_s1 fix_full_std_s0"
    exit ;;
  mix:*)
    IFS=: read -r _ t w <<< "$1"
    $PY mix.py $t $w || { echo "FAILED $1"; exit 1; }
    set -- "val:mix_${t}_a$(awk "BEGIN{printf \"%d\", $w * 100 + 0.5}")" ;;      # 接着评测
  std:*)
    t=${1#std:}
    log=$SA/runs/$t.std.log
    [ -f $O/std_$t.multi.jsonl ] || $PY eval.py --data $D --split val --mode multi --parser hermes --adapter $SA/runs/$t/adapter \
      --out "$O/std_$t.{mode}.jsonl" > $log 2>&1
    if [ -f $O/std_$t.multi.jsonl ]; then
      echo "STD $t $(date +%H:%M:%S) $(grep SUMMARY $log | grep -oE '"(strict|first_strict|used_tool|bad|explicit|calls)": [0-9.]+' | tr '\n' ' ')"
    else
      echo "FAILED $1"
    fi
    exit ;;
esac
if [[ $1 == val:* ]]; then
  t=${1#val:}
  [ -f $O/val_$t.single.jsonl ] || eval_val $t
  echo "VAL $t $(date +%H:%M:%S) $(ls $O/val_$t.*.jsonl | wc -l) 个文件"
  exit
fi

# ---------- 训练 ----------
tag=$1; arm=${tag%_s*}; seed=${tag##*_s}
G="$PY grpo.py --tag $tag --seed $seed --mode multi"
R="$G --branch 4"                                              # 每步 4 组从报错现场重新采样
sft="--init $SA/runs/sft_s$seed/adapter"                       # 起点：只用标准 SQL 做的 SFT
fix="--init $SA/runs/sft_fix_s$seed/adapter"                   # 起点：SFT + 纠错样本
case $arm in
  # 从原始模型出发
  single)       X="$PY grpo.py --tag $tag --seed $seed --mode single" ;;
  multi)        X="$G" ;;
  branch)       X="$R" ;;
  multi_exec)   X="$G --reward exec" ;;                        # 宽松奖励
  # SFT
  sft)          X="$PY sft.py --tag $tag --seed $seed" ;;
  sft_fix)      X="$PY sft.py --tag $tag --seed $seed --fix 1" ;;
  sft_fix3)     X="$PY sft.py --tag $tag --seed $seed --fix 1 --epochs 3" ;;      # 多训一轮：强化学习的提升是不是因为 SFT 没训够
  # 从 SFT + 纠错样本出发，三种做法 × 两种学习率（主实验）
  fix_branch)   X="$R $fix" ;;                                 # 只看答案，1e-4
  fix_lr)       X="$R $fix --lr 3e-5" ;;
  fix_full)     X="$R $fix --gate 2" ;;                        # 完整流程才给分
  fix_full_lr)  X="$R $fix --gate 2 --lr 3e-5" ;;
  fix_kl)       X="$R $fix --kl 0.1" ;;                        # 只看答案 + KL
  fix_kl_lr)    X="$R $fix --kl 0.1 --lr 3e-5" ;;
  # 其他对照
  fix_long)     X="$R $fix --lr 3e-5 --steps 300 --snap 150" ;;      # 坏了以后会不会自己好；前 150 步就是 fix_lr
  fix_gate)     X="$R $fix --gate 1" ;;                        # 门槛里没有“交答案”这一条
  fix_full_std) X="$R $fix --gate 2 --parser hermes" ;;        # 和 fix_full 一样，只把解析器换成标准的
  fix_tok)      X="$R $fix --agg token" ;;                     # 损失按 token 平均，不按每条回答自己的长度平均
  sft_branch)   X="$R $sft" ;;                                 # 起点换成没有纠错样本的 SFT
  sft_proj)     X="$R $sft --proj 1" ;;                        # TACA 的优势投影，只跑了开头 25 步，没有跑完
  *) echo "FAILED $tag 不认识的组 $arm"; exit 1 ;;
esac

errset dev
[[ $arm == sft_fix || $arm == sft_fix3 ]] && errset train

L=$SA/runs/$tag
if [ -f $L/adapter/adapter_model.safetensors ]; then
  echo "SKIP $tag"
else
  for try in 1 2 3; do                                         # 显存不足等意外退出时，从断点续跑
    echo "START $tag try $try $(date +%H:%M:%S)"
    $X >> $L.log 2>&1 && break
    echo "FAILED $tag try $try: $(last_error $L.log)"
    sleep 20
  done
fi

# 学习率恒定、种子相同，所以 fix_long 的前 150 步单独拿出来就是 fix_lr
N=$SA/runs/fix_lr_s$seed
if [ $arm = fix_long ] && [ -d $L/adapter_150 ] && [ ! -d $N ]; then
  mkdir $N
  cp -r $L/adapter_150 $N/adapter
  head -150 $L/train_log.jsonl > $N/train_log.jsonl
  head -7 $L/val_log.jsonl > $N/val_log.jsonl
  sed 's/"steps": 300/"steps": 150/' $L/args.json > $N/args.json
fi

# SFT 没有训练中的评测，结束后在验证集上测一次
if [[ $arm == sft || $arm == sft_fix || $arm == sft_fix3 ]] && [ ! -f $O/val_$tag.multi.jsonl ]; then
  eval_val $tag
  grep SUMMARY $SA/runs/$tag.val.log | cut -c1-420
fi
echo "END $tag $(date +%H:%M:%S) $(tail -1 $L/val_log.jsonl 2> /dev/null | cut -c1-200)"
