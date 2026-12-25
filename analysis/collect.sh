#!/bin/bash
# 把训练日志和压缩后的逐题成绩从 $SA 收到 $RES（默认 results/，会覆盖仓库自带的结果；想分开放就先设 RES=outputs/results）。
RES=${RES:-results}
mkdir -p "$RES/logs"
for d in "$SA"/runs/*/; do
  t=$(basename "$d")
  [ -f "$d/args.json" ] || continue
  mkdir -p "$RES/logs/$t"
  cp "$d"/args.json "$d"/*_log.jsonl "$RES/logs/$t/" 2> /dev/null
done
sed -i "s#$SA#\$SA#g" "$RES"/logs/*/args.json      # 日志里不留本机路径
for s in val test; do
  ls "$SA"/evals/${s}_*.multi.jsonl > /dev/null 2>&1 && $PY analysis/pack_scores.py $s
done
