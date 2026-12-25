#!/bin/bash
# 依次跑训练（单卡，一次一个）。名单在 $SA/runs/todo.txt，一行一个名称，开跑一个删一行；运行中可以随时改名单和 job.sh。
# 用法：bash queue.sh >> $SA/runs/queue.log
T=$SA/runs/todo.txt
while true; do
  tag=$(grep -m1 . $T | tr -d ' \r'); [ -z "$tag" ] && break
  sed -i "0,/./{/./d}" $T                                      # 删掉第一个非空行
  bash job.sh $tag
done
echo ALL_FINISHED
