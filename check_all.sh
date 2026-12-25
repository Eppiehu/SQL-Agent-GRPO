#!/bin/bash
# 不占显卡的全部检查：先 source env.sh，再 bash check_all.sh | tee results/checks.txt。同时跑，约半分钟，按顺序输出。
# test_env.py 需要准备好的 Spider 数据，check_loss.py 需要 verl。要显卡的只有 tests/check_shared.py，单独跑。
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
T=$(mktemp -d)
run() { "$PY" "tests/$@" > "$T/$1" 2>&1; echo "退出码 $?" >> "$T/$1"; }
tests="test_quick test_env test_rollout test_pack test_sft check_loss"
for t in $tests; do
  [ $t = test_env ] && run $t.py "$SA/spider" & 
  [ $t = test_env ] || run $t.py &
done
wait
for t in $tests; do echo "## $t.py"; grep -v "Warning\|warn(" "$T/$t.py" | tail -20; done
! grep -Lx "退出码 0" "$T"/* | grep .
