# 在仓库根目录用 Bash 执行：source env.sh（先激活自己的 Python 环境）
cd -- "$(dirname -- "${BASH_SOURCE[0]}")" || return 1
export SA="${SA:-$PWD/outputs}"      # 数据、模型、训练产物都放在这里，不进 git
export PY="${PY:-python}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
mkdir -p "$SA"/runs "$SA"/evals
