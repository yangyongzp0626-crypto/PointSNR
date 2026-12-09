#!/usr/bin/env bash
set -euo pipefail

# =================配置区域=================
VENV_NAME="${VENV_NAME:-dela}"
GPU_ID="${GPU_ID:-2}"
TRAIN_SCRIPT="mytrain_amp.py"
PYTHON_BIN="python"

# 任务列表: "模型名,配置名,ID"
JOBS=(
  "mymodel,config,mymodel.1"
  "mymodel,config,mymodel.2"
  "mymodel,config,mymodel.3"
)
# =========================================

# 1. 激活环境
activate_venv() {
  local envname="$1"
  if command -v conda >/dev/null 2>&1; then
    eval "$(conda shell.bash hook)"
    conda activate "$envname" && echo "Activated conda: $envname" && return 0
  fi
  source "$HOME/.virtualenvs/$envname/bin/activate" 2>/dev/null && echo "Activated virtualenv" && return 0
  echo "Using system python"
}
activate_venv "$VENV_NAME" || true

# 2. 设置显卡
export CUDA_VISIBLE_DEVICES="${GPU_ID}"
echo "Using GPU: $CUDA_VISIBLE_DEVICES"

# 3. 辅助函数：解析任务字符串
parse_job() {
  IFS=', ' read -r m c id <<<"$1"
  echo "$m" "$c" "$id"
}

# 4. 主循环：只运行命令，绝不修改文件
for jobline in "${JOBS[@]}"; do
  # 解析任务
  read -r model config cur_id <<< "$(parse_job "$jobline")"

  # 定义日志路径
  LOG_DIR="output/log/${cur_id}"
  mkdir -p "$LOG_DIR" "output/model/${cur_id}"

  echo ">>> Running: Model=$model | Config=$config | ID=$cur_id"

  # 直接运行，不修改任何文件！
  "$PYTHON_BIN" -u "$TRAIN_SCRIPT" \
      --model "$model" \
      --config "$config" \
      --cur_id "$cur_id" \
      > "${LOG_DIR}/out.log" 2> "${LOG_DIR}/err.log"

  echo "    Finished."
done

echo "All done."