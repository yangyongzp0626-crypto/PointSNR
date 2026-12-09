#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
python_bin="${PYTHON_BIN:-python}"
model_dir="../01ModelNet40"
checkpoint_dir="${POINTSNR_CHECKPOINT_DIR:-$model_dir/output/model}"

run_variant() {
  local variant="$1"
  local model="$2"
  local config="$3"
  shift 3
  for run in 1 2 3; do
    local name="${variant}_${run}"
    "$python_bin" test.py \
      --model-path "$model_dir/$model.py" \
      --config-path "$model_dir/$config.py" \
      --ckpt "$checkpoint_dir/$name/best.pt" \
      --name "$name" "$@"
  done
}

for variant in farthest_k nearst_k random_k topk_20 wo_offset wo_aux; do
  run_variant "mymodel_3_ab_$variant" "mymodel_3_ab_$variant" config "$@"
done
run_variant mymodel_3_ab_head_dim_one mymodel_3 config_head_dim_one "$@"
