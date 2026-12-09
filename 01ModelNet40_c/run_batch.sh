#!/usr/bin/env bash
set -u

cd /home/yy/04PointSNR/01ModelNet40_c

PY=/home/yy/anaconda3/envs/dela/bin/python
B=/home/yy/04PointSNR/01ModelNet40
MD=$B/output/model
LOGD=$PWD/output/batch_logs
mkdir -p "$LOGD"

run() {
  local gpu=$1 model=$2 config=$3 ckpt_dir=$4 name=$5
  echo "[$(date +%H:%M:%S)] start  gpu=$gpu $name"
  CUDA_VISIBLE_DEVICES="$gpu" "$PY" test.py \
    --model-path "$B/$model" \
    --config-path "$B/$config" \
    --ckpt "$MD/$ckpt_dir/best.pt" \
    --name "$name" > "$LOGD/$name.log" 2>&1
  local rc=$?
  echo "[$(date +%H:%M:%S)] done   gpu=$gpu $name exit=$rc"
}

(
  run 1 mymodel_3_ab_farthest_k.py config.py mymodel_3_ab_farthest_k_1 mymodel_3_ab_farthest_k_1
  run 1 mymodel_3_ab_farthest_k.py config.py mymodel_3_ab_farthest_k_2 mymodel_3_ab_farthest_k_2
  run 1 mymodel_3_ab_farthest_k.py config.py mymodel_3_ab_farthest_k_3 mymodel_3_ab_farthest_k_3
  run 1 mymodel_3_ab_nearst_k.py   config.py mymodel_3_ab_nearst_k_1   mymodel_3_ab_nearst_k_1
  run 1 mymodel_3_ab_nearst_k.py   config.py mymodel_3_ab_nearst_k_2   mymodel_3_ab_nearst_k_2
  run 1 mymodel_3_ab_random_k.py   config.py mymodel_3_ab_random_k_1   mymodel_3_ab_random_k_1
  run 1 mymodel_3_ab_random_k.py   config.py mymodel_3_ab_random_k_2   mymodel_3_ab_random_k_2
) > "$LOGD/group_gpu1.log" 2>&1 &

(
  run 4 mymodel_3_ab_nearst_k.py   config.py mymodel_3_ab_nearst_k_3   mymodel_3_ab_nearst_k_3
  run 4 mymodel_3_ab_random_k.py   config.py mymodel_3_ab_random_k_3   mymodel_3_ab_random_k_3
  run 4 mymodel_3_ab_topk_20.py    config.py mymodel_3_ab_topk_20_1    mymodel_3_ab_topk_20_1
  run 4 mymodel_3_ab_topk_20.py    config.py mymodel_3_ab_topk_20_2    mymodel_3_ab_topk_20_2
  run 4 mymodel_3_ab_topk_20.py    config.py mymodel_3_ab_topk_20_3    mymodel_3_ab_topk_20_3
  run 4 mymodel_3_ab_wo_offset.py  config.py mymodel_3_ab_wo_offset_1  mymodel_3_ab_wo_offset_1
  run 4 mymodel_3_ab_wo_offset.py  config.py mymodel_3_ab_wo_offset_2  mymodel_3_ab_wo_offset_2
) > "$LOGD/group_gpu4.log" 2>&1 &

(
  run 5 mymodel_3_ab_wo_offset.py  config.py mymodel_3_ab_wo_offset_3  mymodel_3_ab_wo_offset_3
  run 5 mymodel_3_ab_wo_aux.py     config.py mymodel_3_ab_wo_aux_1     mymodel_3_ab_wo_aux_1
  run 5 mymodel_3_ab_wo_aux.py     config.py mymodel_3_ab_wo_aux_2     mymodel_3_ab_wo_aux_2
  run 5 mymodel_3_ab_wo_aux.py     config.py mymodel_3_ab_wo_aux_3     mymodel_3_ab_wo_aux_3
  run 5 mymodel_3.py config_head_dim_one.py mymodel_3_ab_head_dim_one_1 mymodel_3_ab_head_dim_one_1
  run 5 mymodel_3.py config_head_dim_one.py mymodel_3_ab_head_dim_one_2 mymodel_3_ab_head_dim_one_2
  run 5 mymodel_3.py config_head_dim_one.py mymodel_3_ab_head_dim_one_3 mymodel_3_ab_head_dim_one_3
) > "$LOGD/group_gpu5.log" 2>&1 &

wait
echo "[$(date +%H:%M:%S)] ALL DONE"
