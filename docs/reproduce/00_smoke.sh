#!/usr/bin/env bash
# 스모크 테스트 — 조합이 도는지 max_steps=2로 빠르게 확인 (backbone 로드·perc·데이터).
# 아래가 다 뜨면 정상: [perceptual] 패치완료 / Loaded weights from ...backbone.ckpt / loss_perc
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
cd "$KIT"
export IC_ADAM8BIT=1 IC_PERC=1 IC_PERC_LAM=0.3 IC_PERC_NF=2 IC_PERC_TGATE=0.3 IC_PERC_WARMUP=500
echo "=== SMOKE (max_steps=2, seed=${IC_TRAIN_SEED:-20260820}) ==="
"$PY" -m torch.distributed.run --nproc_per_node=1 --master_port=18898 --max_restarts=0 \
  "$TRAIN/run_train.py" --base "$TRAIN/config_1p4B.yaml" --train --devices 1 --seed "${IC_TRAIN_SEED:-20260820}" \
  lightning.trainer.num_nodes=1 lightning.trainer.accumulate_grad_batches=2 \
  lightning.trainer.max_steps=2 model.base_learning_rate=1e-5 \
  lightning.callbacks.model_checkpoint.params.every_n_train_steps=5000 \
  lightning.callbacks.resume_checkpoint.params.every_n_train_steps=4000 \
  2>&1 | grep -iE "perceptual|Loaded weights|스킵|adam8bit|loss_perc|Traceback|Error|OOM" | tail -15
echo "=== 위에 perceptual/Loaded weights/loss_perc 보이면 정상 ==="
