#!/usr/bin/env bash
# STAGE 1 — Run1 베이스 학습 (action-conditioned FT, 손실 없음).
#   backbone(1.4B)부터 fresh 풀FT, eff2, lr 1e-5. 80k가 정점(0.2021).
#   출력: open/baseline/outputs/diffusion/inha_action_diffusion_1p4B/checkpoints/
# 사용:  bash 01_base.sh            (기본 80000 step)
#        IC_STEPS=100000 bash 01_base.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
STEPS="${IC_STEPS:-80000}"
SEED="${IC_TRAIN_SEED:-20260820}"        # ★학습시드 (DACON 기본 20230211과 다르게). IC_TRAIN_SEED로 변경
cd "$KIT"
export IC_ADAM8BIT=1
echo "=== STAGE1 Run1 베이스: config_1p4B.yaml, eff2, max_steps=$STEPS, seed=$SEED ==="
"$PY" -m torch.distributed.run --nproc_per_node=1 --master_port=18800 --max_restarts=0 \
  "$TRAIN/run_train.py" --base "$TRAIN/config_1p4B.yaml" --train --devices 1 --seed "$SEED" \
  lightning.trainer.num_nodes=1 lightning.trainer.accumulate_grad_batches=2 \
  lightning.trainer.max_steps="$STEPS" model.base_learning_rate=1e-5
echo "=== STAGE1 완료. 체크포인트: $OUTD/diffusion/inha_action_diffusion_1p4B/checkpoints/ ==="
ls -t "$OUTD/diffusion/inha_action_diffusion_1p4B/checkpoints/"epoch=*.ckpt 2>/dev/null | head -3
