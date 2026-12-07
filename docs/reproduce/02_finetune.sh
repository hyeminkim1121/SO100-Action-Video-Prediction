#!/usr/bin/env bash
# STAGE 2 — Run1이후 파인튜닝 = 챔피언 (80k warmstart + DINO/r3d perceptual, nf2).
#   sweet spot = 5000 step(=10k샘플). perc-only(idm 없음)이 챔피언 0.1713.
#   출력: open/baseline/outputs/diffusion/inha_perconly_1p4B/checkpoints/
# 사용:  bash 02_finetune.sh                 (STAGE1 최신 80k에서 warmstart)
#        IC_WARMSTART=<ckpt> bash 02_finetune.sh
#        IC_IDM=1 bash 02_finetune.sh        (perc+idm 변형; outputs/geo/idm_v2.pt 필요)
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
cd "$KIT"

WARM="${IC_WARMSTART:-$(latest_ckpt "$OUTD/diffusion/inha_action_diffusion_1p4B/checkpoints")}"
[ -n "$WARM" ] && [ -e "$WARM" ] || { echo "❌ warmstart 체크포인트 없음. STAGE1 먼저 또는 IC_WARMSTART 지정."; exit 1; }
echo "[warmstart] $WARM"

export IC_ADAM8BIT=1
export IC_WARMSTART="$WARM"
export IC_PERC=1 IC_PERC_LAM="${IC_PERC_LAM:-0.3}" IC_PERC_NF="${IC_PERC_NF:-2}" IC_PERC_TGATE=0.3 IC_PERC_WARMUP=500
[ "${IC_PERC_NF:-2}" -ge 8 ] 2>/dev/null && export IC_PERC_DECODE_CHUNK=2   # nf16이면 청크 decode
if [ "${IC_IDM:-0}" = "1" ]; then
  export IC_LIDM2=1 IC_LIDM2_LAM="${IC_LIDM2_LAM:-0.5}" IC_LIDM2_TGATE=0.3 IC_LIDM2_WARMUP=500
  echo "[idm] IC_LIDM2 λ=$IC_LIDM2_LAM (perc+idm 변형)"
fi

# 챔피언 config(perconly) — 없으면 config_1p4B.yaml 사용
CFG="$TRAIN/config_1p4B_perconly.yaml"; [ -e "$CFG" ] || CFG="$TRAIN/config_1p4B.yaml"
SEED="${IC_TRAIN_SEED:-20260820}"        # ★학습시드 (DACON 기본 20230211과 다르게)
echo "=== STAGE2 파인튜닝: $(basename "$CFG"), perc(DINO+r3d) nf=${IC_PERC_NF:-2} λ=${IC_PERC_LAM:-0.3}, eff2, 5000 step, seed=$SEED ==="
"$PY" -m torch.distributed.run --nproc_per_node=1 --master_port=18801 --max_restarts=0 \
  "$TRAIN/run_train.py" --base "$CFG" --train --devices 1 --seed "$SEED" \
  lightning.trainer.num_nodes=1 lightning.trainer.accumulate_grad_batches=2 \
  lightning.trainer.max_steps=5000 model.base_learning_rate=5e-6 \
  lightning.callbacks.model_checkpoint.params.every_n_train_steps=5000 \
  lightning.callbacks.model_checkpoint.params.save_top_k=-1
echo "=== STAGE2 완료. 이 체크포인트로 03_infer.sh 추론 ==="
