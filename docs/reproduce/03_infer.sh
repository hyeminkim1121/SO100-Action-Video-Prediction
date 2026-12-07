#!/usr/bin/env bash
# STAGE 3 — 추론 + FreeAction CFG. 216개 mp4 생성.
#   글로벌 시딩(기본), fs=24. cfg=2.0 채택(액션 전용 guidance 증폭).
#   출력: open/baseline/outputs/preds_<TAG>/
# 사용:  bash 03_infer.sh                          (챔피언 최신 ckpt, cfg2.0)
#        IC_CKPT=<ckpt> IC_CFG=2.5 IC_TAG=x bash 03_infer.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
cd "$KIT"

CKPT="${IC_CKPT:-$(latest_ckpt "$OUTD/diffusion/inha_perconly_1p4B/checkpoints")}"
[ -n "$CKPT" ] && [ -e "$CKPT" ] || { echo "❌ 추론할 체크포인트 없음. STAGE2 먼저 또는 IC_CKPT 지정."; exit 1; }
CFG="${IC_CFG:-2.0}"; SEED="${IC_SEED:-0}"; TAG="${IC_TAG:-champion}"
OUT="$OUTD/preds_${TAG}_cfg${CFG}"

# 지정 체크포인트로 gen config 생성 (템플릿에서 checkpoint + model_config_file 절대경로화)
GENCFG="$INFER/_gen_tmp_${TAG}.yaml"
"$PY" - "$CKPT" "$GENCFG" "$INFER/config_gen_champion.yaml" "$TRAIN/config_1p4B.yaml" <<'PYEOF'
import sys, re
ckpt, out, tmpl, mcfg = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
txt = open(tmpl).read()
txt = re.sub(r'act_cond_unet_checkpoint:.*', f'act_cond_unet_checkpoint: {ckpt}', txt)
txt = re.sub(r'model_config_file:.*',        f'model_config_file: {mcfg}', txt)   # 번들 코드 절대경로
open(out, 'w').write(txt); print(f"[gen config] {out}\n  ckpt={ckpt}\n  model_config={mcfg}")
PYEOF

export IC_TRAIN_FS=24 IC_ACTION_CFG="$CFG"
echo "=== STAGE3 추론: ckpt=$(basename "$CKPT"), cfg=$CFG, seed=$SEED → 216개 ==="
rm -rf "$OUT"; mkdir -p "$OUT"
"$PY" "$INFER/run_infer.py" --config "$GENCFG" --prediction-root "$OUT" --seed "$SEED"
echo "=== STAGE3 완료: $(ls "$OUT"/*.mp4 2>/dev/null | wc -l)/216 mp4 → $OUT ==="
echo "    다음: IC_PREDS=$OUT bash 04_score.sh"
