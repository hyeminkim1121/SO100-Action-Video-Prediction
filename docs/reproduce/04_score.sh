#!/usr/bin/env bash
# STAGE 4 — 채점 (제출 CSV 생성). 리더보드 제출용.
#   출력: <REPO>/outputs/submission_<TAG>.csv
# 사용:  IC_PREDS=<preds_dir> bash 04_score.sh
#        IC_PREDS=<preds_dir> IC_TAG=champion bash 04_score.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
PREDS="${IC_PREDS:-}"
[ -n "$PREDS" ] && [ -d "$PREDS" ] || { echo "❌ IC_PREDS=<추론 mp4 폴더> 를 지정하세요."; exit 1; }
TAG="${IC_TAG:-$(basename "$PREDS")}"
CSV="$REPO/outputs/submission_${TAG}.csv"; mkdir -p "$REPO/outputs"

cd "$SUBKIT"
echo "=== STAGE4 채점: $PREDS → $CSV ==="
"$PY" make_submission_csv.py --prediction-root "$PREDS" --output-csv "$CSV"
# 로컬 Action(=리더보드 Action성분) 평균 참고 (DINO/Video 60%는 리더보드로만)
"$PY" - "$CSV" <<'PYEOF'
import csv, json, sys, statistics as st
v=[json.loads(f)[0][0] for _,c,f in csv.reader(open(sys.argv[1])) if c=="Action Component"]
print(f"[참고] 전체 로컬 Action 평균 = {st.mean(v):.4f}  (DINO/Video 60%는 리더보드 제출로만 판정)")
PYEOF
echo "=== STAGE4 완료: $CSV → 리더보드 제출 ==="
