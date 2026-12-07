#!/usr/bin/env bash
# 공통 경로·환경. 모든 스테이지 스크립트가 맨 위에서 `source` 한다.
# ── DACON open/ 위치 자동 탐색 ──
#   우선순위: ① IC_DACON(env)  ② docs/reproduce/open  ③ 레포루트/open
#   상대경로 config(../../../train, ../checkpoints) 때문에 최종적으로 레포루트/open 에 있어야 하므로,
#   다른 곳에 두면 심볼릭 링크로 연결한다.
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"     # docs/reproduce/
REPO="$(cd "$HERE/../.." && pwd)"                         # 레포 루트 (train/, infer/ 위치)

# open/ 을 레포루트에 있게 만든다
if [ ! -e "$REPO/open" ]; then
  if   [ -n "${IC_DACON:-}" ] && [ -d "$IC_DACON" ]; then ln -s "$IC_DACON" "$REPO/open"; echo "[common] 심볼릭 $REPO/open → $IC_DACON"
  elif [ -d "$HERE/open" ];                          then ln -s "$HERE/open" "$REPO/open"; echo "[common] 심볼릭 $REPO/open → $HERE/open"
  fi
fi
DACON="$REPO/open"
KIT="$DACON/baseline/challenge_kit"
# ★코드는 이 패키지 안(docs/reproduce/code/)에 번들됨 → docs만으로 자립★
TRAIN="$HERE/code/train"; INFER="$HERE/code/infer"; SUBKIT="$DACON/submission_kit"
OUTD="$DACON/baseline/outputs"
PY="${IC_PY:-python}"                                    # conda env(inha) 활성화 가정. 다르면 IC_PY 지정.

# 필수 자산 점검
_need(){ [ -e "$1" ] || { echo "❌ 없음: $1  (README §준비 참고)"; exit 1; }; }
_need "$KIT"
_need "$DACON/baseline/checkpoints/backbone.ckpt"
_need "$DACON/data/eval/actions"
_need "$TRAIN/run_train.py"; _need "$INFER/run_infer.py"

export PYTHONPATH="$KIT:$KIT/src:$KIT/libs/dynamicrafter"
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python USE_TF=0 TRANSFORMERS_NO_TF=1 USE_FLAX=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# 최신 체크포인트 찾기: $1=체크포인트 디렉토리
latest_ckpt(){ ls -t "$1"/epoch=*-step=*.ckpt 2>/dev/null | head -1; }
