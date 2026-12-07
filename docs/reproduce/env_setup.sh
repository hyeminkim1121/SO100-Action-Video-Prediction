#!/usr/bin/env bash
# 환경 구축 (conda inha). 최초 1회.
set -e
conda create -n inha python=3.11 -y || true
echo ">>> conda activate inha 후 아래 pip 실행 (또는 이 스크립트를 activate 상태에서)"
PY="${IC_PY:-python}"
# ★Blackwell GPU는 cu128 빌드 필수
"$PY" -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
"$PY" -m pip install \
  bitsandbytes==0.50.0 pytorch-lightning==1.9.3 timm==1.0.28 \
  open-clip-torch==2.22.0 transformers==4.48.3 omegaconf==2.1.1 \
  einops==0.6.0 imageio==2.37.3 imageio-ffmpeg numpy==1.26.4 pandas
echo "✓ 환경 준비 완료. (challenge_kit 자체 의존성은 open/baseline/baseline.ipynb 참고)"
