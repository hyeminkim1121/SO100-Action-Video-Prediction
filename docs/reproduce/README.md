# reproduce/ — 바로 실행 가능한 재현 스크립트 (자립형)

Run1(베이스) → Run1이후 파인튜닝(DINO/r3d perceptual, IDM) → FreeAction CFG 추론 → 채점.
상세 설명은 [`../REPRODUCE.md`](../REPRODUCE.md).

## ★자립형★ — 이 폴더(docs/)만으로 완결
```
docs/reproduce/
├─ *.sh                재현 스크립트 (common.sh + 00~04 단계)
├─ code/               ★모든 코드 번들★ (다른 코드 폴더 불필요)
│  ├─ train/           run_train.py + patch_*.py + config_1p4B*.yaml
│  ├─ infer/           run_infer.py + patch_action_cfg.py + config_gen_*.yaml
│  └─ outputs/geo/idm_v2.pt   (IDM 손실용, 번들됨)
└─ (open/)             ← DACON 데이터만 외부에서 배치 (아래 준비)
```
필요한 외부 자산은 **DACON open/ (데이터)** 와 **backbone.ckpt (DynamiCrafter 가중치)** 둘뿐.

## 준비 (한 번)
```
1) 환경:      bash env_setup.sh   (conda inha + 패키지)   ※conda activate inha 후 실행
2) DACON:     대회페이지 open.zip → 아래 중 한 곳에 풀기
              · <레포루트>/open/            (기본, 권장)
              · docs/reproduce/open/         (여기 두면 common.sh가 자동 심볼릭 링크)
              · 또는  IC_DACON=/경로/open   환경변수로 지정
3) backbone:  ★DynamiCrafter 512 순정 가중치★ (데이콘 것 아님) → HuggingFace 직접
              wget https://huggingface.co/Doubiiu/DynamiCrafter_512/resolve/main/model.ckpt \
                   -O open/baseline/checkpoints/backbone.ckpt
4) IDM 손실:  code/outputs/geo/idm_v2.pt 는 이미 번들됨 (추가 준비 불필요)
```
> 스크립트가 경로를 자동 탐색한다. conda env가 `inha`가 아니거나 python 경로가 다르면 `IC_PY=/경로/python`.

## 실행 순서
```bash
bash 00_smoke.sh                          # (권장) max_steps=2 조합 확인
bash 01_base.sh                           # Run1 베이스 80k  (IC_STEPS=100000 로 조절)
bash 02_finetune.sh                       # 챔피언 FT: 80k warmstart + DINO/r3d perc(nf2), 5000 step
IC_CFG=2.0 bash 03_infer.sh               # 추론 216개 (FreeAction cfg=2.0)
IC_PREDS=<위에서 출력된 preds폴더> bash 04_score.sh   # 제출 CSV
```

## 시드 (중요)
```
· 학습 시드: 기본 20260820  (DACON 원본 기본값 20230211과 ★다르게★ = 독립 실행)
             → IC_TRAIN_SEED=<원하는값> 으로 변경. 예) IC_TRAIN_SEED=42 bash 01_base.sh
· 추론 시드: 03_infer는 --seed 0 (글로벌 시딩, DACON 추론 기본)
```
학습 시드 변경은 데이터셔플·dropout만 바꾸는 정당한 독립 실행(추론 시드 튜닝=과적합과 다름).

## 주요 변형 (env 토글)
| 하고 싶은 것 | 명령 |
|---|---|
| 학습 시드 변경 | `IC_TRAIN_SEED=42 bash 01_base.sh` (02도 동일) |
| perc+idm 파인튜닝 | `IC_IDM=1 bash 02_finetune.sh` |
| nf16 perceptual | `IC_PERC_NF=16 bash 02_finetune.sh` |
| perc 가중치 변경 | `IC_PERC_LAM=0.5 bash 02_finetune.sh` |
| cfg 스윕 | `for c in 1.5 2 2.5 3; do IC_CFG=$c IC_TAG=c$c bash 03_infer.sh; done` |
| 특정 체크포인트 추론 | `IC_CKPT=<ckpt> bash 03_infer.sh` |

## 기대 결과 (리더보드 Total, 낮을수록 좋음)
```
챔피언(02_finetune 기본 → 03_infer cfg2.0):  0.1713   ← perc-only nf2 eff2 10k샘플
IC_IDM=1 변형(perc+idm):                      0.1736
Run1 베이스 80k(파인튜닝 없이 cfg2.0):        0.1856
```
> sweet spot = 5000 step(10k샘플). 넘으면 악화. DINO/Video 60%는 로컬 측정 불가 → cfg 선택은 리더보드로.
