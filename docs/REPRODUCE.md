# 재현 가이드 — Action-Conditioned Video Generation (DynamiCrafter 1.4B)

DACON 챌린지킷 위에 **①action-conditioning 추가 ②학습 손실 추가(perceptual/IDM) ③FreeAction CFG 추론**을
얹은 전체 파이프라인을 다른 워크스테이션에서 처음부터 재현하는 문서.

> **레퍼런스 결과(챔피언)**: perc-only · nf2 · eff2 · 80k warmstart · 10k샘플(5000 step) · cfg2.0 → 리더보드 **0.1713**

---

## 0. 큰 그림

```
DACON 챌린지킷 (baseline, 11M 소형 모델)          ← 주최측 제공
        │
        │ 우리가 얹은 것:
        ├─ ① DynamiCrafter 1.4B 백본을 action-conditioned로 개조
        │     (action_embed 신설 + delta채널 6→12 + zero-init + fs=24)
        ├─ ② 학습 손실 추가 (env 토글)
        │     · perceptual: 공개 DINOv2 + r3d_18 (feature 거리)
        │     · IDM: 자체 IDMv2 (역동역학 액션 일치)
        └─ ③ 추론 시 FreeAction CFG (액션 전용 guidance 증폭)
```

핵심 설계 원칙: **원본 챌린지킷 파일은 수정하지 않고 "패치(monkeypatch)"로 감싼다.**
→ `run_train.py` / `run_infer.py` 가 진입점이고, 나머지 `patch_*.py` 를 실행시 주입한다.

---

## 0.5 GitHub 설정 & 디렉토리 구조 (다른 워크스테이션 세팅)

### 무엇이 어디서 오나 (포크 대상 구분)
```
· DACON 챌린지킷·데이터 (open/) = ★DACON 대회페이지 다운로드★. GitHub 아님, 포크 대상 아님.
· backbone.ckpt = ★DynamiCrafter 512 (Tencent) 순정 1.4B 가중치★. 데이콘 것 아님.
      huggingface.co/Doubiiu/DynamiCrafter_512/resolve/main/model.ckpt 를 받아 backbone.ckpt로 이름만 바꾼 것.
      (DACON 고유물은 11M 소형 baseline_diffusion.ckpt 뿐. 우리 1.4B는 순정 DynamiCrafter.)
· ★우리 코드층 (train/ infer/ scripts/ docs/)★ = 이것만 우리 GitHub 레포로 관리 → 새 머신서 clone.
```
즉 "포크/레포"는 **우리 코드**에 대한 것이고, DACON `open/` 과 `backbone.ckpt` 는 대용량이라 git 밖에 둔다.

### 디렉토리 구조 (★상대경로 고정 — 반드시 이 배치 유지★)
config·명령이 `../../../train/...`, `../checkpoints/backbone.ckpt` 같은 **상대경로**를 쓰므로 배치가 고정이다:
```
ic/                                    ← 레포 루트 (git init 여기서)
├─ train/        (git ✓)  run_train.py, patch_*.py, config_1p4B*.yaml
├─ infer/        (git ✓)  run_infer.py, patch_action_cfg.py, config_gen_*.yaml
├─ scripts/      (git ✓)  런처·오케스트레이터
├─ docs/         (git ✓)  REPRODUCE.md (이 문서)
├─ outputs/geo/idm_v2.pt  (IDM 손실용, 별도 복사 — 작음)
└─ open/         ← ★DACON 다운로드 (git ✗ = .gitignore)★
   ├─ data/
   │  ├─ train/  (8.5G, lerobot 56개 데이터셋) + so100_action_statistics.json
   │  └─ eval/   (52M, images/ + actions/ 216개)
   ├─ submission_kit/                 채점기 (action_extractor.ckpt 53M)
   └─ baseline/
      ├─ challenge_kit/               ★학습·추론 cwd★ (src/ldwma, libs/dynamicrafter, scripts/inference)
      ├─ checkpoints/backbone.ckpt    DynamiCrafter 1.4B (9.8G, git ✗)
      └─ outputs/diffusion/           학습결과 체크포인트 (생성됨, git ✗)
```

### A. GitHub 레포 만들기 (원본 머신에서 최초 1회)
```bash
cd ic/
cat > .gitignore <<'EOF'
open/
outputs/
logs/
cosmos_* vid2world/ irasim_ws/ wan2.1/ refs/ pre/ sub/ viz/
*.ckpt
*.pt
*.mp4
!outputs/geo/idm_v2.pt      # IDM만 예외 (작음; 크면 git-lfs)
EOF
git init
git add train/ infer/ scripts/ docs/ .gitignore
git commit -m "action-conditioned DynamiCrafter + perceptual/IDM losses + FreeAction CFG"
# GitHub 빈 레포 생성 후 push:
gh repo create hyeminkim1121/SO100-Action-Video-Prediction --public --source=. --push
#   (또는 수동: git remote add origin git@github.com:hyeminkim1121/SO100-Action-Video-Prediction.git && git push -u origin main)
```

### B. 새 워크스테이션에서 재현
```bash
# 1) 우리 코드 clone (레포 루트가 ic/ 가 되게)
git clone https://github.com/hyeminkim1121/SO100-Action-Video-Prediction.git ic && cd ic

# 2) DACON 패키지 배치 — 대회페이지에서 받은 open.zip 을 레포 루트에 풀어 ic/open/ 이 되게
unzip open.zip -d .                # → ic/open/{data, submission_kit, baseline}

# 3) backbone.ckpt = DynamiCrafter 512 순정 가중치 → HuggingFace에서 직접
wget https://huggingface.co/Doubiiu/DynamiCrafter_512/resolve/main/model.ckpt \
     -O open/baseline/checkpoints/backbone.ckpt      # (약 9.7G, 이름만 backbone.ckpt로)

# 4) IDM 손실 쓸 거면: idm_v2.pt → ic/outputs/geo/idm_v2.pt (원본 머신에서 복사)

# 5) 환경 구축(§1) → 스모크(§8) → 재현(§7)
```

> **DynamiCrafter 포크가 꼭 필요한가?** 아니다. 모델 *코드*는 이미 `challenge_kit/libs/dynamicrafter` 에 포함돼 있고
> 우리는 *가중치* backbone.ckpt 만 쓴다. 원본이 궁금하면 `gh repo fork Doubiiu/DynamiCrafter` (선택).

---

## 1. 환경 (conda)

**하드웨어**: RTX PRO 6000/5000 Blackwell 또는 A6000 급 (VRAM 48GB 권장). Blackwell은 CUDA 12.8 빌드 필수.

```bash
conda create -n inha python=3.11 -y
conda activate inha
```

**핵심 패키지 (실측 버전 — 정확히 맞출 것)**:
```
torch==2.7.1+cu128          # ★Blackwell은 cu128 빌드 필수 (cu121은 안 돎)
torchvision==0.22.1+cu128   # r3d_18 (Video perceptual, BSD-3)
bitsandbytes==0.50.0        # 8-bit Adam (옵티마이저 8GB 절감)
pytorch-lightning==1.9.3    # ★버전 민감 (ModelCheckpoint state_key 등)
timm==1.0.28                # DINOv2 vit_small_patch14_dinov2 (Apache-2.0)
open-clip-torch==2.22.0
transformers==4.48.3
omegaconf==2.1.1
einops==0.6.0
imageio==2.37.3             # mp4 저장 (libx264)
numpy==1.26.4
```
```bash
pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
pip install bitsandbytes==0.50.0 pytorch-lightning==1.9.3 timm==1.0.28 \
            open-clip-torch==2.22.0 transformers==4.48.3 omegaconf==2.1.1 \
            einops==0.6.0 imageio==2.37.3 imageio-ffmpeg numpy==1.26.4 pandas
```

---

## 2. 복사할 자산 (다른 워크스테이션으로)

```
open/baseline/challenge_kit/              # DACON 제공 (src/, libs/dynamicrafter/, scripts/inference/)
open/baseline/checkpoints/backbone.ckpt   # DynamiCrafter 1.4B 사전학습 (9.8GB) ★필수
open/submission_kit/                       # 채점기 (action_extractor.ckpt 포함)
open/data/train/                           # 학습 데이터 (lerobot so100) + so100_action_statistics.json
open/data/eval/                            # 평가 216개 (images/ + actions/)
outputs/geo/idm_v2.pt                       # 자체 IDM (IDM 손실 쓸 때만)

# 우리 코드 (챌린지킷 위에 얹는 패치층):
train/run_train.py            train/patch_dataset.py     train/patch_attention.py
train/patch_checkpoint.py     train/patch_perceptual.py  train/patch_lidm_v2.py
train/config_1p4B*.yaml
infer/run_infer.py            infer/patch_action_cfg.py  infer/config_gen_*.yaml
```

> `dataset_paths: auto` 는 `open/data/train/` 하위 lerobot 데이터셋을 자동 스캔한다.
> 데이터 경로가 다르면 config `data.params.root` 를 맞출 것.

---

## 3. ① Action-Conditioning 추가 (핵심 개조)

DynamiCrafter 백본은 액션 조건이 없다. 우리가 추가한 것:

### 3-1. 모델 구조 (`train/config_1p4B.yaml`)
```yaml
model:
  pretrained_checkpoint: ../checkpoints/backbone.ckpt   # 1.4B 백본에서 시작
  base_learning_rate: 1e-5                               # 1.4B FT는 낮게 (맨바닥 1e-4보다)
  params:
    use_ema: True            # ⚠️ backbone엔 model_ema 없음 → 로드 후 LitEma 재생성
    fps_condition_type: "fps"
    unet_config:
      params:
        action_conditioned: True    # ★액션 조건 활성화
        action_dims: 12             # ★절대6 + delta6 = 12
        fs_condition: true          # fps_embedding 사용 (baseline은 false)
  data:
    traj_len: 16                # 16프레임 (conditioning 프레임 0 포함)
    normalize_actions: True     # so100_action_statistics.json로 표준화
    fps: 24                     # ★★중요: baseline fps=6이 학습 망침 (아래 설명)
```

**신설되는 파라미터**: `action_embed.{0,2}.{weight,bias}` + `null_action_emb` (그 외는 백본 그대로).

### 3-2. delta 채널 6→12 (`train/patch_dataset.py`)
액션은 6차원(관절)인데 모델은 12차원을 받는다. **학습·추론이 동일 함수를 써야** 조용한 붕괴를 막는다:
```python
def add_delta_channels(act):        # (...,T,6) -> (...,T,12)
    delta = act - act[..., :1, :]   # a_t - a_0 (초기프레임 대비 변화량)
    return torch.cat([act, delta], dim=-1)
```

### 3-3. action_embed **zero-init** (`train/run_train.py:zero_init_action_embed`)
```
action_embed[-1].weight/bias = 0  →  0스텝에 emb=time_emb = 순정 DynamiCrafter와 완전 동일
```
없으면 랜덤 action_embed가 **첫 스텝에 1.4B 사전학습을 파괴**한다. (warmstart/fromscratch 시엔 생략)

### 3-4. ⚠️ fs=24 함정 (반드시)
```
DynamiCrafter fps_embedding: fs=6="프레임당 큰 움직임", fs=24="작은 움직임"
우리 데이터는 6fps지만 프레임당 ~1.45도 = 거의 정지 → 고fps에 가까움
→ 학습·추론 모두 fs=24 로 조건. (baseline이 실제fps=6 쓰는 게 학습 망침)
→ 추론에서 IC_TRAIN_FS=24 로 맞춤 (mp4 컨테이너 fps=6과는 분리)
```

---

## 4. ② 학습 손실 추가 (env 토글)

`run_train.py` 가 실행 시 env를 읽어 손실을 주입한다(원본 미수정). **적용 순서**:
```
seed_everything → patch_attention(SDPA) → patch_dataset(delta) → patch_checkpoint
→ get_model(1.4B 로드) → [IC_LIDM2] → [IC_PERC] → warmstart/zero-init → trainer.fit
```

### 환경변수 레퍼런스

| 목적 | 환경변수 | 기본 | 설명 |
|---|---|---|---|
| **8bit Adam** | `IC_ADAM8BIT=1` | off | 옵티마이저 11GB→3GB (perceptual 공간 확보) |
| **clean 데이터** | `IC_SKIP_DATASETS="a,b,.."` | 없음 | 데이터셋 6개 비파괴 스킵 (아래 목록) |
| **Perceptual** | `IC_PERC=1` | off | DINO+Video feature 거리 손실 |
| | `IC_PERC_LAM=0.5` | 1.0 | 손실 가중치 λ |
| | `IC_PERC_NF=2` | 4 | perceptual에 쓰는 프레임 수 (nf) |
| | `IC_PERC_TGATE=0.3` | 0.3 | t<0.3에서만 (x̂₀ 신뢰구간) |
| | `IC_PERC_WARMUP=500` | 500 | λ 선형 램프업 스텝 |
| | `IC_PERC_DECODE_CHUNK=2` | 없음 | nf16일 때 VAE decode 청크 (nf2는 불필요) |
| **IDM 손실** | `IC_LIDM2=1` | off | 자체 IDMv2 역동역학 손실 |
| | `IC_LIDM2_LAM=0.5` | 0.3 | λ |
| | `IC_LIDM2_TGATE=0.3` | 0.3 | t<0.3 게이팅 |
| | `IC_LIDM2_WARMUP=500` | 500 | 램프업 |
| **웜스타트** | `IC_WARMSTART=<ckpt>` | 없음 | 80k 등에서 가중치 로드 (zero-init 생략, 새 옵티마이저) |
| **맨바닥** | `IC_FROMSCRATCH=1` | off | UNet 랜덤init (VAE/CLIP만 로드) |

**clean 스킵 6개** (화면전체 움직임 = eval과 카테고리 다름):
```
Chojins/chess_game_001_blue_stereo, Chojins/chess_game_001_red_stereo,
Chojins/chess_game_009_white, bensprenger/chess_game_001_blue_stereo,
Chojins/chess_game_000_white_red, lirislab/guess_who_so100
```

**손실 상세**:

- **Perceptual = DINO + r3d** (`patch_perceptual.py`) — 핵심 승부수:
  - **DINO**: `timm.create_model("vit_small_patch14_dinov2.lvd142m", pretrained=True)` (Apache-2.0)
  - **Video(r3d)**: `torchvision.models.video.r3d_18(weights=R3D_18_Weights.DEFAULT)` (BSD-3)
  - **흐름**: 저노이즈(t<0.3)에서 x̂₀(latent) 복원 → nf프레임 **미분 decode**(청크+gradient checkpointing) → DINO + r3d feature 추출 → **GT 프레임 feature와 L1 거리** → λ(warmup 선형램프)로 확산손실에 더함.
  - **추출기는 얼림(no grad), 생성기 UNet만 업데이트.** nf16도 청크 decode로 48GB 안.
  - ⚠️ **채점기가 쓰는 DINOv2/r3d_18과 ★같은 공개모델★을 독립 로드** = "train-to-the-metric"이지만 공개모델·자체구현이라 규정 clean (데이콘 2026-08-03 승인).

- **IDM** (`patch_lidm_v2.py`): x̂₀(latent) → IDMv2(latent 3D-CNN + GRU) → 6-dim 절대액션 → 주어진 액션과 L1. **decode 불필요**(latent 직접), UNet만 업데이트(IDM 얼림). `outputs/geo/idm_v2.pt` 필요. **자체 IDM = 규정 clean.**

### 학습 실행 (예: Run1세팅 + clean + perc nf2)
```bash
cd open/baseline/challenge_kit
export PYTHONPATH="$PWD:$PWD/src:$PWD/libs/dynamicrafter"
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python USE_TF=0 USE_FLAX=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export IC_ADAM8BIT=1
export IC_SKIP_DATASETS="Chojins/chess_game_001_blue_stereo,...(6개)"
export IC_PERC=1 IC_PERC_LAM=0.5 IC_PERC_NF=2 IC_PERC_TGATE=0.3 IC_PERC_WARMUP=500
# +IDM 원하면: export IC_LIDM2=1 IC_LIDM2_LAM=0.5

python -m torch.distributed.run --nproc_per_node=1 --master_port=18820 --max_restarts=0 \
  ../../../train/run_train.py --base ../../../train/config_1p4B_clean.yaml --train --devices 1 \
  lightning.trainer.num_nodes=1 \
  lightning.trainer.accumulate_grad_batches=2 \        # ★유효배치2 = Run1 세팅
  lightning.trainer.max_steps=20000 \
  model.base_learning_rate=1e-5 \
  lightning.callbacks.model_checkpoint.params.every_n_train_steps=5000 \
  lightning.callbacks.model_checkpoint.params.save_top_k=-1 \
  lightning.callbacks.resume_checkpoint.params.every_n_train_steps=4000
```
> **유효배치(eff)** = `batch_size(1) × accumulate_grad_batches`. Run1=eff2. ds02는 accumulate=16(eff16).
> `max_steps`는 옵티마이저 스텝. eff2에서 5000 step = 10k 샘플(=우리 sweet spot).

---

## 5. ③ 추론 + FreeAction CFG

`infer/run_infer.py` 가 원본 `generate_baseline_videos.py` 를 감싼다. 하는 일:
1. **액션 6→12** (`patch_dataset.add_delta_channels`, 학습과 동일 함수)
2. **fs=24** 주입 (`IC_TRAIN_FS`, mp4 컨테이너 fps와 분리)
3. **SDPA 어텐션** (원본 대비 수치동등, 2.4배 빠름)
4. **FreeAction CFG** (`patch_action_cfg.py`, 아래)

### FreeAction CFG (`IC_ACTION_CFG=s`)
```
표준 CFG는 이미지+액션 둘 다 null (joint) → 액션 전용 아님.
FreeAction: uncond 분기에서 ★액션만 null★(이미지는 유지)
  → 이미지 guidance는 상쇄, ★액션 효과만 s배 증폭★
s=1.0(기본): 원본과 수치 동일 (안전). s>1.0: cond/uncond 2회 forward (추론 2배).
검증: s=1.5>1.0 개선, s=2.0이 표준 채택.
```

### 추론 실행 (챔피언과 동일 조건)
```bash
cd open/baseline/challenge_kit
export PYTHONPATH="$PWD:$PWD/src:$PWD/libs/dynamicrafter"
export IC_TRAIN_FS=24 IC_ACTION_CFG=2.0        # ★FreeAction cfg=2.0
python ../../../infer/run_infer.py \
  --config ../../../infer/config_gen_champion.yaml \    # 체크포인트 지정 config
  --prediction-root ../outputs/preds_xxx --seed 0
# → 216개 mp4 생성 (~71분/PRO5000, ~43분/PRO6000)
```
> gen config는 `config_gen_champion.yaml` 처럼 `act_cond_unet_checkpoint:` 만 학습결과로 바꾼 것.
> `model_config_file: ../../../train/config_1p4B.yaml` (아키텍처).

**(선택) per-sample 결정적 시딩** `IC_PERSAMPLE_SEED=1`: 각 샘플 노이즈를 `(seed, sample_id)`로 시드
→ 생성 순서 무관(subset 튜닝용). 표준 재현엔 불필요(글로벌 시딩이 기본).

---

## 6. ④ 채점 (제출 CSV)

```bash
cd open/submission_kit
python make_submission_csv.py \
  --prediction-root ../baseline/outputs/preds_xxx \
  --output-csv ../../outputs/submission_xxx.csv
# → DINO/Video feature + Action Component per-sample. 리더보드 제출용.
```
- **Action Component** = mean|action_extractor(생성16프레임) − 주어진eval액션|. eval 액션이 입력이라 **로컬=리더보드 동일**.
- **DINO/Video** = feature 저장(GT 숨김) → 거리는 리더보드만 계산. **로컬로 판정 불가**(중요).
- Score = 0.3·DINO + 0.3·Video + 0.4·Action (낮을수록 좋음).

---

## 7. 전체 재현 — 복사용 상세 명령 (Run1 → 파인튜닝 → CFG)

모든 학습·추론은 **cwd = `open/baseline/challenge_kit`** 에서. 공통 export를 먼저:
```bash
cd open/baseline/challenge_kit
export PYTHONPATH="$PWD:$PWD/src:$PWD/libs/dynamicrafter"
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python USE_TF=0 TRANSFORMERS_NO_TF=1 USE_FLAX=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
TRAIN=../../../train ; INFER=../../../infer   # 상대경로 별칭
```

### STAGE 1 — Run1 베이스 학습 (action-conditioned FT, 손실 없음)
> DynamiCrafter 1.4B(backbone)를 action-conditioned로 풀FT. **80k가 정점**(0.2021). 여기엔 perceptual/idm 없음.
```bash
export IC_ADAM8BIT=1                       # (선택) 메모리 절감. 베이스는 손실 없어 없어도 됨
python -m torch.distributed.run --nproc_per_node=1 --master_port=18800 --max_restarts=0 \
  $TRAIN/run_train.py --base $TRAIN/config_1p4B.yaml --train --devices 1 \
  lightning.trainer.num_nodes=1 \
  lightning.trainer.accumulate_grad_batches=2 \      # ★eff2 = Run1
  lightning.trainer.max_steps=80000 \
  model.base_learning_rate=1e-5
# → outputs/diffusion/inha_action_diffusion_1p4B/checkpoints/ 에 체크포인트
#   (backbone부터 fresh, action_embed zero-init 자동)
```

### STAGE 2 — Run1이후 파인튜닝 = 챔피언 (80k warmstart + DINO/r3d perceptual)
> STAGE1의 80k에서 **warmstart** → perceptual(DINO+r3d, nf2)만 5000 step. **10k샘플 = sweet spot → 0.1713.**
```bash
export IC_WARMSTART=../outputs/diffusion/inha_action_diffusion_1p4B/checkpoints/<80k>.ckpt
export IC_ADAM8BIT=1
export IC_PERC=1 IC_PERC_LAM=0.3 IC_PERC_NF=2 IC_PERC_TGATE=0.3 IC_PERC_WARMUP=500   # ★DINO+r3d
# (idm 없음: IC_LIDM2 미설정)
python -m torch.distributed.run --nproc_per_node=1 --master_port=18801 --max_restarts=0 \
  $TRAIN/run_train.py --base $TRAIN/config_1p4B.yaml --train --devices 1 \
  lightning.trainer.num_nodes=1 \
  lightning.trainer.accumulate_grad_batches=2 \      # ★eff2
  lightning.trainer.max_steps=5000 \                 # ★5000 step = 10k샘플 = sweet spot
  model.base_learning_rate=5e-6 \                    # FT는 베이스(1e-5)보다 낮게
  lightning.callbacks.model_checkpoint.params.every_n_train_steps=5000
# → 챔피언 체크포인트. (nf16 원하면 IC_PERC_NF=16 IC_PERC_DECODE_CHUNK=2)
```

**변형 — +IDM (resume10k 계열)**: 위 STAGE2에 아래만 추가하면 perc+idm.
```bash
export IC_LIDM2=1 IC_LIDM2_LAM=0.5 IC_LIDM2_TGATE=0.3 IC_LIDM2_WARMUP=500   # idm_v2.pt 필요
```

### STAGE 3 — 추론 + FreeAction CFG
> 챔피언 체크포인트를 gen config로 지정. **cfg=2.0**, fs=24, seed 0, 글로벌 시딩(기본).
```bash
# gen config: config_gen_champion.yaml 의 act_cond_unet_checkpoint: 를 STAGE2 결과로 바꿔둠
export IC_TRAIN_FS=24 IC_ACTION_CFG=2.0            # ★FreeAction cfg=2.0
python $INFER/run_infer.py \
  --config $INFER/config_gen_champion.yaml \
  --prediction-root ../outputs/preds_champion --seed 0
# → 216개 mp4 (~71분/PRO5000)
```
**(선택) cfg 스윕** — cfg만 바꿔 여러 벌 생성 후 리더보드로 Total 최적 선택:
```bash
for CFG in 1.5 2.0 2.5 3.0; do
  export IC_ACTION_CFG=$CFG
  python $INFER/run_infer.py --config $INFER/config_gen_champion.yaml \
    --prediction-root ../outputs/preds_cfg${CFG} --seed 0
  # 각각 STAGE4로 CSV → 제출 → Total 비교 (DINO/Video 60%는 리더보드로만 판정 가능)
done
```

### STAGE 4 — 채점 (제출 CSV)
```bash
cd ../../submission_kit          # = open/submission_kit
python make_submission_csv.py \
  --prediction-root ../baseline/outputs/preds_champion \
  --output-csv ../../outputs/submission_champion.csv
# → 리더보드 제출 → 0.1713
```

---

## 8. 검증 (스모크 테스트)

발사 전 max_steps=2로 조합 확인 (backbone 로드·손실 적용·데이터 스킵):
```bash
# 위 학습 명령에서 max_steps=2 로만 바꿔 실행 → 아래가 다 뜨면 정상:
[perceptual] 패치완료 lam=0.5 nf=2 warmup=500        # perc 적용
[dataset] ★블록리스트 6개 데이터셋 스킵: 10544→8683   # clean 적용
>>> Loaded weights from pretrained checkpoint: backbone.ckpt   # 1.4B 로드
[adam8bit] torch.optim.AdamW → bnb.AdamW8bit          # 8bit adam
Epoch 0: ... loss=0.19 ... train/loss_perc_step=0.28  # 손실 정상
```

### 흔한 함정
- **6차원 shape 에러**: run_infer 안 감싸고 원본 실행 → action_embed(12)에 6dim. 반드시 래퍼 사용.
- **랜덤 액션 노이즈**: zero-init 누락 → 첫 스텝에 사전학습 파괴. warmstart/fromscratch 아니면 zero-init 필수.
- **fps=6 학습붕괴**: fs=24로 override 안 하면 움직임 프리셋 어긋남 (조용한 성능붕괴).
- **PYTHONPATH 누락**: `$KIT` 루트 없으면 `ModuleNotFoundError: scripts`. `$KIT:$KIT/src:$KIT/libs/dynamicrafter` 셋 다.
- **ModelCheckpoint 충돌**: 두 콜백의 every_n_train_steps가 같으면 즉사. 반드시 다르게.

---

## 부록 A. 검증된 결과 (같은 코드로 재현 시 기대값, 리더보드 Total)

| 레시피 | 조건 | Total |
|---|---|---|
| perconly5000 🏆 | 80k FT + perc(nf2) + eff2 + 10k샘플 + cfg2.0 | **0.1713** |
| percnf16 5000 | 위에서 nf16만 | 0.1719 |
| resume10k | 80k FT + perc+idm + 10k샘플 | 0.1736 |
| base80k | FT 없음 + cfg2.0 | 0.1856 |
| ft20k | perc+idm + 20k샘플 | 0.1954 |
| Run1 80k | 베이스만 (no cfg) | 0.2021 |

> **sweet spot = 10k 샘플(eff2 5000 step)**. 넘으면 악화. idm/nf16/장기학습은 챔피언 못 넘음.
