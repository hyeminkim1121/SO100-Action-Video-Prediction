# 계보와 대조 — 공식 DynamiCrafter / AVID / 데이콘 / 우리

작성 2026-07-17. 근거는 전부 실물 대조(코드 clone + config diff + 체크포인트 텐서 검사)이며,
추측인 곳은 "추측"이라고 명시했다.

---

## 0. 한 줄 요약

```
공식 DynamiCrafter (Tencent)  =  이미지+★텍스트★ → 영상.  액션 개념 ★없음★.  1.4B UNet.
        │  fork + 액션 조건화 추가
        ▼
AVID (Microsoft Research, arXiv 2410.12822)  =  DynamiCrafter + 액션.  RT1 로봇 데이터로 검증.
        │  fork + 데이터로더 교체 (RT1/TF → LeRobot SO-100) + ★축소★
        ▼
데이콘 챌린지 킷  =  AVID 코드 그대로 + 11M 축소 베이스라인
        │  축소를 되돌림 + 우리 개선
        ▼
우리 Run 1  =  AVID 의 "Action-Conditioned Finetuning (1.4B)" ★재현★ + delta 액션 + zero-init
```

**AVID 논문 Table 2 에서 "Action-Conditioned Finetuning (1.4B)" 이 최강 베이스라인이다**
(Action Err 1.297 / FID 2.965 / SSIM 0.852 / LPIPS 0.134 / PSNR 25.6 — 거의 전 지표 1위).
**우리 Run 1 이 바로 그것이다.**

---

## 1. 계보의 증거

추측이 아니라 실물로 확인했다.

| 증거 | 내용 |
|---|---|
| **패키지 이름** | AVID `latent_diffusion/src/★ldwma★/` ≡ 데이콘 `challenge_kit/src/★ldwma★/` |
| **import 잔재** | 데이콘 `openaimodel3d.py` 의 유일한 로직 변경: `from ★avid_utils★.helpers import prob_mask_like` → `from video_utils.helpers import ...` |
| **학습 스크립트** | AVID `scripts/train_diffusion.py` ≡ 데이콘 것과 **바이트 단위 동일** |
| **백본** | 둘 다 `huggingface.co/Doubiiu/DynamiCrafter_512/resolve/main/model.ckpt` |
| **`action_dims` 기본값 7** | SO-100 은 6-DOF 인데 코드 기본값이 7 = RT1 의 EE(6)+gripper(1) |
| **`add_act_time_emb`** | AVID 논문: *"For Procgen and RT1, we **concatenate** and **add** the action embeddings with the time step embeddings **respectively**"* → 플래그 이름 그대로. RT1(로봇) = **add**. |
| **라이브러리 diff** | 데이콘 vs AVID 의 `lvdm/` : `attention.py`·`ddim.py` **완전 동일**, 나머지는 wandb→CSVLogger 호환 + pudb 제거뿐 |

---

## 2. 코드 계층 대조 (AST 구조 비교)

| 파일 | 공식 DC | AVID | 데이콘 | 판정 |
|---|---|---|---|---|
| `modules/attention.py` | 9 클래스 | 9 | 9 | **셋 다 완전 동일**. `image_cross_attention`(`to_k_ip`/`to_v_ip`) 포함 전부 원본 |
| `modules/networks/openaimodel3d.py` | 7 클래스 | **9** | 9 | AVID 가 `DownsampleToSize`/`UpsampleToSize` 추가 + `UNetModel` 안에 `action_embed`/`null_action_emb` |
| `models/samplers/ddim.py` | — | ≡ 데이콘 | ≡ AVID | 동일 |
| `modules/encoders/resampler.py` | ≡ AVID | — | — | 공식과 완전 동일 |
| `scripts/train_diffusion.py` | (없음) | ≡ 데이콘 | ≡ AVID | 바이트 동일 |

**→ 어텐션 블록·VAE·CLIP·Resampler 는 공식 DynamiCrafter 원본 그대로다.**
AVID 가 더한 것은 액션 조건화뿐이고, 데이콘은 그것마저 손대지 않았다.

---

## 3. config 4자 대조

| 항목 | 공식 DC | AVID | 데이콘 | **우리** | 비고 |
|---|---|---|---|---|---|
| **── UNet 아키텍처 ──** |
| `model_channels` | 320 | 320 | **32** | **320** | 데이콘만 1/10 |
| `channel_mult` | [1,2,4,4] | [1,2,4,4] | **[1,2,3]** | **[1,2,4,4]** | |
| `attention_resolutions` | [4,2,1] | [4,2,1] | **[4,2]** | **[4,2,1]** | 데이콘은 ds=1 누락 |
| `num_head_channels` | 64 | 64 | **16** | **64** | |
| `use_scale_shift_norm` | (생략=False) | (생략=False) | **True** | **False** | 데이콘이 틀림. True 면 `emb_layers` 2배 → 44개 shape 불일치 |
| `in_channels` | 8 | 8 | 8 | 8 | 4 노이즈 + 4 이미지 (VDG) |
| `temporal_length` | 16 | 16 | 16 | 16 | |
| `context_dim` | 1024 | 1024 | 1024 | 1024 | |
| `image_cross_attention` | True | True | True | True | |
| `addition_attention` | True | True | True | True | |
| **── fs 조건 ──** |
| `fs_condition` | **True** | **True** | **False** | **True** | ★데이콘이 꺼둠★ |
| `default_fs` | **24** | 10 | 10 | 10 | fs 를 항상 명시하므로 **죽은 값** |
| `data fps` (모델이 보는 fs) | — | **24** | (미사용) | **24** | ★아래 4절★ |
| **── 액션 (공식엔 없음) ──** |
| `action_conditioned` | — | True | True | True | |
| `action_dims` | — | 7 (EE delta) | 6 (관절각) | **12** (관절각+delta) | ★우리 개선★ |
| `add_act_time_emb` | — | **True** | (미설정=False) | **True** | ★1.4B 로드의 열쇠★ |
| `action_dropout_prob` | — | 0.0 | 0.0 | **0.1** | 우리 선택 |
| **── 확산 ──** |
| `parameterization` | v | v | v | v | |
| `rescale_betas_zero_snr` | True | True | True | True | |
| `perframe_ae` | True | True | True | True | **시간압축 0 → 16프레임 ↔ latent 16칸 1:1** |
| `use_ema` | **False** | True | True | True | ★`backbone.ckpt` 에 `model_ema` 0개인 이유★ |
| **── 학습 ──** |
| `base_learning_rate` | — | 2e-5 | 1e-4 | **1e-5** | 배치 보정 |
| `linear_warmup_steps` | — | 500 | 250 | **500** | AVID 에 맞춤 |
| `only_reload_modules` | — | **없음(=전부 로드)** | UNet 제외 | +`model.diffusion_model` | ★아래 5절★ |
| `save_only_unet` | — | **없음** | True | True | ★데이콘이 추가. resume 를 깨뜨림★ |
| `batch_size` × `accum` | — | 8×2=**16** | 1×2 | 1×2=**2** | VRAM 강제 |
| `precision` | — | 16 | 16 | **bf16** | |
| `max_steps` | — | 500,000 | 100,000 | 100,000 | |
| **총 샘플** | — | **8,000,000** | — | **200,000** | ★40배 차이★ |

---

## 4. 데이콘이 AVID 에서 바꾼 것 = 우리가 되돌린 것

### (a) 1.4B 를 두 겹으로 차단

```yaml
# 잠금 1
only_reload_modules: ["first_stage_model","cond_stage_model","embedder","image_proj_model"]
#                     ↑ UNet 만 빠짐. AVID 엔 이 키가 ★아예 없어서 전부 로드★된다.

# 잠금 2
add_act_time_emb 미설정  →  코드 기본값 False
#   False: action_embed → embed_dim//2,  time_embed_dim = embed_dim//2 (=640)
#          emb = cat([time_emb, act_emb])
#   True : action_embed → embed_dim,     time_embed_dim = embed_dim (=1280)
#          emb = time_emb + act_emb
#   → False 면 time_embed 출력이 640 이라 사전학습(1280)이 ★shape 불일치로 로드 불가★
```
**둘 중 하나만 고치면 안 된다.** 잠금1만 풀면 shape 에러, 잠금2만 켜면 UNet 이 안 온다.

⚠️ **이건 함정이 아니다.** `add_act_time_emb: False`(=concat)는 맨바닥 11M 학습엔 오히려 합리적이다
(두 신호를 분리해서 유지). 사전학습을 쓰려는 순간에만 문제가 된다.
"베이스라인 = 참가자가 개선할 최소 출발점"이라는 정의에 충실한 설정이다.

### (b) fs 를 꺼버림 → 값이 방치됨 ★가장 미묘한 것★

```
공식 DynamiCrafter :  default_fs: ★24★          "이 모델의 네이티브 동작점은 24"
AVID  rtx.py:84    :  fps: int = ★24★           RT1 이 실제 3fps 여도 24 를 넘김
데이콘             :  fs_condition: ★false★     → fps_embedding 모듈이 ★생성조차 안 됨★
                       lerobot_so100.py:346  fps = 진짜 fps(6)  → ★모델이 버리므로 무해했음★
우리               :  fs_condition: true 로 켬  → ★죽어있던 6 이 살아나 모델을 망침★
```

**"데이콘이 6으로 낮춘 것"이 아니다. 데이콘은 이 기능을 껐고, 6은 아무도 안 본 유물이었다.**
우리가 켜면서 비로소 살아났다.

**fs 의 의미** (`openaimodel3d.py:756-760`):
```python
fs_emb   = timestep_embedding(fs, model_channels)
fs_embed = self.fps_embedding(fs_emb)
emb = emb + fs_embed          # ← time_emb, act_emb 와 ★같은 AdaGN 배관★
```
= "이 영상은 초당 몇 프레임인가" → 모델이 **프레임당 움직임 크기**를 정한다.
```
fs 낮음(6)  → "프레임 간격이 크다" → ★크게 움직여야지★ → 물체 지어냄, f5부터 붕괴
fs 높음(24) → "프레임 간격이 촘촘" → ★조금만 움직이자★ → 안정
```
우리 데이터는 6fps 지만 **프레임당 1.45도 = 시각적으로 거의 정지** → 고fps 영상처럼 보인다.

**실측** (학습 전 스윕, train 6클립, DINO+Video 합):
| fs | 합 | |
|---|---|---|
| 6 (데이콘 유물) | **0.4386** | 붕괴 |
| 24 (**AVID/공식**) | **0.3463** | 21% 개선 |
| 32 / 48 / 100 | 0.3391 / 0.3379 / 0.3350 | 24 와의 차이는 **노이즈 바닥(~0.03) 안** → 구분 불가 |

→ **24 채택.** 임의로 벗어날 근거가 없다.

### (c) `save_only_unet: True` 추가 → resume 파괴

AVID 엔 이 키가 없다. 데이콘이 추가했고, `on_save_checkpoint` 가 `model*` 로 시작하는 키만 남기는데
PL 의 복구 경로는 **strict 로드**라 `betas`/`first_stage_model`/... 이 없어서 터진다.
→ 실측으로 확인(스모크 C8). **`patch_checkpoint.py` 로 우회.**

---

## 5. 우리가 AVID 를 벗어난 곳 (전부 의도적)

| # | 항목 | AVID | 우리 | 근거 |
|---|---|---|---|---|
| 1 | **`zero-init action_embed`** | **랜덤** | **0** | ⚠️ **최대 이탈.** ControlNet/AdaLN-Zero 표준. 0스텝 = 순정 DynamiCrafter (실측 `|액션 유무 차이| = 0.00e+00`). AVID 는 8M 샘플로 초기 교란을 회복하지만 **우리는 200k 라 회복 여유가 없다**. 이론 근거이지 논문 근거가 아님. |
| 2 | **`action_dims: 12`** | 7 (EE delta) | 12 (관절각 6 + delta 6) | **AVID 의 EE 는 이미 캘리브레이션 불변**. 우리 관절각은 아니다 — 측정: `wrist_roll` 데이터셋간 47.1도 vs 실제 움직임 18.4도 = **비율 2.56 → 절대각이 노이즈**. delta 가 EE 의 대체재. 순기구학(URDF)은 외부 데이터 소지라 불가. |
| 3 | `action_dropout_prob: 0.1` | 0.0 | 0.1 | `null_action_emb` 학습 → 액션 CFG 가능. **지금 안 켜면 재학습 없이 영원히 불가.** 논문의 Action CFG 부진(3.188)은 **서로 다른 두 모델 합성**이라 단일 모델 CFG 인 우리와 무관. 비용 10%. |
| 4 | `base_learning_rate: 1e-5` | 2e-5 | 1e-5 | AVID 는 유효배치 **16**, 우리는 **2**. 선형 스케일 2.5e-6 / sqrt 스케일 7.1e-6 → **우리 1e-5 는 이미 높은 편.** 2e-5 로 올리면 위험. (`scale_lr: False` 라 자동 보정 없음 — 실측 확인) |
| 5 | `ddim_eta: 0.0` | 1.0 | 0.0 | 스윕 실측 동점(0.4383 vs 0.4386)인데 **완전 결정적** → 재현성(규정) 공짜 확보 |
| 6 | `precision: bf16` | 16 | bf16 | Blackwell 네이티브. 비디오 확산은 fp16 에서 NaN 위험(지수부 부족) |
| 7 | `benchmark: False` | True | False | 재현성. **속도 손해 없음**(고정 shape 이라 autotuner 이득 미미 — 실측 1.07초/배치로 동일) |
| 8 | `batch_size: 1`, `limit_val_batches: 0` | 8, 50 | 1, 0 | ⚠️ **VRAM 강제.** 45.7/48.9GB. `ema_scope()` 가 +5.6GB → val 은 확정 OOM |
| 9 | `only_reload_modules` 5개 | 없음(전부) | 5개 | **증명 완료: 동등.** 버려지는 13개 키(`betas`/`alphas_cumprod`/`scale_arr`...)는 config 에서 결정적으로 재계산되며 **`betas` 최대차 0.000e+00** |

### 엔지니어링 (수학을 바꾸지 않음)
`SDPA 패치`(naive attention 이 48GB 에서 OOM. 4.13→1.07초/배치. 4경로 수치 동등성 1e-7),
`patch_checkpoint`(resume 복구), `데이터셋 버그 2개`(워커 rng 중복 / val 시작점 랜덤 — AVID 의 TF 로더엔 없는 **데이콘 LeRobot 로더의 버그**),
`NaN/Attention 가드`, `config 검증기 47항목`

---

## 6. 우리가 넘을 수 없는 벽

```
AVID :  8,000,000 샘플   (7일 × 4× A100 80GB)
우리 :    200,000 샘플   (62시간 × 1× RTX PRO 5000 48GB)
                          ───────── ★40배★ ─────────
```
**AVID 의 Action Err 1.297 은 우리 상한이 아니라 그 아래 어딘가다.** config 로 못 고친다.

---

## 7. AVID 논문이 우리 관측을 재현한다

| 우리 독립 측정 | AVID Table 2 (RT1 + DynamiCrafter) |
|---|---|
| 순정 DynamiCrafter 가 정지 영상에 짐 (0.3379 vs 0.3027) | **Pretrained Base (1.4B): Action Err 4.183** — 최악 |
| 캡션 주면 나빠짐 (0.4386 → 0.4636) | **Language-Cond. FT: 3.859** — 액션 없는 것과 거의 같음 |
| 데이콘 11M 맨바닥이 0.517 | Action-Cond. Diffusion(맨바닥 145M) 1.384 > FT(1.4B) 1.297 |
| — | **Action-Cond. Finetuning (1.4B): 1.297 ← ★우리 Run 1★** |

## 8. AVID 가 우리에게 주는 경고

1. **액션 CFG 가 잘 안 됐다** (Classifier Guidance 4.182 / Action CFG 3.188).
   → 3단계 FreeAction 기대치 하향. 단 그들은 **두 모델 합성**이라 직접 비교 아님.
2. **위치는 높은 t 에서 결정된다.**
   > *"the adapter is more responsible for generating **low-frequency information, such as the positions of objects**, which is defined **early in the reverse process**"*

   → **제 L_idm 설계("t 가 작을 때만 적용")가 틀렸다.** 액션이 통제하는 게 위치인데,
     위치가 정해지는 구간을 피해서 손실을 걸려 했다. 재설계 필요.
3. **마스크가 배경/팔을 자동 분리한다.**
   > *"The mask is reduced nearer to 0 **around the robot arm**... pretrained model's predictions are predominantly used for **maintaining background textures**"*
   > *"On RT1 AVID has a **higher mask value**... because the **backgrounds in RT1 are mostly static**"*

   → **② Vidarc 마스크 손실의 근거가 논문급으로 강해짐.** 우리는 고정 카메라라 RT1 보다 더 극단적.

## 9. Run 2 재료 (AVID 레포에서 뽑아둠)

```
refs/causica/research_experiments/avid/latent_diffusion/
  src/ldwma/models/avid.py             ← 학습된 마스크 어댑터 (② 의 참조 구현)
  libs/dynamicrafter/lvdm/models/action_predictor.py  ← Action Error Ratio 모델 (① IDM 의 참조)
  configs/train/avid/avid_*.yaml       ← 어댑터 설정
  configs/train/control_net/*.yaml     ← ControlNet 비교군
```
단 논문 기준 **풀 파인튜닝(1.297) > ControlNet(1.708) > AVID(1.609)** 이므로
**우리는 이미 최선의 방법을 하고 있다.** 계산량만 더 있으면 된다.

---

## 부록 — 재현 방법

```bash
# AVID (MIT License)
git clone --depth 1 --filter=blob:none --sparse https://github.com/microsoft/causica.git
cd causica && git sparse-checkout set research_experiments/avid
# 공식 DynamiCrafter (Apache 2.0)
git clone --depth 1 https://github.com/Doubiiu/DynamiCrafter.git
```
둘 다 `refs/` 에 받아뒀다. **학습·추론 경로는 이 코드를 쓰지 않는다** — 데이콘 킷이 동일 코드이고,
규정·재현성 면에서 주최측이 아는 구조를 쓰는 게 안전하다. 참조용으로만 둔다.
