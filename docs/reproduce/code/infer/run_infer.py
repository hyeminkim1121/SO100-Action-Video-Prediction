"""eval 216개 영상 생성 — 데이콘 추론 스크립트에 우리 학습 설정을 맞춰 넣는다.

원본 scripts/inference/generate_baseline_videos.py 를 수정하지 않고 감싼다.

────────────────────────────────────────────────────────────────────────
[왜 감싸야 하는가] 추론 경로가 6차원 액션을 만든다

scripts/eval/feature_csv_utils.py:131-138 build_inference_batch
    action_tensor = (action_tensor - action_mean) / action_std     # (16, 6)
    return {"act": torch.stack(actions), ...}

우리 모델은 action_dims: 12 (절대 6 + delta 6) 로 학습된다.
-> 감싸지 않으면 action_embed 의 Linear(12, 1280) 에 6차원이 들어가 shape 에러.
-> 학습을 57시간 돌린 "뒤에" 발견하게 된다.

★ 학습과 똑같은 함수(patch_dataset.add_delta_channels)를 쓴다.
  delta 정의가 train/infer 에서 조금이라도 다르면 모델은 조용히 헛것을 본다.

[SDPA] 추론에서도 어텐션 패치를 적용한다. 없으면 naive attention 이라 느리고
       (2.4배) 큰 배치에서 OOM 이다. 수치 동등성은 patch_attention.verify() 로 확인됨.

[EMA] 원본 108줄이 model.ema_scope() 를 쓴다.
      backbone.ckpt 에는 model_ema 가 0개라 순정 백본으로 추론하면 랜덤 가중치가 나온다.
      우리 학습 체크포인트에는 model_ema 가 1523개 들어 있으므로(스모크 확인) 안전하다.
      ⚠️ 학습 안 된 백본만으로 추론할 때는 --no-ema 를 쓸 것.
────────────────────────────────────────────────────────────────────────

실행 (cwd = challenge_kit):
    python <REPO>/docs/reproduce/code/infer/run_infer.py \
        --config ../../../infer/config_eval_1p4B.yaml \
        --prediction-root ../outputs/preds_1p4B
"""

from __future__ import annotations

import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "train"))

import patch_attention
import patch_dataset


def main() -> None:
    patch_attention.apply()
    if not patch_attention.verify():
        raise RuntimeError("SDPA 패치가 원본과 다른 출력을 냅니다. 추론 중단.")

    import scripts.inference.generate_baseline_videos as G

    # ── 액션 전용 CFG (FreeAction) 패치 ─────────────────────────────────
    # IC_ACTION_CFG=s (s>1) 이면 액션만 증폭. s=1.0(기본) 이면 원본과 수치 동일.
    # lvdm 이 G import 로 로드된 뒤여야 하므로 여기서 적용한다.
    import patch_action_cfg
    patch_action_cfg.apply()

    # ── 순정 백본(= 우리 0스텝) 기준선 측정용 ────────────────────────────
    # IC_BASELINE=1 이면 "학습 전 상태"를 정확히 재현한다. 함정이 둘 있다:
    #
    #  ① EMA: backbone.ckpt 에 model_ema 키가 ★0개★ 다 (공식 config 가 use_ema: False).
    #         get_model() 은 랜덤 초기값으로 LitEma 를 만들고, 원본 108줄의
    #         ema_scope() 가 그 ★랜덤 가중치를 모델에 복사★ 해버린다 -> 쓰레기 영상.
    #         ddpm3d 의 ema_scope 는 use_ema 가 False 면 no-op 이므로 그걸 끈다.
    #
    #  ② action_embed: backbone 에 없으므로 ★랜덤★ 으로 남는다 -> 액션이 노이즈로 주입됨.
    #         우리 학습은 zero-init 에서 출발하므로, 기준선도 0 이어야 ★같은 모델★ 이다.
    #         (실측: zero-init 이면 |액션 유무 차이| = 0.00e+00 = 순정 DynamiCrafter)
    if os.environ.get("IC_BASELINE"):
        original_load = G.load_diffusion_model

        def load_baseline(config_path, checkpoint_path, device):
            eval_cfg, model, sampler = original_load(config_path, checkpoint_path, device)
            model.use_ema = False                       # ① ema_scope() 를 no-op 으로
            unet = model.model.diffusion_model
            if getattr(unet, "action_conditioned", False):
                last = unet.action_embed[-1]
                torch.nn.init.zeros_(last.weight)       # ② 우리 0스텝과 동일하게
                torch.nn.init.zeros_(last.bias)
                print(f"[baseline] action_embed[-1] {tuple(last.weight.shape)} -> 0 "
                      f"| null_action_emb max={unet.null_action_emb.abs().max().item():.6f}")
            print("[baseline] ★순정 백본 모드★: use_ema=False, action_embed=0 "
                  "= 우리 학습 0스텝과 동일")
            return eval_cfg, model, sampler

        G.load_diffusion_model = load_baseline

    original_build = G.build_inference_batch

    # ★ 학습에서 모델이 본 fs 값. 반드시 config_1p4B.yaml 의 data.params.fps 와 같아야 한다.
    #   어긋나면 모델이 학습 때와 다른 "움직임 크기" 프리셋으로 그린다 (조용한 성능 붕괴).
    train_fs = int(os.environ.get("IC_TRAIN_FS", "24"))

    # ── per-sample 결정적 시딩 (IC_PERSAMPLE_SEED=1) ──────────────────────
    # 원본은 torch.manual_seed(seed)를 시작에 ★한 번만★ 건다. DDIM eta=0이라
    # 샘플당 초기노이즈 1회 draw → 노이즈가 "몇 번째로 생성되느냐"에 의존한다.
    # → 20개 subset의 노이즈 ≠ full-216의 노이즈. subset 튜닝이 무의미해짐.
    # 여기서 각 샘플 노이즈를 (base_seed, sample_id)로 결정적으로 시딩 → 순서/개수 무관.
    # build_inference_batch는 batch(배치=1)마다 호출되고 batch_ids(args[1])를 가지며
    # sampler.sample 직전에 실행 → 시딩 지점으로 적합. grid/최종 full-216에 동일 적용.
    persample = os.environ.get("IC_PERSAMPLE_SEED")
    base_seed = 0
    if "--seed" in sys.argv:
        try:
            base_seed = int(sys.argv[sys.argv.index("--seed") + 1])
        except (ValueError, IndexError):
            base_seed = 0

    def build_with_delta(*args, **kwargs):
        if persample:
            batch_ids = args[1] if len(args) > 1 else kwargs.get("sample_ids", [])
            sid = batch_ids[0]
            idx = int(sid.split("_")[-1])
            torch.manual_seed((base_seed * 1_000_003 + idx) % (2 ** 31 - 1))
        batch = original_build(*args, **kwargs)
        act = batch["act"]
        if act.shape[-1] != 6:
            raise RuntimeError(f"6차원 액션을 기대했는데 {act.shape[-1]}차원입니다.")
        batch["act"] = patch_dataset.add_delta_channels(act)  # ★ 학습과 동일한 함수

        # fs 를 학습값으로 맞춘다.
        # ⚠️ 원본은 --fps 하나를 ① 모델 조건(fs) 과 ② mp4 컨테이너 fps 에 ★같이★ 쓴다.
        #    여기서 ①만 덮어써서 둘을 분리한다. ②는 --fps(=6, 데이터의 진짜 fps)로 남는다.
        #    (채점기는 mp4 의 fps 를 읽지 않는다 — read_video_uint8 은 프레임 수만 검사.
        #     그래도 파일 메타데이터가 거짓이 될 이유는 없다.)
        batch["fps"] = torch.full_like(batch["fps"], train_fs)
        batch["frame_stride"] = torch.full_like(batch["frame_stride"], train_fs)
        return batch

    # generate_baseline_videos 가 from ... import 로 가져간 모듈 전역 이름을 덮는다.
    G.build_inference_batch = build_with_delta
    print(f"[infer] build_inference_batch -> delta 채널 (act 6->12) + fs={train_fs} (학습과 일치)")

    # 원본엔 샘플 개수를 줄이는 인자가 없다(항상 216개 전부).
    # 검증/속도측정용으로 IC_LIMIT 로만 자른다. 제출용 실행에서는 설정하지 않는다.
    limit = os.environ.get("IC_LIMIT")
    if limit:
        original_list = G.list_challenge_sample_ids
        G.list_challenge_sample_ids = lambda root: original_list(root)[: int(limit)]
        print(f"[infer] ⚠️ IC_LIMIT={limit} -> 앞 {limit}개만 생성 (제출용 아님)")

    # IC_SAMPLES=sample_000012,sample_000090,... -> 지정한 샘플만 생성 (비교/시각화용)
    samples = os.environ.get("IC_SAMPLES")
    if samples:
        ids = [s.strip() for s in samples.split(",") if s.strip()]
        G.list_challenge_sample_ids = lambda root: ids
        print(f"[infer] ⚠️ IC_SAMPLES -> {ids} 만 생성 (제출용 아님)")

    G.main()


if __name__ == "__main__":
    main()
