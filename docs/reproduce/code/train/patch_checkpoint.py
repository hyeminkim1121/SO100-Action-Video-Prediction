"""save_only_unet 체크포인트로도 PL resume 이 되게 한다.

────────────────────────────────────────────────────────────────────────
[문제] save_only_unet: True 와 PL 의 resume 은 구조적으로 양립하지 않는다

ddpm3d.py:1201 on_save_checkpoint
    if self.save_only_unet:
        checkpoint["state_dict"] = {k: v for k, v in self.state_dict().items()
                                    if k.startswith("model") or k.startswith("ema_model")}

-> 체크포인트에서 다음이 통째로 빠진다:
     first_stage_model.*   (VAE)
     cond_stage_model.*    (CLIP 텍스트)
     embedder.*            (CLIP 이미지)
     image_proj_model.*    (Resampler)
     betas / alphas_cumprod / ... / scale_arr   (확산 스케줄 버퍼)

그런데 PL 의 복구 경로는 strict 로드다:
    checkpoint_connector.restore_model() -> strategy.load_model_state_dict(ckpt)
        -> lightning_module.load_state_dict(sd)        # strict=True

-> RuntimeError: Missing key(s) in state_dict: "betas", "first_stage_model.encoder...."
   (실측: 스모크 C8 에서 재현됨. 즉 우리 런에는 크래시 복구 수단이 없었다.)

────────────────────────────────────────────────────────────────────────
[해결] 빠진 키를 "현재 모델 값" 으로 채워서 strict 로드를 만족시킨다

이게 정확한 복원인 이유:
  · 빠진 건 전부 프리즌 모듈(VAE/CLIP/Resampler)과 확산 스케줄 버퍼다.
  · 프리즌 모듈은 학습 중 절대 변하지 않는다 -> 언제 읽어도 backbone.ckpt 의 값 그대로.
  · 스케줄 버퍼는 config 로부터 결정적으로 재계산된다.
  · resume 시점에 get_model() 이 이미 backbone.ckpt 를 로드해둔 상태이므로
    "현재 모델 값" 이 바로 저장 시점의 값과 같다.

[안전장치] 채워 넣는 키에 "학습되는 파라미터" 가 하나라도 섞이면 즉시 중단한다.
           그건 진짜로 잃어버린 학습 결과라는 뜻이므로 조용히 넘어가면 안 된다.

[대안과 비교] save_only_unet: False 로 두면 파일이 11.5GB -> 약 16GB 로 커지고
              resume 은 23GB -> 약 28GB 가 된다. 체크포인트 7개면 +30GB 이상이고
              디스크가 이미 93% 다. 프리즌 가중치를 7번 중복 저장할 이유가 없다.
────────────────────────────────────────────────────────────────────────
"""

from __future__ import annotations


def apply(verbose: bool = True) -> None:
    """LatentVisualDiffusion 에 on_load_checkpoint 훅을 심는다. 여러 번 불러도 안전하다.

    PL 은 restore_model() 에서 load_state_dict 보다 먼저 이 훅을 부른다.
    """
    from lvdm.models.ddpm3d import LatentVisualDiffusion

    if getattr(LatentVisualDiffusion, "_resume_patched", False):
        if verbose:
            print("[ckpt] 이미 패치됨 -> 건너뜀")
        return

    def on_load_checkpoint(self, checkpoint):
        sd = checkpoint["state_dict"]
        current = self.state_dict()

        missing = [k for k in current if k not in sd]
        if not missing:
            return

        # 학습되는 파라미터가 빠져 있다면 그건 진짜 유실이다. 조용히 덮으면 안 된다.
        trainable = {n for n, p in self.named_parameters() if p.requires_grad}
        lost = sorted(k for k in missing if k in trainable)
        if lost:
            raise RuntimeError(
                f"체크포인트에 학습되는 파라미터 {len(lost)}개가 없습니다. 예: {lost[:5]}. "
                "현재 모델 값으로 덮으면 학습 결과가 조용히 사라집니다. 중단합니다."
            )

        for k in missing:
            sd[k] = current[k]

        groups = {}
        for k in missing:
            groups[k.split(".")[0]] = groups.get(k.split(".")[0], 0) + 1
        print(f"[ckpt] resume: 프리즌/버퍼 {len(missing)}개 키를 현재 모델 값으로 채움 {groups}")

    LatentVisualDiffusion.on_load_checkpoint = on_load_checkpoint
    LatentVisualDiffusion._resume_patched = True
    if verbose:
        print("[ckpt] save_only_unet 체크포인트로 resume 가능하도록 패치")
