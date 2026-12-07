"""액션 전용 CFG (FreeAction) — 런타임 패치. ★원본 미수정★ (patch_attention 방식).

[무엇]
  DDIMSampler.p_sample_ddim 을 감싸, unconditional(guidance 기준) 분기를
  "★이미지 조건은 c 와 완전히 동일, 액션만 제거★" 로 바꾼다.

[왜 이렇게]
  · act 는 conditioning 딕셔너리 c 안의 "act" 키로 흐른다 (ddpm3d.py:1232 -> :790 **cond 언팩).
  · 기존 uc = {c_concat, c_crossattn(★제로 이미지★)} 이고 "act" 키가 없다
    -> 기존 CFG 는 ★이미지+액션 둘 다★ null = joint guidance (액션 전용 아님).
  · 우리는 화질을 지키며 ★액션만★ 증폭하고 싶다:
        c_actnull = {k:v for c.items() if k!="act"}
          -> c_concat, c_crossattn(★진짜 이미지 emb★) 유지, "act" 만 삭제
          -> UNet forward 에서 act=None -> null_action_emb 사용 (openaimodel3d.py:742)
        e_t = e_actnull + s * (e_cond − e_actnull)
          -> 이미지 guidance 는 두 분기에서 동일해 상쇄, ★액션 효과만 s 배 증폭★

[스케일]
  env IC_ACTION_CFG = s.
    s == 1.0 (기본) : ★아무것도 안 바꿈★ = 원본과 수치 동일 (안전).
    s  > 1.0        : 액션 전용 CFG 발동 (추론 2배 = cond/uncond 2회 forward).

[규정]
  · 추론 전용, 재학습 0, 제출킷 무수정, 원본 파일 무수정(런타임 패치).
  · s 튜닝은 ★train held-out 에서★ 할 것 (eval 에서 고르면 회색지대).
"""

from __future__ import annotations

import os


def current_scale() -> float:
    return float(os.environ.get("IC_ACTION_CFG", "1.0"))


def apply(verbose: bool = True) -> None:
    # generate_baseline_videos 를 먼저 import 한 뒤 호출하면 lvdm 이 이미 로드돼 있다.
    from lvdm.models.samplers import ddim as _ddim

    if getattr(_ddim.DDIMSampler, "_action_cfg_patched", False):
        if verbose:
            print(f"[action-cfg] 이미 패치됨 (IC_ACTION_CFG={current_scale()})")
        return

    _orig = _ddim.DDIMSampler.p_sample_ddim

    def p_sample_ddim_actcfg(
        self, x, c, *args,
        unconditional_guidance_scale=1.0,
        unconditional_conditioning=None,
        **kw,
    ):
        s = current_scale()
        # 액션 전용 CFG: s>1 이고 c 에 "act" 가 있을 때만.
        if s != 1.0 and isinstance(c, dict) and "act" in c:
            c_actnull = {k: v for k, v in c.items() if k != "act"}  # 이미지 유지, 액션만 제거
            return _orig(
                self, x, c, *args,
                unconditional_guidance_scale=s,
                unconditional_conditioning=c_actnull,
                **kw,
            )
        # s==1.0 또는 act 없음 -> 원본 그대로 (기존 동작 100% 보존)
        return _orig(
            self, x, c, *args,
            unconditional_guidance_scale=unconditional_guidance_scale,
            unconditional_conditioning=unconditional_conditioning,
            **kw,
        )

    _ddim.DDIMSampler.p_sample_ddim = p_sample_ddim_actcfg
    _ddim.DDIMSampler._action_cfg_patched = True

    if verbose:
        s = current_scale()
        mode = f"★액션 전용 CFG 발동 (s={s})★" if s != 1.0 else "s=1.0 -> 원본과 동일 (비활성)"
        print(f"[action-cfg] p_sample_ddim 패치 적용. {mode}")


def verify() -> bool:
    """s=1.0 이면 패치가 원본 동작을 바꾸지 않는지 (경로상) 확인.
    실제 수치 동등은 s=1.0 생성물이 기존과 동일한지로 검증한다(호출측)."""
    from lvdm.models.samplers import ddim as _ddim
    return bool(getattr(_ddim.DDIMSampler, "_action_cfg_patched", False))
