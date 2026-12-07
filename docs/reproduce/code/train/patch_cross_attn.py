"""액션 cross-attention — 픽셀별 관절 라우팅 (전역 AdaGN이 못하는 ★공간 조건화★).

────────────────────────────────────────────────────────────────────────
[무엇]  전역 AdaGN(action→time_emb, 모든 픽셀 동일) 위에, 픽셀이 액션 토큰을
        골라보는 decoupled cross-attn 을 얹는다. IP-Adapter(이미지 조건화)와 동일 패턴.

기존 attn2:  to_q + to_k/to_v(텍스트) + to_k_ip/to_v_ip(이미지)
             out = out_text + scale·out_img
추가:        to_k_action/to_v_action(액션) + action_alpha(0)
             out += tanh(action_alpha)·out_action

[액션 토큰]  act(b,t,12) → action_context_encoder(MLP) → (b,t,K,1024)
             → 프레임별 (b·t, K, 1024).  ★놀던 텍스트/이미지 attn 은 안 건드림★(별도 경로).

[zero-init]  action_alpha=0 → tanh(0)=0 → 초기 기여 ★0 = base 모델 그대로★ (안전).
             학습 동역학: alpha 가 먼저 자라고(gradient 통과), 이후 encoder/to_k_action
             학습 = AdaLN-Zero / ControlNet zero-conv 와 동일. 사전학습 안 깨짐.

[근거]  CPU 검증(2026-07-21): 관절→팔위치 R²0.71, 팔부위별 다른 관절(중앙3종).
        AdaGN(전역)이 구조적으로 못 하는 픽셀별 라우팅이 데이터에 실재.

[규정]  ★URDF 미사용★. 준 관절각(+delta)에서 FK 를 ★학습으로★ 익힘 = 외부정보 없음 = 안전.
        (EE 좌표를 URDF-FK 로 계산해 입력하면 위반이지만, 여기선 계산 안 함.)

[호환]  patch_attention(SDPA) ★뒤에★ 적용. _sdpa_forward 를 액션 term 포함본으로 교체.
env:    IC_XATTN=1 활성,  IC_XATTN_K 토큰수(기본 8).
────────────────────────────────────────────────────────────────────────
"""
from __future__ import annotations

import os

import torch
import torch.nn.functional as F
from einops import rearrange
from torch import nn

# per-forward 액션 토큰 (b·t, K, 1024). 래핑된 UNet.forward 가 매번 채운다.
_ACTION_TOKENS: dict = {"cur": None}


def _attend(q, k, v, heads: int):
    q, k, v = (rearrange(t, "b n (h d) -> b h n d", h=heads) for t in (q, k, v))
    o = F.scaled_dot_product_attention(q, k, v)
    return rearrange(o, "b h n d -> b n (h d)")


def _sdpa_action_forward(self, x, context=None, mask=None):
    """patch_attention 의 _sdpa_forward + ★액션 decoupled 경로★. 원본 분기 그대로 유지."""
    from lvdm.common import default, exists

    # relative_position / mask 경로는 액션 없이 표준 처리 (우리 config 엔 mask 없음)
    spatial_self_attn = context is None
    h = self.heads
    q = self.to_q(x)
    context = default(context, x)

    k_ip = v_ip = None
    if self.image_cross_attention and not spatial_self_attn:
        context, context_image = (
            context[:, : self.text_context_len, :],
            context[:, self.text_context_len :, :],
        )
        k, v = self.to_k(context), self.to_v(context)
        k_ip, v_ip = self.to_k_ip(context_image), self.to_v_ip(context_image)
    else:
        if not spatial_self_attn:
            context = context[:, : self.text_context_len, :]
        k, v = self.to_k(context), self.to_v(context)

    out = _attend(q, k, v, h)

    if k_ip is not None:
        out_ip = _attend(q, k_ip, v_ip, h)
        if self.image_cross_attention_scale_learnable:
            out = out + self.image_cross_attention_scale * out_ip * (torch.tanh(self.alpha) + 1)
        else:
            out = out + self.image_cross_attention_scale * out_ip

    # ── ★액션 decoupled cross-attn★ (attn2 이고 액션 토큰 배치가 맞을 때만) ──
    at = _ACTION_TOKENS["cur"]
    if (
        getattr(self, "action_K", 0) > 0
        and at is not None
        and not spatial_self_attn
        and at.shape[0] == q.shape[0]  # 배치(b·t) 일치 가드 (공간 cross-attn 만)
    ):
        k_a, v_a = self.to_k_action(at), self.to_v_action(at)
        out_a = _attend(q, k_a, v_a, h)
        out = out + torch.tanh(self.action_alpha) * out_a

    return self.to_out(out)


def apply(model, K=None, verbose: bool = True) -> None:
    """model = LatentDiffusion. UNet(model.model.diffusion_model)에 액션 cross-attn 추가.

    ⚠️ patch_attention.apply() ★뒤에★ 호출할 것 (CrossAttention.forward 를 다시 교체).
    """
    from lvdm.modules import attention as attn_mod
    from lvdm.modules.attention import CrossAttention

    unet = model.model.diffusion_model
    K = int(os.environ.get("IC_XATTN_K", 8 if K is None else K))
    CONTEXT_DIM = 1024

    # action_dims 를 action_embed 첫 Linear 에서 읽는다 (우리 설정 = 12)
    action_dims = 12
    if hasattr(unet, "action_embed"):
        for sub in unet.action_embed:
            if isinstance(sub, nn.Linear):
                action_dims = sub.in_features
                break

    p = next(unet.parameters())
    dev, dt = p.device, p.dtype

    # 1) 크로스어텐션(attn2, image_cross_attention=True) 마다 액션 경로 추가
    n_ca = 0
    for m in unet.modules():
        if isinstance(m, CrossAttention) and getattr(m, "image_cross_attention", False):
            inner = m.to_k.out_features
            m.to_k_action = nn.Linear(CONTEXT_DIM, inner, bias=False).to(dev, dt)
            m.to_v_action = nn.Linear(CONTEXT_DIM, inner, bias=False).to(dev, dt)
            m.action_alpha = nn.Parameter(torch.zeros((), device=dev, dtype=dt))  # ★zero-init★
            m.action_K = K
            n_ca += 1

    # 2) 액션 인코더 (act(b,t,action_dims) → K 토큰) — UNet 에 부착
    hidden = 512
    unet.action_context_encoder = nn.Sequential(
        nn.Linear(action_dims, hidden),
        nn.SiLU(),
        nn.Linear(hidden, K * CONTEXT_DIM),
    ).to(dev, dt)
    unet.action_xattn_K = K

    # 3) CrossAttention.forward 교체 (SDPA + 액션). patch_attention 뒤라 안전.
    attn_mod.CrossAttention.forward = _sdpa_action_forward
    attn_mod.CrossAttention._xattn_action_patched = True

    # 4) UNet.forward 얇은 래핑: 액션 토큰 계산 → 전역 저장 → 원본 호출
    if not getattr(unet, "_xattn_fwd_wrapped", False):
        orig = unet.forward

        def wrapped(x, timesteps, context=None, act=None, **kw):
            if act is not None:
                atk = unet.action_context_encoder(act)  # (b, t, K·cd)
                atk = rearrange(atk, "b t (k c) -> (b t) k c", k=K)
                _ACTION_TOKENS["cur"] = atk
            else:
                _ACTION_TOKENS["cur"] = None
            return orig(x, timesteps, context=context, act=act, **kw)

        unet.forward = wrapped
        unet._xattn_fwd_wrapped = True

    if verbose:
        nnew = sum(
            pp.numel()
            for nm, pp in unet.named_parameters()
            if any(s in nm for s in ("action_context_encoder", "to_k_action", "to_v_action", "action_alpha"))
        )
        print(
            f"[xattn] ★액션 cross-attn ON★: {n_ca}개 블록, K={K} 토큰/프레임, "
            f"action_dims={action_dims}, 신규 {nnew / 1e6:.1f}M 파라미터, zero-init(alpha=0)"
        )
