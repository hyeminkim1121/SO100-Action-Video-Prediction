"""Vidarc 마스크 손실 — 움직이는 영역(팔/그리퍼/조작물체)에 손실 가중. 런타임 패치.

원본 lvdm/models/ddpm3d.py LatentDiffusion.p_losses 를 수정하지 않고 감싼다.

────────────────────────────────────────────────────────────────────────
[무엇] 손실을 "배경 지배"에서 "움직이는 영역 강조"로 재균형한다.

원본:  loss_simple = ‖v_pred − v_target‖² 의 ★모든 픽셀 균등 평균★
       → 프레임의 ~90%가 정적 배경 → 손실이 배경에 지배 → 그리퍼(10%) 방치 → 붕괴

마스크: M = |x_t − x_0| > τ  (프레임별, GT latent = "움직인 곳" = 팔/그리퍼/움직이는 물체)
        loss = ★가중평균( (1 + w·M) · ‖v_pred − v_target‖² )★
        → 움직이는 영역 오차를 (1+w)배 벌줌 → 모델이 그 영역을 정밀 렌더

[정규화] 가중"평균"(÷Σweight)이라 손실 스케일이 원본과 비슷 → lr 불변.
[근거]  2026-07-17 검증: τ=0.10 → 중앙 커버 16.3%, 레버리지 6배(w=5).
        데이터 재확인(2026-07-20): 125데이터셋 중 84% tight, diffuse는 무해(M≈1=스케일).
[안전]  · 배경은 가중 1 (0 아님) → 안 망가짐
        · diffuse(M≈전체)면 (1+w) 균일 = 단순 스케일 → 무동작(하방 막힘)
        · 학습 전용 (GT latent x_start 사용, 추론엔 마스크 없음)
[커버]  움직이는 물체도 잡힘 (put_banana 바나나가 마스크에 포함됨, 검증).

env:  IC_MASK_TAU (기본 0.10),  IC_MASK_W (기본 5.0)
────────────────────────────────────────────────────────────────────────
"""

from __future__ import annotations

import os

import torch
from lvdm.models.ddpm3d import default

# 여러 배치(데이터셋별) τ-커버율 분포 진단
_CALIB = {"n": 0, "N": 40, "taus": [0.1, 0.15, 0.2, 0.25, 0.3, 0.4], "acc": {}, "done": False}


def apply(tau: float | None = None, w: float | None = None, verbose: bool = True) -> None:
    from lvdm.models.ddpm3d import LatentDiffusion

    TAU = float(os.environ.get("IC_MASK_TAU", 0.10 if tau is None else tau))
    W = float(os.environ.get("IC_MASK_W", 5.0 if w is None else w))
    # ★t게이팅 문턱: t<TGATE(노이즈 적어 팔 보임)에서만 강조. 기본 1000=게이팅없음(uniform).★
    TGATE = float(os.environ.get("IC_MASK_TGATE", 1000))

    def masked_p_losses(self, x_start, cond, t, noise=None, **kwargs):
        # ── 원본과 동일한 forward ──
        if self.noise_strength > 0:
            b, c, f, _, _ = x_start.shape
            offset_noise = torch.randn(b, c, f, 1, 1, device=x_start.device)
            noise = default(noise, lambda: torch.randn_like(x_start) + self.noise_strength * offset_noise)
        else:
            noise = default(noise, lambda: torch.randn_like(x_start))
        x_noisy = self.q_sample(x_start=x_start, t=t, noise=noise)
        model_output, info = self.apply_model(x_noisy, t, cond, **kwargs)

        loss_dict = {}
        prefix = "train" if self.training else "val"

        if self.parameterization == "x0":
            target = x_start
        elif self.parameterization == "eps":
            target = noise
        elif self.parameterization == "v":
            target = self.get_v(x_start, noise, t)
        else:
            raise NotImplementedError()

        # ── ★마스크: 움직인 영역 (GT latent에서) ─────────────────────────
        with torch.no_grad():
            x0 = x_start[:, :, 0:1]                                   # (B,C,1,H,W) 첫프레임 latent
            chg = (x_start - x0).abs().mean(dim=1, keepdim=True)      # (B,1,F,H,W) 채널평균 변화
            if not _CALIB["done"]:  # 여러 배치(데이터셋별) 커버율 분포 누적
                for tt in _CALIB["taus"]:
                    _CALIB["acc"].setdefault(tt, []).append((chg > tt).float().mean().item() * 100)
                _CALIB["n"] += 1
                if _CALIB["n"] >= _CALIB["N"]:
                    _CALIB["done"] = True
                    import statistics as _st
                    print(f"[mask-calib] === {_CALIB['N']}배치(데이터셋별) τ-커버율 분포 ===")
                    for tt in _CALIB["taus"]:
                        cs = sorted(_CALIB["acc"][tt])
                        m = len(cs)
                        print(f"[mask-calib]   τ={tt}: 중앙 {_st.median(cs):.0f}%  "
                              f"10%={cs[m//10]:.0f}% 90%={cs[9*m//10]:.0f}%  범위 {cs[0]:.0f}~{cs[-1]:.0f}%")
            M = (chg > TAU).to(x_start.dtype)                         # 이진 마스크
            # ★t게이팅: 팔이 보이는 낮은 t에서만 강조 (높은 t=노이즈얼룩 → 뭉개짐 방지)★
            gate = (t < TGATE).to(x_start.dtype).view(-1, 1, 1, 1, 1)  # 샘플별 (B,1,1,1,1)
            weight = 1.0 + W * M * gate                                # 낮은 t: 강조 / 높은 t: 1배
            wf = weight.expand(-1, x_start.shape[1], -1, -1, -1)      # (B,C,F,H,W) C로 브로드캐스트(view)

        per_elem = self.get_loss(model_output, target, mean=False)   # (B,C,F,H,W)
        # ★가중 평균 (per-sample, 정규화로 스케일 유지)★
        loss_simple = (wf * per_elem).sum(dim=[1, 2, 3, 4]) / wf.sum(dim=[1, 2, 3, 4]).clamp(min=1.0)
        loss_dict.update({f"{prefix}/loss_simple": loss_simple.mean()})
        loss_dict.update({f"{prefix}/mask_cov": M.mean().detach()})   # 커버율 로깅 (τ 확인용)

        # ── 이후 원본과 동일 ──
        if self.logvar.device is not self.device:
            self.logvar = self.logvar.to(self.device)
        logvar_t = self.logvar[t]
        loss = loss_simple / torch.exp(logvar_t) + logvar_t
        if self.learn_logvar:
            loss_dict.update({f"{prefix}/loss_gamma": loss.mean()})
            loss_dict.update({"logvar": self.logvar.data.mean()})
        loss = self.l_simple_weight * loss.mean()

        # vlb 는 원본대로 unweighted (original_elbo_weight=0 이라 기여 0이지만 형식 유지)
        loss_vlb = per_elem.mean(dim=(1, 2, 3, 4))
        loss_vlb = (self.lvlb_weights[t] * loss_vlb).mean()
        loss_dict.update({f"{prefix}/loss_vlb": loss_vlb})
        loss += self.original_elbo_weight * loss_vlb
        loss_dict.update({f"{prefix}/loss": loss})

        return loss, loss_dict, info

    LatentDiffusion.p_losses = masked_p_losses
    if verbose:
        _g = "게이팅없음(uniform)" if TGATE >= 1000 else f"t<{int(TGATE)}에서만 강조(t게이팅)"
        print(f"[mask] ★Vidarc 마스크 손실 ON★: τ={TAU}, w={W}, t게이트={TGATE} [{_g}] "
              f"(움직이는영역 가중평균, 정규화로 lr 불변)")
