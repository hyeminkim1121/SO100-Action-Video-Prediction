"""★L_idm — inverse-dynamics consistency loss (런타임 패치, 학습코드 무수정)★

설계 (① + 규정 검토 완료):
  z0_pred = predict_start_from_z_and_v(x_noisy, t, v_pred)      (v예측 → 깨끗한 latent 복원)
  L_idm   = relu( |IDM(z0_pred) − (a_t − a_0)| − m )            m ≈ 0.09 (채점기 바닥)
  loss   += γ · w(t) · L_idm

규정 안전 4조건 (전부 충족):
  ① IDM = ★자체 모델★ (submission_kit extractor 아님)  ② 타깃 = ★train parquet delta★ (증류 아님)
  ③ IDM = train만 학습 (outputs/geo/idm.pt)            ④ URDF/FK 하드코딩 없음 (데이터서 학습한 CNN)

호환성 (확인됨):
  · scale_factor 0.18215 == idm.pt 학습 스케일 → z0_pred 공간 = IDM 입력 공간 일치
  · act = cond["act"] (b,16,12) = [절대6|delta6] → target = act[...,6:] = 정규화된 (a_t−a_0)
    (patch_dataset: 정규화 후 delta → 8_idm.py 타깃과 동일 공간)

t-게이팅 (양방향 제약: 위치는 높은 t서 결정 ↔ z0_pred는 낮은 t서 신뢰):
  · 기본 = 하드 게이트 t∈[t_lo,t_hi] (예측가능, γ 해석 명확)
  · 옵션 = SNR 소프트 가중 √(ᾱ/(1−ᾱ))  → idm_t_gate_probe.py 로 실측 후 조정

사용 (run_train.py 에서):
  import patch_lidm; patch_lidm.apply(model, gamma=0.05, t_gate=(200,600), warmup=1500)
"""
from __future__ import annotations
import os
import torch
import torch.nn as nn
import torch.nn.functional as F

# ★repo 루트★ (train/ 의 부모) — 학습 cwd 가 challenge_kit 이라 상대경로가 안 먹힘.
_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# ── IDM 아키텍처 (8_idm.py 와 바이트 동일해야 idm.pt 로드됨) ──────────────
class IDM(nn.Module):
    def __init__(s):
        super().__init__()
        def c3(i, o, st):
            return nn.Sequential(nn.Conv3d(i, o, (1, 3, 3), (1, st, st), (0, 1, 1)),
                                 nn.GroupNorm(8, o), nn.SiLU())
        s.enc = nn.Sequential(
            nn.Conv3d(4, 64, 3, 1, 1), nn.GroupNorm(8, 64), nn.SiLU(),
            c3(64, 128, 2), c3(128, 128, 2),
            nn.Conv3d(128, 128, 3, 1, 1), nn.GroupNorm(8, 128), nn.SiLU())
        s.head = nn.Sequential(nn.Linear(128, 64), nn.SiLU(), nn.Linear(64, 6))

    def forward(s, z):                    # z: (B,4,16,40,64) — 0.18215 스케일 공간
        z = F.avg_pool3d(z, (1, 4, 4))    # (B,4,16,10,16)
        h = s.enc(z).mean((3, 4))         # (B,128,16)
        return s.head(h.permute(0, 2, 1))  # (B,16,6)


_STATE: dict = {}


def _t_weight(model, t):
    """프레임 t별 아님 — diffusion timestep t별 게이팅/가중 (b,)."""
    lo, hi = _STATE["t_gate"]
    gate = ((t >= lo) & (t <= hi)).float()
    if not _STATE["snr_weight"]:
        return gate
    abar = model.alphas_cumprod[t].float()          # ᾱ_t (b,)
    snr = abar / (1.0 - abar + 1e-8)
    w = snr.sqrt().clamp(max=_STATE["snr_clamp"])
    return gate * w


def apply(model, idm_path=None, gamma=0.05, margin=0.09,
          t_gate=(200, 600), snr_weight=False, snr_clamp=4.0, warmup=1500,
          verbose=True):
    """model 인스턴스의 p_losses/apply_model 을 감싸 L_idm 을 더한다 (멱등)."""
    if getattr(model, "_lidm_patched", False):
        if verbose:
            print("[L_idm] 이미 패치됨 — skip")
        return
    dev = next(model.parameters()).device

    # ── idm.pt 경로 해석 (cwd=challenge_kit 이라 repo 루트 기준) ──
    if idm_path is None:
        idm_path = os.path.join(_REPO, "outputs", "geo", "idm.pt")
    elif not os.path.isabs(idm_path) and not os.path.exists(idm_path):
        idm_path = os.path.join(_REPO, idm_path)

    # ── 얼린 IDM 로드 ──
    idm = IDM().to(dev)
    sd = torch.load(idm_path, map_location="cpu", weights_only=False)
    sd = sd["model"] if "model" in sd else sd
    idm.load_state_dict(sd)
    idm.eval()
    for p in idm.parameters():
        p.requires_grad_(False)
    heldout = sd.get("heldout") if isinstance(sd, dict) else None

    _STATE.update(idm=idm, gamma=float(gamma), margin=float(margin),
                  t_gate=tuple(t_gate), snr_weight=bool(snr_weight),
                  snr_clamp=float(snr_clamp), warmup=int(warmup), step=0, stash={})

    orig_apply_model = model.apply_model
    orig_p_losses = model.p_losses

    def apply_model_wrapped(x_noisy, t, cond, **kwargs):
        out, info = orig_apply_model(x_noisy, t, cond, **kwargs)
        # ★같은 p_losses 호출 내에서 즉시 소비할 stash★ (학습 중 apply_model 은 p_losses 에서만 호출)
        _STATE["stash"] = {"x_noisy": x_noisy, "t": t, "out": out}
        return out, info

    def p_losses_wrapped(x_start, cond, t, noise=None, **kwargs):
        # 1) 원본 확산손실 (내부에서 apply_model_wrapped 가 stash 채움)
        loss, loss_dict, info = orig_p_losses(x_start, cond, t, noise=noise, **kwargs)

        # 2) L_idm (학습 시 + act 존재 + γ>0)
        st = _STATE["stash"]
        if (model.training and _STATE["gamma"] > 0 and isinstance(cond, dict)
                and "act" in cond and st):
            act = cond["act"]                                   # (b,16,12)
            target_delta = act[..., 6:].to(st["out"].dtype)     # (b,16,6) = (a_t−a_0) 정규화
            # z0_pred: v-param 이면 predict_start_from_z_and_v
            if model.parameterization == "v":
                z0 = model.predict_start_from_z_and_v(st["x_noisy"], st["t"], st["out"])
            elif model.parameterization == "eps":
                z0 = model.predict_start_from_noise(st["x_noisy"], st["t"], st["out"])
            else:
                z0 = st["out"]
            # ★device 지연 이동★: IDM 은 model 서브모듈이 아니라 PL 이 GPU 로 안 옮긴다.
            idm = _STATE["idm"]
            if next(idm.parameters()).device != z0.device:
                idm.to(z0.device)
            pred_delta = idm(z0)                                 # (b,16,6)  grad → UNet
            per = F.relu((pred_delta - target_delta).abs() - _STATE["margin"]).mean(dim=(1, 2))  # (b,)
            w = _t_weight(model, st["t"])                        # (b,)
            l_idm = (w * per).sum() / (w.sum() + 1e-8)           # 게이트 내 평균
            _STATE["step"] += 1
            g = _STATE["gamma"] * min(1.0, _STATE["step"] / max(1, _STATE["warmup"]))
            loss = loss + g * l_idm
            prefix = "train" if model.training else "val"
            loss_dict[f"{prefix}/loss_idm"] = l_idm.detach()
            loss_dict[f"{prefix}/gamma_eff"] = torch.tensor(g, device=loss.device)
            loss_dict[f"{prefix}/loss"] = loss.detach()
        _STATE["stash"] = {}
        return loss, loss_dict, info

    model.apply_model = apply_model_wrapped
    model.p_losses = p_losses_wrapped
    model._lidm_patched = True
    if verbose:
        print(f"[L_idm] 패치 완료 | γ={gamma} warmup={warmup} m={margin} "
              f"t_gate={t_gate} snr={snr_weight} | IDM held-out={heldout}")


def set_gamma(gamma):
    _STATE["gamma"] = float(gamma)
