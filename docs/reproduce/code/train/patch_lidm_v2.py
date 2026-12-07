"""L_idm v2: 새 IDMv2(latent+GRU) 사용. x̂₀(latent) → IDMv2 → 6-dim ★절대★ 액션 → L1.
t<0.3 게이팅(x̂₀ 신뢰구간). latent 직접 = decode 불필요. 업데이트=UNet만(IDM 얼림).
자체 IDM(제출킷 미사용) = 규정 clean. 로깅: train/loss_lidm.
"""
import os, torch
import torch.nn as nn
import torch.nn.functional as F

_S = {}
_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # 레포 루트 (train/의 상위) — 이식성


class IDMv2(nn.Module):
    def __init__(s, hid=192, gru=256):
        super().__init__()
        def c3(i, o, st): return nn.Sequential(
            nn.Conv3d(i, o, (1, 3, 3), (1, st, st), (0, 1, 1)), nn.GroupNorm(8, o), nn.SiLU())
        s.enc = nn.Sequential(
            nn.Conv3d(4, 64, 3, 1, 1), nn.GroupNorm(8, 64), nn.SiLU(),
            c3(64, 128, 2), c3(128, hid, 2),
            nn.Conv3d(hid, hid, 3, 1, 1), nn.GroupNorm(8, hid), nn.SiLU())
        s.gru = nn.GRU(hid, gru, num_layers=1, batch_first=True, bidirectional=True)
        s.head = nn.Sequential(nn.LayerNorm(gru * 2), nn.Linear(gru * 2, 128), nn.SiLU(),
                               nn.Dropout(0.1), nn.Linear(128, 6))
    def forward(s, z):
        h = s.enc(z).mean((3, 4))
        h, _ = s.gru(h.permute(0, 2, 1))
        return s.head(h)


def apply(model, lam=0.3, t_gate_frac=0.3, warmup=500, idm_path=None, verbose=True):
    if getattr(model, "_lidm2_patched", False):
        return
    dev = next(model.parameters()).device
    if idm_path is None:
        idm_path = os.path.join(_REPO, "outputs", "geo", "idm_v2.pt")
    idm = IDMv2().to(dev)
    sd = torch.load(idm_path, map_location="cpu", weights_only=False)
    sd = sd["model"] if "model" in sd else sd
    idm.load_state_dict(sd)
    idm.train()   # ★GRU backward는 train모드 필요★ (dropout만 eval)
    for _mm in idm.modules():
        if isinstance(_mm, nn.Dropout):
            _mm.eval()
    for p in idm.parameters():
        p.requires_grad_(False)
    hm = None
    try:
        hm = torch.load(idm_path, map_location="cpu", weights_only=False).get("held_mae")
    except Exception:
        pass
    _S.update(idm=idm, lam=float(lam), tg=int(t_gate_frac * model.num_timesteps),
              warmup=int(warmup), step=0, stash={})
    oa, op = model.apply_model, model.p_losses

    def aw(x_noisy, t, cond, **kw):
        out, info = oa(x_noisy, t, cond, **kw)
        _S["stash"] = {"x": x_noisy, "t": t, "out": out}
        return out, info

    def pw(x_start, cond, t, noise=None, **kw):
        loss, ld, info = op(x_start, cond, t, noise=noise, **kw)
        st = _S["stash"]
        _S["step"] += 1
        if model.training and _S["lam"] > 0 and st and isinstance(cond, dict) and "act" in cond:
            m = (st["t"] < _S["tg"]).float()
            if float(m.sum()) > 0:
                if model.parameterization == "v":
                    z0 = model.predict_start_from_z_and_v(st["x"], st["t"], st["out"])
                else:
                    z0 = model.predict_start_from_noise(st["x"], st["t"], st["out"])
                idm = _S["idm"]
                if next(idm.parameters()).device != z0.device:
                    idm.to(z0.device)
                pred = idm(z0.float())                      # (b,16,6)
                target = cond["act"][..., :6].to(pred.dtype)  # ★절대 6-dim (채점 정합)★
                l = F.l1_loss(pred, target, reduction="none").mean((1, 2))   # (b,)
                lp = ((l * m).sum()) / (m.sum() + 1e-6)
                w = _S["lam"] * min(1.0, _S["step"] / max(1, _S["warmup"]))
                loss = loss + w * lp
                ld["train/loss_lidm"] = lp.detach()
        return loss, ld, info

    model.apply_model = aw
    model.p_losses = pw
    model._lidm2_patched = True
    if verbose:
        print(f"[L_idm2] 패치완료 lam={lam} t_gate<{_S['tg']} idm={idm_path} (held_mae={hm})", flush=True)
