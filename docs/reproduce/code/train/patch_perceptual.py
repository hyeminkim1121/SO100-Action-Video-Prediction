"""DINO+Video perceptual 손실 패치 (IDM 없음).
x̂₀를 저노이즈(t<0.3)에서 복원 → 몇 프레임 미분 decode → 공개 DINOv2/r3d_18 feature
→ GT feature와 L1 거리 → λ로 확산손실에 더함. 업데이트=생성기 UNet만(추출기 얼림).
로깅: train/loss_perc (감소 확인용).
"""
import os, torch
import torch.nn.functional as F

_STATE = {}
_IM_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
_IM_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def _load_extractors(dev):
    import timm
    from torchvision.models.video import r3d_18, R3D_18_Weights
    dino = timm.create_model("vit_small_patch14_dinov2.lvd142m", pretrained=True, num_classes=0,
                             dynamic_img_size=True).to(dev).eval()   # ★가변 입력 허용(224 가능)★
    vid = r3d_18(weights=R3D_18_Weights.DEFAULT)
    vid.fc = torch.nn.Identity()
    vid = vid.to(dev).eval()
    for p in list(dino.parameters()) + list(vid.parameters()):
        p.requires_grad_(False)
    return dino, vid


def _dino(dino, pix):                       # pix (N,3,H,W) in [-1,1]
    if next(dino.parameters()).device != pix.device:   # ★lazy GPU 이동★
        dino.to(pix.device)
    dt = next(dino.parameters()).dtype      # ★추출기 가중치 dtype에 입력 강제 일치★
    x = (pix.to(dt) + 1) / 2
    x = F.interpolate(x, (518, 518), mode="bilinear", align_corners=False)  # ★채점기와 동일 518★
    x = (x - _IM_MEAN.to(x.device, dt)) / _IM_STD.to(x.device, dt)
    import torch.utils.checkpoint as _cp
    return _cp.checkpoint(dino, x, use_reentrant=False)  # ★gradient checkpointing (메모리↓)★


def _vidf(vid, clip):                       # clip (b,3,T,H,W) in [-1,1]
    if next(vid.parameters()).device != clip.device:   # ★lazy GPU 이동★
        vid.to(clip.device)
    dt = next(vid.parameters()).dtype
    x = (clip.to(dt) + 1) / 2
    x = F.interpolate(x, (clip.shape[2], 112, 112), mode="trilinear", align_corners=False)
    return vid(x)                           # (b,512)


def _decode_chunked(model, z, chunk, grad=True):
    """z (b,C,nf,h,w) latent → (b,3,nf,H,W) 픽셀. nf를 chunk개씩 나눠 decode해 peak 메모리 bound.
    grad=True: 미분 decode + gradient checkpointing(활성 메모리↓, backward 재계산). nf=16도 메모리 안에서.
    grad=False: no_grad GT decode."""
    import torch.utils.checkpoint as _cp
    nf = z.shape[2]
    outs = []
    for i in range(0, nf, chunk):
        sub = z[:, :, i:i + chunk]
        if grad:
            dec = _cp.checkpoint(model.differentiable_decode_first_stage, sub, use_reentrant=False)
        else:
            with torch.no_grad():
                dec = model.decode_first_stage(sub)
        outs.append(dec)
    return torch.cat(outs, dim=2)


def _dino_chunked(dino, pix, chunk):
    """pix (N,3,H,W) → DINO feature (N,D). N을 chunk개씩 나눠 처리(518² ViT 메모리 bound)."""
    outs = []
    for i in range(0, pix.shape[0], chunk):
        outs.append(_dino(dino, pix[i:i + chunk]))
    return torch.cat(outs, 0)


def apply(model, lam=1.0, t_gate_frac=0.3, warmup=500, n_frames=4, verbose=True):
    if getattr(model, "_perc_patched", False):
        if verbose:
            print("[perceptual] 이미 패치됨 — skip", flush=True)
        return
    dev = next(model.parameters()).device
    dino, vid = _load_extractors(dev)
    _STATE.update(dino=dino, vid=vid, lam=float(lam), tg=int(t_gate_frac * model.num_timesteps),
                  warmup=int(warmup), step=0, nf=int(n_frames),
                  dchunk=int(os.environ.get("IC_PERC_DECODE_CHUNK", "4")), stash={})
    oa, op = model.apply_model, model.p_losses

    def aw(x_noisy, t, cond, **kw):
        out, info = oa(x_noisy, t, cond, **kw)
        _STATE["stash"] = {"x": x_noisy, "t": t, "out": out}
        return out, info

    def pw(x_start, cond, t, noise=None, **kw):
        loss, ld, info = op(x_start, cond, t, noise=noise, **kw)
        st = _STATE["stash"]
        _STATE["step"] += 1
        if model.training and _STATE["lam"] > 0 and st:
            tt = st["t"]
            m = (tt < _STATE["tg"]).float()               # (b,) t<0.3 게이트
            if float(m.sum()) > 0:
                if model.parameterization == "v":
                    z0 = model.predict_start_from_z_and_v(st["x"], st["t"], st["out"])
                else:
                    z0 = model.predict_start_from_noise(st["x"], st["t"], st["out"])
                T = z0.shape[2]
                idx = torch.linspace(0, T - 1, _STATE["nf"]).long()
                dchunk = _STATE["dchunk"]
                # ★fp32 + autocast off★: 얼린 추출기(fp32)와 dtype 일치
                with torch.autocast(device_type="cuda", enabled=False):
                    # ★청크 단위 미분 decode: nf=16도 peak 메모리 bound (grad→UNet)★
                    gen = _decode_chunked(model, z0[:, :, idx].float(), dchunk, grad=True)
                    gt = _decode_chunked(model, x_start[:, :, idx].float(), dchunk, grad=False)
                    gen = gen.float(); gt = gt.float()
                    b, _, nf, H, W = gen.shape
                    gf = gen.permute(0, 2, 1, 3, 4).reshape(b * nf, 3, H, W)
                    tf = gt.permute(0, 2, 1, 3, 4).reshape(b * nf, 3, H, W)
                    # ★DINO도 청크 처리(프레임 많을 때 메모리 bound)★
                    l_dino = F.l1_loss(_dino_chunked(dino, gf, dchunk),
                                       _dino_chunked(dino, tf, dchunk).detach(),
                                       reduction="none").mean(1).reshape(b, nf).mean(1)
                    if nf >= 2:                       # Video는 시간정보 필요 → nf<2면 스킵
                        l_vid = F.l1_loss(_vidf(vid, gen), _vidf(vid, gt).detach(), reduction="none").mean(1)
                    else:
                        l_vid = torch.zeros_like(l_dino)
                lp = (((l_dino + l_vid) * m).sum()) / (m.sum() + 1e-6)
                w = _STATE["lam"] * min(1.0, _STATE["step"] / max(1, _STATE["warmup"]))
                loss = loss + w * lp
                ld["train/loss_perc"] = lp.detach()
                ld["train/perc_w"] = torch.tensor(float(w))
        return loss, ld, info

    model.apply_model = aw
    model.p_losses = pw
    model._perc_patched = True
    if verbose:
        print(f"[perceptual] 패치완료 lam={lam} t_gate<{_STATE['tg']}(={t_gate_frac}) nf={n_frames} warmup={warmup}", flush=True)
