"""1단계 학습 진입점 — DynamiCrafter 1.4B 복구 + 액션 조건화.

원본 open/baseline/challenge_kit/scripts/train_diffusion.py (51줄) 를 기반으로,
원본을 수정하지 않고 필요한 것만 얹었다.

────────────────────────────────────────────────────────────────────────
원본이 이미 하는 것 (그대로 씀)
    seed_everything(args.seed)                 random / numpy / torch 시드
    if model.use_ema: model.model_ema = LitEma(model.model)
        -> backbone.ckpt 에는 model_ema 키가 0개다. 이 재생성이 없으면
           EMA 가 랜덤 가중치에서 시작해 decay 0.9999 로 수만 스텝을 기어간다.
           주최측이 이미 넣어뒀다.

우리가 추가한 것
    1. 어텐션 SDPA 교체        naive attention 이 48GB 에서도 OOM. 2.4배 가속도 덤.
    2. 데이터셋 패치           워커 rng 중복 / val 시작점 랜덤 / delta 채널
    3. action_embed zero-init  없으면 랜덤 초기값이 1.4B 사전학습을 첫 스텝에 파괴
    4. 로드 검증               1.4B 가 실제로 들어갔는지 매 실행 확인 (조용한 실패 방지)
    5. 액션 차원 검증          데이터(12) 와 config(action_dims) 불일치를 학습 전에 잡음
    6. NaN 가드                57시간짜리가 조용히 망가지는 걸 막음
    7. resume 배선             원본은 trainer.fit(model, data) 만 부른다.
                               --auto_resume 인자는 있으나 어디서도 쓰이지 않는 죽은 코드.
    8. 결정론 강제             config 의 benchmark: True 를 무력화
────────────────────────────────────────────────────────────────────────

실행:
    cd open/baseline/challenge_kit
    export PYTHONPATH="$(pwd)/src:$(pwd)/libs/dynamicrafter:$PYTHONPATH"
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    python -m torch.distributed.launch --nproc_per_node=1 --nnodes=1 \
        --master_addr=127.0.0.1 --master_port=12360 --node_rank=0 \
        <REPO>/docs/reproduce/code/train/run_train.py \
        --base configs/train/inha_action_diffusion_1p4B.yaml \
        --train --devices 1 lightning.trainer.num_nodes=1
"""

import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import patch_attention
import patch_checkpoint
import patch_dataset
import torch
from lvdm.ema import LitEma
from lvdm.utils.train import (
    get_env_vars,
    get_model,
    get_parser,
    get_trainer,
    prepare_logger,
    set_model_lr,
)
from lvdm.utils.utils import instantiate_from_config
from omegaconf import OmegaConf
from pytorch_lightning import seed_everything
from pytorch_lightning.callbacks import Callback
from pytorch_lightning.trainer import Trainer


class NaNGuard(Callback):
    """손실이 NaN/inf 가 되면 즉시 중단한다.

    bf16 은 fp16 보다 안전하지만 v-prediction + 소배치라 발산 가능성은 남는다.
    57시간짜리가 40시간째 조용히 망가지는 걸 막는다.
    """

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        loss = outputs.get("loss") if isinstance(outputs, dict) else outputs
        if loss is not None and not torch.isfinite(torch.as_tensor(loss)):
            raise RuntimeError(
                f"[NaNGuard] step {trainer.global_step} 에서 loss={loss} (NaN/inf). "
                "학습 중단. precision / learning_rate 를 재검토하세요."
            )


class AttentionGuard(Callback):
    """SDPA 패치가 실제 학습 그래프에서도 100% 먹었는지 첫 배치에서 확인한다.

    verify() 는 합성 레이어로 검증한 것이라, 진짜 UNet 안에서 relative_position 이나
    mask 가 있는 레이어가 하나라도 있으면 그건 naive 로 폴백해 OOM 위험이 남는다.
    (config 상 없어야 하지만 '없어야 한다' 와 '없다' 는 다르다)
    """

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if batch_idx > 0:
            return
        n = patch_attention.fallback_count()
        if n > 0:
            raise RuntimeError(
                f"[AttentionGuard] 첫 배치에서 원본 어텐션으로 {n}회 폴백했습니다. "
                "relative_position/mask 를 쓰는 레이어가 있다는 뜻이며 OOM 위험이 있습니다. "
                "config 의 use_relative_position / use_causal_attention 을 확인하세요."
            )
        print(f"[attention] 첫 배치 폴백 {n}회 -> 전 레이어 SDPA 확인")


def enforce_determinism() -> None:
    """cudnn 을 결정적으로 둔다.

    규정: Private Score 를 복원할 수 있어야 한다. 상위 7팀은 실제 재현 검증을 받는다.
    (엄밀히 규정이 요구하는 재현성은 추론 쪽이지만, 학습도 결정적으로 두면 무해하다)
    """
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    print("[repro] cudnn.deterministic=True, benchmark=False")


def assert_determinism() -> None:
    """Trainer 생성 "후" 에 cudnn 설정이 살아있는지 확인한다.

    ★ 이게 필요한 이유(실측):
        enforce_determinism()          -> benchmark = False
        Trainer(benchmark=True)        -> benchmark = True   ← 조용히 되살림

    즉 config 의 lightning.trainer.benchmark 가 True 면 enforce_determinism() 은
    아무 효과 없는 죽은 코드가 되고, 로그만 "benchmark=False" 라고 거짓말한다.
    config 를 benchmark: False 로 고쳤으므로 여기서 실제로 그런지 확인한다.
    """
    if torch.backends.cudnn.benchmark:
        raise RuntimeError(
            "Trainer 생성 후 cudnn.benchmark 가 True 로 되살아났습니다. "
            "config 의 lightning.trainer.benchmark 를 False 로 두세요 "
            "(enforce_determinism() 보다 Trainer 가 나중에 실행되므로 Trainer 가 이깁니다)."
        )
    print(
        f"[repro] Trainer 생성 후 확인: cudnn.benchmark={torch.backends.cudnn.benchmark}, "
        f"deterministic={torch.backends.cudnn.deterministic}"
    )


def zero_init_action_embed(model) -> None:
    """action_embed 의 마지막 선형층을 0 으로 초기화한다.

    act_emb = 0  ->  emb = time_emb  ->  학습 0스텝에 순정 DynamiCrafter 와 완전히 동일.
    사전학습 1.4B 를 100% 보존한 채 액션 청취 능력만 0 에서부터 배운다.
    (AdaLN-Zero / ControlNet 과 같은 원리)

    이게 없으면 랜덤 초기값이 첫 스텝부터 사전학습 백본을 헤집는다.
    """
    unet = model.model.diffusion_model
    if not getattr(unet, "action_conditioned", False):
        print("[zero-init] action_conditioned=False -> 액션 조건화가 꺼져 있습니다")
        return
    if not getattr(unet, "add_act_time_emb", False):
        raise RuntimeError(
            "add_act_time_emb=False 입니다. 이러면 time_embed 출력이 절반(640)이 되어 "
            "1.4B 사전학습 가중치가 로드되지 않습니다. config 에서 True 로 바꾸세요."
        )
    last = unet.action_embed[-1]
    torch.nn.init.zeros_(last.weight)
    torch.nn.init.zeros_(last.bias)
    print(f"[zero-init] action_embed[-1] {tuple(last.weight.shape)} -> 0")
    print(f"[zero-init] null_action_emb 최대절대값 = {unet.null_action_emb.abs().max().item():.6f}")


def verify_load(model, model_cfg) -> None:
    """1.4B 가 실제로 로드됐는지 매 실행마다 검증한다. 조용한 실패를 막는다."""
    unet = model.model.diffusion_model
    n = sum(p.numel() for p in unet.parameters())
    print(f"[load] UNet 파라미터 {n / 1e9:.3f}B")
    if n < 1.0e9:
        raise RuntimeError(
            f"UNet 이 {n / 1e6:.0f}M 입니다. 1.4B 가 아닙니다. "
            "config 의 model_channels 를 확인하세요 (베이스라인 32 -> 원본 320)."
        )
    prefixes = list(model_cfg.get("only_reload_modules", []))
    if "model.diffusion_model" not in prefixes:
        raise RuntimeError(
            "only_reload_modules 에 'model.diffusion_model' 이 없습니다. "
            "이러면 1.4B 사전학습 UNet 을 버리고 맨바닥부터 학습합니다 "
            "(= 데이콘 베이스라인이 0.517 에 머문 원인)."
        )
    w = unet.input_blocks[0][0].weight
    print(f"[load] input_blocks.0.0.weight std={w.std().item():.5f} mean={w.mean().item():.5f}")
    print(f"[load] only_reload_modules = {prefixes}")


def verify_action_dims(data, config) -> None:
    """데이터의 액션 차원과 config 의 action_dims 가 맞물리는지 확인한다.

    안 맞으면 학습 도중이 아니라 지금 터지는 게 낫다 (2.4일을 날리지 않게).
    """
    sample = data.train_dataset[0]
    data_dim = sample["act"].shape[-1]
    cfg_dim = config.model.params.unet_config.params.action_dims
    print(f"[data] act {tuple(sample['act'].shape)} | video {tuple(sample['video'].shape)}")
    if data_dim != cfg_dim:
        raise RuntimeError(
            f"데이터의 액션 차원({data_dim}) != config 의 action_dims({cfg_dim}). "
            "patch_dataset 의 add_delta 설정과 config 를 맞추세요."
        )
    print(f"[data] action_dims 일치: {data_dim}")


if __name__ == "__main__":
    now, local_rank, global_rank, num_rank = get_env_vars()

    parser = get_parser()
    parser = Trainer.add_argparse_args(parser)
    args, unknown = parser.parse_known_args()

    seed_everything(args.seed)
    enforce_determinism()
    patch_attention.apply()
    # 합성 레이어로 3개 경로(self / text-cross / image-cross) 수치 동등성 확인.
    # 몇 초면 끝나므로 매 실행 돌린다. 조용히 틀린 어텐션으로 57시간을 태우는 것보다 싸다.
    if not patch_attention.verify():
        raise RuntimeError("SDPA 패치가 원본과 다른 출력을 냅니다. 학습 중단.")
    patch_attention.reset_fallback_count()  # verify 가 센 것을 지우고 학습분만 센다
    patch_dataset.apply(add_delta=True)
    patch_checkpoint.apply()  # save_only_unet 체크포인트로도 resume 되게
    # ★8-bit Adam (IC_ADAM8BIT=1): 옵티마이저 상태 11GB→~3GB (perceptual/L_idm 손실 공간 확보)★
    if os.environ.get("IC_ADAM8BIT") == "1":
        import bitsandbytes as bnb
        torch.optim.AdamW = bnb.optim.AdamW8bit
        print("[adam8bit] torch.optim.AdamW → bnb.AdamW8bit (~8GB 절감)", flush=True)
    # ★Vidarc 마스크 손실 (IC_MASK=1 일 때만). plain 런은 영향 없음.★
    if os.environ.get("IC_MASK") == "1":
        import patch_mask_loss
        patch_mask_loss.apply()

    configs = [OmegaConf.load(cfg) for cfg in args.base]
    config = OmegaConf.merge(*configs, OmegaConf.from_dotlist(unknown))
    lightning_config = config.pop("lightning", OmegaConf.create())
    trainer_config = lightning_config.get("trainer", OmegaConf.create())

    logger, workdir, ckptdir, cfgdir, loginfo = prepare_logger(
        lightning_config, config, global_rank, now
    )
    # get_trainer_callbacks 는 'model_checkpoint' 키에만 dirpath 를 주입한다.
    # 우리가 추가한 resume_checkpoint 는 dirpath 없이 로거 폴더로 새므로 여기서 강제한다.
    if "resume_checkpoint" in lightning_config.get("callbacks", {}):
        lightning_config.callbacks.resume_checkpoint.params.dirpath = str(ckptdir)
        print(f"[resume] 복구 체크포인트 위치 -> {ckptdir}")

    # 모델 ---------------------------------------------------------------
    model = get_model(config.model, workdir)  # 내부에서 load_checkpoints() -> 1.4B 주입
    # ★IC_FROMSCRATCH=1: 맨바닥 학습 (UNet 로드 안 함, VAE/CLIP만). verify_load 우회★
    _fromscratch = os.environ.get("IC_FROMSCRATCH") == "1"
    if _fromscratch:
        unet = model.model.diffusion_model
        n = sum(p.numel() for p in unet.parameters())
        print(f"[fromscratch] ★맨바닥 학습★: UNet {n/1e6:.1f}M (사전학습 로드 안 함, VAE/CLIP만)")
    else:
        verify_load(model, config.model)
    # ★액션 cross-attn (IC_XATTN=1 일 때만). plain 런은 영향 없음.★
    #   patch_attention(SDPA) 뒤 + configure_optimizers 전에 부착 → 새 파라미터가 옵티마이저 포함.
    #   zero-init(alpha=0) 이라 0스텝엔 base 모델 그대로 (resume/warm-start 모두 이 뒤에서 로드).
    if os.environ.get("IC_XATTN") == "1":
        import patch_cross_attn
        patch_cross_attn.apply(model)
    # ★L_idm inverse-dynamics 손실 (IC_LIDM=1 일 때만). plain 런은 영향 없음.★
    #   model.p_losses/apply_model 을 감싼다. IDM 은 얼려서 별도 로드(device 지연이동).
    #   γ/t_gate/warmup/snr 은 env 로 조정. 규정안전(자체IDM·train타깃·URDF무).
    if os.environ.get("IC_LIDM") == "1":
        import patch_lidm
        patch_lidm.apply(
            model,
            gamma=float(os.environ.get("IC_LIDM_GAMMA", "0.05")),
            margin=float(os.environ.get("IC_LIDM_MARGIN", "0.09")),
            t_gate=(int(os.environ.get("IC_LIDM_TLO", "200")),
                    int(os.environ.get("IC_LIDM_THI", "600"))),
            snr_weight=os.environ.get("IC_LIDM_SNR") == "1",
            warmup=int(os.environ.get("IC_LIDM_WARMUP", "1500")),
        )
    # ★L_idm v2 (IC_LIDM2=1): 새 IDMv2(latent+GRU), 절대6dim, t<0.3, 자체IDM(규정clean).★
    if os.environ.get("IC_LIDM2") == "1":
        import patch_lidm_v2
        patch_lidm_v2.apply(
            model,
            lam=float(os.environ.get("IC_LIDM2_LAM", "0.3")),
            t_gate_frac=float(os.environ.get("IC_LIDM2_TGATE", "0.3")),
            warmup=int(os.environ.get("IC_LIDM2_WARMUP", "500")),
        )
    # ★DINO+Video perceptual 손실 (IC_PERC=1 일 때만). 공개모델(timm/torchvision) 독립로드.★
    if os.environ.get("IC_PERC") == "1":
        import patch_perceptual
        patch_perceptual.apply(
            model,
            lam=float(os.environ.get("IC_PERC_LAM", "1.0")),
            t_gate_frac=float(os.environ.get("IC_PERC_TGATE", "0.3")),
            warmup=int(os.environ.get("IC_PERC_WARMUP", "500")),
            n_frames=int(os.environ.get("IC_PERC_NF", "4")),
        )
    # ★웜스타트: IC_WARMSTART 체크포인트(예: 80k)에서 UNet+action_embed 로드 → zero_init 생략★
    #   80k 는 옵티마이저 상태가 없어 "resume" 불가 → 가중치만 웜스타트 + 새 옵티마이저.
    warm = os.environ.get("IC_WARMSTART")
    if warm:
        sd = torch.load(warm, map_location="cpu", weights_only=False)
        sd = sd.get("state_dict", sd)
        missing, unexpected = model.load_state_dict(sd, strict=False)
        n_act = sum(1 for k in sd if "action_embed" in k)
        print(f"[warmstart] {warm}")
        print(f"[warmstart]   로드: 누락 {len(missing)} / 예상외 {len(unexpected)} / action_embed 키 {n_act}개")
        print("[warmstart]   ★zero_init 생략★ (웜스타트 모델의 action_embed 이미 학습됨)")
    elif _fromscratch:
        print("[fromscratch] ★zero_init 생략★ (맨바닥이라 보호할 사전학습 UNet 없음)")
    else:
        zero_init_action_embed(model)
    model = set_model_lr(model, config.model, num_rank, config.data.params.batch_size)

    if model.use_ema:
        model.model_ema = LitEma(model.model)  # 원본 로직. 사전학습 로드 후 EMA 재생성.
        print("[ema] LitEma 재생성 (로드된 1.4B 기준)")

    # 데이터 -------------------------------------------------------------
    data = instantiate_from_config(config.data)
    data.setup()
    print(f"[data] train {len(data.train_dataset)} clips / val {len(data.val_dataset)} clips")
    verify_action_dims(data, config)

    # 트레이너 -----------------------------------------------------------
    trainer = get_trainer(
        lightning_config=lightning_config,
        trainer_config=trainer_config,
        config=config,
        args=args,
        workdir=workdir,
        ckptdir=ckptdir,
        logger=logger,
    )
    assert_determinism()  # Trainer 가 cudnn.benchmark 를 되살리지 않았는지 확인
    trainer.callbacks.append(NaNGuard())
    trainer.callbacks.append(AttentionGuard())

    # 이어서 학습 --------------------------------------------------------
    resume_ckpts = sorted(
        Path(ckptdir).glob("resume-*.ckpt"), key=lambda p: p.stat().st_mtime, reverse=True
    )
    ckpt_path = str(resume_ckpts[0]) if resume_ckpts else None
    start_step = 0
    if ckpt_path:
        start_step = int(torch.load(ckpt_path, map_location="cpu", weights_only=False)["global_step"])
        print(f"[resume] 이어서 학습: {ckpt_path} (global_step={start_step})")
    else:
        print("[resume] 이전 체크포인트 없음 -> 처음부터")
    config_max_steps = int(trainer_config.get("max_steps", 100000))

    print(f"\n[train] 시작. 체크포인트 -> {ckptdir}")
    t0 = time.time()
    trainer.fit(model, data, ckpt_path=ckpt_path)

    # 스모크에서 예산(스텝시간/VRAM)을 읽기 위한 요약. 전체 런에서도 무해하다.
    el = time.time() - t0
    done = trainer.global_step - (start_step or 0)
    accum = int(trainer.accumulate_grad_batches)
    peak = torch.cuda.max_memory_allocated() / 1e9
    total = torch.cuda.get_device_properties(0).total_memory / 1e9
    print("\n" + "=" * 60)
    print(f"[예산] 경과 {el:.1f}초 / 옵티마이저 스텝 {done}개 (accum={accum} -> 배치 {done * accum}개)")
    print(f"[예산] 피크 VRAM {peak:.2f} / {total:.1f} GB  (헤드룸 {total - peak:.2f} GB)")
    if done > 0:
        per_batch = el / (done * accum)
        # 항상 100k 스텝 기준으로 환산한다 (스모크에서 max_steps 를 낮춰도 의미가 있게).
        full_h = per_batch * 100_000 * accum / 3600
        print(f"[예산] 배치당 {per_batch:.3f}초 -> 100k 스텝 환산 약 {full_h:.1f}시간 "
              f"({full_h / 24:.2f}일)")
        print("[예산] ※ 스모크에서는 워커 기동/첫 배치/체크포인트 쓰기가 섞여 크게 과대추정된다. "
              "정상 스텝시간은 진행바의 연속 배치 간 델타로 볼 것.")
        print(f"[예산] max_time = {trainer_config.get('max_time')}")
    print("=" * 60)
