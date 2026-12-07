# Action-Conditioned Video Prediction on Real Robot Data (SO-100)

Inha AI Challenge 2026 (Inha Univ. AI Convergence Research Center × DACON) — **6th / 41 teams**

Given a start frame and a 16-step action sequence of a real SO-100 6-DOF robot arm, the model generates the next 16 video frames.
This repo contains the full training / inference pipeline built on top of the official challenge kit.

| Stage | Leaderboard score (lower is better) |
| --- | --- |
| Provided baseline (11M) | 0.5170 |
| 1.4B backbone restored + action conditioning | 0.2021 |
| + FreeAction CFG (action-only guidance) | 0.1856 |
| + perceptual loss (final) | **0.1713** |

## What I did

1. **Traced the baseline's lineage.** Package names and leftover imports led back to AVID (Microsoft Research, arXiv 2410.12822), a fork of DynamiCrafter. The kit shipped an 11M scaled-down model with the 1.4B pretrained weights blocked in two places. I restored the 1.4B DynamiCrafter backbone. → [`docs/lineage.md`](docs/lineage.md)
2. **Stable fine-tuning of the 1.4B backbone.** A new `action_embed` is zero-initialized, so at step 0 the model is identical to the pretrained one and the pretraining is not destroyed by random action features.
3. **Fixing real-robot data mismatches.** Delta-action channels were added to absolute joint angles (6 → 12 dims, invariant to per-robot calibration offsets). Correcting a wrong fps embedding alone improved the local score by 21% (0.4386 → 0.3463).
4. **Perceptual loss + selective action guidance.** DINOv2 / r3d_18 feature-distance loss at low-noise timesteps, and a classifier-free guidance at inference that nulls *only* the action condition to amplify its effect (FreeAction CFG).

Design principle: the official challenge-kit files are never modified. All changes are injected as runtime patches (`patch_*.py`) from the entry points `run_train.py` / `run_infer.py`.

## Repository layout

```
docs/
├─ REPRODUCE.md            full reproduction guide (Korean)
├─ lineage.md              DynamiCrafter → AVID → challenge kit → ours, with evidence
└─ reproduce/
   ├─ 00_smoke.sh … 04_score.sh   stage scripts (smoke → base → finetune → infer → score)
   ├─ common.sh / env_setup.sh
   └─ code/
      ├─ train/   run_train.py, patch_*.py, config_1p4B*.yaml
      ├─ infer/   run_infer.py, patch_action_cfg.py, config_gen_*.yaml
      └─ outputs/geo/idm_v2.pt     small inverse-dynamics model used by the optional IDM loss
requirements.txt
```

## Quick start

Two external assets are required and are **not** included here:

- the DACON challenge data/kit (`open/`, downloaded from the competition page) placed at the repo root
- the DynamiCrafter 512 weights:
  `wget https://huggingface.co/Doubiiu/DynamiCrafter_512/resolve/main/model.ckpt -O open/baseline/checkpoints/backbone.ckpt`

```bash
bash docs/reproduce/env_setup.sh
bash docs/reproduce/00_smoke.sh        # sanity check (2 steps)
bash docs/reproduce/01_base.sh         # base run, 80k steps
bash docs/reproduce/02_finetune.sh     # perceptual-loss finetune, 5k steps
IC_CFG=2.0 bash docs/reproduce/03_infer.sh
IC_PREDS=<preds dir> bash docs/reproduce/04_score.sh
```

Details, environment toggles and expected scores: [`docs/reproduce/README.md`](docs/reproduce/README.md).

## Acknowledgements

Built on [DynamiCrafter](https://github.com/Doubiiu/DynamiCrafter) and [AVID](https://arxiv.org/abs/2410.12822), and the challenge kit provided by the organizers.

Author: Kim Hyemin (Inha University, Probabilistic Cognition & Reasoning Lab)
