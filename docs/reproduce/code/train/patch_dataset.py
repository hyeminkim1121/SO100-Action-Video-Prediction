"""LeRobot SO-100 데이터셋의 버그 2개를 고치고, delta 액션 채널을 추가한다.

원본(open/baseline/challenge_kit/src/ldwma/datasets/lerobot_so100.py)을 수정하지 않고
런타임에 덮어쓴다. 코드 제출 시 우리 변경분이 이 파일 하나로 드러나게 하기 위함.

────────────────────────────────────────────────────────────────────────
[버그 1] 워커 8개가 같은 난수열을 뽑는다

원본은 __init__ 에서 만든 self.rng = random.Random(seed) 를
__getitem__ 의 start_idx = self.rng.randint(...) 에서 재사용한다.

num_workers=8 이면 fork 로 rng 상태가 통째로 복제되므로 8개 워커가 완전히 같은
난수열을 생성한다. 샘플 다양성이 1/8 로 줄어든다.
(PyTorch DataLoader 는 워커마다 전역 random 모듈은 재시드하지만,
 dataset 인스턴스가 들고 있는 random.Random 객체는 건드리지 않는다)

수정: 학습 시 전역 random 을 쓴다. DataLoader 가 워커/에폭마다 base_seed+worker_id 로
      재시드해주므로 워커간 중복이 사라지고 에폭마다 다른 창이 뽑힌다.

────────────────────────────────────────────────────────────────────────
[버그 2] 검증셋의 시작 프레임이 매번 바뀐다

val 데이터셋도 같은 __getitem__ 을 쓰므로 평가할 때마다 다른 16프레임 창이 뽑힌다.
로컬 스코어가 흔들려서 "개선됐는지"를 판단할 수 없다.

수정: train=False 이면 index 로만 결정되는 고정 시작점을 쓴다.

────────────────────────────────────────────────────────────────────────
[개선] delta 액션 채널 (action_dims 6 -> 12)

측정 결과:
    절대 관절각(정규화) : 범위 ±3σ 이상, 카메라/로봇 캘리브레이션에 의존
    delta (a_t - a_0)  : 평균 0.3369, 최대 3.998   -> 10배 좁고 캘리브레이션 불변

절대각만 주면 모델이 "이미지 속 팔이 지금 몇 도인지"를 스스로 추론해서 빼야 한다.
delta 를 직접 주면 그 부담이 사라지고, 128개 데이터셋에 걸쳐 의미가 일관된다.
action_embed 는 어차피 새로 학습하므로 차원을 늘리는 비용은 0.

⚠️ config 의 action_dims 와 반드시 짝을 맞출 것. 추론 경로도 같은 함수를 써야 한다.
────────────────────────────────────────────────────────────────────────
"""

from __future__ import annotations

import random

import torch


def add_delta_channels(act: torch.Tensor) -> torch.Tensor:
    """정규화된 액션에 delta 채널을 붙인다. (..., T, 6) -> (..., T, 12)

    delta = a_t - a_0 (초기 프레임 대비 변화량)
    학습과 추론이 반드시 같은 함수를 써야 하므로 여기 한 곳에만 둔다.
    """
    if act.shape[-1] != 6:
        raise ValueError(f"6차원 액션을 기대했는데 {act.shape[-1]}차원입니다.")
    delta = act - act[..., :1, :]
    return torch.cat([act, delta], dim=-1)


def apply(add_delta: bool = True, verbose: bool = True) -> None:
    """데이터셋 패치를 적용한다. 데이터셋 인스턴스 생성 전에 호출할 것."""
    import numpy as np
    import pandas as pd
    from ldwma.datasets.lerobot_so100 import (
        LeRobotSO100Dataset,
        _decode_video_clip,
        preprocess_video,
    )

    original_init = LeRobotSO100Dataset.__init__

    import os
    # ★비파괴 데이터 스킵★: env IC_SKIP_DATASETS="org/ds,org/ds,..." 인 example 만 제외 (파일 삭제 X)
    BLOCK = [s.strip() for s in os.environ.get("IC_SKIP_DATASETS", "").split(",") if s.strip()]

    def patched_init(self, *args, **kwargs):
        # 원본은 train 플래그를 쓰고 버린다. val 여부를 알아야 하므로 보존한다.
        self._is_train = kwargs.get("train", args[2] if len(args) > 2 else True)
        original_init(self, *args, **kwargs)
        if BLOCK:
            before = len(self.examples)
            self.examples = [e for e in self.examples
                             if not any(b in str(e["data_ref"]) for b in BLOCK)]
            self.dataset_paths = [p for p in self.dataset_paths
                                  if not any(b in str(p) for b in BLOCK)]
            if verbose:
                print(f"[dataset] ★블록리스트 {len(BLOCK)}개 데이터셋 스킵: "
                      f"{before}→{len(self.examples)} examples (-{before - len(self.examples)})★")

    def patched_getitem(self, index: int) -> dict:
        example = self.examples[index]
        max_start = example["length"] - self.traj_len * self.downsample

        if getattr(self, "_is_train", True):
            # 버그 1: 전역 random -> DataLoader 가 워커/에폭마다 재시드해준다
            start_idx = random.randint(0, max_start)
        else:
            # 버그 2: index 로만 결정 -> 언제 평가해도 같은 클립/창
            start_idx = random.Random(10_000 + index).randint(0, max_start)

        frame_indices = [start_idx + i * self.downsample for i in range(self.traj_len)]

        with self._materialize_file(example["data_ref"]) as data_path:
            table = pd.read_parquet(data_path, columns=["action"])
        actions = np.stack(table["action"].iloc[frame_indices].to_numpy()).astype(np.float32)
        if actions.shape[-1] != 6:
            raise ValueError(f"SO-100 액션 6차원을 기대했는데 {actions.shape[-1]}: {example['data_ref']}")

        with self._materialize_file(example["video_ref"]) as video_path:
            video = _decode_video_clip(video_path, frame_indices)

        act = torch.from_numpy(actions)
        if self.action_mean is not None and self.action_std is not None:
            act = (act - self.action_mean) / self.action_std
        if add_delta:
            act = add_delta_channels(act)

        return {
            "video": preprocess_video(video, self.target_height, self.target_width, self.pad),
            "act": act,
            "caption": example["task"],
            "fps": torch.tensor(example["fps"], dtype=torch.long),
            "frame_stride": torch.tensor(example["frame_stride"], dtype=torch.long),
            "start_idx": torch.tensor(start_idx, dtype=torch.long),
        }

    LeRobotSO100Dataset.__init__ = patched_init
    LeRobotSO100Dataset.__getitem__ = patched_getitem

    if verbose:
        print("[dataset] 워커 rng 중복 해소 (전역 random 사용)")
        print("[dataset] val 시작점 고정 (index 기반)")
        print(f"[dataset] delta 채널 {'ON (action_dims 6->12)' if add_delta else 'OFF'}")
