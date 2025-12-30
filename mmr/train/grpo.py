from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F

from mmr.data.formats import ReflectionTrace
from mmr.utils import safe_mean, safe_std


@dataclass
class GRPOConfig:
    lr: float = 1e-5
    max_length: int = 512
    clip_adv: float = 5.0


def compute_group_advantages(traces: List[ReflectionTrace]) -> List[float]:
    """
    对应你文中：
    - 轨迹级回报 R_i（这里用 trace.trajectory_return）
    - 群体均值/标准化
    - 优势 A_i = (R_i - mean) / std
    """

    returns = [float(t.trajectory_return) for t in traces]
    m = safe_mean(returns)
    s = safe_std(returns)
    adv = [(r - m) / s for r in returns]
    return adv


def grpo_loss_from_logprobs(logprobs: torch.Tensor, advantages: torch.Tensor) -> torch.Tensor:
    """
    最小实现的 GRPO 目标：
    maximize E[ A * log π(trajectory) ]
    => minimize -E[ A * log π ]
    """

    return -(advantages * logprobs).mean()
