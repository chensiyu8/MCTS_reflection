from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Protocol, Tuple

import torch


@dataclass
class GenerateConfig:
    max_new_tokens: int = 64
    temperature: float = 0.8
    top_p: float = 0.95
    do_sample: bool = True


@dataclass
class CrossModalHidden:
    """
    统一暴露跨模态隐藏表征：
    - text_hidden: [T, D]（仅文本部分，对应推理动作/问题文本）
    - patch_hidden: [P, D]（图像 patch token）
    - image_hidden: [D]（图像全局表示，可选）
    """

    text_hidden: torch.Tensor
    patch_hidden: torch.Tensor
    image_hidden: Optional[torch.Tensor] = None


class MultimodalPolicy(Protocol):
    device: torch.device

    def generate_reasoning_step(
        self,
        question: str,
        image_path: str,
        history_steps: List[str],
        cfg: GenerateConfig,
    ) -> str:
        """在给定推理历史下生成一个新的推理动作（自然语言一步）。"""

    def rollout_to_answer(
        self,
        question: str,
        image_path: str,
        history_steps: List[str],
        max_steps: int,
        cfg: GenerateConfig,
    ) -> Tuple[List[str], str]:
        """从当前状态继续生成，直到输出最终答案或达到最大步数。返回(完整推理步骤序列, 最终答案字符串)。"""

    @torch.no_grad()
    def cross_modal_hidden_for_text(
        self,
        question: str,
        image_path: str,
        text: str,
        layer_from_top: int = 1,
    ) -> CrossModalHidden:
        """
        返回用于计算视觉相关性奖励的隐藏表征。
        layer_from_top=1 表示倒数第1层（最后一层），2 表示倒数第2层，依此类推。
        """

    def save(self, out_dir: str) -> None: ...

    @classmethod
    def load(cls, ckpt_dir: str, device: str = "cpu") -> "MultimodalPolicy": ...
