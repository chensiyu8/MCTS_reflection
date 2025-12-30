from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import torch
import torch.nn.functional as F

from mmr.models.base import MultimodalPolicy


@dataclass
class VisualRewardConfig:
    """
    视觉相关性奖励（对应你文中 Expansion 的视觉一致性筛选信号）：

    核心形式（按文字复现为可计算版本）：
    - 提取倒数第 L 层跨模态隐藏表示
    - 对每个文本 token，计算与所有 patch token 的相似度
    - 对每个 token 取 max_p(sim)，再对 token 求平均

    alpha: 视觉相关性阈值（用于筛选/裁剪）
    use_relu: 是否对 (sim - alpha) 做 ReLU，强化“至少对齐到某个 patch”
    """

    layer_from_top: int = 1
    alpha: float = 0.15
    use_relu: bool = True
    use_cosine: bool = True


def _select_visual_tokens_mask(token_count: int) -> torch.Tensor:
    """
    你文中 T_vis 是“与视觉条件相关的推理 token 集合”。
    真实系统可用词性/指代/视觉词表等方法选择，这里给出可跑的最小实现：默认全选。
    """

    return torch.ones(token_count, dtype=torch.bool)


@torch.no_grad()
def visual_relevance_reward(
    policy: MultimodalPolicy,
    question: str,
    image_path: str,
    candidate_step_text: str,
    cfg: VisualRewardConfig,
) -> float:
    h = policy.cross_modal_hidden_for_text(
        question=question,
        image_path=image_path,
        text=candidate_step_text,
        layer_from_top=cfg.layer_from_top,
    )

    text_h = h.text_hidden  # [T, D]
    patch_h = h.patch_hidden  # [P, D]
    if text_h.numel() == 0 or patch_h.numel() == 0:
        return 0.0

    if cfg.use_cosine:
        text_h = F.normalize(text_h, dim=-1)
        patch_h = F.normalize(patch_h, dim=-1)

    # sim[t,p] = <h_t, v_p>
    sim = text_h @ patch_h.transpose(0, 1)  # [T, P]
    max_sim = sim.max(dim=1).values  # [T]

    mask = _select_visual_tokens_mask(max_sim.shape[0]).to(max_sim.device)
    max_sim = max_sim[mask]
    if max_sim.numel() == 0:
        return 0.0

    if cfg.use_relu:
        # 强化“超过阈值才算显式对齐”
        score = torch.relu(max_sim - cfg.alpha).mean()
    else:
        score = max_sim.mean()

    return float(score.item())
