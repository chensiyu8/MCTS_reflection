from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F

from mmr.data.formats import ReflectionTrace
from mmr.models.toy_mllm import ToyMLLM


@dataclass
class SFTConfig:
    lr: float = 2e-5
    answer_weight: float = 1.0
    reasoning_weight: float = 0.5
    reflection_weight: float = 0.5
    max_length: int = 512


def _format_training_text(t: ReflectionTrace) -> Tuple[str, str, str]:
    """
    将一条反思样本组织成三段：
    - reasoning: 反思修正后的高质量推理路径
    - answer: 最终答案
    - reflection: 反思文本

    训练时分别对三段施加不同 loss mask。
    """

    reasoning = "\n".join([f"Step {i+1}: {s}" for i, s in enumerate(t.reflected_steps)])
    answer = t.gold_answer
    reflection = t.reflection_text
    return reasoning, answer, reflection


def build_sft_batch(model: ToyMLLM, traces: List[ReflectionTrace], device: torch.device, max_length: int) -> Dict[str, torch.Tensor]:
    """
    统一构建“图像前缀 + 文本”输入，并产生三个 mask：
    - answer_mask, reasoning_mask, reflection_mask 对应你文中三项损失。

    说明：Toy-MLLM 的 LM 接受 inputs_embeds，因此这里直接构建 token ids，
    后续在 forward 里用 prefix embeds 拼接。
    """

    prompts: List[str] = []
    spans: List[Tuple[int, int, int]] = []  # (reason_end, answer_end, full_end) in token indices (text-only)

    for t in traces:
        reasoning, answer, reflection = _format_training_text(t)
        # 统一模板：问题 + 推理 + 最终答案 + 反思
        txt = (
            "You are a multimodal reasoning assistant.\n"
            f"Question: {t.question.strip()}\n"
            "Reasoning:\n"
            f"{reasoning}\n"
            "Final Answer: "
            f"{answer}\n"
            "Reflection:\n"
            f"{reflection}\n"
        )
        # 计算各段 token 边界
        prefix_txt = (
            "You are a multimodal reasoning assistant.\n"
            f"Question: {t.question.strip()}\n"
            "Reasoning:\n"
        )
        reason_txt = f"{reasoning}\n"
        ans_prefix = "Final Answer: "
        ans_txt = f"{answer}\n"
        ref_prefix = "Reflection:\n"

        tok0 = model.tokenizer(prefix_txt, add_special_tokens=False)["input_ids"]
        tok1 = model.tokenizer(reason_txt, add_special_tokens=False)["input_ids"]
        tok2 = model.tokenizer(ans_prefix, add_special_tokens=False)["input_ids"]
        tok3 = model.tokenizer(ans_txt, add_special_tokens=False)["input_ids"]
        tok4 = model.tokenizer(ref_prefix, add_special_tokens=False)["input_ids"]
        tok5 = model.tokenizer(reflection + "\n", add_special_tokens=False)["input_ids"]

        reason_end = len(tok0) + len(tok1)
        answer_end = reason_end + len(tok2) + len(tok3)
        full_end = answer_end + len(tok4) + len(tok5)

        prompts.append(txt)
        spans.append((reason_end, answer_end, full_end))

    enc = model.tokenizer(
        prompts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_length,
    )
    input_ids = enc["input_ids"].to(device)
    attn = enc["attention_mask"].to(device)

    # labels: shift by 1 inside LM loss
    labels = input_ids.clone()
    labels[input_ids == model.tokenizer.pad_token_id] = -100

    # 三个 mask（按 token index 近似切分；若被截断，mask 自动短）
    B, T = input_ids.shape
    reasoning_mask = torch.zeros((B, T), dtype=torch.bool, device=device)
    answer_mask = torch.zeros((B, T), dtype=torch.bool, device=device)
    reflection_mask = torch.zeros((B, T), dtype=torch.bool, device=device)

    for i, (reason_end, answer_end, full_end) in enumerate(spans):
        # 这里只对“内容 token”加 mask：reasoning 是 tok1 区间，answer 是 tok3 区间，reflection 是 tok5 区间
        # 为简化：用边界差分近似，要求模板稳定
        r0 = 0
        r1 = min(reason_end, T)
        a1 = min(answer_end, T)
        f1 = min(full_end, T)

        # reasoning 内容在 [prefix_reasoning, reason_end)
        reasoning_mask[i, :r1] = True
        # answer 内容在 [reason_end, answer_end)
        answer_mask[i, r1:a1] = True
        # reflection 内容在 [answer_end, full_end)
        reflection_mask[i, a1:f1] = True

    return {
        "input_ids": input_ids,
        "attention_mask": attn,
        "labels": labels,
        "reasoning_mask": reasoning_mask,
        "answer_mask": answer_mask,
        "reflection_mask": reflection_mask,
    }


def sft_loss(model_out_logits: torch.Tensor, labels: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """
    对指定 mask 区域计算自回归交叉熵损失。
    """

    # shift
    logits = model_out_logits[:, :-1, :].contiguous()
    target = labels[:, 1:].contiguous()
    m = mask[:, 1:].contiguous()

    # 忽略 pad
    target2 = target.clone()
    target2[~m] = -100
    loss = F.cross_entropy(logits.view(-1, logits.size(-1)), target2.view(-1), ignore_index=-100)
    return loss
