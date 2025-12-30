from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

from mmr.utils import safe_mean


@dataclass
class ReflectionExample:
    wrong_steps: List[str]
    correct_steps: Optional[List[str]]
    reflection_text: str
    reflected_steps: List[str]
    value: float


class SimpleReflectionGenerator:
    """
    过程反思文本生成器（对应你文中 Simulation 中用 LLM 生成反思文本）。

    为避免引入额外大模型依赖，这里提供一个可跑的最小版本：
    - 输入一条错误路径 + 一条正确路径（若存在）
    - 输出：指出错误、给出纠正原则、并给出“从错误路径某步跳转到正确路径某步”的修正轨迹

    后续你可替换成真实的 LLM(ϕ) 调用（例如通过 API 或更强的本地模型）。
    """

    def generate(
        self,
        question: str,
        wrong_steps: List[str],
        correct_steps: Optional[List[str]],
    ) -> ReflectionExample:
        # 选择一个“分歧点”：这里用最简单的策略——最后一步前
        jump_from = max(0, len(wrong_steps) - 1)
        jump_to = 0
        if correct_steps:
            jump_to = max(0, min(jump_from, len(correct_steps) - 1))

        if correct_steps:
            reflection = (
                "反思：上述推理存在偏差。\n"
                f"- 错误发生在 Step {jump_from+1} 附近：该步虽然语言上自洽，但未能与图像线索/题意充分对齐。\n"
                "- 纠正策略：回到上一步，重新从图像中提取关键实体/数量关系，并沿着可验证的逻辑推进。\n"
                f"- 跳转修正：从错误路径 Step {jump_from+1} 回退，然后接入正确路径 Step {jump_to+1} 继续。\n"
            )
            reflected = wrong_steps[:jump_from] + correct_steps[jump_to:]
        else:
            # 没有可参考正确路径时，仍生成“自我纠错”范式，但价值较低
            reflection = (
                "反思：当前推理可能存在不可靠之处。\n"
                "- 纠正策略：回到图像证据，明确可观察事实，再重建推理链。\n"
            )
            reflected = wrong_steps

        # 反思价值：是否包含“错误+纠正+跳转”要素
        has_error = "错误" in reflection
        has_fix = ("纠正" in reflection) or ("修正" in reflection)
        has_jump = "跳转" in reflection
        value = 0.2 + 0.3 * float(has_error) + 0.3 * float(has_fix) + 0.2 * float(has_jump)

        return ReflectionExample(
            wrong_steps=wrong_steps,
            correct_steps=correct_steps,
            reflection_text=reflection.strip(),
            reflected_steps=reflected,
            value=float(value),
        )


def aggregate_reflection_value(examples: List[ReflectionExample]) -> float:
    return safe_mean([ex.value for ex in examples])
