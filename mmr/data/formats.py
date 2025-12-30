from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional


@dataclass
class RawSample:
    id: str
    question: str
    image_path: str
    answer: str


@dataclass
class ReflectionTrace:
    """
    MCTS 输出的反思型训练样本（对应你文中 ①~⑦ 的信息）。
    """

    id: str
    question: str
    image_path: str
    gold_answer: str

    wrong_steps: List[str]
    correct_steps: Optional[List[str]]
    reflection_text: str
    reflected_steps: List[str]

    # 用于训练/GRPO 的附加字段
    node_value: float
    trajectory_return: float
    group_state_steps: List[str]
    trajectory_steps: List[str]

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ReflectionTrace":
        return cls(
            id=str(d["id"]),
            question=str(d["question"]),
            image_path=str(d["image_path"]),
            gold_answer=str(d.get("gold_answer") or d.get("answer") or ""),
            wrong_steps=list(d.get("wrong_steps") or []),
            correct_steps=(list(d["correct_steps"]) if d.get("correct_steps") is not None else None),
            reflection_text=str(d.get("reflection_text") or ""),
            reflected_steps=list(d.get("reflected_steps") or d.get("trajectory_steps") or []),
            node_value=float(d.get("node_value") or 0.0),
            trajectory_return=float(d.get("trajectory_return") or d.get("node_value") or 0.0),
            group_state_steps=list(d.get("group_state_steps") or []),
            trajectory_steps=list(d.get("trajectory_steps") or d.get("reflected_steps") or []),
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "question": self.question,
            "image_path": self.image_path,
            "gold_answer": self.gold_answer,
            "wrong_steps": self.wrong_steps,
            "correct_steps": self.correct_steps,
            "reflection_text": self.reflection_text,
            "reflected_steps": self.reflected_steps,
            "node_value": self.node_value,
            "trajectory_return": self.trajectory_return,
            "group_state_steps": self.group_state_steps,
            "trajectory_steps": self.trajectory_steps,
        }
