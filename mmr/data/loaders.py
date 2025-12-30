from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional

from mmr.data.formats import RawSample, ReflectionTrace
from mmr.utils import read_jsonl


def load_raw_jsonl(path: str | Path) -> List[RawSample]:
    items = read_jsonl(path)
    out: List[RawSample] = []
    for it in items:
        out.append(
            RawSample(
                id=str(it.get("id") or it.get("sample_id") or len(out)),
                question=str(it["question"]),
                image_path=str(it["image_path"]),
                answer=str(it.get("answer") or it.get("gold_answer") or ""),
            )
        )
    return out


def load_reflection_traces(path: str | Path) -> List[ReflectionTrace]:
    items = read_jsonl(path)
    return [ReflectionTrace.from_dict(it) for it in items]


def group_traces_by_state(traces: List[ReflectionTrace]) -> Dict[str, List[ReflectionTrace]]:
    """
    GRPO 需要“共享相同起始状态”的轨迹群体。
    这里用 (id + group_state_steps) 作为 group key。
    """

    groups: Dict[str, List[ReflectionTrace]] = {}
    for t in traces:
        key = f"{t.id}||" + "||".join(t.group_state_steps)
        groups.setdefault(key, []).append(t)
    return groups
