from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from mmr.models.base import GenerateConfig, MultimodalPolicy
from mmr.mcts.reflection import ReflectionExample, SimpleReflectionGenerator, aggregate_reflection_value
from mmr.mcts.visual_reward import VisualRewardConfig, visual_relevance_reward
from mmr.utils import exact_match, safe_mean


@dataclass
class MCTSConfig:
    # Expansion
    expand_samples: int = 12  # k: 每次扩展采样候选动作数
    keep_topk: int = 5  # 视觉一致性筛选保留前 K
    # Simulation
    rollouts_per_child: int = 4
    max_steps: int = 8
    # Selection
    ucb_c: float = 1.4
    # Reward mixing
    w_ans: float = 1.0
    w_vis: float = 0.4
    w_ref: float = 0.6
    # Candidate node threshold
    node_reward_threshold: float = 0.0

    gen_cfg: GenerateConfig = field(default_factory=lambda: GenerateConfig(max_new_tokens=64, temperature=0.9, top_p=0.95))
    vis_cfg: VisualRewardConfig = field(default_factory=VisualRewardConfig)


@dataclass
class Trajectory:
    steps: List[str]
    final_answer: str
    is_correct: bool


@dataclass
class Node:
    history_steps: List[str]
    parent: Optional["Node"] = None
    children: Dict[str, "Node"] = field(default_factory=dict)  # action_text -> child node
    N: int = 0  # visit count
    W: float = 0.0  # total value
    Q: float = 0.0  # mean value
    # cached rewards
    vis_step_reward: Optional[float] = None  # 当前扩展动作的视觉奖励（对 edge）

    def ucb(self, c: float) -> float:
        if self.parent is None:
            return self.Q
        return self.Q + c * math.sqrt(math.log(self.parent.N + 1) / (self.N + 1e-6))


class MCTSReflector:
    """
    对应你文中 MCTS 四阶段：
    - Selection: UCB 选择候选节点
    - Expansion: 采样动作 + 视觉一致性筛选保留 TopK
    - Simulation: 从子节点 rollouts，得到正确/错误路径，并生成反思修正路径
    - Backpropagation: 将综合奖励回溯更新 (N, W, Q)
    """

    def __init__(self, policy: MultimodalPolicy, cfg: MCTSConfig):
        self.policy = policy
        self.cfg = cfg
        self.reflector = SimpleReflectionGenerator()

    def _select(self, root: Node) -> Node:
        node = root
        while node.children:
            # 选择 UCB 最大的子节点
            node = max(node.children.values(), key=lambda ch: ch.ucb(self.cfg.ucb_c))
        return node

    def _expand(self, question: str, image_path: str, node: Node) -> List[Tuple[str, Node]]:
        # 采样 expand_samples 个候选动作
        candidates: List[Tuple[str, float]] = []
        for _ in range(self.cfg.expand_samples):
            action = self.policy.generate_reasoning_step(
                question=question,
                image_path=image_path,
                history_steps=node.history_steps,
                cfg=self.cfg.gen_cfg,
            )
            action = action.strip()
            if not action:
                continue
            # 视觉一致性评分（动作级）
            v = visual_relevance_reward(self.policy, question, image_path, action, self.cfg.vis_cfg)
            candidates.append((action, v))

        # 去重并按视觉评分排序，保留 TopK
        best: Dict[str, float] = {}
        for a, v in candidates:
            if a not in best or v > best[a]:
                best[a] = v
        ranked = sorted(best.items(), key=lambda x: x[1], reverse=True)[: self.cfg.keep_topk]

        expanded: List[Tuple[str, Node]] = []
        for action, v in ranked:
            if action in node.children:
                continue
            child = Node(history_steps=node.history_steps + [action], parent=node)
            child.vis_step_reward = float(v)
            node.children[action] = child
            expanded.append((action, child))
        return expanded

    def _simulate_child(
        self,
        question: str,
        image_path: str,
        gold_answer: str,
        child: Node,
    ) -> Tuple[float, List[Trajectory], List[ReflectionExample], float]:
        """
        返回：
        - R_node: 综合奖励
        - trajectories: rollouts 轨迹
        - reflections: 反思样本集合
        - ans_ratio: 正确率估计（用于 R_ans）
        """
        trajs: List[Trajectory] = []
        correct_steps_pool: List[List[str]] = []
        wrong_steps_pool: List[List[str]] = []

        for _ in range(self.cfg.rollouts_per_child):
            steps, ans = self.policy.rollout_to_answer(
                question=question,
                image_path=image_path,
                history_steps=child.history_steps,
                max_steps=self.cfg.max_steps,
                cfg=self.cfg.gen_cfg,
            )
            ok = exact_match(ans, gold_answer)
            trajs.append(Trajectory(steps=steps, final_answer=ans, is_correct=ok))
            (correct_steps_pool if ok else wrong_steps_pool).append(steps)

        ans_ratio = len(correct_steps_pool) / max(1, len(trajs))

        # 反思：对每条错误路径，配对一条正确路径（若存在）
        reflections: List[ReflectionExample] = []
        for wrong in wrong_steps_pool:
            correct = random.choice(correct_steps_pool) if correct_steps_pool else None
            reflections.append(self.reflector.generate(question=question, wrong_steps=wrong, correct_steps=correct))

        r_ref = aggregate_reflection_value(reflections) if reflections else 0.0

        # 视觉路径奖励：累积历史动作的视觉奖励（最小实现：平均）
        vis_rewards: List[float] = []
        n = child
        while n.parent is not None:
            if n.vis_step_reward is not None:
                vis_rewards.append(float(n.vis_step_reward))
            n = n.parent
        r_vis_path = safe_mean(list(reversed(vis_rewards))) if vis_rewards else 0.0

        # 综合奖励：R = w1*R_ans + w2*R_vis + w3*R_ref
        R = self.cfg.w_ans * float(ans_ratio) + self.cfg.w_vis * float(r_vis_path) + self.cfg.w_ref * float(r_ref)
        return float(R), trajs, reflections, float(ans_ratio)

    def _backprop(self, node: Node, value: float) -> None:
        n: Optional[Node] = node
        while n is not None:
            n.N += 1
            n.W += float(value)
            n.Q = n.W / n.N
            n = n.parent

    def run(
        self,
        sample_id: str,
        question: str,
        image_path: str,
        gold_answer: str,
        num_iters: int = 24,
    ) -> List[Dict]:
        """
        返回可直接写入 JSONL 的反思型数据条目列表。
        每条数据包含：原始问题/图像/标准答案/错误步骤/正确步骤/反思文本/反思修正轨迹/节点价值等。
        """
        root = Node(history_steps=[])
        outputs: List[Dict] = []

        for _ in range(num_iters):
            leaf = self._select(root)
            expanded = self._expand(question, image_path, leaf)
            if not expanded:
                # 没能扩展就回溯一个很小的值，避免卡死
                self._backprop(leaf, 0.0)
                continue

            for action, child in expanded:
                R, trajs, reflections, ans_ratio = self._simulate_child(question, image_path, gold_answer, child)
                if R < self.cfg.node_reward_threshold:
                    # 仍然回溯，但不产出数据（按你文中“仅保留奖励大于阈值节点”）
                    self._backprop(child, R)
                    continue

                self._backprop(child, R)

                # 组织输出：包括正确/错误轨迹与反思修正
                correct_trajs = [t for t in trajs if t.is_correct]
                one_correct = correct_trajs[0] if correct_trajs else None

                for ref in reflections or []:
                    outputs.append(
                        {
                            "id": sample_id,
                            "question": question,
                            "image_path": image_path,
                            "gold_answer": gold_answer,
                            "expanded_action": action,
                            "node_value": R,
                            "ans_ratio": ans_ratio,
                            "wrong_steps": ref.wrong_steps,
                            "correct_steps": one_correct.steps if one_correct else ref.correct_steps,
                            "reflection_text": ref.reflection_text,
                            "reflected_steps": ref.reflected_steps,
                            "reflection_value": ref.value,
                            # 轨迹级信息（用于 GRPO group）
                            "group_state_steps": leaf.history_steps,
                            "trajectory_steps": ref.reflected_steps,
                            "trajectory_return": R,
                        }
                    )

        return outputs
