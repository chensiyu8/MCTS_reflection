from __future__ import annotations

import argparse
from pathlib import Path

from tqdm import tqdm

from mmr.data.loaders import load_raw_jsonl
from mmr.mcts.mcts import MCTSConfig, MCTSReflector
from mmr.models.toy_mllm import ToyMLLM, ToyMLLMConfig
from mmr.utils import write_jsonl


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_jsonl", type=str, required=True)
    ap.add_argument("--out_jsonl", type=str, required=True)
    ap.add_argument("--device", type=str, default="cpu")

    ap.add_argument("--num_iters", type=int, default=24)
    ap.add_argument("--expand_samples", type=int, default=12)
    ap.add_argument("--keep_topk", type=int, default=5)
    ap.add_argument("--rollouts_per_child", type=int, default=4)
    ap.add_argument("--max_steps", type=int, default=8)

    ap.add_argument("--w_ans", type=float, default=1.0)
    ap.add_argument("--w_vis", type=float, default=0.4)
    ap.add_argument("--w_ref", type=float, default=0.6)
    ap.add_argument("--node_reward_threshold", type=float, default=0.0)

    ap.add_argument("--vis_alpha", type=float, default=0.15)
    ap.add_argument("--vis_layer_from_top", type=int, default=1)

    args = ap.parse_args()

    samples = load_raw_jsonl(args.input_jsonl)
    policy = ToyMLLM(ToyMLLMConfig(), device=args.device).eval()

    cfg = MCTSConfig(
        expand_samples=args.expand_samples,
        keep_topk=args.keep_topk,
        rollouts_per_child=args.rollouts_per_child,
        max_steps=args.max_steps,
        w_ans=args.w_ans,
        w_vis=args.w_vis,
        w_ref=args.w_ref,
        node_reward_threshold=args.node_reward_threshold,
    )
    cfg.vis_cfg.alpha = args.vis_alpha
    cfg.vis_cfg.layer_from_top = args.vis_layer_from_top

    mcts = MCTSReflector(policy=policy, cfg=cfg)

    all_items = []
    for s in tqdm(samples, desc="MCTS-generate"):
        out = mcts.run(
            sample_id=s.id,
            question=s.question,
            image_path=s.image_path,
            gold_answer=s.answer,
            num_iters=args.num_iters,
        )
        all_items.extend(out)

    write_jsonl(args.out_jsonl, all_items)


if __name__ == "__main__":
    main()
