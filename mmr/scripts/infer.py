from __future__ import annotations

import argparse

from tqdm import tqdm

from mmr.data.loaders import load_raw_jsonl
from mmr.models.base import GenerateConfig
from mmr.models.toy_mllm import ToyMLLM
from mmr.utils import write_jsonl


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt_dir", type=str, required=True)
    ap.add_argument("--input_jsonl", type=str, required=True)
    ap.add_argument("--out_jsonl", type=str, required=True)
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--max_steps", type=int, default=8)
    ap.add_argument("--max_new_tokens", type=int, default=64)
    args = ap.parse_args()

    samples = load_raw_jsonl(args.input_jsonl)
    model = ToyMLLM.load(args.ckpt_dir, device=args.device).eval()
    gen_cfg = GenerateConfig(max_new_tokens=args.max_new_tokens, temperature=0.7, top_p=0.9, do_sample=True)

    outs = []
    for s in tqdm(samples, desc="infer"):
        steps, ans = model.rollout_to_answer(
            question=s.question,
            image_path=s.image_path,
            history_steps=[],
            max_steps=args.max_steps,
            cfg=gen_cfg,
        )
        outs.append(
            {
                "id": s.id,
                "question": s.question,
                "image_path": s.image_path,
                "gold_answer": s.answer,
                "pred_answer": ans,
                "pred_steps": steps,
            }
        )

    write_jsonl(args.out_jsonl, outs)


if __name__ == "__main__":
    main()
