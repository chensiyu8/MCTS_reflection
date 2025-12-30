from __future__ import annotations

import argparse
import math

import torch
from torch.optim import AdamW
from tqdm import tqdm

from mmr.data.loaders import group_traces_by_state, load_reflection_traces
from mmr.models.toy_mllm import ToyMLLM
from mmr.train.grpo import GRPOConfig, compute_group_advantages, grpo_loss_from_logprobs


def _trajectory_prompt(question: str, steps: list[str]) -> str:
    reasoning = "\n".join([f"Step {i+1}: {s}" for i, s in enumerate(steps)])
    return (
        "You are a multimodal reasoning assistant.\n"
        f"Question: {question.strip()}\n"
        "Reasoning:\n"
        f"{reasoning}\n"
    )


def _prefix_embed(model: ToyMLLM, image_path: str, device: torch.device) -> torch.Tensor:
    patch_t, _ = model._encode_image_tokens(image_path)  # noqa: SLF001
    pref = model._select_prefix(patch_t)  # noqa: SLF001
    return pref.to(device)


@torch.no_grad()
def _logprob_of_trajectory(model: ToyMLLM, image_path: str, prompt: str, device: torch.device, max_length: int) -> torch.Tensor:
    """
    计算 log π(trajectory) 的最小实现：对 prompt 做 teacher-forcing，
    求所有 token 的 logprob 之和（忽略 padding）。
    """

    tok = model.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=max_length)
    input_ids = tok["input_ids"].to(device)
    attn = tok["attention_mask"].to(device)

    prefix = _prefix_embed(model, image_path, device).unsqueeze(0)  # [1,N,D]
    text_emb = model.lm.get_input_embeddings()(input_ids)  # [1,T,D]
    inputs_embeds = torch.cat([prefix, text_emb], dim=1)
    attn2 = torch.cat([torch.ones(prefix.shape[:2], device=device), attn], dim=1)

    out = model.lm(inputs_embeds=inputs_embeds, attention_mask=attn2, use_cache=False, return_dict=True)
    logits = out.logits  # [1,N+T,V]

    # 对齐：只对文本 token 段计算 logprob（prefix 不算）
    logits_t = logits[:, prefix.shape[1] : -1, :]  # [1,T-1,V]
    target = input_ids[:, 1:]  # [1,T-1]
    attn_t = attn[:, 1:].bool()

    logp = torch.log_softmax(logits_t, dim=-1)
    token_logp = logp.gather(-1, target.unsqueeze(-1)).squeeze(-1)  # [1,T-1]
    token_logp = token_logp.masked_fill(~attn_t, 0.0)
    return token_logp.sum(dim=1)  # [1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_jsonl", type=str, required=True)
    ap.add_argument("--init_dir", type=str, required=True)
    ap.add_argument("--out_dir", type=str, required=True)
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch_size", type=int, default=1)  # group 为单位，默认 1 个 group
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--max_length", type=int, default=512)
    ap.add_argument("--clip_adv", type=float, default=5.0)
    args = ap.parse_args()

    device = torch.device(args.device)
    traces = load_reflection_traces(args.train_jsonl)
    groups = list(group_traces_by_state(traces).values())

    model = ToyMLLM.load(args.init_dir, device=args.device).train()
    cfg = GRPOConfig(lr=args.lr, max_length=args.max_length, clip_adv=args.clip_adv)
    opt = AdamW(model.parameters(), lr=cfg.lr)

    steps_per_epoch = math.ceil(len(groups) / args.batch_size)
    for ep in range(args.epochs):
        model.train()
        pbar = tqdm(range(steps_per_epoch), desc=f"GRPO epoch {ep+1}/{args.epochs}")
        for i in pbar:
            batch_groups = groups[i * args.batch_size : (i + 1) * args.batch_size]
            if not batch_groups:
                continue

            losses = []
            for g in batch_groups:
                adv = compute_group_advantages(g)
                adv_t = torch.tensor(adv, device=device, dtype=torch.float32).clamp(-cfg.clip_adv, cfg.clip_adv)

                logps = []
                for tr in g:
                    prompt = _trajectory_prompt(tr.question, tr.trajectory_steps)
                    lp = _logprob_of_trajectory(model, tr.image_path, prompt, device, cfg.max_length)
                    logps.append(lp)
                logps_t = torch.cat(logps, dim=0)  # [G]

                loss_g = grpo_loss_from_logprobs(logps_t, adv_t)
                losses.append(loss_g)

            loss = torch.stack(losses).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            pbar.set_postfix({"loss": float(loss.item())})

    model.eval()
    model.save(args.out_dir)


if __name__ == "__main__":
    main()
